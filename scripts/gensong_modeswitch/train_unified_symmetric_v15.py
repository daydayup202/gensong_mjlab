"""From-scratch narrow-stance, strict-symmetry, high-stability 4W + 2W driving & mode-switching (v15)."""
from dataclasses import asdict, replace
from datetime import datetime
import inspect
import os
from pathlib import Path
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scripts.train import TrainConfig
from mjlab.tasks.gensong_easywheel import mdp
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from gensong_symmetry import gensong_symmetry_augmentation
from train_unified_contact_v9 import perturb_after_mode_change
from train_unified_speed_v12 import (
  lift_aware_stand_still,
  sharp_front_wheel_lift_2w,
)
from train_unified_symmetric_v14 import (
  delayed_mode_change_push_v14,
  drive_boosted_ang_vel_z_v14,
  drive_boosted_lin_vel_xy_v14,
  pen_wheel_mirror_pos,
  symmetric_reference_mode_pose_v14,
)
from unified_stage1_reference_v3 import JOINTS, make_reference_cfg

# Nominal straight-leg (leg_1=0, leg_2=0) wheel spans measured from MuJoCo kinematics.
NOMINAL_REAR_WHEEL_SPAN = 0.355
NOMINAL_FRONT_WHEEL_SPAN = 0.151


def pen_leg_joint_mirror_v15(
  env,
  asset_cfg: SceneEntityCfg,
  l2_scale: float = 25.0,
  l1_scale: float = 3.0,
) -> torch.Tensor:
  """Strong L2+L1 sum penalty on left-right leg joint mirror error (q_L + q_R != 0) across all 5 pairs."""
  q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  diff = q[:, :5] + q[:, 5:]
  return l2_scale * diff.square().sum(dim=1) + l1_scale * diff.abs().sum(dim=1)


def pen_leg_vel_mirror_v15(
  env,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Keep left and right leg joint velocities synchronized in mirror lockstep (qd_L + qd_R = 0)."""
  qd = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
  return (qd[:, :5] + qd[:, 5:]).square().sum(dim=1)


def pen_hip_roll_yaw_v15(
  env,
  asset_cfg: SceneEntityCfg,
  l2_scale: float = 25.0,
  l1_scale: float = 4.0,
) -> torch.Tensor:
  """Strong L2+L1 sum penalty keeping hip roll (leg_1) and hip yaw (leg_2) tightly at 0 on both legs."""
  q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  q_ry = q[:, (0, 1, 5, 6)]
  return l2_scale * q_ry.square().sum(dim=1) + l1_scale * q_ry.abs().sum(dim=1)


def pen_hip_roll_yaw_vel_v15(
  env,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Damp lateral hip roll and hip yaw joint velocity."""
  qd = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
  return qd[:, (0, 1, 5, 6)].square().sum(dim=1)


def pen_wheel_span_v15(
  env,
  body_cfg: SceneEntityCfg,
  rear_target: float = NOMINAL_REAR_WHEEL_SPAN,
  front_target: float = NOMINAL_FRONT_WHEEL_SPAN,
  l2_scale: float = 25.0,
  l1_scale: float = 6.0,
) -> torch.Tensor:
  """Lock base-frame rear and front wheel lateral spacing tightly around nominal straight-leg widths."""
  robot = env.scene[body_cfg.name]
  pos_w = robot.data.body_link_pos_w[:, body_cfg.body_ids, :]
  root_pos = robot.data.root_link_pos_w[:, None, :]
  root_quat = robot.data.root_link_quat_w[:, None, :].expand(-1, 4, -1)
  rel_b = quat_apply_inverse(root_quat, pos_w - root_pos)
  rear_span = rel_b[:, 0, 1] - rel_b[:, 1, 1]
  front_span = rel_b[:, 2, 1] - rel_b[:, 3, 1]
  err_rear = (rear_span - rear_target).abs()
  err_front = (front_span - front_target).abs()
  return l2_scale * (err_rear.square() + err_front.square()) + l1_scale * (err_rear + err_front)


def pen_excess_pitch_2w_v15(
  env,
  deadzone: float = 0.26,
) -> torch.Tensor:
  """Allow natural ~0.18 rad 2W CoM pitch while penalizing excessive forward/backward tilt (>~15 deg)."""
  two = (env.command_manager.get_term('wheel_mode').command[:, 0] > 0.5).float()
  gx = env.scene['robot'].data.projected_gravity_b[:, 0].abs()
  excess = (gx - deadzone).clamp_min(0.0)
  return two * excess.square()


def drive_schedule_v15(
  env,
  env_ids,
  max_speed: float = 0.50,
  min_speed: float = 0.15,
  max_yaw: float = 0.50,
  min_yaw: float = 0.15,
  combo_speed: float = 0.40,
  combo_yaw: float = 0.40,
  min_accel: float = 0.30,
  max_accel: float = 0.60,
  min_seg_s: float = 2.5,
  max_seg_s: float = 4.5,
  ramp_iters: int = 350,
  steps_per_iter: int = 24,
) -> None:
  """Dynamic multi-segment symmetric driving + hard-braking curriculum in BOTH 4W and 2W modes."""
  del env_ids
  mode = env.command_manager.get_term('wheel_mode')
  velocity = env.command_manager.get_term('base_velocity')
  if not hasattr(env, '_v15_goal'):
    env._v15_goal = torch.zeros((env.num_envs, 3), device=env.device)
    env._v15_seg_left = torch.zeros(env.num_envs, device=env.device)
    env._v15_accel = torch.full((env.num_envs,), 0.40, device=env.device)

  goal = env._v15_goal
  seg_left = env._v15_seg_left
  accel = env._v15_accel

  reset_mask = env.episode_length_buf == 0
  if reset_mask.any():
    velocity.vel_command_b[reset_mask] = 0.0
    seg_left[reset_mask] = 0.0

  seg_left -= env.step_dt

  progress = min(1.0, float(env.common_step_counter) / float(max(1, ramp_iters * steps_per_iter)))
  scale = 0.30 + 0.70 * progress
  cur_min_v = min_speed * scale
  cur_max_v = max_speed * scale
  cur_min_w = min_yaw * scale
  cur_max_w = max_yaw * scale
  cur_combo_v = combo_speed * scale
  cur_combo_w = combo_yaw * scale

  # Resample command on reset, mode switch, OR mid-mode segment expiry (trains fwd->bwd, bwd->turn, fwd->brake!).
  new = (mode.mode_elapsed < env.step_dt * 1.5) | reset_mask | (seg_left <= 0.0)
  count = int(new.sum())
  if count:
    samples = torch.zeros((count, 3), device=env.device)
    u = torch.rand(count, device=env.device)
    # 25% brake/stationary, 20% fwd, 20% bwd, 20% pure turn (L/R 50/50), 15% combined
    fwd = (u >= 0.25) & (u < 0.45)
    bwd = (u >= 0.45) & (u < 0.65)
    turn = (u >= 0.65) & (u < 0.85)
    both = u >= 0.85

    if fwd.any():
      n = int(fwd.sum())
      samples[fwd, 0] = cur_min_v + torch.rand(n, device=env.device) * (cur_max_v - cur_min_v)
    if bwd.any():
      n = int(bwd.sum())
      samples[bwd, 0] = -(cur_min_v + torch.rand(n, device=env.device) * (cur_max_v - cur_min_v))
    if turn.any():
      n = int(turn.sum())
      sign = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      samples[turn, 2] = sign * (cur_min_w + torch.rand(n, device=env.device) * (cur_max_w - cur_min_w))
    if both.any():
      n = int(both.sum())
      s_vx = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      s_wz = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      samples[both, 0] = s_vx * (0.10 * scale + torch.rand(n, device=env.device) * (cur_combo_v - 0.10 * scale))
      samples[both, 2] = s_wz * (0.10 * scale + torch.rand(n, device=env.device) * (cur_combo_w - 0.10 * scale))

    goal[new] = samples
    seg_left[new] = min_seg_s + torch.rand(count, device=env.device) * (max_seg_s - min_seg_s)
    accel[new] = min_accel + torch.rand(count, device=env.device) * (max_accel - min_accel)

  # Drive in BOTH 4W and 2W after 1.8s post-switch settle, and brake cleanly 2.0s before next switch.
  moving = (mode.mode_elapsed >= 1.8) & (mode.time_left > 2.0)
  desired = torch.where(moving[:, None], goal, torch.zeros_like(goal))
  step_delta = (accel * env.step_dt)[:, None]
  delta = torch.clamp(desired - velocity.vel_command_b, -step_delta, step_delta)
  velocity.vel_command_b += delta
  velocity.vel_command_w[:] = velocity.vel_command_b
  velocity.is_standing_env[:] = False
  velocity.is_world_env[:] = False
  velocity.is_forward_env[:] = False


def make_v15_cfg() -> TrainConfig:
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  config = replace(TrainConfig.from_task(task), env=make_reference_cfg())

  # Mode windows 7.5-12.5s allow 2-3 dynamic velocity transitions per mode plus 2+ switches/episode.
  config.env.commands['wheel_mode'].resampling_time_range = (7.5, 12.5)
  config.env.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  config.env.commands['base_velocity'].init_velocity_prob = 0.0

  # Terminate fallen robots cleanly at 60 deg.
  config.env.terminations['fell_over'] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={'limit_angle': 1.05},
  )

  # Core velocity, lift, 4W contact, and symmetrized straight-leg reference rewards.
  config.env.rewards['stand_still'] = RewardTermCfg(
    func=lift_aware_stand_still,
    weight=-1.5,
    params={'lin_threshold': 0.05, 'ang_threshold': 0.05, 'lift_grace_s': 1.5},
  )
  config.env.rewards['rew_lin_vel_xy'] = RewardTermCfg(
    func=drive_boosted_lin_vel_xy_v14,
    weight=5.0,
    params={'command_name': 'base_velocity', 'std': 0.16, 'lift_grace_s': 1.5, 'lift_scale': 0.25, 'drive_boost': 2.0},
  )
  config.env.rewards['rew_ang_vel_z'] = RewardTermCfg(
    func=drive_boosted_ang_vel_z_v14,
    weight=3.5,
    params={'command_name': 'base_velocity', 'std': 0.16, 'drive_boost': 2.0},
  )
  config.env.rewards['rew_front_wheel_lift_2w'] = RewardTermCfg(
    func=sharp_front_wheel_lift_2w,
    weight=18.0,
    params={'body_cfg': SceneEntityCfg('robot', body_names=('left_wheel_2', 'right_wheel_2'))},
  )
  config.env.rewards['pen_front_wheel_contact_2w'].weight = -2.0
  config.env.rewards['rew_front_wheel_contact_4w'].weight = 8.0
  config.env.rewards['rew_mode_reference_pose'] = RewardTermCfg(
    func=symmetric_reference_mode_pose_v14,
    weight=4.0,
    params={'asset_cfg': SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)},
  )

  # Fix base feet_distance range to center tightly on nominal straight-leg rear wheel span (0.355m).
  config.env.rewards['pen_feet_distance'].weight = -8.0
  config.env.rewards['pen_feet_distance'].params['min_feet_distance'] = 0.33
  config.env.rewards['pen_feet_distance'].params['max_feet_distance'] = 0.38

  # Stronger body stability & motion smoothness damping.
  config.env.rewards['pen_ang_vel_xy'].weight = -1.0
  config.env.rewards['pen_lin_vel_z'].weight = -0.8
  config.env.rewards['pen_flat_orientation_l2'].weight = -4.0
  config.env.rewards['pen_action_rate'].weight = -0.05
  config.env.rewards['pen_action_smoothness'].weight = -0.01

  leg_cfg = SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)
  wheel_cfg = SceneEntityCfg(
    'robot',
    body_names=('left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'),
    preserve_order=True,
  )

  # Strict narrow-stance, straight-hip, and left-right mirror symmetry penalties (active at ALL times).
  config.env.rewards['pen_leg_joint_mirror_v15'] = RewardTermCfg(
    func=pen_leg_joint_mirror_v15,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 3.0},
  )
  config.env.rewards['pen_leg_vel_mirror_v15'] = RewardTermCfg(
    func=pen_leg_vel_mirror_v15,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_hip_roll_yaw_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_v15,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 4.0},
  )
  config.env.rewards['pen_hip_roll_yaw_vel_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_vel_v15,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_wheel_span_v15'] = RewardTermCfg(
    func=pen_wheel_span_v15,
    weight=-1.0,
    params={
      'body_cfg': wheel_cfg,
      'rear_target': NOMINAL_REAR_WHEEL_SPAN,
      'front_target': NOMINAL_FRONT_WHEEL_SPAN,
      'l2_scale': 25.0,
      'l1_scale': 6.0,
    },
  )
  config.env.rewards['pen_wheel_mirror_pos'] = RewardTermCfg(
    func=pen_wheel_mirror_pos,
    weight=-12.0,
    params={'body_cfg': wheel_cfg},
  )
  config.env.rewards['pen_excess_pitch_2w_v15'] = RewardTermCfg(
    func=pen_excess_pitch_2w_v15,
    weight=-8.0,
    params={'deadzone': 0.26},
  )

  config.env.metrics = {
    'raw_' + name: MetricsTermCfg(func=term.func, params=term.params.copy())
    for name, term in config.env.rewards.items()
    if term is not None and inspect.isfunction(term.func)
  }

  config.env.events['mode_change_push'] = EventTermCfg(func=delayed_mode_change_push_v14, mode='step')
  config.env.events['low_speed_schedule'] = EventTermCfg(func=drive_schedule_v15, mode='step')
  config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '3072'))

  # Clean from-scratch PPO with 2x mirror data augmentation + stronger mirror loss.
  config.agent.resume = False
  config.agent.clip_actions = 15.0
  config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '1500'))
  config.agent.save_interval = int(os.environ.get('GENSONG_SAVE_INTERVAL', '250'))
  config.agent.algorithm.num_mini_batches = int(os.environ.get('GENSONG_NUM_MINI_BATCHES', '8'))
  config.agent.algorithm.learning_rate = float(os.environ.get('GENSONG_LR', '5e-4'))
  config.agent.algorithm.schedule = 'adaptive'
  config.agent.algorithm.desired_kl = float(os.environ.get('GENSONG_DESIRED_KL', '0.01'))
  config.agent.algorithm.entropy_coef = float(os.environ.get('GENSONG_ENTROPY_COEF', '0.0015'))
  config.agent.logger = 'tensorboard'
  config.agent.experiment_name = 'gensong_unified_v1'
  config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage2_narrow_sym_stable_v15')
  return config


def main() -> None:
  os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
  os.environ['MUJOCO_GL'] = 'egl'
  os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
  device = 'cuda:0'

  configure_torch_backends()
  cfg = make_v15_cfg()

  log_root_path = (Path('logs') / 'rsl_rl' / cfg.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
  if cfg.agent.run_name:
    log_dir_name += f'_{cfg.agent.run_name}'
  log_dir = log_root_path / log_dir_name

  print(f'[INFO] Logging fresh narrow-stance symmetric stable v15 in directory: {log_dir}', flush=True)

  raw_env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)
  dump_yaml(log_dir / 'params' / 'env.yaml', env_cfg)
  dump_yaml(log_dir / 'params' / 'agent.yaml', agent_cfg)

  mirror_coeff = float(os.environ.get('GENSONG_MIRROR_COEFF', '1.5'))
  agent_cfg['algorithm']['symmetry_cfg'] = {
    'use_data_augmentation': True,
    'use_mirror_loss': True,
    'mirror_loss_coeff': mirror_coeff,
    'data_augmentation_func': gensong_symmetry_augmentation,
  }
  print(f'[INFO] Enabled native PPO symmetry from scratch (data_aug=True, mirror_loss_coeff={mirror_coeff})', flush=True)

  runner = MjlabOnPolicyRunner(env, agent_cfg, str(log_dir), device)
  runner.add_git_repo_to_log(__file__)

  runner.learn(num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == '__main__':
  main()
