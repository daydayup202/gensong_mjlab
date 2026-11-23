"""From-scratch symmetric 4W + 2W driving & mode-switching training (v14)."""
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
  _is_lifting_window,
  lift_aware_stand_still,
  sharp_front_wheel_lift_2w,
)
from unified_stage1_reference_v3 import JOINTS, make_reference_cfg

_SYM_REFERENCE: dict[tuple[str, str], dict[str, torch.Tensor]] = {}


def _get_sym_reference(env, reference_path: str) -> dict[str, torch.Tensor]:
  key = (reference_path, str(env.device))
  if key not in _SYM_REFERENCE:
    data = torch.load(reference_path, map_location=env.device, weights_only=True)
    if tuple(data['joint_names']) != JOINTS or abs(float(data['dt']) - env.step_dt) > 1e-6:
      raise ValueError('Reference joint order or step time does not match task')
    sym_data: dict[str, torch.Tensor] = {}
    for qkey in ('lift_joints', 'lower_joints'):
      q = data[qkey].clone()
      # Exact left-right mirror average (q_R = -q_L) and zero hip roll/yaw (leg_1, leg_2).
      q_sym_l = 0.5 * (q[:, :5] - q[:, 5:])
      q_sym_l[:, :2] = 0.0
      sym_data[qkey] = torch.cat([q_sym_l, -q_sym_l], dim=1)
    for gkey in ('lift_gravity', 'lower_gravity'):
      g = data[gkey].clone()
      g[:, 1] = 0.0
      g = g / torch.linalg.vector_norm(g, dim=1, keepdim=True).clamp_min(1e-6)
      sym_data[gkey] = g
    _SYM_REFERENCE[key] = sym_data
  return _SYM_REFERENCE[key]


def symmetric_reference_mode_pose_v14(
  env,
  asset_cfg: SceneEntityCfg,
  reference_path: str = 'logs/training/gensong_unified_teacher_reference_v1.pt',
  joint_std: float = 0.30,
  gravity_std: float = 0.25,
) -> torch.Tensor:
  """Symmetrized straight-leg pose guidance for stationary/switching; decays to 0 while driving in 4W or 2W."""
  ref = _get_sym_reference(env, reference_path)
  term = env.command_manager.get_term('wheel_mode')
  two = term.command[:, 0] > 0.5
  elapsed = term.mode_elapsed
  switched = env.episode_length_buf.float() * env.step_dt > elapsed + 0.05
  index = torch.clamp((elapsed / env.step_dt).long(), 0, 299)
  index = torch.where(switched, index, torch.full_like(index, 299))

  target_q = torch.where(two[:, None], ref['lift_joints'][index], ref['lower_joints'][index])
  target_g = torch.where(two[:, None], ref['lift_gravity'][index], ref['lower_gravity'][index])

  robot = env.scene[asset_cfg.name]
  q_error = (robot.data.joint_pos[:, asset_cfg.joint_ids] - target_q).square().mean(dim=1)
  gravity_error = (robot.data.projected_gravity_b - target_g).square().mean(dim=1)
  val = torch.exp(-q_error / (joint_std * joint_std) - gravity_error / (gravity_std * gravity_std))

  cmd = env.command_manager.get_command('base_velocity')
  cmd_mag = torch.linalg.vector_norm(cmd[:, :2], dim=1) + cmd[:, 2].abs()
  drive_scale = torch.clamp(1.0 - cmd_mag / 0.15, min=0.0)
  return val * drive_scale


def pen_leg_joint_mirror_l2(
  env,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize any left-right leg joint asymmetry (q_L + q_R != 0) across all 5 leg joints."""
  q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  return (q[:, :5] + q[:, 5:]).square().mean(dim=1)


def pen_hip_roll_yaw_l2(
  env,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Keep hip roll (leg_1) and hip yaw (leg_2) straight (near 0) on both legs."""
  q = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  return q[:, (0, 1, 5, 6)].square().mean(dim=1)


def pen_wheel_mirror_pos(
  env,
  body_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize base-frame left-right wheel mirror position error for rear (wheel_1) and front (wheel_2) pairs."""
  robot = env.scene[body_cfg.name]
  pos_w = robot.data.body_link_pos_w[:, body_cfg.body_ids, :]
  root_pos = robot.data.root_link_pos_w[:, None, :]
  root_quat = robot.data.root_link_quat_w[:, None, :].expand(-1, 4, -1)
  rel_b = quat_apply_inverse(root_quat, pos_w - root_pos)
  rear_err = (
    (rel_b[:, 0, 0] - rel_b[:, 1, 0]).abs()
    + (rel_b[:, 0, 1] + rel_b[:, 1, 1]).abs()
    + (rel_b[:, 0, 2] - rel_b[:, 1, 2]).abs()
  )
  front_err = (
    (rel_b[:, 2, 0] - rel_b[:, 3, 0]).abs()
    + (rel_b[:, 2, 1] + rel_b[:, 3, 1]).abs()
    + (rel_b[:, 2, 2] - rel_b[:, 3, 2]).abs()
  )
  return 0.5 * (rear_err + front_err)


def drive_boosted_lin_vel_xy_v14(
  env,
  command_name: str = 'base_velocity',
  std: float = 0.16,
  lift_grace_s: float = 1.5,
  lift_scale: float = 0.25,
  drive_boost: float = 2.0,
) -> torch.Tensor:
  """Track linear velocity in both 4W and 2W with 2x boost while driving and grace during 4W->2W lift."""
  val = mdp.track_lin_vel_xy_exp(env, command_name=command_name, std=std)
  cmd = env.command_manager.get_command(command_name)
  lin_mag = torch.linalg.vector_norm(cmd[:, :2], dim=1)
  scale = torch.where(lin_mag > 0.05, torch.full_like(val, drive_boost), torch.ones_like(val))
  lifting = _is_lifting_window(env, lift_grace_s=lift_grace_s)
  scale = torch.where(lifting, torch.full_like(val, lift_scale), scale)
  return val * scale


def drive_boosted_ang_vel_z_v14(
  env,
  command_name: str = 'base_velocity',
  std: float = 0.16,
  drive_boost: float = 2.0,
) -> torch.Tensor:
  """Track yaw rate in both 4W and 2W with 2x boost while turning."""
  val = mdp.track_ang_vel_z_exp(env, command_name=command_name, std=std)
  cmd = env.command_manager.get_command(command_name)
  scale = torch.where(cmd[:, 2].abs() > 0.05, torch.full_like(val, drive_boost), torch.ones_like(val))
  return val * scale


def delayed_mode_change_push_v14(
  env,
  env_ids,
  start_iter: int = 300,
  steps_per_iter: int = 24,
) -> None:
  """Enable post-switch velocity perturbations once initial lift & balance are established."""
  if env.common_step_counter < start_iter * steps_per_iter:
    return
  perturb_after_mode_change(env, env_ids)


def drive_schedule_v14(
  env,
  env_ids,
  max_speed: float = 0.50,
  min_speed: float = 0.15,
  max_yaw: float = 0.50,
  min_yaw: float = 0.15,
  combo_speed: float = 0.40,
  combo_yaw: float = 0.40,
  acceleration: float = 0.25,
  ramp_iters: int = 400,
  steps_per_iter: int = 24,
) -> None:
  """Symmetric driving command curriculum active in BOTH 4W and 2W modes (30%->100% over ramp_iters)."""
  del env_ids
  mode = env.command_manager.get_term('wheel_mode')
  velocity = env.command_manager.get_term('base_velocity')
  if not hasattr(env, '_speed_curriculum_goal'):
    env._speed_curriculum_goal = torch.zeros((env.num_envs, 3), device=env.device)
  goal = env._speed_curriculum_goal

  reset_mask = env.episode_length_buf == 0
  if reset_mask.any():
    velocity.vel_command_b[reset_mask] = 0.0

  progress = min(1.0, float(env.common_step_counter) / float(max(1, ramp_iters * steps_per_iter)))
  scale = 0.30 + 0.70 * progress
  cur_min_v = min_speed * scale
  cur_max_v = max_speed * scale
  cur_min_w = min_yaw * scale
  cur_max_w = max_yaw * scale
  cur_combo_v = combo_speed * scale
  cur_combo_w = combo_yaw * scale

  new = (mode.mode_elapsed < env.step_dt * 1.5) | reset_mask
  count = int(new.sum())
  if count:
    samples = torch.zeros((count, 3), device=env.device)
    u = torch.rand(count, device=env.device)
    # 20% stationary, 20% fwd, 20% bwd, 25% pure turn (L/R 50/50), 15% combined
    fwd = (u >= 0.20) & (u < 0.40)
    bwd = (u >= 0.40) & (u < 0.60)
    turn = (u >= 0.60) & (u < 0.85)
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

  # Drive in BOTH 4W and 2W once settled after switch (>=2.0s) and brake before next switch (>2.5s left).
  moving = (mode.mode_elapsed >= 2.0) & (mode.time_left > 2.5)
  desired = torch.where(moving[:, None], goal, torch.zeros_like(goal))
  step_delta = acceleration * env.step_dt
  velocity.vel_command_b += (desired - velocity.vel_command_b).clamp(-step_delta, step_delta)
  velocity.vel_command_w[:] = velocity.vel_command_b
  velocity.is_standing_env[:] = False
  velocity.is_world_env[:] = False
  velocity.is_forward_env[:] = False


def make_v14_cfg() -> TrainConfig:
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  config = replace(TrainConfig.from_task(task), env=make_reference_cfg())

  # Mode windows 6.5-11s give 2-6.5s driving in both 4W and 2W plus 2-3 switches/episode.
  config.env.commands['wheel_mode'].resampling_time_range = (6.5, 11.0)
  config.env.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  config.env.commands['base_velocity'].init_velocity_prob = 0.0

  # Terminate fallen robots cleanly at 60 deg so training never enters degenerate singular states.
  config.env.terminations['fell_over'] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={'limit_angle': 1.05},
  )

  # Core velocity, lift, and symmetrized straight-leg reference rewards.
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
  config.env.rewards['rew_front_wheel_contact_4w'].weight = 5.0
  config.env.rewards['rew_mode_reference_pose'] = RewardTermCfg(
    func=symmetric_reference_mode_pose_v14,
    weight=4.0,
    params={'asset_cfg': SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)},
  )

  # Explicit leg symmetry & straight-hip posture rewards (active at all times in both 4W and 2W).
  config.env.rewards['pen_leg_joint_mirror_l2'] = RewardTermCfg(
    func=pen_leg_joint_mirror_l2,
    weight=-6.0,
    params={'asset_cfg': SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)},
  )
  config.env.rewards['pen_hip_roll_yaw_l2'] = RewardTermCfg(
    func=pen_hip_roll_yaw_l2,
    weight=-3.5,
    params={'asset_cfg': SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)},
  )
  config.env.rewards['pen_wheel_mirror_pos'] = RewardTermCfg(
    func=pen_wheel_mirror_pos,
    weight=-6.0,
    params={
      'body_cfg': SceneEntityCfg(
        'robot',
        body_names=('left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'),
        preserve_order=True,
      )
    },
  )

  config.env.metrics = {
    'raw_' + name: MetricsTermCfg(func=term.func, params=term.params.copy())
    for name, term in config.env.rewards.items()
    if term is not None and inspect.isfunction(term.func)
  }

  config.env.events['mode_change_push'] = EventTermCfg(func=delayed_mode_change_push_v14, mode='step')
  config.env.events['low_speed_schedule'] = EventTermCfg(func=drive_schedule_v14, mode='step')
  config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '3072'))

  # Clean from-scratch PPO with 2x mirror data augmentation + mirror loss (6144 effective envs/iter).
  config.agent.resume = False
  config.agent.clip_actions = 15.0
  config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
  config.agent.save_interval = int(os.environ.get('GENSONG_SAVE_INTERVAL', '250'))
  config.agent.algorithm.num_mini_batches = int(os.environ.get('GENSONG_NUM_MINI_BATCHES', '8'))
  config.agent.algorithm.learning_rate = float(os.environ.get('GENSONG_LR', '5e-4'))
  config.agent.algorithm.schedule = 'adaptive'
  config.agent.algorithm.desired_kl = float(os.environ.get('GENSONG_DESIRED_KL', '0.01'))
  config.agent.algorithm.entropy_coef = float(os.environ.get('GENSONG_ENTROPY_COEF', '0.0015'))
  config.agent.logger = 'tensorboard'
  config.agent.experiment_name = 'gensong_unified_v1'
  config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage2_symmetric_4w2w_v14')
  return config


def main() -> None:
  os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
  os.environ['MUJOCO_GL'] = 'egl'
  os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
  device = 'cuda:0'

  configure_torch_backends()
  cfg = make_v14_cfg()

  log_root_path = (Path('logs') / 'rsl_rl' / cfg.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
  if cfg.agent.run_name:
    log_dir_name += f'_{cfg.agent.run_name}'
  log_dir = log_root_path / log_dir_name

  print(f'[INFO] Logging fresh from-scratch symmetric v14 in directory: {log_dir}', flush=True)

  raw_env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)
  dump_yaml(log_dir / 'params' / 'env.yaml', env_cfg)
  dump_yaml(log_dir / 'params' / 'agent.yaml', agent_cfg)

  mirror_coeff = float(os.environ.get('GENSONG_MIRROR_COEFF', '1.0'))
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
