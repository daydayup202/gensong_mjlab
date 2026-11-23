"""Stage-3 ±0.5 two-wheel speed expansion & symmetry fine-tuning (v13) from v12/model_500.pt."""
from dataclasses import asdict, replace
from datetime import datetime
import inspect
import os
from pathlib import Path
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scripts.train import TrainConfig
from mjlab.tasks.gensong_easywheel import mdp
from mjlab.utils.os import dump_yaml, get_checkpoint_path
from mjlab.utils.torch import configure_torch_backends

from unified_stage1_reference_v3 import JOINTS, make_reference_cfg, reference_mode_pose
from train_unified_contact_v9 import perturb_after_mode_change
from train_unified_speed_v12 import (
  _is_lifting_window,
  lift_aware_stand_still,
  sharp_front_wheel_lift_2w,
)


def _is_driving_2w(env) -> torch.Tensor:
  mode_two = env.command_manager.get_term('wheel_mode').command[:, 0] > 0.5
  cmd = env.command_manager.get_command('base_velocity')
  cmd_mag = torch.linalg.vector_norm(cmd[:, :2], dim=1) + cmd[:, 2].abs()
  return mode_two & (cmd_mag > 0.05)


def drive_boosted_lin_vel_xy(
  env,
  command_name: str = 'base_velocity',
  std_stationary: float = 0.20,
  std_driving: float = 0.16,
  drive_multiplier: float = 2.0,
  lift_grace_s: float = 1.5,
  lift_scale: float = 0.25,
) -> torch.Tensor:
  """Sharper, higher-weight linear velocity tracking when actively driving in 2W."""
  asset = env.scene['robot']
  cmd = env.command_manager.get_command(command_name)
  err_sq = torch.sum(torch.square(cmd[:, :2] - asset.data.root_link_lin_vel_b[:, :2]), dim=1)
  driving = _is_driving_2w(env)
  std = torch.where(driving, torch.full_like(err_sq, std_driving), torch.full_like(err_sq, std_stationary))
  val = torch.exp(-err_sq / (std * std))
  mult = torch.where(driving, torch.full_like(val, drive_multiplier), torch.ones_like(val))
  lifting = _is_lifting_window(env, lift_grace_s=lift_grace_s)
  mult = torch.where(lifting, torch.full_like(val, lift_scale), mult)
  return val * mult


def drive_boosted_ang_vel_z(
  env,
  command_name: str = 'base_velocity',
  std_stationary: float = 0.20,
  std_driving: float = 0.16,
  drive_multiplier: float = 2.0,
) -> torch.Tensor:
  """Sharper, higher-weight yaw velocity tracking when actively driving/turning in 2W."""
  asset = env.scene['robot']
  cmd = env.command_manager.get_command(command_name)
  err_sq = torch.square(cmd[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
  driving = _is_driving_2w(env)
  std = torch.where(driving, torch.full_like(err_sq, std_driving), torch.full_like(err_sq, std_stationary))
  val = torch.exp(-err_sq / (std * std))
  mult = torch.where(driving, torch.full_like(val, drive_multiplier), torch.ones_like(val))
  return val * mult


def transition_reference_mode_pose_v13(
  env,
  asset_cfg: SceneEntityCfg,
  reference_path: str = 'logs/training/gensong_unified_teacher_reference_v1.pt',
  joint_std: float = 0.30,
  gravity_std: float = 0.25,
) -> torch.Tensor:
  """Full pose guidance in 4W/switch/stationary-2W; decays to 0 during 2W driving."""
  val = reference_mode_pose(
    env,
    asset_cfg=asset_cfg,
    reference_path=reference_path,
    joint_std=joint_std,
    gravity_std=gravity_std,
  )
  mode_two = env.command_manager.get_term('wheel_mode').command[:, 0] > 0.5
  cmd = env.command_manager.get_command('base_velocity')
  cmd_mag = torch.linalg.vector_norm(cmd[:, :2], dim=1) + cmd[:, 2].abs()
  drive_scale = torch.clamp(1.0 - cmd_mag / 0.15, min=0.0)
  scale = torch.where(mode_two, drive_scale, torch.ones_like(drive_scale))
  return val * scale


def speed_schedule_v13(
  env,
  env_ids,
  max_speed: float = 0.55,
  min_speed: float = 0.15,
  max_yaw: float = 0.55,
  min_yaw: float = 0.15,
  acceleration: float = 0.25,
) -> None:
  del env_ids
  mode = env.command_manager.get_term('wheel_mode')
  velocity = env.command_manager.get_term('base_velocity')
  if not hasattr(env, '_speed_curriculum_goal'):
    env._speed_curriculum_goal = torch.zeros((env.num_envs, 3), device=env.device)
  goal = env._speed_curriculum_goal

  reset_mask = env.episode_length_buf == 0
  if reset_mask.any():
    velocity.vel_command_b[reset_mask] = 0.0

  new = (mode.mode_elapsed < env.step_dt * 1.5) | reset_mask
  count = int(new.sum())
  if count:
    samples = torch.zeros((count, 3), device=env.device)
    u = torch.rand(count, device=env.device)
    # 25% stationary, 15% pure forward, 25% pure backward, 10% pure turn-L, 15% pure turn-R, 10% combo
    fwd = (u >= 0.25) & (u < 0.40)
    bwd = (u >= 0.40) & (u < 0.65)
    turn_l = (u >= 0.65) & (u < 0.75)
    turn_r = (u >= 0.75) & (u < 0.90)
    both = u >= 0.90

    if fwd.any():
      n = int(fwd.sum())
      samples[fwd, 0] = min_speed + torch.rand(n, device=env.device) * (max_speed - min_speed)
    if bwd.any():
      n = int(bwd.sum())
      samples[bwd, 0] = -(min_speed + torch.rand(n, device=env.device) * (max_speed - min_speed))
    if turn_l.any():
      n = int(turn_l.sum())
      samples[turn_l, 2] = min_yaw + torch.rand(n, device=env.device) * (max_yaw - min_yaw)
    if turn_r.any():
      n = int(turn_r.sum())
      samples[turn_r, 2] = -(min_yaw + torch.rand(n, device=env.device) * (max_yaw - min_yaw))
    if both.any():
      n = int(both.sum())
      samples[both, 0] = (torch.rand(n, device=env.device) * 2.0 - 1.0) * 0.45
      samples[both, 2] = (torch.rand(n, device=env.device) * 2.0 - 1.0) * 0.45

    goal[new] = samples

  # Require 2 s stationary window after switching and 2.5 s before the next switch (safe decel from 0.55 at 0.25 m/s^2).
  moving = (mode.command[:, 0] > 0.5) & (mode.mode_elapsed >= 2.0) & (mode.time_left > 2.5)
  desired = torch.where(moving[:, None], goal, torch.zeros_like(goal))
  step_delta = acceleration * env.step_dt
  velocity.vel_command_b += (desired - velocity.vel_command_b).clamp(-step_delta, step_delta)
  velocity.vel_command_w[:] = velocity.vel_command_b
  velocity.is_standing_env[:] = False
  velocity.is_world_env[:] = False
  velocity.is_forward_env[:] = False


def make_v13_cfg() -> TrainConfig:
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  config = replace(TrainConfig.from_task(task), env=make_reference_cfg())

  config.env.commands['wheel_mode'].resampling_time_range = (7.0, 12.0)
  config.env.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  config.env.commands['base_velocity'].init_velocity_prob = 0.0

  config.env.rewards['stand_still'] = RewardTermCfg(
    func=lift_aware_stand_still,
    weight=-1.5,
    params={'lin_threshold': 0.05, 'ang_threshold': 0.05, 'lift_grace_s': 1.5},
  )
  config.env.rewards['rew_lin_vel_xy'] = RewardTermCfg(
    func=drive_boosted_lin_vel_xy,
    weight=5.0,
    params={
      'command_name': 'base_velocity',
      'std_stationary': 0.20,
      'std_driving': 0.16,
      'drive_multiplier': 2.0,
      'lift_grace_s': 1.5,
      'lift_scale': 0.25,
    },
  )
  config.env.rewards['rew_ang_vel_z'] = RewardTermCfg(
    func=drive_boosted_ang_vel_z,
    weight=3.5,
    params={
      'command_name': 'base_velocity',
      'std_stationary': 0.20,
      'std_driving': 0.16,
      'drive_multiplier': 2.0,
    },
  )
  config.env.rewards['rew_front_wheel_lift_2w'] = RewardTermCfg(
    func=sharp_front_wheel_lift_2w,
    weight=18.0,
    params={'body_cfg': SceneEntityCfg('robot', body_names=('left_wheel_2', 'right_wheel_2'))},
  )
  config.env.rewards['pen_front_wheel_contact_2w'].weight = -2.0
  config.env.rewards['rew_front_wheel_contact_4w'].weight = 5.0
  config.env.rewards['rew_mode_reference_pose'] = RewardTermCfg(
    func=transition_reference_mode_pose_v13,
    weight=4.0,
    params={'asset_cfg': SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)},
  )
  config.env.metrics = {
    'raw_' + name: MetricsTermCfg(func=term.func, params=term.params.copy())
    for name, term in config.env.rewards.items()
    if term is not None and inspect.isfunction(term.func)
  }

  config.env.events['mode_change_push'] = EventTermCfg(func=perturb_after_mode_change, mode='step')
  config.env.events['low_speed_schedule'] = EventTermCfg(func=speed_schedule_v13, mode='step')
  config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))

  config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '1050'))
  config.agent.save_interval = int(os.environ.get('GENSONG_SAVE_INTERVAL', '150'))
  config.agent.algorithm.learning_rate = float(os.environ.get('GENSONG_LR', '4e-5'))
  config.agent.algorithm.schedule = 'adaptive'
  config.agent.algorithm.desired_kl = 0.008
  config.agent.algorithm.entropy_coef = float(os.environ.get('GENSONG_ENTROPY_COEF', '0.0002'))
  config.agent.logger = 'tensorboard'
  config.agent.experiment_name = 'gensong_unified_v1'
  config.agent.resume = True
  config.agent.load_run = '2026-11-20_17-57-06_stage2_low_speed_v12'
  config.agent.load_checkpoint = 'model_500.pt'
  config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage3_speed_0p5_v13')
  return config


def main() -> None:
  os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
  os.environ['MUJOCO_GL'] = 'egl'
  os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
  device = 'cuda:0'

  configure_torch_backends()
  cfg = make_v13_cfg()

  log_root_path = (Path('logs') / 'rsl_rl' / cfg.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
  if cfg.agent.run_name:
    log_dir_name += f'_{cfg.agent.run_name}'
  log_dir = log_root_path / log_dir_name

  resume_path = get_checkpoint_path(log_root_path, cfg.agent.load_run, cfg.agent.load_checkpoint)
  print(f'[INFO] Logging experiment in directory: {log_dir}', flush=True)
  print(f'[INFO] Fine-tuning actor/critic from: {resume_path}', flush=True)

  raw_env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)
  dump_yaml(log_dir / 'params' / 'env.yaml', env_cfg)
  dump_yaml(log_dir / 'params' / 'agent.yaml', agent_cfg)

  runner = MjlabOnPolicyRunner(env, agent_cfg, str(log_dir), device)
  runner.add_git_repo_to_log(__file__)

  runner.load(
    str(resume_path),
    load_cfg={'actor': True, 'critic': True, 'optimizer': False, 'iteration': False, 'rnd': False},
    strict=True,
    map_location=device,
  )

  # Keep action std tight (around 0.17..0.22) so policy explores ±0.5 safely without losing deterministic lift.
  min_init_std = float(os.environ.get('GENSONG_MIN_INIT_STD', '0.16'))
  max_init_std = float(os.environ.get('GENSONG_MAX_INIT_STD', '0.22'))
  with torch.no_grad():
    std_param = runner.alg.actor.distribution.std_param
    before = [round(x, 3) for x in std_param.detach().cpu().tolist()]
    std_param.clamp_(min=min_init_std, max=max_init_std)
    after = [round(x, 3) for x in std_param.detach().cpu().tolist()]
  print(f'[INFO] Clamped action std_param ([{min_init_std}, {max_init_std}]): {before} -> {after}', flush=True)

  runner.learn(num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == '__main__':
  main()
