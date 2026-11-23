"""Stage-2 low-speed two-wheel fine-tuning (v12) fixing deterministic lift collapse."""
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


def _is_lifting_window(env, lift_grace_s: float = 1.5) -> torch.Tensor:
  mode = env.command_manager.get_term('wheel_mode')
  elapsed = mode.mode_elapsed
  switched = env.episode_length_buf.float() * env.step_dt > elapsed + 0.05
  return (mode.command[:, 0] > 0.5) & switched & (elapsed < lift_grace_s)


def lift_aware_stand_still(
  env,
  lin_threshold: float = 0.05,
  ang_threshold: float = 0.05,
  lift_grace_s: float = 1.5,
) -> torch.Tensor:
  """Suppress zero-velocity penalty during the brief 4W->2W lift impulse."""
  val = mdp.stand_still(env, lin_threshold=lin_threshold, ang_threshold=ang_threshold)
  lifting = _is_lifting_window(env, lift_grace_s=lift_grace_s)
  return torch.where(lifting, torch.zeros_like(val), val)


def lift_aware_lin_vel_xy(
  env,
  command_name: str = 'base_velocity',
  std: float = 0.20,
  lift_grace_s: float = 1.5,
  lift_scale: float = 0.25,
) -> torch.Tensor:
  """Soften linear velocity tracking during the 4W->2W breakaway kick."""
  val = mdp.track_lin_vel_xy_exp(env, command_name=command_name, std=std)
  lifting = _is_lifting_window(env, lift_grace_s=lift_grace_s)
  scale = torch.where(lifting, torch.full_like(val, lift_scale), torch.ones_like(val))
  return val * scale


def sharp_front_wheel_lift_2w(
  env,
  body_cfg: SceneEntityCfg,
  command_name: str = 'wheel_mode',
) -> torch.Tensor:
  """Zero reward when front wheels sit on the ground (~0.075 m); 1.0 at >=0.14 m."""
  height = env.scene[body_cfg.name].data.body_link_pos_w[:, body_cfg.body_ids, 2].min(dim=1).values
  mode = env.command_manager.get_command(command_name)[:, 0]
  return torch.clamp((height - 0.075) / 0.065, min=0.0, max=1.0) * (mode > 0.5).float()


def transition_reference_mode_pose(
  env,
  asset_cfg: SceneEntityCfg,
  reference_path: str = 'logs/training/gensong_unified_teacher_reference_v1.pt',
  joint_std: float = 0.30,
  gravity_std: float = 0.25,
) -> torch.Tensor:
  """Keep strong stationary/switch pose guidance, relax during 2W driving."""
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
  drive_scale = torch.clamp(1.0 - cmd_mag / 0.15, min=0.15)
  scale = torch.where(mode_two, drive_scale, torch.ones_like(drive_scale))
  return val * scale


def low_speed_schedule_v12(
  env,
  env_ids,
  max_speed: float = 0.35,
  min_speed: float = 0.10,
  max_yaw: float = 0.35,
  min_yaw: float = 0.10,
  acceleration: float = 0.20,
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
    # 35% stationary, 20% pure forward, 25% pure backward, 15% pure turn, 5% combined
    fwd = (u >= 0.35) & (u < 0.55)
    bwd = (u >= 0.55) & (u < 0.80)
    turn = (u >= 0.80) & (u < 0.95)
    both = u >= 0.95

    if fwd.any():
      n = int(fwd.sum())
      samples[fwd, 0] = min_speed + torch.rand(n, device=env.device) * (max_speed - min_speed)
    if bwd.any():
      n = int(bwd.sum())
      samples[bwd, 0] = -(min_speed + torch.rand(n, device=env.device) * (max_speed - min_speed))
    if turn.any():
      n = int(turn.sum())
      sign = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      samples[turn, 2] = sign * (min_yaw + torch.rand(n, device=env.device) * (max_yaw - min_yaw))
    if both.any():
      n = int(both.sum())
      samples[both, 0] = (torch.rand(n, device=env.device) * 2.0 - 1.0) * max_speed
      samples[both, 2] = (torch.rand(n, device=env.device) * 2.0 - 1.0) * max_yaw

    goal[new] = samples

  # Require 2 s stationary window after switching and 2 s before the next switch.
  moving = (mode.command[:, 0] > 0.5) & (mode.mode_elapsed >= 2.0) & (mode.time_left > 2.0)
  desired = torch.where(moving[:, None], goal, torch.zeros_like(goal))
  step_delta = acceleration * env.step_dt
  velocity.vel_command_b += (desired - velocity.vel_command_b).clamp(-step_delta, step_delta)
  velocity.vel_command_w[:] = velocity.vel_command_b
  velocity.is_standing_env[:] = False
  velocity.is_world_env[:] = False
  velocity.is_forward_env[:] = False


def make_v12_cfg() -> TrainConfig:
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  config = replace(TrainConfig.from_task(task), env=make_reference_cfg())

  # Slightly longer mode windows so 2W driving has 2-7 s steady-state windows while still switching 3-5x/ep.
  config.env.commands['wheel_mode'].resampling_time_range = (6.0, 11.0)
  config.env.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  config.env.commands['base_velocity'].init_velocity_prob = 0.0

  # Rewards: strong lift contrast + lift-aware velocity tracking + driving-relaxed reference pose.
  config.env.rewards['stand_still'] = RewardTermCfg(
    func=lift_aware_stand_still,
    weight=-1.5,
    params={'lin_threshold': 0.05, 'ang_threshold': 0.05, 'lift_grace_s': 1.5},
  )
  config.env.rewards['rew_lin_vel_xy'] = RewardTermCfg(
    func=lift_aware_lin_vel_xy,
    weight=6.0,
    params={'command_name': 'base_velocity', 'std': 0.20, 'lift_grace_s': 1.5, 'lift_scale': 0.25},
  )
  config.env.rewards['rew_ang_vel_z'].weight = 4.0
  config.env.rewards['rew_ang_vel_z'].params['std'] = 0.20
  config.env.rewards['rew_front_wheel_lift_2w'] = RewardTermCfg(
    func=sharp_front_wheel_lift_2w,
    weight=18.0,
    params={'body_cfg': SceneEntityCfg('robot', body_names=('left_wheel_2', 'right_wheel_2'))},
  )
  config.env.rewards['pen_front_wheel_contact_2w'].weight = -2.0
  config.env.rewards['rew_front_wheel_contact_4w'].weight = 5.0
  config.env.rewards['rew_mode_reference_pose'] = RewardTermCfg(
    func=transition_reference_mode_pose,
    weight=4.0,
    params={'asset_cfg': SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)},
  )
  config.env.metrics = {
    'raw_' + name: MetricsTermCfg(func=term.func, params=term.params.copy())
    for name, term in config.env.rewards.items()
    if term is not None and inspect.isfunction(term.func)
  }

  config.env.events['mode_change_push'] = EventTermCfg(func=perturb_after_mode_change, mode='step')
  config.env.events['low_speed_schedule'] = EventTermCfg(func=low_speed_schedule_v12, mode='step')
  config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))

  # Tight, stable PPO fine-tuning to eliminate stochasticity gap and late-training blowup.
  config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '1500'))
  config.agent.save_interval = int(os.environ.get('GENSONG_SAVE_INTERVAL', '250'))
  config.agent.algorithm.learning_rate = float(os.environ.get('GENSONG_LR', '5e-5'))
  config.agent.algorithm.schedule = 'adaptive'
  config.agent.algorithm.desired_kl = 0.008
  config.agent.algorithm.entropy_coef = float(os.environ.get('GENSONG_ENTROPY_COEF', '0.0002'))
  config.agent.logger = 'tensorboard'
  config.agent.experiment_name = 'gensong_unified_v1'
  config.agent.resume = True
  config.agent.load_run = '2026-11-20_11-24-10_stage1_contact_v9'
  config.agent.load_checkpoint = 'model_5997.pt'
  config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage2_low_speed_v12')
  return config


def main() -> None:
  os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
  os.environ['MUJOCO_GL'] = 'egl'
  os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
  device = 'cuda:0'

  configure_torch_backends()
  cfg = make_v12_cfg()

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

  # Load actor & critic weights (preserving obs_normalizer), but use a fresh optimizer & iteration counter.
  runner.load(
    str(resume_path),
    load_cfg={'actor': True, 'critic': True, 'optimizer': False, 'iteration': False, 'rnd': False},
    strict=True,
    map_location=device,
  )

  # Cap inflated action stds (e.g. leg_5=1.45, wheel=0.92 in v9) so training rollouts match deterministic lift.
  max_init_std = float(os.environ.get('GENSONG_MAX_INIT_STD', '0.30'))
  with torch.no_grad():
    std_param = runner.alg.actor.distribution.std_param
    before = [round(x, 3) for x in std_param.detach().cpu().tolist()]
    std_param.clamp_(max=max_init_std)
    after = [round(x, 3) for x in std_param.detach().cpu().tolist()]
  print(f'[INFO] Clamped action std_param (max={max_init_std}): {before} -> {after}', flush=True)

  runner.learn(num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == '__main__':
  main()
