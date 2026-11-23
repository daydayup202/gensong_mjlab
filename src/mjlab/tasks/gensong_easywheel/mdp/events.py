from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
  import torch

  from mjlab.envs import ManagerBasedRlEnv


def noop(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None = None, **kwargs) -> None:
  del env, env_ids, kwargs


def reset_two_wheel_curriculum_pose(env, env_ids, max_fraction: float = 0.5, focus_min: float = 0.0, focus_probability: float = 0.0):
  """Reset between the solved two-wheel pose and the four-wheel default."""
  import torch
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  robot = env.scene['robot']
  fraction = torch.rand(len(env_ids), device=env.device) * max_fraction
  focused = torch.rand(len(env_ids), device=env.device) < focus_probability
  focus_sample = focus_min + torch.rand(len(env_ids), device=env.device) * (max_fraction - focus_min)
  fraction = torch.where(focused, focus_sample, fraction)
  root = robot.data.default_root_state[env_ids].clone()
  root[:, :3] += env.scene.env_origins[env_ids]
  root[:, 2] += (1.4 - 1.3243434) * fraction
  four_quat = torch.tensor([1., 0., 0., 0.], device=env.device)
  quat = root[:, 3:7] * (1. - fraction[:, None]) + four_quat * fraction[:, None]
  root[:, 3:7] = quat / quat.norm(dim=1, keepdim=True)
  root[:, 7:] = 0.
  pos = robot.data.default_joint_pos[env_ids].clone()
  for name, target in {
    'joint_left_leg_3': 0., 'joint_left_leg_4': .6544984695,
    'joint_left_leg_5': -1.308996939, 'joint_right_leg_3': 0.,
    'joint_right_leg_4': -.6544984695, 'joint_right_leg_5': 1.308996939,
  }.items():
    joint_ids, _ = robot.find_joints((name,))
    idx = joint_ids[0]
    pos[:, idx] = pos[:, idx] * (1. - fraction) + target * fraction
  robot.write_root_state_to_sim(root, env_ids=env_ids)
  robot.write_joint_state_to_sim(pos, torch.zeros_like(pos), env_ids=env_ids)


_transition_state_cache = {}


def reset_return_transition_states(env, env_ids, source_dir: str, replay_probability: float = 0.6, turn_probability: float = 0.6, velocity_noise_xy: float = 0.0, yaw_rate_noise: float = 0.0):
  """Replay measured lift-policy states; restore their matching velocity commands."""
  import os
  import torch
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  cache_key = (source_dir, str(env.device))
  if cache_key not in _transition_state_cache:
    pools = []
    for names in (('stationary', 'forward', 'backward'), ('left', 'right')):
      parts = [torch.load(os.path.join(source_dir, n + '.pt'), map_location=env.device, weights_only=True) for n in names]
      expected_names = list(env.scene['robot'].joint_names)
      if any(p['joint_names'] != expected_names for p in parts):
        raise ValueError('Transition dataset joint order does not match robot')
      pools.append({key: torch.cat([p[key] for p in parts]) for key in ('root', 'joint_pos', 'joint_vel', 'command')})
    _transition_state_cache[cache_key] = pools
  if not hasattr(env, '_return_transition_mask'):
    env._return_transition_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._return_transition_command = torch.zeros((env.num_envs, 3), device=env.device)
  env._return_transition_mask[env_ids] = False
  chosen = env_ids[torch.rand(len(env_ids), device=env.device) < replay_probability]
  if len(chosen) == 0:
    return
  turn_mask = torch.rand(len(chosen), device=env.device) < turn_probability
  robot = env.scene['robot']
  for group, pool in enumerate(_transition_state_cache[cache_key]):
    subset = chosen[turn_mask if group == 1 else ~turn_mask]
    if len(subset) == 0:
      continue
    sample = torch.randint(len(pool['root']), (len(subset),), device=env.device)
    root = pool['root'][sample].clone()
    root[:, :3] += env.scene.env_origins[subset]
    if velocity_noise_xy:
      root[:, 7:9] += (2. * torch.rand((len(subset), 2), device=env.device) - 1.) * velocity_noise_xy
    if yaw_rate_noise:
      root[:, 12] += (2. * torch.rand(len(subset), device=env.device) - 1.) * yaw_rate_noise
    robot.write_root_state_to_sim(root, env_ids=subset)
    robot.write_joint_state_to_sim(pool['joint_pos'][sample], pool['joint_vel'][sample], env_ids=subset)
    env._return_transition_mask[subset] = True
    env._return_transition_command[subset] = pool['command'][sample]
