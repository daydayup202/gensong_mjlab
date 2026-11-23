"""Stationary unified task in the tested two-wheel policy's reference frame."""
from copy import deepcopy
import inspect
import torch
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.tasks.registry import load_env_cfg
from unified_stage1 import make_stage1_cfg


def reset_warm_pose(env, env_ids, two_wheel_probability=.5):
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if not hasattr(env, '_unified_start_two'):
    env._unified_start_two = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  two = torch.rand(len(env_ids), device=env.device) < two_wheel_probability
  env._unified_start_two[env_ids] = two
  robot = env.scene['robot']
  root = robot.data.default_root_state[env_ids].clone()
  root[:, :3] += env.scene.env_origins[env_ids]
  four = ~two
  root[four, 2] = env.scene.env_origins[env_ids[four], 2] + 1.4
  root[four, 3:7] = torch.tensor([1., 0., 0., 0.], device=env.device)
  root[:, 7:] = 0.
  positions = robot.data.default_joint_pos[env_ids].clone()
  for name, value in {
      'joint_left_leg_3': 0., 'joint_left_leg_4': .6544984695,
      'joint_left_leg_5': -1.308996939, 'joint_right_leg_3': 0.,
      'joint_right_leg_4': -.6544984695, 'joint_right_leg_5': 1.308996939,
  }.items():
    joint_ids, _ = robot.find_joints((name,))
    positions[four, joint_ids[0]] = value
  robot.write_root_state_to_sim(root, env_ids=env_ids)
  robot.write_joint_state_to_sim(positions, torch.zeros_like(positions), env_ids=env_ids)


def dense_unified_clearance(env, body_cfg: SceneEntityCfg, command_name='wheel_mode'):
  height = env.scene[body_cfg.name].data.body_link_pos_w[:, body_cfg.body_ids, 2].min(dim=1).values
  mode = env.command_manager.get_command(command_name)[:, 0]
  return torch.clamp((height - .04) / .10, min=0., max=1.) * (mode > .5).float()


def make_warm_cfg(play=False):
  cfg = make_stage1_cfg(play=play)
  teacher = load_env_cfg('Mjlab-Gensong-EasyWheel-TwoWheel', play=play)
  cfg.scene.entities['robot'].init_state = deepcopy(teacher.scene.entities['robot'].init_state)
  cfg.events['reset_unified_pose'] = EventTermCfg(
      func=reset_warm_pose, mode='reset',
      params={'two_wheel_probability': 0. if play else .5},
  )
  cfg.rewards['rew_front_wheel_lift_2w'] = RewardTermCfg(
      func=dense_unified_clearance, weight=6.,
      params={'body_cfg': SceneEntityCfg('robot', body_names=('left_wheel_2', 'right_wheel_2'))},
  )
  cfg.metrics = {
      'raw_' + name: MetricsTermCfg(func=term.func, params=term.params.copy())
      for name, term in cfg.rewards.items()
      if term is not None and inspect.isfunction(term.func)
  }
  return cfg
