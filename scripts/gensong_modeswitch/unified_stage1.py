"""Unified stationary wheel-mode task and paired four/two-wheel resets."""
from dataclasses import dataclass, fields
import inspect
import torch
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.tasks.gensong_easywheel import mdp
from mjlab.tasks.registry import load_env_cfg


class UnifiedWheelModeCommand(mdp.WheelModeCommand):
  def _resample_command(self, env_ids):
    is_reset = self.command_counter[env_ids] == 0
    super()._resample_command(env_ids)
    reset_ids = env_ids[is_reset]
    if len(reset_ids) and hasattr(self._env, '_unified_start_two'):
      self.set_mode(reset_ids, self._env._unified_start_two[reset_ids].float())


@dataclass(kw_only=True)
class UnifiedWheelModeCommandCfg(mdp.WheelModeCommandCfg):
  def build(self, env):
    return UnifiedWheelModeCommand(self, env)


def reset_unified_pose(env, env_ids, two_wheel_probability=0.5):
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if not hasattr(env, '_unified_start_two'):
    env._unified_start_two = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  two = torch.rand(len(env_ids), device=env.device) < two_wheel_probability
  env._unified_start_two[env_ids] = two
  robot = env.scene['robot']
  root = robot.data.default_root_state[env_ids].clone()
  root[:, :3] += env.scene.env_origins[env_ids]
  root[two, 2] = env.scene.env_origins[env_ids[two], 2] + 1.3243434
  root[two, 3:7] = torch.tensor([0.99841828, 0., -0.05622226, 0.], device=env.device)
  root[:, 7:] = 0.
  positions = robot.data.default_joint_pos[env_ids].clone()
  for name, value in {
      'joint_left_leg_3': .165233, 'joint_left_leg_4': .676675,
      'joint_left_leg_5': -1.181922, 'joint_right_leg_3': -.165233,
      'joint_right_leg_4': -.676675, 'joint_right_leg_5': 1.181922,
  }.items():
    j, _ = robot.find_joints((name,))
    positions[two, j[0]] = value
  robot.write_root_state_to_sim(root, env_ids=env_ids)
  robot.write_joint_state_to_sim(positions, torch.zeros_like(positions), env_ids=env_ids)


def make_stage1_cfg(play=False):
  cfg = load_env_cfg('Mjlab-Gensong-EasyWheel-ModeSwitch', play=play)
  old = cfg.commands['wheel_mode']
  cfg.commands['wheel_mode'] = UnifiedWheelModeCommandCfg(**{
      f.name: getattr(old, f.name) for f in fields(old) if f.init
  })
  cfg.commands['wheel_mode'].resampling_time_range = (5., 8.)
  velocity = cfg.commands['base_velocity']
  velocity.ranges.lin_vel_x = (0., 0.)
  velocity.ranges.lin_vel_y = (0., 0.)
  velocity.ranges.ang_vel_z = (0., 0.)
  velocity.rel_standing_envs = 1.
  cfg.curriculum.pop('switch_velocity', None)
  cfg.events.pop('push_robot', None)
  cfg.events['reset_unified_pose'] = EventTermCfg(
      func=reset_unified_pose, mode='reset',
      params={'two_wheel_probability': 0. if play else .5},
  )
  cfg.actions['joint_pos'].scale = .10
  cfg.episode_length_s = 32. if not play else 1e9
  cfg.rewards['pen_base_height'] = RewardTermCfg(func=mdp.mode_conditioned_base_height, weight=-.2)
  cfg.rewards['pen_feet_distance'].weight = -2.
  cfg.rewards['pen_vel_non_wheel_l2'].weight = -.02
  cfg.rewards['pen_action_rate'].weight = -.03
  cfg.rewards['pen_action_smoothness'].weight = -.005
  cfg.rewards['rew_front_wheel_contact_4w'].weight = 4.
  cfg.rewards['rew_front_wheel_lift_2w'] = RewardTermCfg(
      func=mdp.bounded_front_wheel_lift, weight=6.,
      params={'body_cfg': SceneEntityCfg('robot', body_names=('left_wheel_2', 'right_wheel_2')),
              'target_height': .06},
  )
  cfg.rewards['pen_front_wheel_contact_2w'].weight = -1.
  cfg.metrics = {
      'raw_' + name: MetricsTermCfg(func=term.func, params=term.params.copy())
      for name, term in cfg.rewards.items()
      if term is not None and inspect.isfunction(term.func)
  }
  return cfg
