"""Mode-conditioned pose guidance from successful stationary switch trajectories."""
import inspect
import torch
from mjlab.managers import RewardTermCfg, SceneEntityCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from unified_stage1_warm import make_warm_cfg

JOINTS = ('joint_left_leg_1', 'joint_left_leg_2', 'joint_left_leg_3', 'joint_left_leg_4', 'joint_left_leg_5',
          'joint_right_leg_1', 'joint_right_leg_2', 'joint_right_leg_3', 'joint_right_leg_4', 'joint_right_leg_5')
_REFERENCE = {}


def reference_mode_pose(env, asset_cfg: SceneEntityCfg,
                        reference_path='logs/training/gensong_unified_teacher_reference_v1.pt',
                        joint_std=.30, gravity_std=.25):
  key = (reference_path, str(env.device))
  if key not in _REFERENCE:
    data = torch.load(reference_path, map_location=env.device, weights_only=True)
    if tuple(data['joint_names']) != JOINTS or abs(float(data['dt']) - env.step_dt) > 1e-6:
      raise ValueError('Reference joint order or step time does not match task')
    _REFERENCE[key] = data
  ref = _REFERENCE[key]
  term = env.command_manager.get_term('wheel_mode')
  two = term.command[:, 0] > .5
  elapsed = term.mode_elapsed
  # A reset already starts in the requested stance, so its target is the
  # terminal stance. Reference phase timing applies only after a mode change.
  switched = env.episode_length_buf.float() * env.step_dt > elapsed + .05
  index = torch.clamp((elapsed / env.step_dt).long(), 0, 299)
  index = torch.where(switched, index, torch.full_like(index, 299))
  lift_q, lower_q = ref['lift_joints'][index], ref['lower_joints'][index]
  lift_g, lower_g = ref['lift_gravity'][index], ref['lower_gravity'][index]
  target_q = torch.where(two[:, None], lift_q, lower_q)
  target_g = torch.where(two[:, None], lift_g, lower_g)
  robot = env.scene[asset_cfg.name]
  q_error = (robot.data.joint_pos[:, asset_cfg.joint_ids] - target_q).square().mean(dim=1)
  gravity_error = (robot.data.projected_gravity_b - target_g).square().mean(dim=1)
  return torch.exp(-q_error / (joint_std * joint_std) - gravity_error / (gravity_std * gravity_std))


def make_reference_cfg(play=False):
  cfg = make_warm_cfg(play=play)
  cfg.rewards['rew_mode_reference_pose'] = RewardTermCfg(
      func=reference_mode_pose, weight=4.,
      params={'asset_cfg': SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)},
  )
  cfg.metrics = {
      'raw_' + name: MetricsTermCfg(func=term.func, params=term.params.copy())
      for name, term in cfg.rewards.items()
      if term is not None and inspect.isfunction(term.func)
  }
  return cfg
