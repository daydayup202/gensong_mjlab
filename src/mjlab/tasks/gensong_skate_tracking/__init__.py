"""Gensong GS 2W wheeled-humanoid skating & motion imitation tasks."""

from mjlab.tasks.gensong_skate_tracking.config.env_cfgs import (
  gensong_2w_skate_tracking_env_cfg,
)
from mjlab.tasks.gensong_skate_tracking.config.rl_cfg import (
  gensong_2w_skate_multi_ppo_runner_cfg,
  gensong_2w_skate_tracking_ppo_runner_cfg,
)
from mjlab.tasks.gensong_skate_tracking.mdp import WheeledMotionCommandCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner


def _multi_env_cfg(has_state_estimation: bool, play: bool = False):
  cfg = gensong_2w_skate_tracking_env_cfg(
    has_state_estimation=has_state_estimation, play=play
  )
  cmd = cfg.commands["motion"]
  assert isinstance(cmd, WheeledMotionCommandCfg)
  # Ensure balanced coverage across all clips while still focusing on hard segments.
  cmd.adaptive_uniform_ratio = 0.25
  return cfg


register_mjlab_task(
  task_id="Mjlab-Tracking-Skate-Gensong-2W",
  env_cfg=gensong_2w_skate_tracking_env_cfg(has_state_estimation=True),
  play_env_cfg=gensong_2w_skate_tracking_env_cfg(has_state_estimation=True, play=True),
  rl_cfg=gensong_2w_skate_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Skate-Gensong-2W-NoStateEst",
  env_cfg=gensong_2w_skate_tracking_env_cfg(has_state_estimation=False),
  play_env_cfg=gensong_2w_skate_tracking_env_cfg(
    has_state_estimation=False, play=True
  ),
  rl_cfg=gensong_2w_skate_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Skate-Gensong-2W-Multi",
  env_cfg=_multi_env_cfg(has_state_estimation=True, play=False),
  play_env_cfg=_multi_env_cfg(has_state_estimation=True, play=True),
  rl_cfg=gensong_2w_skate_multi_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst",
  env_cfg=_multi_env_cfg(has_state_estimation=False, play=False),
  play_env_cfg=_multi_env_cfg(has_state_estimation=False, play=True),
  rl_cfg=gensong_2w_skate_multi_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
