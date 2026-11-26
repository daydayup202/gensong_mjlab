"""Unified whole-body multi-mode (4W / 2W / 1W), variable-height, multi-terrain task."""

from mjlab.tasks.gensong_omni.config.env_cfgs import (
  gensong_omni_env_cfg,
  gensong_omni_flat_env_cfg,
)
from mjlab.tasks.gensong_omni.config.rl_cfg import (
  gensong_omni_ppo_runner_cfg,
)
from mjlab.tasks.registry import register_mjlab_task

register_mjlab_task(
  task_id="Mjlab-Gensong-Omni",
  env_cfg=gensong_omni_env_cfg(),
  play_env_cfg=gensong_omni_env_cfg(play=True),
  rl_cfg=gensong_omni_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-Omni-Flat",
  env_cfg=gensong_omni_flat_env_cfg(),
  play_env_cfg=gensong_omni_flat_env_cfg(play=True),
  rl_cfg=gensong_omni_ppo_runner_cfg(),
)
