"""Universal 17-DoF causal upper-body imitation RL task for gensong_handv2."""

from mjlab.tasks.gensong_handv2_mimic.config.env_cfgs import (
  gensong_handv2_upper_mimic_env_cfg,
)
from mjlab.tasks.gensong_handv2_mimic.config.rl_cfg import (
  gensong_handv2_upper_mimic_ppo_runner_cfg,
)
from mjlab.tasks.registry import register_mjlab_task

register_mjlab_task(
  task_id="Mjlab-UpperMimic-Gensong-Handv2",
  env_cfg=gensong_handv2_upper_mimic_env_cfg(),
  play_env_cfg=gensong_handv2_upper_mimic_env_cfg(play=True),
  rl_cfg=gensong_handv2_upper_mimic_ppo_runner_cfg(),
)
