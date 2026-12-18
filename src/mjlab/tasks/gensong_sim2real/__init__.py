"""Gensong 83.3 kg Sim-to-Real phased RL task registration."""

from mjlab.tasks.gensong_sim2real.config.env_cfgs import (
  gensong_sim2real_2w_env_cfg,
  gensong_sim2real_4w_env_cfg,
)
from mjlab.tasks.gensong_sim2real.config.rl_cfg import (
  gensong_sim2real_ppo_runner_cfg,
)
from mjlab.tasks.registry import register_mjlab_task

register_mjlab_task(
  task_id="Mjlab-Gensong-Sim2Real-4W",
  env_cfg=gensong_sim2real_4w_env_cfg(),
  play_env_cfg=gensong_sim2real_4w_env_cfg(play=True),
  rl_cfg=gensong_sim2real_ppo_runner_cfg("gensong_sim2real_4w"),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-Sim2Real-2W",
  env_cfg=gensong_sim2real_2w_env_cfg(),
  play_env_cfg=gensong_sim2real_2w_env_cfg(play=True),
  rl_cfg=gensong_sim2real_ppo_runner_cfg("gensong_sim2real_2w"),
)
