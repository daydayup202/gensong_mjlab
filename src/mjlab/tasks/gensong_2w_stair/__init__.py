from mjlab.tasks.registry import register_mjlab_task

from mjlab.tasks.gensong_2w_stair.config.env_cfgs import (
  gensong_2w_stair_env_cfg,
  gensong_2w_stair_flat_env_cfg,
)
from mjlab.tasks.gensong_2w_stair.config.rl_cfg import (
  gensong_2w_stair_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Mjlab-Gensong-2W-Stair",
  env_cfg=gensong_2w_stair_env_cfg(),
  play_env_cfg=gensong_2w_stair_env_cfg(play=True),
  rl_cfg=gensong_2w_stair_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-2W-Stair-Flat",
  env_cfg=gensong_2w_stair_flat_env_cfg(),
  play_env_cfg=gensong_2w_stair_flat_env_cfg(play=True),
  rl_cfg=gensong_2w_stair_ppo_runner_cfg(),
)
