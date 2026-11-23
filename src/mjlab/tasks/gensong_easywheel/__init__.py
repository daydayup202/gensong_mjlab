from mjlab.tasks.gensong_easywheel.config.env_cfgs import (
  gensong_easywheel_flat_env_cfg,
  gensong_easywheel_flat_switch_env_cfg,
  gensong_easywheel_mode_switch_env_cfg,
  gensong_easywheel_two_wheel_env_cfg,
  gensong_easywheel_guided_switch_env_cfg,
  gensong_easywheel_folded_two_wheel_env_cfg,
  gensong_easywheel_lift_switch_env_cfg,
  gensong_easywheel_curriculum_two_wheel_env_cfg,
  gensong_easywheel_return_four_env_cfg,
  gensong_easywheel_return_replay_env_cfg,
  gensong_easywheel_return_robust_env_cfg,
)
from mjlab.tasks.gensong_easywheel.config.rl_cfg import (
  gensong_easywheel_ppo_runner_cfg,
)
from mjlab.tasks.registry import register_mjlab_task

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-Flat",
  env_cfg=gensong_easywheel_flat_env_cfg(),
  play_env_cfg=gensong_easywheel_flat_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-Flat-Switch-2W",
  env_cfg=gensong_easywheel_flat_switch_env_cfg(),
  play_env_cfg=gensong_easywheel_flat_switch_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-ModeSwitch",
  env_cfg=gensong_easywheel_mode_switch_env_cfg(),
  play_env_cfg=gensong_easywheel_mode_switch_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-TwoWheel",
  env_cfg=gensong_easywheel_two_wheel_env_cfg(),
  play_env_cfg=gensong_easywheel_two_wheel_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-GuidedSwitch",
  env_cfg=gensong_easywheel_guided_switch_env_cfg(),
  play_env_cfg=gensong_easywheel_guided_switch_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-TwoWheelFolded",
  env_cfg=gensong_easywheel_folded_two_wheel_env_cfg(),
  play_env_cfg=gensong_easywheel_folded_two_wheel_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-LiftSwitch",
  env_cfg=gensong_easywheel_lift_switch_env_cfg(),
  play_env_cfg=gensong_easywheel_lift_switch_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-TwoWheelCurriculum",
  env_cfg=gensong_easywheel_curriculum_two_wheel_env_cfg(),
  play_env_cfg=gensong_easywheel_curriculum_two_wheel_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-ReturnFour",
  env_cfg=gensong_easywheel_return_four_env_cfg(),
  play_env_cfg=gensong_easywheel_return_four_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-ReturnReplay",
  env_cfg=gensong_easywheel_return_replay_env_cfg(),
  play_env_cfg=gensong_easywheel_return_replay_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)

register_mjlab_task(
  task_id="Mjlab-Gensong-EasyWheel-ReturnRobust",
  env_cfg=gensong_easywheel_return_robust_env_cfg(),
  play_env_cfg=gensong_easywheel_return_robust_env_cfg(play=True),
  rl_cfg=gensong_easywheel_ppo_runner_cfg(),
)
