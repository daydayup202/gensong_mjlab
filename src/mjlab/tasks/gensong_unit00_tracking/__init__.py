"""Unit00 V2.2 19-axis whole-body residual-PD tracking RL tasks."""

from mjlab.tasks.gensong_unit00_tracking.config.env_cfgs import (
  gensong_unit00_mobile_tracking_env_cfg,
  gensong_unit00_sim2real_tracking_env_cfg,
  gensong_unit00_tracking_env_cfg,
)
from mjlab.tasks.gensong_unit00_tracking.config.rl_cfg import (
  gensong_unit00_tracking_ppo_runner_cfg,
)
from mjlab.tasks.registry import register_mjlab_task

register_mjlab_task(
  task_id="Mjlab-Tracking-Gensong-Unit00",
  env_cfg=gensong_unit00_tracking_env_cfg(play=False, decimation=10),
  play_env_cfg=gensong_unit00_tracking_env_cfg(play=True, decimation=10),
  rl_cfg=gensong_unit00_tracking_ppo_runner_cfg(
    experiment_name="gensong_unit00_tracking"
  ),
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Gensong-Unit00-100Hz",
  env_cfg=gensong_unit00_tracking_env_cfg(
    play=False,
    decimation=5,
    round2_rewards=True,
    enable_dr=True,
    curriculum_preset="100hz",
  ),
  play_env_cfg=gensong_unit00_tracking_env_cfg(
    play=True,
    decimation=5,
    round2_rewards=True,
    enable_dr=False,
    curriculum_preset="100hz",
  ),
  rl_cfg=gensong_unit00_tracking_ppo_runner_cfg(
    experiment_name="gensong_unit00_tracking_100hz",
    max_iterations=5000,
    save_interval=250,
    entropy_coef=0.003,
    desired_kl=0.02,
  ),
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Gensong-Unit00-Mobile-100Hz",
  env_cfg=gensong_unit00_mobile_tracking_env_cfg(
    play=False,
    decimation=5,
    enable_dr=True,
    enable_curriculum=True,
  ),
  play_env_cfg=gensong_unit00_mobile_tracking_env_cfg(
    play=True,
    decimation=5,
    enable_dr=False,
    enable_curriculum=False,
  ),
  rl_cfg=gensong_unit00_tracking_ppo_runner_cfg(
    experiment_name="gensong_unit00_mobile_tracking_100hz",
    max_iterations=4000,
    save_interval=250,
    entropy_coef=0.003,
    desired_kl=0.02,
  ),
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Gensong-Unit00-Sim2Real-100Hz",
  env_cfg=gensong_unit00_sim2real_tracking_env_cfg(
    play=False,
    decimation=5,
    enable_dr=True,
    enable_curriculum=False,
  ),
  play_env_cfg=gensong_unit00_sim2real_tracking_env_cfg(
    play=True,
    decimation=5,
    enable_dr=False,
    enable_curriculum=False,
  ),
  rl_cfg=gensong_unit00_tracking_ppo_runner_cfg(
    experiment_name="gensong_unit00_sim2real_100hz",
    max_iterations=2500,
    save_interval=250,
    entropy_coef=0.003,
    desired_kl=0.02,
  ),
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Gensong-Unit00-Sim2Real-Guarded-100Hz",
  env_cfg=gensong_unit00_sim2real_tracking_env_cfg(
    play=False,
    decimation=5,
    enable_dr=True,
    enable_curriculum=False,
    enable_deploy_guard=True,
  ),
  play_env_cfg=gensong_unit00_sim2real_tracking_env_cfg(
    play=True,
    decimation=5,
    enable_dr=False,
    enable_curriculum=False,
    enable_deploy_guard=True,
  ),
  rl_cfg=gensong_unit00_tracking_ppo_runner_cfg(
    experiment_name="gensong_unit00_sim2real_guarded_100hz",
    max_iterations=1200,
    save_interval=100,
    entropy_coef=0.003,
    desired_kl=0.02,
  ),
)
