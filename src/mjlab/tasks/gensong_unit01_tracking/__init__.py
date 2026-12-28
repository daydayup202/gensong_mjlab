"""Unit-01 V3 (twofinger_id) 19-axis whole-body residual-PD tracking RL tasks."""

from mjlab.tasks.gensong_unit01_tracking.config.env_cfgs import (
  gensong_unit01_sim2real_p72_tracking_env_cfg,
  gensong_unit01_sim2real_p73_tracking_env_cfg,
)
from mjlab.tasks.gensong_unit01_tracking.config.rl_cfg import (
  gensong_unit01_tracking_ppo_runner_cfg,
)
from mjlab.tasks.registry import register_mjlab_task

register_mjlab_task(
  task_id="Mjlab-Tracking-Gensong-Unit01-Sim2Real-P72-100Hz",
  env_cfg=gensong_unit01_sim2real_p72_tracking_env_cfg(
    play=False,
    decimation=5,
    enable_dr=True,
    enable_curriculum=True,
    enable_deploy_guard=True,
    self_collision=True,
  ),
  play_env_cfg=gensong_unit01_sim2real_p72_tracking_env_cfg(
    play=True,
    decimation=5,
    enable_dr=False,
    enable_curriculum=False,
    enable_deploy_guard=True,
    self_collision=True,
  ),
  rl_cfg=gensong_unit01_tracking_ppo_runner_cfg(
    experiment_name="gensong_unit01_sim2real_p72_100hz",
    max_iterations=2500,
    save_interval=250,
    entropy_coef=0.002,
    desired_kl=0.015,
    learning_rate=3.0e-4,
  ),
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz",
  env_cfg=gensong_unit01_sim2real_p73_tracking_env_cfg(
    play=False,
    decimation=5,
    num_envs=4096,
    enable_dr=True,
    enable_curriculum=True,
    enable_deploy_guard=True,
  ),
  play_env_cfg=gensong_unit01_sim2real_p73_tracking_env_cfg(
    play=True,
    decimation=5,
    num_envs=1,
    enable_dr=False,
    enable_curriculum=False,
    enable_deploy_guard=True,
  ),
  rl_cfg=gensong_unit01_tracking_ppo_runner_cfg(
    experiment_name="gensong_unit01_sim2real_p73_100hz",
    max_iterations=1800,
    save_interval=200,
    entropy_coef=0.0025,
    desired_kl=0.015,
    learning_rate=1.5e-4,
  ),
)
