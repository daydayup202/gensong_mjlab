"""Continue the replay policy with a smaller reset-velocity disturbance."""
import mjlab.tasks  # noqa: F401 -- register tasks
from mjlab.scripts.train import TrainConfig, launch_training

TASK = 'Mjlab-Gensong-EasyWheel-ReturnReplay'
config = TrainConfig.from_task(TASK)
config.env.scene.num_envs = 4096
# Keep replay and turn sampling at their proven baseline values. Only introduce
# a small velocity disturbance, rather than changing sampling at the same time.
config.env.events['reset_return_transition_states'].params.update(
    velocity_noise_xy=0.025, yaw_rate_noise=0.04,
)
config.agent.max_iterations = 2000
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_two_wheel_v1'
config.agent.resume = True
config.agent.load_run = '2026-11-15_10-54-34_return_replay_v1'
config.agent.load_checkpoint = 'model_15993.pt'
config.agent.run_name = 'return_mild_disturbance_v1'
launch_training(TASK, config)
