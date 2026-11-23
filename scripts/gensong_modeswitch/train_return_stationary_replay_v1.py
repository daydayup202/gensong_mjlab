"""Fine-tune return from the robust stationary lift's actual states."""
import os
import mjlab.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

TASK = 'Mjlab-Gensong-EasyWheel-ReturnReplay'
config = TrainConfig.from_task(TASK)
config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
config.env.events['reset_return_transition_states'].params.update(
    source_dir='logs/training/transition_states_stationary_robust_v1',
    replay_probability=0.6, turn_probability=0.0,
    velocity_noise_xy=0.025, yaw_rate_noise=0.04,
)
velocity = config.env.commands['base_velocity']
velocity.ranges.lin_vel_x = (0., 0.)
velocity.ranges.lin_vel_y = (0., 0.)
velocity.ranges.ang_vel_z = (0., 0.)
velocity.rel_standing_envs = 1.0
config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_two_wheel_v1'
config.agent.resume = True
config.agent.load_run = '2026-11-16_10-19-52_return_mild_disturbance_v1'
config.agent.load_checkpoint = 'model_17992.pt'
config.agent.run_name = os.environ.get('GENSONG_TRAIN_RUN_NAME', 'return_stationary_replay_v1')
launch_training(TASK, config)
