"""Fine-tune high-speed two-wheel clearance without replacing the baseline."""
import os
import mjlab.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

TASK = 'Mjlab-Gensong-EasyWheel-TwoWheel'
config = TrainConfig.from_task(TASK)
config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
config.env.curriculum.pop('switch_velocity', None)
command = config.env.commands['base_velocity']
command.ranges.lin_vel_x = (-1.5, 1.5)
command.ranges.ang_vel_z = (-0.3, 0.3)
command.rel_standing_envs = 0.15
config.env.rewards['two_wheel_clearance'].weight = 8.0
config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_two_wheel_v1'
config.agent.resume = True
config.agent.load_run = '2026-11-17_00-30-24_two_wheel_speed_v1'
config.agent.load_checkpoint = 'model_11995.pt'
config.agent.run_name = os.environ.get('GENSONG_TRAIN_RUN_NAME', 'two_wheel_clearance_v2')
launch_training(TASK, config)
