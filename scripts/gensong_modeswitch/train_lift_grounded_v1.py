"""Fine-tune lift from the full range of four-wheel starting poses."""
import mjlab.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training

TASK = 'Mjlab-Gensong-EasyWheel-TwoWheelCurriculum'
config = TrainConfig.from_task(TASK)
config.env.scene.num_envs = 4096
config.env.events['reset_curriculum_pose'].params.update(
    max_fraction=1.0, focus_min=0.8, focus_probability=0.5,
)
config.agent.max_iterations = 2000
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_two_wheel_v1'
config.agent.resume = True
config.agent.load_run = '2026-11-13_13-27-21_curriculum_stage3'
config.agent.load_checkpoint = 'model_9996.pt'
config.agent.run_name = 'lift_grounded_v1'
launch_training(TASK, config)
