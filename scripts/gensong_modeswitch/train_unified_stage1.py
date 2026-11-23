"""Train stage 1 from scratch; mode-conditioned single policy, no pushes."""
import os
import mjlab.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training
from unified_stage1 import make_stage1_cfg

TASK = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
config = TrainConfig.from_task(TASK)
# TrainConfig is frozen; its nested configuration objects are mutable.
stage_cfg = make_stage1_cfg()
object.__setattr__(config, 'env', stage_cfg)
config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_unified_v1'
config.agent.resume = False
config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage1_stationary')
launch_training(TASK, config)
