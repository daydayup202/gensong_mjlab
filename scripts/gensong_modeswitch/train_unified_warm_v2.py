"""Fine-tune a mode-conditioned policy initialized from a verified lift model."""
from dataclasses import replace
import os
import mjlab.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training
from unified_stage1_warm import make_warm_cfg

TASK = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
config = replace(TrainConfig.from_task(TASK), env=make_warm_cfg())
config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_unified_v1'
config.agent.resume = True
config.agent.load_run = 'warmstart_lift_v2'
config.agent.load_checkpoint = 'model_0.pt'
config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage1_warm_v2')
launch_training(TASK, config)
