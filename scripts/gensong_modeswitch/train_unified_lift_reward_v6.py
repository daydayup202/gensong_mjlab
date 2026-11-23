"""Train a single wheel-mode policy, using prior successful poses as guidance."""
from dataclasses import replace
import os
import mjlab.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, launch_training
from unified_stage1_reference_v3 import make_reference_cfg

TASK = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
config = replace(TrainConfig.from_task(TASK), env=make_reference_cfg())
config.env.rewards['rew_lin_vel_xy'].weight = 3.0
config.env.rewards['rew_ang_vel_z'].weight = 2.0
config.env.rewards['rew_front_wheel_lift_2w'].weight = 18.0
config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
config.agent.save_interval = 2000
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_unified_v1'
config.agent.resume = True
config.agent.load_run = 'warmstart_return_v5'
config.agent.load_checkpoint = 'model_0.pt'
config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage1_lift_reward_v6')
launch_training(TASK, config)
