"""Fine-tune two-wheel locomotion with gradually wider speed commands."""
import os
import mjlab.tasks  # noqa: F401
from mjlab.managers import CurriculumTermCfg
from mjlab.scripts.train import TrainConfig, launch_training


def speed_curriculum(env, env_ids, ramp_steps=36000):
  del env_ids
  fraction = min(max(env.common_step_counter / ramp_steps, 0.0), 1.0)
  limit = 0.5 + fraction
  command = env.command_manager.get_term('base_velocity')
  command.cfg.ranges.lin_vel_x = (-limit, limit)
  command.cfg.ranges.ang_vel_z = (-0.3, 0.3)
  command.cfg.rel_standing_envs = 0.15
  return limit


TASK = 'Mjlab-Gensong-EasyWheel-TwoWheel'
config = TrainConfig.from_task(TASK)
config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
command = config.env.commands['base_velocity']
command.ranges.lin_vel_x = (-0.5, 0.5)
command.ranges.ang_vel_z = (-0.3, 0.3)
command.rel_standing_envs = 0.15
config.env.curriculum['switch_velocity'] = CurriculumTermCfg(func=speed_curriculum)
config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_two_wheel_v1'
config.agent.resume = True
config.agent.load_run = '2026-11-13_13-27-21_curriculum_stage3'
config.agent.load_checkpoint = 'model_9996.pt'
config.agent.run_name = os.environ.get('GENSONG_TRAIN_RUN_NAME', 'two_wheel_speed_v1')
launch_training(TASK, config)
