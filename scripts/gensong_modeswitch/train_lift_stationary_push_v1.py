"""Fine-tune stationary lift with reset velocity perturbations and random forces."""
import os
import torch
import mjlab.tasks  # noqa: F401
from mjlab.managers.event_manager import EventTermCfg
from mjlab.scripts.train import TrainConfig, launch_training


def perturb_reset_velocity(env, env_ids, probability=0.5, delta_v=0.15):
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  selected = env_ids[torch.rand(len(env_ids), device=env.device) < probability]
  if not len(selected):
    return
  velocity = torch.zeros((len(selected), 6), device=env.device)
  angle = torch.rand(len(selected), device=env.device) * (2 * torch.pi)
  magnitude = torch.rand(len(selected), device=env.device) * delta_v
  velocity[:, 0] = magnitude * torch.cos(angle)
  velocity[:, 1] = magnitude * torch.sin(angle)
  env.scene['robot'].write_root_link_velocity_to_sim(velocity, env_ids=selected)


TASK = 'Mjlab-Gensong-EasyWheel-TwoWheelCurriculum'
config = TrainConfig.from_task(TASK)
config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
config.env.events['reset_lift_velocity_disturbance'] = EventTermCfg(
    func=perturb_reset_velocity, mode='reset',
    params={'probability': 0.5, 'delta_v': 0.15},
)
config.env.events['push_robot'].params['probability'] = 0.005
velocity = config.env.commands['base_velocity']
velocity.ranges.lin_vel_x = (0.0, 0.0)
velocity.ranges.lin_vel_y = (0.0, 0.0)
velocity.ranges.ang_vel_z = (0.0, 0.0)
velocity.rel_standing_envs = 1.0
config.env.curriculum.pop('switch_velocity', None)
config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_two_wheel_v1'
config.agent.resume = True
config.agent.load_run = '2026-11-13_13-27-21_curriculum_stage3'
config.agent.load_checkpoint = 'model_9996.pt'
config.agent.run_name = os.environ.get('GENSONG_TRAIN_RUN_NAME', 'lift_stationary_push_v1')
launch_training(TASK, config)
