"""Learn a stationary bridge from measured high-speed-policy stopping states."""
import os
from dataclasses import fields
import torch
import mjlab.tasks  # noqa: F401
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.gensong_easywheel import mdp


def compatible_leg_pose(env, asset_cfg: SceneEntityCfg, std: float = 0.2):
  positions = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]
  target = torch.tensor([0.244, -0.246], dtype=positions.dtype, device=positions.device)
  return torch.exp(-((positions - target) ** 2).sum(dim=1) / (std * std))


TASK = 'Mjlab-Gensong-EasyWheel-TwoWheel'
config = TrainConfig.from_task(TASK)
config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
config.env.curriculum.pop('switch_velocity', None)
original = config.env.commands['base_velocity']
config.env.commands['base_velocity'] = mdp.ReturnReplayVelocityCommandCfg(**{
    f.name: getattr(original, f.name) for f in fields(original) if f.init
})
command = config.env.commands['base_velocity']
command.ranges.lin_vel_x = (0., 0.)
command.ranges.lin_vel_y = (0., 0.)
command.ranges.ang_vel_z = (0., 0.)
command.rel_standing_envs = 1.0
config.env.events['reset_return_transition_states'] = EventTermCfg(
    func=mdp.reset_return_transition_states, mode='reset', params={
        'source_dir': 'logs/training/speed_stop_states_v1',
        'replay_probability': 0.7, 'turn_probability': 0.,
        'velocity_noise_xy': 0.025, 'yaw_rate_noise': 0.04,
    },
)
config.env.rewards['two_wheel_clearance'].weight = 8.0
config.env.rewards['bridge_compatible_leg_pose'] = RewardTermCfg(
    func=compatible_leg_pose, weight=4.0, params={
        'asset_cfg': SceneEntityCfg('robot', joint_names=('joint_left_leg_3', 'joint_right_leg_3'), preserve_order=True),
    },
)
config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_two_wheel_v1'
config.agent.resume = True
config.agent.load_run = '2026-11-17_13-53-23_two_wheel_handoff_v3'
config.agent.load_checkpoint = 'model_14999.pt'
config.agent.run_name = os.environ.get('GENSONG_TRAIN_RUN_NAME', 'stop_bridge_v1')
launch_training(TASK, config)
