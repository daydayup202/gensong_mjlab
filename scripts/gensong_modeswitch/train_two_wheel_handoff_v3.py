"""Train the speed policy from measured lift-policy states and mild disturbances."""
import os
from dataclasses import fields
import mjlab.tasks  # noqa: F401
from mjlab.managers import EventTermCfg
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.gensong_easywheel import mdp

TASK = 'Mjlab-Gensong-EasyWheel-TwoWheel'
config = TrainConfig.from_task(TASK)
config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
config.env.curriculum.pop('switch_velocity', None)
original = config.env.commands['base_velocity']
config.env.commands['base_velocity'] = mdp.ReturnReplayVelocityCommandCfg(**{
    f.name: getattr(original, f.name) for f in fields(original) if f.init
})
command = config.env.commands['base_velocity']
command.ranges.lin_vel_x = (-1.5, 1.5)
command.ranges.ang_vel_z = (-0.3, 0.3)
command.rel_standing_envs = 0.15
config.env.events['reset_return_transition_states'] = EventTermCfg(
    func=mdp.reset_return_transition_states, mode='reset', params={
        'source_dir': 'logs/training/transition_states_stationary_robust_v1',
        'replay_probability': 0.5, 'turn_probability': 0.,
        'velocity_noise_xy': 0.05, 'yaw_rate_noise': 0.04,
    },
)
config.env.events['push_robot'].params['probability'] = 0.005
config.env.rewards['two_wheel_clearance'].weight = 8.0
config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
config.agent.save_interval = 500
config.agent.logger = 'tensorboard'
config.agent.experiment_name = 'gensong_two_wheel_v1'
config.agent.resume = True
config.agent.load_run = '2026-11-17_11-04-27_two_wheel_clearance_v2'
config.agent.load_checkpoint = 'model_13000.pt'
config.agent.run_name = os.environ.get('GENSONG_TRAIN_RUN_NAME', 'two_wheel_handoff_v3')
launch_training(TASK, config)
