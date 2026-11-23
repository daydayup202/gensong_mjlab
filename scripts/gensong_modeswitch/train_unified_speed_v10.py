"""Low-speed two-wheel curriculum with stationary switch windows."""
from dataclasses import replace
import os
import torch
import mjlab.tasks  # noqa: F401
from mjlab.managers import EventTermCfg
from mjlab.scripts.train import TrainConfig, launch_training
from unified_stage1_reference_v3 import make_reference_cfg
from train_unified_contact_v9 import perturb_after_mode_change


def low_speed_schedule(env, env_ids, max_speed=.3, max_yaw=.3, acceleration=.3):
    del env_ids
    mode = env.command_manager.get_term('wheel_mode')
    velocity = env.command_manager.get_term('base_velocity')
    if not hasattr(env, '_speed_curriculum_goal'):
        env._speed_curriculum_goal = torch.zeros((env.num_envs, 3), device=env.device)
    goal = env._speed_curriculum_goal
    new = mode.mode_elapsed < env.step_dt * 1.5
    count = int(new.sum())
    if count:
        samples = torch.zeros((count, 3), device=env.device)
        samples[:, 0] = (torch.rand(count, device=env.device) * 2 - 1) * max_speed
        samples[:, 2] = (torch.rand(count, device=env.device) * 2 - 1) * max_yaw
        samples[torch.rand(count, device=env.device) < .35] = 0.
        goal[new] = samples
    # Use zero target at least 2 s before the next switch, and wait 2 s after it.
    moving = (mode.command[:, 0] > .5) & (mode.mode_elapsed >= 2.) & (mode.time_left > 2.)
    desired = torch.where(moving[:, None], goal, torch.zeros_like(goal))
    velocity.vel_command_b += (desired - velocity.vel_command_b).clamp(-acceleration * env.step_dt, acceleration * env.step_dt)
    velocity.vel_command_w[:] = velocity.vel_command_b
    velocity.is_standing_env[:] = False
    velocity.is_world_env[:] = False
    velocity.is_forward_env[:] = False


def main():
    task='Mjlab-Gensong-EasyWheel-ModeSwitch'
    config=replace(TrainConfig.from_task(task),env=make_reference_cfg())
    config.env.rewards['rew_lin_vel_xy'].weight=6.
    config.env.rewards['rew_ang_vel_z'].weight=4.
    config.env.rewards['rew_front_wheel_lift_2w'].weight=18.
    config.env.rewards['rew_front_wheel_contact_4w'].weight=5.
    config.env.commands['base_velocity'].resampling_time_range=(1e8,1e8)
    config.env.commands['base_velocity'].init_velocity_prob=0.
    config.env.events['mode_change_push']=EventTermCfg(func=perturb_after_mode_change,mode='step')
    config.env.events['low_speed_schedule']=EventTermCfg(func=low_speed_schedule,mode='step')
    config.env.scene.num_envs=int(os.environ.get('GENSONG_TRAIN_ENVS','4096'))
    config.agent.max_iterations=int(os.environ.get('GENSONG_TRAIN_ITERS','2000'))
    config.agent.save_interval=2000
    config.agent.logger='tensorboard';config.agent.experiment_name='gensong_unified_v1'
    config.agent.resume=True;config.agent.load_run='2026-11-20_11-24-10_stage1_contact_v9';config.agent.load_checkpoint='model_5997.pt'
    config.agent.run_name=os.environ.get('GENSONG_RUN_NAME','stage2_low_speed_v10')
    launch_training(task,config)
if __name__=='__main__':main()
