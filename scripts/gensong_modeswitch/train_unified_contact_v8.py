"""Continue the validated stationary policy with switch-time velocity impulses."""
from dataclasses import replace
import os
import torch
import mjlab.tasks  # noqa: F401
from mjlab.managers import EventTermCfg
from mjlab.scripts.train import TrainConfig, launch_training
from unified_stage1_reference_v3 import make_reference_cfg


def perturb_after_mode_change(env, env_ids, probability=0.5, max_delta_v=0.25):
    mode = env.command_manager.get_term('wheel_mode')
    elapsed = mode.mode_elapsed
    # One control step per change, excluding the episode's initial mode.
    switched = env.episode_length_buf.float() * env.step_dt > elapsed + 0.05
    due = (elapsed >= 0.5) & (elapsed < 0.5 + env.step_dt) & switched
    selected = (due & (torch.rand(env.num_envs, device=env.device) < probability)).nonzero().flatten()
    if selected.numel() == 0:
        return
    angle = torch.rand(len(selected), device=env.device) * (2 * torch.pi)
    magnitude = torch.rand(len(selected), device=env.device) * max_delta_v
    robot = env.scene['robot']
    vel = robot.data.root_link_vel_w[selected].clone()
    vel[:, 0] += magnitude * torch.cos(angle)
    vel[:, 1] += magnitude * torch.sin(angle)
    robot.write_root_link_velocity_to_sim(vel, env_ids=selected)


def main():
    task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
    config = replace(TrainConfig.from_task(task), env=make_reference_cfg())
    config.env.rewards['rew_lin_vel_xy'].weight = 3.0
    config.env.rewards['rew_ang_vel_z'].weight = 2.0
    config.env.rewards['rew_front_wheel_lift_2w'].weight = 18.0
    config.env.rewards['rew_front_wheel_contact_4w'].weight = 8.0
    config.env.events['mode_change_push'] = EventTermCfg(func=perturb_after_mode_change, mode='step')
    config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '4096'))
    config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2000'))
    config.agent.save_interval = 2000
    config.agent.logger = 'tensorboard'
    config.agent.experiment_name = 'gensong_unified_v1'
    config.agent.resume = True
    config.agent.load_run = '2026-11-19_22-23-22_stage1_push_v7'
    config.agent.load_checkpoint = 'model_3998.pt'
    config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage1_contact_v8')
    launch_training(task, config)


if __name__ == '__main__':
    main()
