"""Evaluate repeated stationary 4W/2W transitions with one policy."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.tasks.gensong_easywheel.mdp.rewards import _contact_body_indices
from unified_stage1 import make_stage1_cfg
from unified_stage1_warm import make_warm_cfg


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('checkpoint')
  parser.add_argument('output')
  parser.add_argument('--seed', type=int, default=1234)
  parser.add_argument('--num-envs', type=int, default=32)
  parser.add_argument('--phase-steps', type=int, default=300)
  parser.add_argument('--warm-reference', action='store_true')
  parser.add_argument('--push-dv', type=float, default=0.)
  parser.add_argument('--push-step', type=int, default=25)
  parser.add_argument('--directions', choices=['random','cardinal'], default='cardinal')
  args = parser.parse_args()
  if args.phase_steps < 100:
    raise ValueError('phase-steps must be at least 100')
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  cfg = make_warm_cfg(play=True) if args.warm_reference else make_stage1_cfg(play=True)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  cfg.commands['wheel_mode'].resampling_time_range = (1e8, 1e8)
  cfg.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  agent = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device='cuda:0')
  runner.load(args.checkpoint, load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  policy = runner.get_inference_policy(device='cuda:0')
  mode = raw.command_manager.get_term('wheel_mode')
  velocity = raw.command_manager.get_term('base_velocity')
  robot = raw.scene['robot']
  sensor = raw.scene['contact_forces']
  front = _contact_body_indices(sensor, ('left_wheel_2', 'right_wheel_2'))
  rear = _contact_body_indices(sensor, ('left_wheel_1', 'right_wheel_1'))
  if len(front) != 2 or len(rear) != 2:
    raise RuntimeError(f'Expected four wheel sensors, got front={front}, rear={rear}')
  bodies, _ = robot.find_bodies(('left_wheel_2', 'right_wheel_2'))
  ids = torch.arange(args.num_envs, device='cuda:0')
  obs, _ = env.reset()
  dead = torch.zeros(args.num_envs, device='cuda:0', dtype=torch.bool)
  cumulative = torch.ones_like(dead)
  phases = []
  generator = torch.Generator(device='cuda:0').manual_seed(args.seed + 10000)
  with torch.inference_mode():
    for index, target in enumerate((0., 1., 0., 1., 0.)):
      mode.set_mode(ids, target)
      mode.time_left[:] = 1e8
      velocity.vel_command_b[:] = 0.
      velocity.is_standing_env[:] = False
      velocity.time_left[:] = 1e8
      obs = env.get_observations()
      good, moving, contact_samples, height_samples, torque_samples = [], [], [], [], []
      for step in range(args.phase_steps):
        if args.push_dv and index > 0 and step == args.push_step:
          angle = torch.rand(args.num_envs, device='cuda:0', generator=generator) * (2 * torch.pi)
          if args.directions == 'cardinal':
            angle = (ids % 4).float() * (torch.pi / 2)
          push = robot.data.root_link_vel_w.clone()
          push[:, 0] += args.push_dv * torch.cos(angle)
          push[:, 1] += args.push_dv * torch.sin(angle)
          robot.write_root_link_velocity_to_sim(push, env_ids=ids)
        obs, _, done, _ = env.step(policy(obs))
        dead |= done.bool()
        if step >= args.phase_steps - 100:
          forces = sensor.data.force
          contacts = torch.linalg.vector_norm(forces, dim=-1) > 1.
          rear_both = contacts[:, rear].all(dim=1)
          contact_samples.append(contacts[:, front + rear].float())
          height_samples.append(robot.data.body_link_pos_w[:, bodies, 2].clone())
          torque_samples.append(robot.data.qfrc_actuator.abs().clone())
          if target == 0.:
            condition = rear_both & contacts[:, front].all(dim=1)
          else:
            condition = rear_both & (robot.data.body_link_pos_w[:, bodies, 2].min(dim=1).values > .105)
          good.append(condition)
          moving.append((torch.linalg.vector_norm(robot.data.root_link_lin_vel_b[:, :2], dim=1),
                         robot.data.root_link_ang_vel_b[:, 2].abs()))
      fraction = torch.stack(good).float().mean(0)
      planar = torch.stack([x[0] for x in moving]).mean(0)
      yaw = torch.stack([x[1] for x in moving]).mean(0)
      phase_ok = (fraction > .8) & (planar < .1) & (yaw < .1) & ~dead
      cumulative &= phase_ok
      phases.append({'phase': index, 'mode': '2W' if target else '4W',
                     'contact_fraction_per_wheel': torch.stack(contact_samples).mean((0,1)).tolist(),
                     'front_height_mean_m': torch.stack(height_samples).mean((0,1)).tolist(),
                     'peak_joint_torque_nm': {name: float(torch.stack(torque_samples)[:,:,robot.joint_names.index(name)].max()) for name in ('joint_left_leg_3','joint_left_leg_4','joint_right_leg_3','joint_right_leg_4')},
                     'phase_pass_count': int(phase_ok.sum()),
                     'cumulative_pass_count': int(cumulative.sum()),
                     'survived_count': int((~dead).sum()),
                     'mean_condition_fraction': float(fraction.mean()),
                     'mean_planar_speed': float(planar.mean()),
                     'mean_abs_yaw_rate': float(yaw.mean())})
  result = {'push_dv': args.push_dv, 'push_phase_step': args.push_step, 'directions': args.directions, 'seed': args.seed, 'num_envs': args.num_envs, 'phase_steps': args.phase_steps,
            'phases': phases, 'full_cycles_pass_count': int(cumulative.sum())}
  Path(args.output).write_text(json.dumps(result, indent=2) + '\n')
  print('RESULT_JSON=' + json.dumps(result), flush=True)
  env.close()


if __name__ == '__main__':
  main()
