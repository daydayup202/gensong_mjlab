"""Comprehensive Generalization, Domain Randomization & External-Force Push Rejection Evaluator (v16)."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, SceneEntityCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.noise import UniformNoiseCfg

from unified_stage1_reference_v3 import JOINTS
from unified_stage1_warm import make_warm_cfg


def _apply_heavy_dr(cfg) -> None:
  cfg.events['dr_upper_inertia'] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', body_names=('body', 'waist2', 'waist1', 'head')),
      'alpha_range': (-0.12, 0.16),
      'd_range': (-0.10, 0.10),
      't1_range': (-0.05, 0.05),
      't2_range': (-0.03, 0.03),
      't3_range': (-0.05, 0.05),
    },
  )
  cfg.events['dr_limb_mass'] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', body_names=(r'.*_leg_.*', r'.*_arm_.*')),
      'alpha_range': (-0.08, 0.08),
    },
  )
  cfg.events['rear_wheel_physics_material'].params['ranges'] = (0.35, 1.50)
  cfg.events['front_wheel_physics_material'].params['ranges'] = (0.005, 0.08)
  cfg.events['randomize_actuator_gains'].params['kp_range'] = (0.75, 1.25)
  cfg.events['randomize_actuator_gains'].params['kd_range'] = (0.75, 1.25)
  cfg.events['dr_leg_effort'] = EventTermCfg(
    func=dr.effort_limits,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', actuator_names=(r'(?!.*wheel).*',)),
      'effort_limit_range': (0.75, 1.25),
      'operation': 'scale',
    },
  )
  cfg.events['dr_wheel_fric'] = EventTermCfg(
    func=dr.joint_friction,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', joint_names=(r'joint_.*_wheel_1',)),
      'ranges': (0.02, 0.40),
      'operation': 'abs',
    },
  )
  cfg.events['dr_enc_bias'] = EventTermCfg(
    func=dr.encoder_bias,
    mode='reset',
    params={
      'asset_cfg': SceneEntityCfg('robot', joint_names=(r'joint_.*_leg_.*',)),
      'bias_range': (-0.02, 0.02),
    },
  )
  cfg.observations['actor'].enable_corruption = True
  cfg.observations['obsHistory'].enable_corruption = True
  cfg.observations['actor'].terms['base_ang_vel'].noise = UniformNoiseCfg(n_min=-0.15, n_max=0.15)
  cfg.observations['actor'].terms['proj_gravity'].noise = UniformNoiseCfg(n_min=-0.04, n_max=0.04)
  cfg.observations['actor'].terms['joint_pos'].noise = UniformNoiseCfg(n_min=-0.02, n_max=0.02)
  cfg.observations['actor'].terms['joint_vel'].noise = UniformNoiseCfg(n_min=-0.5, n_max=0.5)
  for k in ('base_ang_vel', 'proj_gravity', 'joint_pos', 'joint_vel'):
    cfg.observations['obsHistory'].terms[k].noise = cfg.observations['actor'].terms[k].noise
  for a in cfg.scene.entities['robot'].articulation.actuators:
    a.delay_min_lag = 1
    a.delay_max_lag = 1


def _run_case(
  ckpt: str,
  name: str,
  num_envs: int,
  seed: int,
  use_dr: bool = False,
  vel_dv: float = 0.0,
  ext_force: float = 0.0,
  force_steps: int = 15,
  mode_val: float = 1.0,
  cmd_vx: float = 0.4,
  cmd_wz: float = 0.0,
  do_switch: bool = False,
) -> dict:
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  cfg = make_warm_cfg(play=True)
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  cfg.episode_length_s = 12.0
  cfg.commands['wheel_mode'].resampling_time_range = (1e8, 1e8)
  cfg.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  if use_dr:
    _apply_heavy_dr(cfg)

  agent = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device='cuda:0')
  runner.load(ckpt, load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  policy = runner.get_inference_policy(device='cuda:0')

  robot = raw.scene['robot']
  body_ids, _ = robot.find_bodies(('body',))
  leg_ids, _ = robot.find_joints(JOINTS, preserve_order=True)
  w_ids, _ = robot.find_bodies(('left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'), preserve_order=True)
  mode = raw.command_manager.get_term('wheel_mode')
  vel = raw.command_manager.get_term('base_velocity')
  ids = torch.arange(num_envs, device='cuda:0')
  ang = torch.linspace(0.0, 2.0 * math.pi, num_envs + 1, device='cuda:0')[:-1]

  env.reset()
  mode.set_mode(ids, mode_val)
  mode.time_left[:] = 1e8
  vel.vel_command_b[:] = 0.0
  vel.is_standing_env[:] = False
  vel.time_left[:] = 1e8
  obs = env.get_observations()

  alive = torch.ones(num_envs, dtype=torch.bool, device='cuda:0')
  w1_devs, leg_mirs, hip_rolls, hip_yaws = [], [], [], []
  with torch.no_grad():
    for s in range(400):
      if do_switch and s == 100:
        mode.set_mode(ids, 1.0 - mode_val)
        mode.time_left[:] = 1e8
        obs = env.get_observations()
      if not do_switch and s == 60:
        vel.vel_command_b[:, 0] = cmd_vx
        vel.vel_command_b[:, 2] = cmd_wz

      if vel_dv > 0.0 and s in (120, 240):
        v_w = robot.data.root_link_vel_w.clone()
        v_w[:, 0] += vel_dv * torch.cos(ang)
        v_w[:, 1] += vel_dv * torch.sin(ang)
        robot.write_root_link_velocity_to_sim(v_w)

      if ext_force > 0.0:
        if (120 <= s < 120 + force_steps) or (240 <= s < 240 + force_steps):
          f = torch.zeros((num_envs, 1, 3), device='cuda:0')
          f[:, 0, 0] = ext_force * torch.cos(ang)
          f[:, 0, 1] = ext_force * torch.sin(ang)
          t = torch.zeros_like(f)
          robot.write_external_wrench_to_sim(f, t, body_ids=body_ids)
        elif s in (120 + force_steps, 240 + force_steps):
          z = torch.zeros((num_envs, 1, 3), device='cuda:0')
          robot.write_external_wrench_to_sim(z, z, body_ids=body_ids)

      obs, _, dones, _ = env.step(policy(obs))
      fell = dones.bool() | (robot.data.projected_gravity_b[:, 2] > -0.5)
      alive &= ~fell

      if s >= 300 and alive.any():
        q = robot.data.joint_pos[alive][:, leg_ids]
        leg_mirs.append(float((q[:, :5] + q[:, 5:]).abs().mean()))
        hip_rolls.append(float(q[:, (0, 5)].abs().mean()))
        hip_yaws.append(float(q[:, (1, 6)].abs().mean()))
        pw = robot.data.body_link_pos_w[alive][:, w_ids]
        rp = robot.data.root_link_pos_w[alive][:, None, :]
        rq = robot.data.root_link_quat_w[alive][:, None, :].expand(-1, 4, -1)
        rel = quat_apply_inverse(rq, pw - rp)
        w1_sp = rel[:, 0, 1] - rel[:, 1, 1]
        w1_devs.append(float((w1_sp - 0.355).abs().mean()))

  env.close()
  res = {
    'case': name,
    'alive': int(alive.sum()),
    'num_envs': num_envs,
    'pass_rate': float(alive.float().mean()),
    'recovery_w1_dev': sum(w1_devs) / max(1, len(w1_devs)),
    'recovery_leg_mir': sum(leg_mirs) / max(1, len(leg_mirs)),
    'recovery_hip_roll': sum(hip_rolls) / max(1, len(hip_rolls)),
    'recovery_hip_yaw': sum(hip_yaws) / max(1, len(hip_yaws)),
  }
  print(
    f"[ROBUST] {name:38s}: {res['alive']:2d}/{num_envs} "
    f"| rec_w1_dev={res['recovery_w1_dev']:.3f}m mir={res['recovery_leg_mir']:.3f} "
    f"roll={res['recovery_hip_roll']:.3f} yaw={res['recovery_hip_yaw']:.3f}",
    flush=True,
  )
  return res


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('checkpoint')
  parser.add_argument('output')
  parser.add_argument('--num-envs', type=int, default=32)
  parser.add_argument('--seed', type=int, default=7001)
  args = parser.parse_args()

  suite = [
    ('2W_fwd_vel_push_0p40', dict(vel_dv=0.40)),
    ('2W_fwd_vel_push_0p60', dict(vel_dv=0.60)),
    ('2W_fwd_vel_push_0p80', dict(vel_dv=0.80)),
    ('2W_fwd_ext_force_120N', dict(ext_force=120.0)),
    ('2W_fwd_ext_force_200N', dict(ext_force=200.0)),
    ('2W_fwd_ext_force_300N', dict(ext_force=300.0)),
    ('2W_fwd_HeavyDR_Noise_Lag', dict(use_dr=True)),
    ('2W_fwd_HeavyDR_200N_Push', dict(use_dr=True, ext_force=200.0)),
    ('4W_turn_HeavyDR_200N_Push', dict(use_dr=True, ext_force=200.0, mode_val=0.0, cmd_vx=0.0, cmd_wz=0.4)),
    ('Switch_4W2W_HeavyDR_150N_Push', dict(use_dr=True, ext_force=150.0, mode_val=0.0, do_switch=True)),
    ('2W_fast_0p60_HeavyDR', dict(use_dr=True, cmd_vx=0.60)),
    ('4W_fast_0p60_HeavyDR', dict(use_dr=True, mode_val=0.0, cmd_vx=0.60)),
  ]

  cases = [_run_case(args.checkpoint, name, args.num_envs, args.seed, **kw) for name, kw in suite]
  tot_alive = sum(c['alive'] for c in cases)
  tot_possible = sum(c['num_envs'] for c in cases)
  out = {
    'checkpoint': args.checkpoint,
    'seed': args.seed,
    'num_envs': args.num_envs,
    'total_alive': tot_alive,
    'total_possible': tot_possible,
    'overall_rate': tot_alive / max(1, tot_possible),
    'cases': cases,
  }
  Path(args.output).parent.mkdir(parents=True, exist_ok=True)
  Path(args.output).write_text(json.dumps(out, indent=2) + '\n')
  print(f"\n[ROBUST TOTAL] {tot_alive}/{tot_possible} ({100.0 * out['overall_rate']:.1f}%)", flush=True)


if __name__ == '__main__':
  main()
