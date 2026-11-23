"""Render External-Force Push Rejection + Heavy Domain Randomization Showcase Video (v16)."""
import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault('MUJOCO_GL', 'egl')

from PIL import Image, ImageDraw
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


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('checkpoint')
  parser.add_argument('output')
  parser.add_argument('--seed', type=int, default=7001)
  args = parser.parse_args()

  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  cfg = make_warm_cfg(play=True)
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  cfg.viewer.width, cfg.viewer.height = 640, 480
  cfg.commands['wheel_mode'].resampling_time_range = (1e8, 1e8)
  cfg.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  cfg.commands['base_velocity'].debug_vis = False

  # Apply real-world Domain Randomization (shifted payload/CoM, lower grip, motor mismatch, sensor noise, 20ms lag)
  cfg.events['dr_upper_inertia'] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', body_names=('body', 'waist2')),
      'alpha_range': (0.08, 0.12),  # ~+20% heavier payload
      't1_range': (0.03, 0.04),     # +3.5cm forward CoM shift
      't2_range': (0.015, 0.02),    # +1.8cm lateral CoM offset
    },
  )
  cfg.events['rear_wheel_physics_material'].params['ranges'] = (0.55, 0.65)
  cfg.events['randomize_actuator_gains'].params['kp_range'] = (0.82, 1.18)
  cfg.events['randomize_actuator_gains'].params['kd_range'] = (0.82, 1.18)
  cfg.observations['actor'].enable_corruption = True
  cfg.observations['obsHistory'].enable_corruption = True
  cfg.observations['actor'].terms['base_ang_vel'].noise = UniformNoiseCfg(n_min=-0.12, n_max=0.12)
  cfg.observations['actor'].terms['proj_gravity'].noise = UniformNoiseCfg(n_min=-0.03, n_max=0.03)
  cfg.observations['actor'].terms['joint_pos'].noise = UniformNoiseCfg(n_min=-0.015, n_max=0.015)
  cfg.observations['actor'].terms['joint_vel'].noise = UniformNoiseCfg(n_min=-0.4, n_max=0.4)
  for k in ('base_ang_vel', 'proj_gravity', 'joint_pos', 'joint_vel'):
    cfg.observations['obsHistory'].terms[k].noise = cfg.observations['actor'].terms[k].noise
  for a in cfg.scene.entities['robot'].articulation.actuators:
    a.delay_min_lag = 1
    a.delay_max_lag = 1

  agent = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device='cuda:0', render_mode='rgb_array')
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device='cuda:0')
  runner.load(args.checkpoint, load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  policy = runner.get_inference_policy(device='cuda:0')

  robot = raw.scene['robot']
  body_ids, _ = robot.find_bodies(('body',))
  front_bodies, _ = robot.find_bodies(('left_wheel_2', 'right_wheel_2'))
  wheel_bodies, _ = robot.find_bodies(('left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'), preserve_order=True)
  leg_ids, _ = robot.find_joints(JOINTS, preserve_order=True)
  mode = raw.command_manager.get_term('wheel_mode')
  vel = raw.command_manager.get_term('base_velocity')
  ids = torch.arange(1, device='cuda:0')

  # (label, mode_target, steps, vx_tgt, wz_tgt, ramp, push_step, push_dur, fx, fy)
  segments = [
    ('1. DR 4W Forward +0.4 + 220N Side Push', 0.0, 200, 0.4, 0.0, 40, 90, 20, 0.0, 220.0),
    ('2. DR 4W Turn +0.4 + 220N Front Push', 0.0, 200, 0.0, 0.4, 40, 90, 20, -220.0, 0.0),
    ('3. DR Lift 4W -> 2W + 180N Mid-Lift Push', 1.0, 220, 0.0, 0.0, 40, 110, 18, 180.0, 80.0),
    ('4. DR 2W Forward +0.4 + 240N Back Shove', 1.0, 220, 0.4, 0.0, 40, 95, 20, 240.0, 0.0),
    ('5. DR 2W Backward -0.4 + 220N Lateral Shove', 1.0, 220, -0.4, 0.0, 50, 100, 20, 0.0, -220.0),
    ('6. DR 2W Turn +0.4 + 220N Diagonal Shove', 1.0, 220, 0.0, 0.4, 40, 100, 20, -155.0, 155.0),
    ('7. DR 2W Brake + Lower 2W -> 4W', 0.0, 180, 0.0, 0.0, 40, 999, 0, 0.0, 0.0),
  ]

  env.reset()
  mode.set_mode(ids, 0.0)
  mode.time_left[:] = 1e8
  vel.vel_command_b[:] = 0.0
  vel.is_standing_env[:] = False
  vel.time_left[:] = 1e8
  obs = env.get_observations()

  frames = []
  cur_vx, cur_wz = 0.0, 0.0
  zeros_w = torch.zeros((1, 1, 3), device='cuda:0')
  with torch.no_grad():
    for label, m_tgt, steps, vx_tgt, wz_tgt, ramp, p_start, p_dur, fx, fy in segments:
      svx, swz = cur_vx, cur_wz
      if 'Lift 4W -> 2W' in label:
        mode.set_mode(ids, 0.0)
      else:
        mode.set_mode(ids, m_tgt)
      mode.time_left[:] = 1e8
      obs = env.get_observations()
      for s in range(steps):
        if 'Lift 4W -> 2W' in label and s == 50:
          mode.set_mode(ids, 1.0)
          mode.time_left[:] = 1e8
          obs = env.get_observations()
        if 'Lower 2W -> 4W' in label and s < 50:
          mode.set_mode(ids, 1.0)
        elif 'Lower 2W -> 4W' in label and s == 50:
          mode.set_mode(ids, 0.0)
          mode.time_left[:] = 1e8
          obs = env.get_observations()

        a = min(1.0, (s + 1) / max(1, ramp))
        cur_vx = svx + (vx_tgt - svx) * a
        cur_wz = swz + (wz_tgt - swz) * a
        vel.vel_command_b[:] = 0.0
        vel.vel_command_b[:, 0] = cur_vx
        vel.vel_command_b[:, 2] = cur_wz
        vel.is_standing_env[:] = False
        vel.time_left[:] = 1e8

        pushing = (p_start <= s < p_start + p_dur)
        if pushing:
          f = torch.tensor([[[fx, fy, 0.0]]], device='cuda:0')
          robot.write_external_wrench_to_sim(f, zeros_w, body_ids=body_ids)
        elif s == p_start + p_dur:
          robot.write_external_wrench_to_sim(zeros_w, zeros_w, body_ids=body_ids)

        obs, _, _, _ = env.step(policy(obs))
        if s % 4 == 0:
          frame = Image.fromarray(raw.render())
          draw = ImageDraw.Draw(frame)
          vx_act = float(robot.data.root_link_lin_vel_b[0, 0])
          wz_act = float(robot.data.root_link_ang_vel_b[0, 2])
          h_front = float(robot.data.body_link_pos_w[0, front_bodies, 2].min())
          q = robot.data.joint_pos[0, leg_ids]
          leg_mir = float((q[:5] + q[5:]).abs().mean())
          hip_roll = float(q[[0, 5]].abs().mean())
          hip_yaw = float(q[[1, 6]].abs().mean())
          pw = robot.data.body_link_pos_w[0, wheel_bodies]
          rp = robot.data.root_link_pos_w[0]
          rq = robot.data.root_link_quat_w[0:1].expand(4, -1)
          rel = quat_apply_inverse(rq, pw - rp)
          w1_sp = float(rel[0, 1] - rel[1, 1])
          cur_mode = '2W' if float(mode.command[0, 0]) > 0.5 else '4W'
          banner_color = (160, 20, 20) if pushing else (0, 0, 0)
          draw.rectangle((0, 0, 640, 82), fill=banner_color)
          draw.text((10, 6), label + ('  <<< PUSHING! >>>' if pushing else ''), fill='yellow' if pushing else 'white')
          draw.text((10, 24), f'cmd: vx={cur_vx:+.2f} wz={cur_wz:+.2f} | act: vx={vx_act:+.2f} wz={wz_act:+.2f} | w1_sp={w1_sp:.3f}m', fill='white')
          fmag = math.hypot(fx, fy) if pushing else 0.0
          draw.text((10, 42), f'mode={cur_mode} | F_ext={fmag:.0f}N | front_z={h_front:.3f}m | mir={leg_mir:.3f} roll={hip_roll:.3f} yaw={hip_yaw:.3f}', fill='white')
          draw.text((10, 60), 'DR: +20% mass, CoM(+3.5,+1.8cm), mu=0.6, Kp/Kd+-18%, noise, 20ms lag', fill=(180, 220, 255))
          frames.append(frame)

  out_path = Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  gif_path = out_path.with_suffix('.gif')
  frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=False)
  subprocess.run(
    [
      'ffmpeg', '-y', '-i', str(gif_path),
      '-movflags', 'faststart', '-pix_fmt', 'yuv420p',
      '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
      str(out_path),
    ],
    check=True,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
  )
  print(f'Saved Push+DR Showcase MP4: {out_path} ({len(frames)} frames)', flush=True)
  env.close()


if __name__ == '__main__':
  main()
