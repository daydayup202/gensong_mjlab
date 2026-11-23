"""Render v17 Heavy-DR + 220-240N Lateral/Omnidirectional Push Rejection + 0.90 m/s High-Speed Showcase with strict Fall Audit."""
import argparse
from dataclasses import asdict
import json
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

  # Identical Heavy DR setup as v16 showcase (+20% mass, CoM +3.5/+1.8cm, mu=0.6, Kp/Kd +-18%, noise, 20ms lag)
  cfg.events['dr_upper_inertia'] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', body_names=('body', 'waist2')),
      'alpha_range': (0.08, 0.12),
      't1_range': (0.03, 0.04),
      't2_range': (0.015, 0.02),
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

  # High-intensity Heavy-DR push & 0.90 m/s high-speed showcase (body-frame lateral + longitudinal + mid-lift shoves)
  segments = [
    ('1. DR 4W Forward +0.4 + 180N Side Push (0.36s)', 0.0, 200, 0.4, 0.0, 40, 90, 18, 0.0, 180.0),
    ('2. DR 4W Fast +0.90 m/s + 220N Front Push', 0.0, 200, 0.9, 0.0, 50, 100, 20, -220.0, 0.0),
    ('3. DR 4W Turn +0.80 rad/s + 180N Side Push', 0.0, 200, 0.0, 0.8, 50, 100, 15, 0.0, -180.0),
    ('4. DR Lift 4W -> 2W + 180N Mid-Lift Push', 1.0, 220, 0.0, 0.0, 40, 110, 18, 180.0, 80.0),
    ('5. DR 2W Fast +0.90 m/s + 240N Back Shove', 1.0, 220, 0.9, 0.0, 55, 110, 20, 240.0, 0.0),
    ('6. DR 2W Backward -0.80 + 165N Lateral Shove', 1.0, 220, -0.8, 0.0, 60, 110, 15, 0.0, -165.0),
    ('7. DR 2W Turn +0.80 + 200N Diagonal Shove', 1.0, 220, 0.0, 0.8, 50, 100, 15, -142.0, 142.0),
    ('8. DR 2W Brake + Lower 2W -> 4W', 0.0, 200, 0.0, 0.0, 50, 999, 0, 0.0, 0.0),
  ]

  env.reset()
  mode.set_mode(ids, 0.0)
  mode.time_left[:] = 1e8
  vel.vel_command_b[:] = 0.0
  vel.is_standing_env[:] = False
  vel.time_left[:] = 1e8
  obs = env.get_observations()

  frames = []
  audit = []
  total_resets = 0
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
      seg_resets = 0
      max_tilt = 0.0
      min_z = 9.9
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
          # Apply force in body heading frame so "Side Push" is strictly lateral to the robot!
          quat = robot.data.root_link_quat_w[0]
          yaw = math.atan2(
            2.0 * float(quat[0] * quat[3] + quat[1] * quat[2]),
            1.0 - 2.0 * float(quat[2] * quat[2] + quat[3] * quat[3]),
          )
          cy, sy = math.cos(yaw), math.sin(yaw)
          fx_w = fx * cy - fy * sy
          fy_w = fx * sy + fy * cy
          f = torch.tensor([[[fx_w, fy_w, 0.0]]], device='cuda:0')
          robot.write_external_wrench_to_sim(f, zeros_w, body_ids=body_ids)
        elif s == p_start + p_dur:
          robot.write_external_wrench_to_sim(zeros_w, zeros_w, body_ids=body_ids)

        obs, _, dones, _ = env.step(policy(obs))
        pg = robot.data.projected_gravity_b[0]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(-pg[2])))))
        z = float(robot.data.root_link_pos_w[0, 2])
        max_tilt = max(max_tilt, tilt)
        min_z = min(min_z, z)
        fell_now = bool(dones[0])
        if fell_now:
          seg_resets += 1
          total_resets += 1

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
          banner_color = (220, 0, 0) if total_resets > 0 else ((160, 20, 20) if pushing else (0, 0, 0))
          draw.rectangle((0, 0, 640, 82), fill=banner_color)
          status = f' [FALLS:{total_resets}]' if total_resets > 0 else ' [FALLS:0]'
          draw.text((10, 6), label + ('  <<< PUSH! >>>' if pushing else '') + status, fill='yellow' if pushing else 'white')
          draw.text((10, 24), f'cmd: vx={cur_vx:+.2f} wz={cur_wz:+.2f} | act: vx={vx_act:+.2f} wz={wz_act:+.2f} | w1_sp={w1_sp:.3f}m', fill='white')
          fmag = math.hypot(fx, fy) if pushing else 0.0
          draw.text((10, 42), f'mode={cur_mode} | F_ext={fmag:.0f}N | front_z={h_front:.3f}m | mir={leg_mir:.3f} roll={hip_roll:.3f} yaw={hip_yaw:.3f}', fill='white')
          draw.text((10, 60), 'DR: +20% mass, CoM(+3.5,+1.8cm), mu=0.6, Kp/Kd+-18%, noise, 20ms lag', fill=(180, 220, 255))
          frames.append(frame)

      seg_info = {'segment': label, 'max_tilt_deg': round(max_tilt, 1), 'min_z_m': round(min_z, 3), 'resets': seg_resets}
      audit.append(seg_info)
      print(f"[AUDIT] {label:48s} | max_tilt={max_tilt:5.1f}deg | min_z={min_z:.3f}m | resets={seg_resets}", flush=True)

  out_path = Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  audit_path = out_path.with_suffix('.audit.json')
  audit_path.write_text(json.dumps({'total_resets': total_resets, 'segments': audit}, indent=2) + '\n')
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
  print(f'Saved v17 Push+HighSpeed+DR Showcase MP4: {out_path} ({len(frames)} frames, total_resets={total_resets})', flush=True)
  env.close()


if __name__ == '__main__':
  main()
