"""Render full symmetric 4W + 2W mission video (4W fwd/bwd/turn L&R -> lift 2W -> 2W fwd/bwd/turn L&R -> lower 4W)."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path
import subprocess

os.environ.setdefault('MUJOCO_GL', 'egl')

from PIL import Image, ImageDraw
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from unified_stage1_reference_v3 import JOINTS
from unified_stage1_warm import make_warm_cfg


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('checkpoint')
  parser.add_argument('output')
  parser.add_argument('--seed', type=int, default=5001)
  parser.add_argument('--speed', type=float, default=0.4)
  args = parser.parse_args()

  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  cfg = make_warm_cfg(play=True)
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  cfg.viewer.width, cfg.viewer.height = 640, 480
  cfg.commands['wheel_mode'].resampling_time_range = (1e8, 1e8)
  cfg.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  cfg.commands['base_velocity'].debug_vis = False

  agent = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device='cuda:0', render_mode='rgb_array')
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device='cuda:0')
  runner.load(args.checkpoint, load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  policy = runner.get_inference_policy(device='cuda:0')

  robot = raw.scene['robot']
  front_bodies, _ = robot.find_bodies(('left_wheel_2', 'right_wheel_2'))
  wheel_bodies, _ = robot.find_bodies(('left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'), preserve_order=True)
  leg_ids, _ = robot.find_joints(JOINTS, preserve_order=True)
  mode = raw.command_manager.get_term('wheel_mode')
  vel = raw.command_manager.get_term('base_velocity')
  ids = torch.arange(1, device='cuda:0')

  v = args.speed
  # (label, mode_target, steps, vx_target, wz_target, ramp_steps)
  segments = [
    ('1. 4W Stand', 0.0, 80, 0.0, 0.0, 1),
    (f'2. 4W Forward +{v:.2f} m/s', 0.0, 180, v, 0.0, 60),
    (f'3. 4W Backward -{v:.2f} m/s', 0.0, 200, -v, 0.0, 80),
    (f'4. 4W Turn Left +{v:.2f} rad/s', 0.0, 180, 0.0, v, 60),
    (f'5. 4W Turn Right -{v:.2f} rad/s', 0.0, 200, 0.0, -v, 80),
    ('6. 4W Stop -> Lift 4W -> 2W', 1.0, 200, 0.0, 0.0, 50),
    (f'7. 2W Forward +{v:.2f} m/s', 1.0, 180, v, 0.0, 60),
    (f'8. 2W Backward -{v:.2f} m/s', 1.0, 200, -v, 0.0, 80),
    (f'9. 2W Turn Left +{v:.2f} rad/s', 1.0, 180, 0.0, v, 60),
    (f'10. 2W Turn Right -{v:.2f} rad/s', 1.0, 200, 0.0, -v, 80),
    ('11. 2W Brake & Hold', 1.0, 120, 0.0, 0.0, 60),
    ('12. Lower 2W -> 4W', 0.0, 150, 0.0, 0.0, 1),
  ]

  obs, _ = env.reset()
  mode.set_mode(ids, 0.0)
  mode.time_left[:] = 1e8
  vel.vel_command_b[:] = 0.0
  vel.is_standing_env[:] = False
  vel.time_left[:] = 1e8
  obs = env.get_observations()

  from mjlab.utils.lab_api.math import quat_apply_inverse
  frames = []
  cur_vx, cur_wz = 0.0, 0.0
  with torch.no_grad():
    for label, m_tgt, steps, vx_tgt, wz_tgt, ramp_steps in segments:
      # For segment 6 (4W Stop -> Lift), ramp velocity to 0 first (50 steps), then lift!
      start_vx, start_wz = cur_vx, cur_wz
      if 'Lift 4W -> 2W' in label:
        mode.set_mode(ids, 0.0)
        mode.time_left[:] = 1e8
        obs = env.get_observations()
      else:
        mode.set_mode(ids, m_tgt)
        mode.time_left[:] = 1e8
        obs = env.get_observations()

      for s in range(steps):
        if 'Lift 4W -> 2W' in label and s == 60:
          mode.set_mode(ids, 1.0)
          mode.time_left[:] = 1e8
          obs = env.get_observations()
        alpha = min(1.0, (s + 1) / max(1, ramp_steps))
        cur_vx = start_vx + (vx_tgt - start_vx) * alpha
        cur_wz = start_wz + (wz_tgt - start_wz) * alpha
        vel.vel_command_b[:] = 0.0
        vel.vel_command_b[:, 0] = cur_vx
        vel.vel_command_b[:, 2] = cur_wz
        vel.is_standing_env[:] = False
        vel.time_left[:] = 1e8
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
          draw.rectangle((0, 0, 620, 78), fill=(0, 0, 0))
          draw.text((10, 6), label, fill='white')
          draw.text((10, 24), f'cmd: vx={cur_vx:+.2f} wz={cur_wz:+.2f} | act: vx={vx_act:+.2f} wz={wz_act:+.2f} | w1_sp={w1_sp:.3f}m', fill='white')
          draw.text((10, 42), f'mode={cur_mode} | front_z={h_front:.3f}m | mir={leg_mir:.3f} | roll={hip_roll:.3f} yaw={hip_yaw:.3f}', fill='white')
          frames.append(frame)

  out_path = Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  gif_path = out_path if out_path.suffix == '.gif' else out_path.with_suffix('.gif')
  frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=False)
  if out_path.suffix == '.mp4':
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
    print(f'Saved MP4: {out_path} ({len(frames)} frames)', flush=True)
  else:
    print(f'Saved GIF: {gif_path} ({len(frames)} frames)', flush=True)
  env.close()


if __name__ == '__main__':
  main()
