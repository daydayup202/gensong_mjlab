"""Render a unified mode-switch + driving GIF (4W -> 2W lift -> fwd/bwd/turn -> 4W lower)."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
from PIL import Image, ImageDraw
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from unified_stage1_warm import make_warm_cfg


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('checkpoint')
  parser.add_argument('output')
  parser.add_argument('--seed', type=int, default=5001)
  parser.add_argument('--speed', type=float, default=0.3)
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
  bodies, _ = robot.find_bodies(('left_wheel_2', 'right_wheel_2'))
  mode = raw.command_manager.get_term('wheel_mode')
  vel = raw.command_manager.get_term('base_velocity')
  ids = torch.arange(1, device='cuda:0')

  v = args.speed
  # (label, mode_target, steps, vx_target, wz_target, ramp_steps)
  segments = [
    ('1. 4W Stand', 0.0, 100, 0.0, 0.0, 1),
    ('2. Lift 4W -> 2W', 1.0, 150, 0.0, 0.0, 1),
    (f'3. 2W Forward +{v:.2f} m/s', 1.0, 220, v, 0.0, 75),
    (f'4. 2W Backward -{v:.2f} m/s', 1.0, 240, -v, 0.0, 100),
    (f'5. 2W Turn +{v:.2f} rad/s', 1.0, 220, 0.0, v, 75),
    ('6. 2W Brake & Hold', 1.0, 150, 0.0, 0.0, 75),
    ('7. Lower 2W -> 4W', 0.0, 150, 0.0, 0.0, 1),
  ]

  obs, _ = env.reset()
  mode.set_mode(ids, 0.0)
  mode.time_left[:] = 1e8
  vel.vel_command_b[:] = 0.0
  vel.is_standing_env[:] = False
  vel.time_left[:] = 1e8
  obs = env.get_observations()

  frames = []
  cur_vx, cur_wz = 0.0, 0.0
  with torch.no_grad():
    for label, m_tgt, steps, vx_tgt, wz_tgt, ramp_steps in segments:
      mode.set_mode(ids, m_tgt)
      mode.time_left[:] = 1e8
      obs = env.get_observations()
      start_vx, start_wz = cur_vx, cur_wz
      for s in range(steps):
        alpha = min(1.0, (s + 1) / max(1, ramp_steps))
        cur_vx = start_vx + (vx_tgt - start_vx) * alpha
        cur_wz = start_wz + (wz_tgt - start_wz) * alpha
        vel.vel_command_b[:] = 0.0
        vel.vel_command_b[:, 0] = cur_vx
        vel.vel_command_b[:, 2] = cur_wz
        vel.is_standing_env[:] = False
        vel.time_left[:] = 1e8
        obs, _, _, _ = env.step(policy(obs))
        if s % 5 == 0:
          frame = Image.fromarray(raw.render())
          draw = ImageDraw.Draw(frame)
          vx_act = float(robot.data.root_link_lin_vel_b[0, 0])
          wz_act = float(robot.data.root_link_ang_vel_b[0, 2])
          h_front = float(robot.data.body_link_pos_w[0, bodies, 2].min())
          draw.rectangle((0, 0, 460, 62), fill=(0, 0, 0))
          draw.text((10, 6), label, fill='white')
          draw.text((10, 24), f'cmd: vx={cur_vx:+.2f} wz={cur_wz:+.2f} | act: vx={vx_act:+.2f} wz={wz_act:+.2f}', fill='white')
          draw.text((10, 42), f'mode={"2W" if m_tgt > 0.5 else "4W"} | front_wheel_z={h_front:.3f} m', fill='white')
          frames.append(frame)

  out_path = Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=False)
  env.close()
  print(f'Saved GIF: {out_path} ({len(frames)} frames)', flush=True)


if __name__ == '__main__':
  main()
