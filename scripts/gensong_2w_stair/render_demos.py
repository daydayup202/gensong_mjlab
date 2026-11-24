"""Render side-by-side contact sheets and MP4 videos for Gensong 2W stair policy."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_2w_stair.mdp.observations import compute_stair_regime
from mjlab.tasks.gensong_2w_stair.mdp.rewards import _wheel_pos_in_base
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


@torch.no_grad()
def render_scenario(
  checkpoint_path: Path,
  terrain_name: str,
  terrain_level: int,
  out_mp4: Path,
  out_sheet: Path | None = None,
  cmd_vx: float = 0.55,
  seconds: float = 10.0,
  device: str = "cuda:0",
) -> dict[str, float]:
  env_cfg = load_env_cfg("Mjlab-Gensong-2W-Stair", play=True)
  assert env_cfg.scene.terrain is not None
  assert env_cfg.scene.terrain.terrain_generator is not None
  gen = env_cfg.scene.terrain.terrain_generator
  gen.num_rows = 10
  gen.num_cols = 6
  gen.curriculum = True
  names = list(gen.sub_terrains.keys())
  col = names.index(terrain_name)

  env_cfg.scene.num_envs = 1
  env_cfg.episode_length_s = seconds + 2.0
  env_cfg.viewer.distance = 3.2
  env_cfg.viewer.elevation = -14.0
  env_cfg.viewer.azimuth = 115.0

  rl_cfg = load_rl_cfg("Mjlab-Gensong-2W-Stair")
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
  vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)

  runner = MjlabOnPolicyRunner(
    vec_env, asdict(rl_cfg), log_dir=None, device=device
  )
  runner.load(str(checkpoint_path))
  policy = runner.get_inference_policy(device=device)

  terrain = raw_env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  level = min(terrain_level, terrain.terrain_origins.shape[0] - 1)
  terrain.terrain_types[:] = col
  terrain.terrain_levels[:] = level
  terrain.env_origins[:] = terrain.terrain_origins[level, col]

  raw_env.reset()
  robot = raw_env.scene["robot"]
  root = robot.data.default_root_state.clone()
  root[:, :3] += terrain.env_origins
  root[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)
  root[:, 7:] = 0.0
  robot.write_root_state_to_sim(root)
  q0 = robot.data.default_joint_pos.clone()
  robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
  raw_env.scene.write_data_to_sim()
  raw_env.sim.forward()
  raw_env.sim.sense()
  raw_env.scene.update(dt=0.0)

  cmd_term = raw_env.command_manager.get_term("base_velocity")
  assert cmd_term is not None
  cmd_term.vel_command_b[:, 0] = cmd_vx
  cmd_term.vel_command_b[:, 1] = 0.0
  cmd_term.vel_command_b[:, 2] = 0.0
  obs = raw_env.observation_manager.compute(update_history=True)

  wheel_ids, _ = robot.find_bodies(("left_wheel_1", "right_wheel_1"), preserve_order=True)
  start_pos = robot.data.root_link_pos_w[0].clone()
  frames: list[np.ndarray] = []
  staggers: list[float] = []
  regimes: list[float] = []
  z_vals: list[float] = []

  num_steps = int(seconds / raw_env.step_dt)
  for step in range(num_steps):
    cmd_term.vel_command_b[:, 0] = cmd_vx
    cmd_term.vel_command_b[:, 1] = 0.0
    cmd_term.vel_command_b[:, 2] = 0.0
    actions = policy(obs)
    obs, _, terminated, _, _ = raw_env.step(actions)
    if step % 2 == 0:  # 25 fps
      frame = raw_env.render()
      if frame is not None:
        frames.append(frame)
    pos_b = _wheel_pos_in_base(robot, wheel_ids)
    staggers.append(float(torch.abs(pos_b[0, 0, 0] - pos_b[0, 1, 0]).item()))
    regimes.append(float(compute_stair_regime(raw_env)[0].item()))
    z_vals.append(float(robot.data.root_link_pos_w[0, 2].item()))
    if terminated[0]:
      break

  end_pos = robot.data.root_link_pos_w[0].clone()
  raw_env.close()

  out_mp4.parent.mkdir(parents=True, exist_ok=True)
  if frames:
    imageio.mimsave(str(out_mp4), frames, fps=25)
    if out_sheet is not None and len(frames) >= 6:
      idxs = np.linspace(0, len(frames) - 1, 6, dtype=int)
      row1 = np.concatenate([frames[i] for i in idxs[:3]], axis=1)
      row2 = np.concatenate([frames[i] for i in idxs[3:]], axis=1)
      sheet = np.concatenate([row1, row2], axis=0)
      imageio.imwrite(str(out_sheet), sheet)

  return {
    "terrain": terrain_name,
    "level": level,
    "dist_m": float(torch.norm(end_pos[:2] - start_pos[:2]).item()),
    "elev_gain_m": float(max(z_vals) - start_pos[2].item()) if z_vals else 0.0,
    "mean_stagger_x_m": float(np.mean(staggers)) if staggers else 0.0,
    "max_stagger_x_m": float(np.max(staggers)) if staggers else 0.0,
    "mean_stair_regime": float(np.mean(regimes)) if regimes else 0.0,
    "frames": len(frames),
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--out-dir", type=Path, default=Path("docs/media/gensong_2w_stair"))
  parser.add_argument("--level", type=int, default=5)
  parser.add_argument("--cmd-vx", type=float, default=0.55)
  parser.add_argument("--terrains", type=str, default="flat,slope_up,stairs_up")
  parser.add_argument("--prefix", type=str, default="")
  args = parser.parse_args()

  prefix = f"{args.prefix}_" if args.prefix else ""
  for name in [t.strip() for t in args.terrains.split(",") if t.strip()]:
    info = render_scenario(
      checkpoint_path=args.checkpoint,
      terrain_name=name,
      terrain_level=args.level,
      out_mp4=args.out_dir / f"{prefix}{name}_lvl{args.level}.mp4",
      out_sheet=args.out_dir / f"{prefix}{name}_lvl{args.level}_sheet.png",
      cmd_vx=args.cmd_vx,
    )
    print(info)


if __name__ == "__main__":
  main()
