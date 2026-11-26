"""Headless EGL demo video & contact-sheet renderer for Gensong Omni unified policy."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path

import mediapy as media
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_omni.config.env_cfgs import (
  gensong_omni_env_cfg,
  gensong_omni_flat_env_cfg,
)
from mjlab.tasks.gensong_omni.config.rl_cfg import gensong_omni_ppo_runner_cfg
from mjlab.tasks.gensong_omni.mdp.commands import (
  MODE_1W_L,
  MODE_1W_R,
  MODE_2W,
  MODE_4W,
  OmniModeCommand,
  OmniVelocityCommand,
  set_omni_reset_override,
)


def _record_clip(
  env: RslRlVecEnvWrapper,
  policy,
  out_mp4: Path,
  schedule: list[tuple[int, int, float, float, float, float]],
  total_steps: int,
  terrain_col: int | None = None,
  terrain_level: int = 4,
) -> None:
  raw = env.unwrapped
  if terrain_col is not None and raw.scene.terrain is not None:
    assert raw.scene.terrain.terrain_origins is not None
    raw.scene.terrain.terrain_types[:] = terrain_col
    raw.scene.terrain.terrain_levels[:] = terrain_level
    raw.scene.env_origins[:] = raw.scene.terrain.terrain_origins[
      terrain_level, terrain_col
    ]

  init_mode, init_h = schedule[0][1], schedule[0][2]
  set_omni_reset_override(raw, None, init_mode, init_h)

  obs, _ = env.reset()
  mode_term = raw.command_manager.get_term("omni_mode")
  vel_term = raw.command_manager.get_term("base_velocity")
  assert isinstance(mode_term, OmniModeCommand)
  assert isinstance(vel_term, OmniVelocityCommand)

  sched_idx = 0
  cur_mode, cur_h, cur_vx, cur_wz, cur_ov = schedule[0][1:]
  mode_term.set_manual_command(cur_mode, cur_h, cur_ov)
  vel_term.set_manual_velocity(cur_vx, cur_wz)

  frames: list[np.ndarray] = []
  with torch.no_grad():
    for step in range(total_steps):
      while sched_idx + 1 < len(schedule) and step >= schedule[sched_idx + 1][0]:
        sched_idx += 1
        cur_mode, cur_h, cur_vx, cur_wz, cur_ov = schedule[sched_idx][1:]
        mode_term.set_manual_command(cur_mode, cur_h, cur_ov)
        vel_term.set_manual_velocity(cur_vx, cur_wz)

      obs, _, _, _ = env.step(policy(obs))
      frame = raw.render()
      if frame is not None:
        frames.append(frame)

  out_mp4.parent.mkdir(parents=True, exist_ok=True)
  media.write_video(str(out_mp4), frames, fps=50)
  print(f"[RENDER] Saved {out_mp4} ({len(frames)} frames)", flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description="Render Gensong Omni showcase videos.")
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--out-dir", type=str, default="docs/media/gensong_omni")
  parser.add_argument("--level", type=int, default=6)
  parser.add_argument("--flat-only", action="store_true")
  parser.add_argument(
    "--only",
    type=str,
    default="",
    help="Optional comma-separated clip keys: all_modes,4w_slope,2w_slope_up,2w_slope_down,2w_stairs_up,2w_stairs_down",
  )
  parser.add_argument("--device", type=str, default="cuda:0")
  args = parser.parse_args()
  selected = {k.strip() for k in args.only.split(",") if k.strip()}

  def _want(key: str) -> bool:
    return not selected or key in selected

  os.environ.setdefault("MUJOCO_GL", "egl")
  cfg = (
    gensong_omni_flat_env_cfg(play=True)
    if args.flat_only
    else gensong_omni_env_cfg(play=True)
  )
  cfg.scene.num_envs = 1
  cfg.viewer.width = 960
  cfg.viewer.height = 540
  if not args.flat_only and cfg.scene.terrain and cfg.scene.terrain.terrain_generator:
    cfg.scene.terrain.terrain_generator.num_rows = 10
    cfg.scene.terrain.terrain_generator.num_cols = 6
    cfg.scene.terrain.terrain_generator.curriculum = True

  rl_cfg = gensong_omni_ppo_runner_cfg()
  raw_env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array")
  env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(rl_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  out_dir = Path(args.out_dir)
  flat_col = None if args.flat_only else 0

  # 1. All-in-one showcase on flat: 4W -> 4W squat -> 2W (leg_5 parallel) -> 2W deep squat -> 1W-L -> 1W-R -> 4W
  if _want("all_modes"):
    _record_clip(
      env,
      policy,
      out_dir / "omni_all_modes_showcase.mp4",
      [
        (0, MODE_4W, 1.305, 0.50, 0.25, 0.0),
        (120, MODE_4W, 1.19, 0.40, 0.0, 0.0),
        (240, MODE_2W, 1.314, 0.55, 0.40, 0.0),
        (360, MODE_2W, 1.03, 0.40, 0.0, 0.0),
        (480, MODE_2W, 1.314, 0.0, 0.0, 0.0),
        (550, MODE_1W_L, 1.29, 0.0, 0.0, 0.0),
        (700, MODE_2W, 1.314, 0.0, 0.0, 0.0),
        (780, MODE_1W_R, 1.29, 0.0, 0.0, 0.0),
        (930, MODE_4W, 1.305, 0.35, 0.0, 0.0),
      ],
      total_steps=1050,
      terrain_col=flat_col,
      terrain_level=args.level,
    )

  if not args.flat_only:
    if _want("4w_slope"):
      _record_clip(
        env,
        policy,
        out_dir / f"omni_4w_slope_lvl{args.level}.mp4",
        [(0, MODE_4W, 1.305, 0.55, 0.0, 0.0)],
        total_steps=450,
        terrain_col=2,
        terrain_level=args.level,
      )
    if _want("2w_slope_up"):
      _record_clip(
        env,
        policy,
        out_dir / f"omni_2w_slope_up_lvl{args.level}.mp4",
        [(0, MODE_2W, 1.314, 0.60, 0.0, 0.0)],
        total_steps=450,
        terrain_col=2,
        terrain_level=args.level,
      )
    if _want("2w_slope_down"):
      _record_clip(
        env,
        policy,
        out_dir / f"omni_2w_slope_down_lvl{args.level}.mp4",
        [(0, MODE_2W, 1.314, 0.60, 0.0, 0.0)],
        total_steps=450,
        terrain_col=3,
        terrain_level=args.level,
      )
    if _want("2w_stairs_up"):
      _record_clip(
        env,
        policy,
        out_dir / f"omni_2w_stairs_up_lvl{args.level}.mp4",
        [(0, MODE_2W, 1.26, 0.60, 0.0, 0.0)],
        total_steps=500,
        terrain_col=4,
        terrain_level=args.level,
      )
    if _want("2w_stairs_down"):
      _record_clip(
        env,
        policy,
        out_dir / f"omni_2w_stairs_down_lvl{args.level}.mp4",
        [(0, MODE_2W, 1.26, 0.60, 0.0, 0.0)],
        total_steps=500,
        terrain_col=5,
        terrain_level=args.level,
      )

  env.close()


if __name__ == "__main__":
  main()
