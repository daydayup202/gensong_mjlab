"""Comprehensive multi-terrain evaluation for Gensong 2W stair locomotion.

Evaluates a trained RSL-RL checkpoint across all 6 terrain types:
  - flat, random_rough, slope_up, slope_down (ground parallel wheel-drive regime)
  - stairs_up, stairs_down (staggered alternating stair-climbing regime)

Measures per-terrain:
  - survival rate & episode length
  - forward velocity tracking error & mean forward speed
  - net elevation gain (for stairs_up / slope_up)
  - mean stair_regime perception score
  - leg fore/aft stagger |x_L - x_R| (parallelism on ground vs stagger on stairs)
  - bilateral vs single-wheel support ratios & wheel swing clearance
  - wheel rim drive velocity vs base velocity (wheel-drive dominance)
  - leg joint velocity RMS (quiet legs on ground vs active stepping on stairs)

Optionally renders MP4 demo videos for flat and stairs_up.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_LEG_JOINTS,
  GENSONG_2W_WHEEL_RADIUS,
  GENSONG_WHEEL_1_BODIES,
  GENSONG_WHEEL_1_JOINTS,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_2w_stair.mdp.observations import compute_stair_regime
from mjlab.tasks.gensong_2w_stair.mdp.rewards import (
  _contact_body_indices,
  _wheel_pos_in_base,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def _find_latest_checkpoint(exp_dir: Path) -> Path:
  runs = sorted(p for p in exp_dir.iterdir() if p.is_dir())
  if not runs:
    raise FileNotFoundError(f"No runs found under {exp_dir}")
  for run in reversed(runs):
    ckpts = sorted(
      run.glob("model_*.pt"),
      key=lambda p: int(p.stem.split("_")[1]),
    )
    if ckpts:
      return ckpts[-1]
  raise FileNotFoundError(f"No model_*.pt checkpoints found under {exp_dir}")


@torch.no_grad()
def evaluate_checkpoint(
  checkpoint_path: Path,
  task_id: str = "Mjlab-Gensong-2W-Stair",
  num_envs_per_terrain: int = 16,
  terrain_level: int = 5,
  eval_seconds: float = 12.0,
  cmd_vx: float = 0.55,
  with_dr: bool = False,
  device: str = "cuda:0",
  output_json: Path | None = None,
) -> dict[str, Any]:
  env_cfg = load_env_cfg(task_id, play=not with_dr)
  if with_dr:
    env_cfg.curriculum.clear()
  assert env_cfg.scene.terrain is not None
  assert env_cfg.scene.terrain.terrain_generator is not None
  gen = env_cfg.scene.terrain.terrain_generator
  gen.num_rows = 10
  gen.num_cols = 6
  gen.curriculum = True
  terrain_names = list(gen.sub_terrains.keys())
  num_terrains = len(terrain_names)
  total_envs = num_envs_per_terrain * num_terrains
  env_cfg.scene.num_envs = total_envs
  env_cfg.episode_length_s = eval_seconds + 2.0

  rl_cfg = load_rl_cfg(task_id)
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)

  from dataclasses import asdict

  runner = MjlabOnPolicyRunner(
    vec_env, asdict(rl_cfg), log_dir=None, device=device
  )
  runner.load(str(checkpoint_path))
  policy = runner.get_inference_policy(device=device)

  # Assign each group of envs cleanly to one terrain column and fixed difficulty level.
  terrain = raw_env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  level = min(terrain_level, terrain.terrain_origins.shape[0] - 1)
  col_ids = torch.arange(num_terrains, device=device).repeat_interleave(
    num_envs_per_terrain
  )
  terrain.terrain_types[:] = col_ids
  terrain.terrain_levels[:] = level
  terrain.env_origins[:] = terrain.terrain_origins[level, col_ids]

  obs, _ = raw_env.reset()
  # Re-apply deterministic spawn centered on each terrain origin facing +X (straight at stairs/slope).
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

  # Override command to steady forward drive cmd_vx.
  cmd_term = raw_env.command_manager.get_term("base_velocity")
  assert cmd_term is not None
  cmd_term.vel_command_b[:, 0] = cmd_vx
  cmd_term.vel_command_b[:, 1] = 0.0
  cmd_term.vel_command_b[:, 2] = 0.0
  obs = raw_env.observation_manager.compute(update_history=True)

  wheel_body_ids, _ = robot.find_bodies(GENSONG_WHEEL_1_BODIES, preserve_order=True)
  wheel_joint_ids, _ = robot.find_joints(GENSONG_WHEEL_1_JOINTS, preserve_order=True)
  leg_joint_ids, _ = robot.find_joints(GENSONG_2W_LEG_JOINTS, preserve_order=True)
  contact_sensor = raw_env.scene["contact_forces"]
  wheel_contact_ids = _contact_body_indices(contact_sensor, GENSONG_WHEEL_1_BODIES)
  height_sensor = raw_env.scene["wheel_height_scan"]

  num_steps = int(eval_seconds / raw_env.step_dt)
  alive_ever = torch.ones(total_envs, dtype=torch.bool, device=device)
  start_pos = robot.data.root_link_pos_w.clone()
  max_z = start_pos[:, 2].clone()
  min_z = start_pos[:, 2].clone()
  max_dist = torch.zeros(total_envs, device=device)

  # Running accumulators (masked by still-alive envs).
  acc: dict[str, torch.Tensor] = {
    k: torch.zeros(total_envs, device=device)
    for k in (
      "steps",
      "vx",
      "vx_err",
      "stair_regime",
      "stagger_x",
      "stagger_x_active",
      "active_steps",
      "both_contact",
      "single_contact",
      "double_flight",
      "max_wheel_clear",
      "wheel_rim_vx",
      "leg_vel_rms",
      "pitch_abs",
      "roll_abs",
    )
  }

  for _ in range(num_steps):
    cmd_term.vel_command_b[:, 0] = cmd_vx
    cmd_term.vel_command_b[:, 1] = 0.0
    cmd_term.vel_command_b[:, 2] = 0.0

    actions = policy(obs)
    obs, _, terminated, truncated, _ = raw_env.step(actions)

    mask = alive_ever.float()
    pos_w = robot.data.root_link_pos_w
    dist = torch.norm(pos_w[:, :2] - start_pos[:, :2], dim=1)
    max_dist = torch.where(alive_ever, torch.maximum(max_dist, dist), max_dist)
    max_z = torch.where(alive_ever, torch.maximum(max_z, pos_w[:, 2]), max_z)
    min_z = torch.where(alive_ever, torch.minimum(min_z, pos_w[:, 2]), min_z)

    vx = robot.data.root_link_lin_vel_b[:, 0]
    reg = compute_stair_regime(raw_env)
    pos_b = _wheel_pos_in_base(robot, wheel_body_ids)
    stagger_x = torch.abs(pos_b[:, 0, 0] - pos_b[:, 1, 0])

    force = contact_sensor.data.force
    assert force is not None
    in_c = torch.norm(force[:, wheel_contact_ids], dim=-1) > 5.0
    both_c = (in_c[:, 0] & in_c[:, 1]).float()
    single_c = (in_c[:, 0] ^ in_c[:, 1]).float()
    flight_c = ((~in_c[:, 0]) & (~in_c[:, 1])).float()

    clear = torch.clamp(height_sensor.data.heights - GENSONG_2W_WHEEL_RADIUS, min=0.0)
    max_clear = clear.max(dim=1).values

    w_vel = robot.data.joint_vel[:, wheel_joint_ids]
    v_rim = 0.5 * (w_vel[:, 0] - w_vel[:, 1]) * GENSONG_2W_WHEEL_RADIUS
    leg_qd = robot.data.joint_vel[:, leg_joint_ids]
    leg_rms = torch.sqrt(torch.mean(torch.square(leg_qd), dim=1))
    g_b = robot.data.projected_gravity_b

    acc["steps"] += mask
    acc["vx"] += mask * vx
    acc["vx_err"] += mask * torch.abs(vx - cmd_vx)
    acc["stair_regime"] += mask * reg
    acc["stagger_x"] += mask * stagger_x
    active_stair = mask * (reg > 0.5).float()
    acc["stagger_x_active"] += active_stair * stagger_x
    acc["active_steps"] += active_stair
    acc["both_contact"] += mask * both_c
    acc["single_contact"] += mask * single_c
    acc["double_flight"] += mask * flight_c
    acc["max_wheel_clear"] += mask * max_clear
    acc["wheel_rim_vx"] += mask * v_rim
    acc["leg_vel_rms"] += mask * leg_rms
    acc["pitch_abs"] += mask * torch.asin(torch.clamp(torch.abs(g_b[:, 0]), 0.0, 1.0))
    acc["roll_abs"] += mask * torch.asin(torch.clamp(torch.abs(g_b[:, 1]), 0.0, 1.0))

    alive_ever = alive_ever & (~terminated)

  raw_env.close()

  results: dict[str, Any] = {
    "checkpoint": str(checkpoint_path),
    "terrain_level": level,
    "cmd_vx": cmd_vx,
    "eval_seconds": eval_seconds,
    "with_dr": with_dr,
    "terrains": {},
  }

  for col, name in enumerate(terrain_names):
    sl = slice(col * num_envs_per_terrain, (col + 1) * num_envs_per_terrain)
    steps = torch.clamp(acc["steps"][sl], min=1.0)
    act_steps = torch.clamp(acc["active_steps"][sl], min=1.0)
    has_active = (acc["active_steps"][sl] > 0).any().item()
    row = {
      "survival_rate": float(alive_ever[sl].float().mean().item()),
      "mean_alive_s": float((acc["steps"][sl] * 0.02).mean().item()),
      "mean_dist_m": float(max_dist[sl].mean().item()),
      "max_elev_gain_m": float((max_z[sl] - start_pos[sl, 2]).mean().item()),
      "max_elev_drop_m": float((start_pos[sl, 2] - min_z[sl]).mean().item()),
      "mean_vx_mps": float((acc["vx"][sl] / steps).mean().item()),
      "mean_vx_err_mps": float((acc["vx_err"][sl] / steps).mean().item()),
      "mean_stair_regime": float((acc["stair_regime"][sl] / steps).mean().item()),
      "mean_stagger_x_m": float((acc["stagger_x"][sl] / steps).mean().item()),
      "stair_active_stagger_x_m": (
        float((acc["stagger_x_active"][sl] / act_steps).mean().item())
        if has_active
        else 0.0
      ),
      "both_wheel_contact_ratio": float((acc["both_contact"][sl] / steps).mean().item()),
      "single_wheel_contact_ratio": float((acc["single_contact"][sl] / steps).mean().item()),
      "double_flight_ratio": float((acc["double_flight"][sl] / steps).mean().item()),
      "mean_max_wheel_clearance_m": float((acc["max_wheel_clear"][sl] / steps).mean().item()),
      "mean_wheel_rim_vx_mps": float((acc["wheel_rim_vx"][sl] / steps).mean().item()),
      "mean_leg_vel_rms_rads": float((acc["leg_vel_rms"][sl] / steps).mean().item()),
      "mean_pitch_deg": float(math.degrees((acc["pitch_abs"][sl] / steps).mean().item())),
      "mean_roll_deg": float(math.degrees((acc["roll_abs"][sl] / steps).mean().item())),
    }
    results["terrains"][name] = row

  if output_json is not None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

  return results


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--checkpoint", type=Path, default=None)
  parser.add_argument("--level", type=int, default=5)
  parser.add_argument("--cmd-vx", type=float, default=0.55)
  parser.add_argument("--seconds", type=float, default=12.0)
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--with-dr", action="store_true")
  parser.add_argument("--output", type=Path, default=None)
  args = parser.parse_args()

  ckpt = args.checkpoint
  if ckpt is None:
    ckpt = _find_latest_checkpoint(Path("logs/rsl_rl/gensong_2w_stair"))
  res = evaluate_checkpoint(
    checkpoint_path=ckpt,
    num_envs_per_terrain=args.num_envs,
    terrain_level=args.level,
    cmd_vx=args.cmd_vx,
    eval_seconds=args.seconds,
    with_dr=args.with_dr,
    output_json=args.output,
  )
  print(json.dumps(res, indent=2))


if __name__ == "__main__":
  main()
