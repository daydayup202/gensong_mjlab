"""Extract TensorBoard scalars from RSL-RL run and plot training diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def extract_scalars(run_dir: Path) -> dict[str, tuple[list[int], list[float]]]:
  acc = EventAccumulator(str(run_dir))
  acc.Reload()
  tags = acc.Tags().get("scalars", [])
  out: dict[str, tuple[list[int], list[float]]] = {}
  for tag in tags:
    evs = acc.Scalars(tag)
    out[tag] = ([int(e.step) for e in evs], [float(e.value) for e in evs])
  return out


def plot_curves(run_dir: Path, out_png: Path, out_json: Path | None = None) -> None:
  scalars = extract_scalars(run_dir)
  if not scalars:
    raise RuntimeError(f"No tensorboard scalars found in {run_dir}")

  fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)
  fig.suptitle("Gensong 2W Dual-Regime Multi-Terrain & Stair Locomotion Training", fontsize=13, fontweight="bold")

  # 1. Reward & Episode Length
  ax = axes[0, 0]
  if "Train/mean_reward" in scalars:
    s, v = scalars["Train/mean_reward"]
    ax.plot(s, v, color="#2563eb", lw=2, label="Mean Reward")
  ax.set_title("Episode Reward & Survival Length")
  ax.set_xlabel("Iteration")
  ax.set_ylabel("Mean Reward", color="#2563eb")
  ax.grid(True, alpha=0.3)
  if "Train/mean_episode_length" in scalars:
    ax2 = ax.twinx()
    s, v = scalars["Train/mean_episode_length"]
    ax2.plot(s, v, color="#16a34a", lw=2, ls="--", label="Episode Length (steps)")
    ax2.set_ylabel("Episode Length (steps)", color="#16a34a")

  # 2. Per-Terrain Curriculum Levels
  ax = axes[0, 1]
  terrain_tags = [
    ("Curriculum/terrain_levels/flat", "flat", "#64748b"),
    ("Curriculum/terrain_levels/random_rough", "random_rough", "#a855f7"),
    ("Curriculum/terrain_levels/slope_up", "slope_up", "#f59e0b"),
    ("Curriculum/terrain_levels/slope_down", "slope_down", "#eab308"),
    ("Curriculum/terrain_levels/stairs_up", "stairs_up", "#dc2626"),
    ("Curriculum/terrain_levels/stairs_down", "stairs_down", "#0ea5e9"),
  ]
  for tag, label, color in terrain_tags:
    if tag in scalars:
      s, v = scalars[tag]
      ax.plot(s, v, lw=2, color=color, label=label)
  ax.set_title("Curriculum Difficulty Level by Terrain (0-9)")
  ax.set_xlabel("Iteration")
  ax.set_ylabel("Mean Terrain Level")
  ax.legend(fontsize=8, ncol=2)
  ax.grid(True, alpha=0.3)

  # 3. Velocity Tracking Error
  ax = axes[1, 0]
  if "Metrics/base_velocity/error_vel_xy" in scalars:
    s, v = scalars["Metrics/base_velocity/error_vel_xy"]
    ax.plot(s, v, lw=2, color="#ef4444", label="Linear Vel XY Error (m/s)")
  if "Metrics/base_velocity/error_vel_yaw" in scalars:
    s, v = scalars["Metrics/base_velocity/error_vel_yaw"]
    ax.plot(s, v, lw=2, color="#8b5cf6", label="Yaw Rate Error (rad/s)")
  ax.set_title("Velocity Tracking Errors")
  ax.set_xlabel("Iteration")
  ax.set_ylabel("Tracking Error")
  ax.legend(fontsize=9)
  ax.grid(True, alpha=0.3)

  # 4. Dual-Regime Behavioral Rewards
  ax = axes[1, 1]
  beh_tags = [
    ("Episode_Reward/ground_both_wheels_grounded", "Ground: Both Wheels Contact", "#16a34a"),
    ("Episode_Reward/ground_wheel_drive_align", "Ground: Wheel Drive Align", "#0ea5e9"),
    ("Episode_Reward/stair_staggered_stance", "Stair: Staggered Stance", "#dc2626"),
    ("Episode_Reward/stair_alternating_lift", "Stair: Alternating Lift", "#f97316"),
    ("Episode_Reward/stair_feet_air_time", "Stair: Stepping Air Time", "#a855f7"),
    ("Episode_Reward/ground_parallel_x", "Ground: Parallel X Penalty", "#475569"),
  ]
  for tag, label, color in beh_tags:
    if tag in scalars:
      s, v = scalars[tag]
      ax.plot(s, v, lw=1.8, color=color, label=label)
  ax.set_title("Dual-Regime Behavioral Reward Terms")
  ax.set_xlabel("Iteration")
  ax.set_ylabel("Episode Reward Contribution")
  ax.legend(fontsize=7.5, loc="best")
  ax.grid(True, alpha=0.3)

  fig.tight_layout()
  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png)
  plt.close(fig)

  if out_json is not None:
    summary = {}
    for k, (s, v) in scalars.items():
      if v:
        summary[k] = {
          "first": v[0],
          "last": v[-1],
          "max": max(v),
          "min": min(v),
          "steps": len(s),
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--out-png", type=Path, required=True)
  parser.add_argument("--out-json", type=Path, default=None)
  args = parser.parse_args()
  plot_curves(args.run_dir, args.out_png, args.out_json)
  print(f"Saved training plot to {args.out_png}")


if __name__ == "__main__":
  main()
