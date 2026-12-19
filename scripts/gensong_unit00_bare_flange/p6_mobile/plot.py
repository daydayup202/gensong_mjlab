"""Generate P6 mobile-base comparison charts in docs/benchmarks/unit00_p6/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_P6_DIR = Path(__file__).resolve().parent
if str(_P6_DIR) not in sys.path:
  sys.path.insert(0, str(_P6_DIR))

from evaluate import extract_flange_poses  # noqa: E402
from protocol import WINDOWS, local_to_world_flange, plant  # noqa: E402

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import SCENE_XML  # noqa: E402
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (  # noqa: E402
  world_to_body_planar_vel_np,
)

COLORS = {
  "mobile_pd": "#8c8c8c",
  "mobile_p4_zeroshot": "#ff7f0e",
  "mobile_p6_rl": "#1f77b4",
  "wbc_mobile": "#d62728",
}
LABELS = {
  "mobile_pd": "Wheel + Pure PD",
  "mobile_p4_zeroshot": "Wheel + P4 Fixed RL (0-shot)",
  "mobile_p6_rl": "Wheel + P6 Mobile RL (11A)",
  "wbc_mobile": "Real Mobile MPC+WBC (BaseArm)",
}


def plot_flanges_timeseries(out: Path) -> None:
  """Generate p6_mobile_flanges.png: chassis motion + local/world flange errors over 20s."""
  ref = dict(np.load(out / "reference.npz", allow_pickle=False))
  model = plant(SCENE_XML, fixed=False, noslip=1)
  t = ref["t"]
  ref_pos_loc = np.stack((ref["left_pos"], ref["right_pos"]), axis=1)
  l_pw_ref, _ = local_to_world_flange(
    ref["base_pose_ref"], ref["left_pos"], ref["left_quat"]
  )
  r_pw_ref, _ = local_to_world_flange(
    ref["base_pose_ref"], ref["right_pos"], ref["right_quat"]
  )
  ref_pos_w = np.stack((l_pw_ref, r_pw_ref), axis=1)

  loaded: dict[str, dict[str, np.ndarray]] = {}
  for key in ("mobile_pd", "mobile_p4_zeroshot", "mobile_p6_rl", "wbc_mobile"):
    p = out / f"{key}.npz"
    if p.is_file():
      d = dict(np.load(p, allow_pickle=False))
      fpos_loc, _, fpos_w, _ = extract_flange_poses(model, d["state"])
      vb = world_to_body_planar_vel_np(
        d["state"][:, 2], d["vel"][:, 0], d["vel"][:, 1], d["vel"][:, 2]
      )
      loaded[key] = {
        "vx": vb[:, 0],
        "wz": vb[:, 2],
        "loc_mm": np.linalg.norm(fpos_loc - ref_pos_loc, axis=-1).mean(axis=1) * 1000.0,
        "world_mm": np.linalg.norm(fpos_w - ref_pos_w, axis=-1).mean(axis=1) * 1000.0,
        "xy": d["state"][:, :2],
      }

  fig, axes = plt.subplots(4, 1, figsize=(13.5, 11.5), sharex=True, dpi=160)
  win_colors = ["#f5f5f5", "#fff3e0", "#e8f5e9", "#e3f2fd"]
  for ax in axes:
    for (_wname, (a, b)), c in zip(WINDOWS.items(), win_colors, strict=True):
      ax.axvspan(a, b, color=c, alpha=0.55, zorder=0)
    ax.grid(True, alpha=0.35, linestyle="--")

  # Panel 1: Chassis vx & wz command vs achieved
  ax0 = axes[0]
  ax0.plot(t, ref["vx_cmd"], "k--", lw=1.4, label="vx_cmd (m/s)")
  ax0.plot(t, ref["wz_cmd"], "k:", lw=1.4, label="wz_cmd (rad/s)")
  if "mobile_p6_rl" in loaded:
    ax0.plot(t, loaded["mobile_p6_rl"]["vx"], color=COLORS["mobile_p6_rl"], lw=1.2, label="11A vx actual")
    ax0.plot(t, loaded["mobile_p6_rl"]["wz"], color="#2ca02c", lw=1.1, alpha=0.85, label="11A wz actual")
  if "wbc_mobile" in loaded:
    ax0.plot(t, loaded["wbc_mobile"]["vx"], color=COLORS["wbc_mobile"], lw=1.0, alpha=0.8, label="WBC vx actual")
  ax0.set_ylabel("Base Twist\n(m/s, rad/s)")
  ax0.set_title("Unit00 V2.2 P6 Mobile-Base Whole-Body Coordination (20 s, Native MuJoCo NoSlip=1)")
  ax0.legend(loc="lower left", ncol=3, fontsize=8, framealpha=0.9)
  for wname, (a, b) in WINDOWS.items():
    ax0.text(0.5 * (a + b), 0.74, wname, ha="center", va="top", fontsize=8.5, fontweight="bold", alpha=0.8)
  ax0.set_ylim(-0.78, 0.82)

  # Panel 2: Local (base_link) dual-flange position error (all 4)
  ax1 = axes[1]
  for key, dat in loaded.items():
    ax1.plot(t, dat["loc_mm"], color=COLORS[key], lw=1.25, label=LABELS[key])
  ax1.set_ylabel("base_link Pos Err\nMean L/R (mm)")
  ax1.legend(loc="upper right", ncol=2, fontsize=8.5)

  # Panel 3: Zoomed local error (P4 zero-shot vs P6 Mobile RL)
  ax2 = axes[2]
  for key in ("mobile_p4_zeroshot", "mobile_p6_rl"):
    if key in loaded:
      ax2.plot(t, loaded[key]["loc_mm"], color=COLORS[key], lw=1.3, label=LABELS[key])
  ax2.set_ylabel("Zoomed Local Err\nP4 vs P6 (mm)")
  ax2.legend(loc="upper right", fontsize=8.5)

  # Panel 4: World-frame dual-flange position error
  ax3 = axes[3]
  for key, dat in loaded.items():
    ax3.plot(t, dat["world_mm"], color=COLORS[key], lw=1.2, label=LABELS[key])
  ax3.set_ylabel("World Pos Err\nMean L/R (mm)")
  ax3.set_xlabel("Time (s)")
  ax3.legend(loc="upper right", ncol=2, fontsize=8.5)

  fig.tight_layout()
  fig.savefig(out / "p6_mobile_flanges.png", bbox_inches="tight")
  plt.close(fig)


def plot_comparison_bars(out: Path) -> None:
  """Generate p6_mobile_comparison.png: 4-way window bar charts + P4 vs P6 ablation."""
  summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
  ctrls = [
    k
    for k in ("mobile_pd", "mobile_p4_zeroshot", "mobile_p6_rl", "wbc_mobile")
    if k in summary["controllers"]
  ]
  win_list = ["all", "base_still", "straight_braking", "yaw_turn", "mobile_heldout"]
  win_labels = ["All\n(0-20s)", "base_still\n(0-4s)", "straight_braking\n(4-9s)", "yaw_turn\n(9-14s)", "mobile_heldout\n(14-20s)"]

  fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
  x = np.arange(len(win_list))
  width = 0.80 / max(len(ctrls), 1)

  # 1. Local base_link position RMSE (mean L/R mm)
  ax = axes[0, 0]
  max_v = 0.0
  for i, k in enumerate(ctrls):
    vals = [
      0.5
      * (
        summary["controllers"][k]["windows"][w]["local_pos_left_mm"]["rmse"]
        + summary["controllers"][k]["windows"][w]["local_pos_right_mm"]["rmse"]
      )
      for w in win_list
    ]
    max_v = max(max_v, max(vals))
    bars = ax.bar(x + (i - 0.5 * (len(ctrls) - 1)) * width, vals, width, label=LABELS[k], color=COLORS[k])
    for b, v in zip(bars, vals, strict=True):
      ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
  ax.set_xticks(x)
  ax.set_xticklabels(win_labels, fontsize=8.5)
  ax.set_ylabel("Mean L/R Pos RMSE (mm)")
  ax.set_title("Local (base_link) Dual-Flange Position RMSE")
  ax.set_ylim(0, max_v * 1.24)
  ax.grid(True, axis="y", alpha=0.35, linestyle="--")
  ax.legend(fontsize=8, loc="upper left")

  # 2. Local base_link orientation RMSE (mean L/R deg)
  ax = axes[0, 1]
  max_v = 0.0
  for i, k in enumerate(ctrls):
    vals = [
      0.5
      * (
        summary["controllers"][k]["windows"][w]["local_rot_left_deg"]["rmse"]
        + summary["controllers"][k]["windows"][w]["local_rot_right_deg"]["rmse"]
      )
      for w in win_list
    ]
    max_v = max(max_v, max(vals))
    bars = ax.bar(x + (i - 0.5 * (len(ctrls) - 1)) * width, vals, width, label=LABELS[k], color=COLORS[k])
    for b, v in zip(bars, vals, strict=True):
      ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
  ax.set_xticks(x)
  ax.set_xticklabels(win_labels, fontsize=8.5)
  ax.set_ylabel("Mean L/R Rot RMSE (deg)")
  ax.set_title("Local (base_link) Dual-Flange Orientation RMSE")
  ax.set_ylim(0, max_v * 1.24)
  ax.grid(True, axis="y", alpha=0.35, linestyle="--")

  # 3. Key Ablation: P4 Fixed-Base RL (0-shot) vs P6 Mobile-Aware RL (incl. brake_reversal)
  ax = axes[1, 0]
  ab_wins = ["all", "base_still", "static_hold_1_2p2s", "brake_reversal_6_7p2s", "yaw_turn", "mobile_heldout"]
  ab_labels = ["All\n(0-20s)", "base_still\n(0-4s)", "static_hold\n(1-2.2s)", "brake_rev\n(6-7.2s)", "yaw_turn\n(9-14s)", "heldout\n(14-20s)"]
  x_ab = np.arange(len(ab_wins))
  rl_keys = [k for k in ("mobile_p4_zeroshot", "mobile_p6_rl") if k in summary["controllers"]]
  w_rl = 0.36
  max_v = 0.0
  for i, k in enumerate(rl_keys):
    vals = [
      0.5
      * (
        summary["controllers"][k]["windows"][w]["local_pos_left_mm"]["rmse"]
        + summary["controllers"][k]["windows"][w]["local_pos_right_mm"]["rmse"]
      )
      for w in ab_wins
    ]
    max_v = max(max_v, max(vals))
    bars = ax.bar(x_ab + (i - 0.5 * (len(rl_keys) - 1)) * w_rl, vals, w_rl, label=LABELS[k], color=COLORS[k])
    for b, v in zip(bars, vals, strict=True):
      ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
  ax.set_xticks(x_ab)
  ax.set_xticklabels(ab_labels, fontsize=8.5)
  ax.set_ylabel("Mean L/R Pos RMSE (mm)")
  ax.set_title("Ablation: P4 Fixed-Base RL (0-shot) vs P6 Mobile RL (Local Pos)")
  ax.set_ylim(0, max_v * 1.20)
  ax.grid(True, axis="y", alpha=0.35, linestyle="--")
  ax.legend(fontsize=8.5, loc="upper right")

  # 4. World-frame position RMSE (mm)
  ax = axes[1, 1]
  max_v = 0.0
  for i, k in enumerate(ctrls):
    vals = [
      0.5
      * (
        summary["controllers"][k]["windows"][w]["world_pos_left_mm"]["rmse"]
        + summary["controllers"][k]["windows"][w]["world_pos_right_mm"]["rmse"]
      )
      for w in win_list
    ]
    max_v = max(max_v, max(vals))
    bars = ax.bar(x + (i - 0.5 * (len(ctrls) - 1)) * width, vals, width, label=LABELS[k], color=COLORS[k])
    for b, v in zip(bars, vals, strict=True):
      ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
  ax.set_xticks(x)
  ax.set_xticklabels(win_labels, fontsize=8.5)
  ax.set_ylabel("Mean L/R World Pos RMSE (mm)")
  ax.set_title("World-Frame Dual-Flange Position RMSE (Base + Whole-Body)")
  ax.set_ylim(0, max_v * 1.24)
  ax.grid(True, axis="y", alpha=0.35, linestyle="--")

  fig.suptitle("Unit00 V2.2 P6 Four-Way Mobile-Base Whole-Body Coordination Benchmark", fontsize=13, fontweight="bold")
  fig.tight_layout()
  fig.savefig(out / "p6_mobile_comparison.png", bbox_inches="tight")
  plt.close(fig)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("out_dir", type=Path)
  args = ap.parse_args()
  plot_flanges_timeseries(args.out_dir)
  plot_comparison_bars(args.out_dir)
  print(f"Saved charts to {args.out_dir}")


if __name__ == "__main__":
  main()
