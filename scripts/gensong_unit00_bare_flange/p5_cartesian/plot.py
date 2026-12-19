"""Generate P5 three-way Cartesian comparison and error decomposition figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.gensong_unit00_bare_flange.p5_cartesian.evaluate import (
  fk_flanges,
  pose_errors,
  read_trace,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import WINDOWS, plant

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import SCENE_XML


def configure_fonts() -> None:
  plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK JP",
    "Noto Sans CJK SC",
    "DejaVu Sans",
  ]
  plt.rcParams["axes.unicode_minus"] = False


def shade_windows(ax, show_labels: bool = False) -> None:
  colors = ["#f2f4f8", "#ffffff", "#f2f4f8", "#ffffff"]
  for idx, (name, (t0, t1)) in enumerate(WINDOWS.items()):
    ax.axvspan(t0, t1, color=colors[idx % len(colors)], zorder=0)
    if t0 > 0:
      ax.axvline(t0, color="#aaaaaa", lw=0.8, ls="--", zorder=1)
    if show_labels:
      ax.text(
        0.5 * (t0 + t1),
        0.96,
        name,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=9,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.85),
      )


def plot_p5(out: Path) -> None:
  configure_fonts()
  ref = read_trace(out / "reference.npz")
  ik_ref = read_trace(out / "ik_reference.npz")
  model = plant(SCENE_XML, fixed=True, noslip=1)
  t = ref["t"]

  traces = {}
  styles = {
    "ik_pd": ("IK + Pure PD", "#9e9e9e", 1.1, "--"),
    "wbc": ("MPC + WBC (BodyEeOnly)", "#d95f02", 1.5, "-"),
    "ik_rl": ("IK + 100 Hz RL (model_4750)", "#1b9e77", 1.5, "-"),
  }
  e2e = {}
  for key in ("ik_pd", "wbc", "ik_rl"):
    path = out / f"{key}.npz"
    if not path.exists():
      continue
    data = read_trace(path)
    traces[key] = data
    pos, rot = fk_flanges(model, data["state"])
    e2e[key] = pose_errors(pos, rot, ref["pos"], ref["rot"])

  # ------------------------------------------------------------------
  # Figure 1: Dual bare-flange end-to-end position & orientation error over 18 s
  # ------------------------------------------------------------------
  fig, axes = plt.subplots(4, 1, figsize=(12.5, 9.8), sharex=True, dpi=180)
  ylabels = [
    "Left Flange Pos Err (mm)",
    "Right Flange Pos Err (mm)",
    "Left Flange Rot Err (deg)",
    "Right Flange Rot Err (deg)",
  ]
  for row_idx, ax in enumerate(axes):
    shade_windows(ax, show_labels=(row_idx == 0))
    side = row_idx % 2
    is_rot = row_idx >= 2
    ymax = 0.0
    for key in ("ik_pd", "wbc", "ik_rl"):
      if key not in e2e:
        continue
      label, color, lw, ls = styles[key]
      y = np.degrees(e2e[key][1][:, side]) if is_rot else e2e[key][0][:, side]
      ymax = max(ymax, float(np.max(y)))
      ax.plot(t, y, label=label, color=color, lw=lw, ls=ls, alpha=0.92)
    ax.set_ylabel(ylabels[row_idx], fontsize=9.5)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.0, float(t[-1]))
    ax.set_ylim(0.0, ymax * (1.22 if row_idx == 0 else 1.12))

  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.955),
    ncol=3,
    fontsize=9.5,
    framealpha=0.95,
  )
  axes[-1].set_xlabel("Time (s)", fontsize=10)
  fig.suptitle(
    "Unit00 V2.2 P5: Dual Bare-Flange 6-DoF End-to-End Tracking Error (500 Hz Native MuJoCo, NoSlip=1)",
    fontsize=12,
    fontweight="bold",
    y=0.985,
  )
  fig.tight_layout(rect=(0, 0, 1, 0.92))
  fig.savefig(out / "p5_ee_flanges.png")
  plt.close(fig)

  # ------------------------------------------------------------------
  # Figure 2: Per-window 3-way bar comparison + IK vs RL error decomposition
  # ------------------------------------------------------------------
  ik_state = np.pad(ik_ref["q"], ((0, 0), (4, 0)))
  ik_pos, ik_rot = fk_flanges(model, ik_state)
  ik_pos_mm, ik_rot_rad = pose_errors(ik_pos, ik_rot, ref["pos"], ref["rot"])

  rl_data = traces["ik_rl"]
  rl_pos, rl_rot = fk_flanges(model, rl_data["state"])
  rl_ctrl_mm, rl_ctrl_rad = pose_errors(rl_pos, rl_rot, ik_pos, ik_rot)

  win_names = ["all", *WINDOWS]
  x = np.arange(len(win_names))

  fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=180)
  width = 0.25
  for ax_idx, (title, ylabel, is_rot) in enumerate(
    [
      ("Dual-Flange Position RMSE (Mean L/R)", "Position RMSE (mm)", False),
      ("Dual-Flange Orientation RMSE (Mean L/R)", "Orientation RMSE (deg)", True),
    ]
  ):
    ax = axes[0, ax_idx]
    vmax = 0.0
    for ci, key in enumerate(("ik_pd", "wbc", "ik_rl")):
      if key not in e2e:
        continue
      label, color, _, _ = styles[key]
      vals = []
      for w in win_names:
        mask = np.ones(len(t), bool) if w == "all" else (ref["trajectory"] == w)
        arr = np.degrees(e2e[key][1][mask]) if is_rot else e2e[key][0][mask]
        vals.append(float(np.mean(np.sqrt(np.mean(arr**2, axis=0)))))
      vmax = max(vmax, max(vals))
      bars = ax.bar(x + (ci - 1) * width, vals, width=width, label=label, color=color)
      for bar, v in zip(bars, vals, strict=True):
        ax.text(
          bar.get_x() + bar.get_width() / 2,
          v + vmax * 0.015,
          f"{v:.2f}",
          ha="center",
          va="bottom",
          fontsize=7.5,
        )
    ax.set_ylim(0.0, vmax * 1.24)
    ax.set_xticks(x)
    ax.set_xticklabels(win_names, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

  for ax_idx, (title, ylabel, is_rot) in enumerate(
    [
      ("IK + 100 Hz RL Position Error Decomposition (Log Scale)", "Position RMSE (mm)", False),
      ("IK + 100 Hz RL Orientation Error Decomposition (Log Scale)", "Orientation RMSE (deg)", True),
    ]
  ):
    ax = axes[1, ax_idx]
    e2e_v, ctrl_v, ik_v = [], [], []
    for w in win_names:
      mask = np.ones(len(t), bool) if w == "all" else (ref["trajectory"] == w)
      if is_rot:
        e2e_v.append(float(np.mean(np.sqrt(np.mean(np.degrees(e2e["ik_rl"][1][mask]) ** 2, axis=0)))))
        ctrl_v.append(float(np.mean(np.sqrt(np.mean(np.degrees(rl_ctrl_rad[mask]) ** 2, axis=0)))))
        ik_v.append(float(np.mean(np.sqrt(np.mean(np.degrees(ik_rot_rad[mask]) ** 2, axis=0)))))
      else:
        e2e_v.append(float(np.mean(np.sqrt(np.mean(e2e["ik_rl"][0][mask] ** 2, axis=0)))))
        ctrl_v.append(float(np.mean(np.sqrt(np.mean(rl_ctrl_mm[mask] ** 2, axis=0)))))
        ik_v.append(float(np.mean(np.sqrt(np.mean(ik_pos_mm[mask] ** 2, axis=0)))))

    ax.bar(x - width, e2e_v, width=width, label="End-to-End (FK(q_act) vs T*)", color="#1b9e77")
    ax.bar(x, ctrl_v, width=width, label="RL Control Err (FK(q_act) vs FK(q_IK))", color="#386cb0")
    ax.bar(x + width, np.maximum(ik_v, 1e-6), width=width, label="IK Solver Err (FK(q_IK) vs T*)", color="#e7298a")
    ax.set_yscale("log")
    ax.set_ylim(5e-7, max(e2e_v) * 40.0)
    ax.set_xticks(x)
    ax.set_xticklabels(win_names, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

  fig.suptitle(
    "Unit00 V2.2 P5: Three-Way Cartesian Summary & IK / Control Error Decomposition",
    fontsize=12,
    fontweight="bold",
  )
  fig.tight_layout(rect=(0, 0, 1, 0.96))
  fig.savefig(out / "p5_error_decomposition.png")
  plt.close(fig)
  print(f"Saved plots to {out / 'p5_ee_flanges.png'} and {out / 'p5_error_decomposition.png'}")


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  plot_p5(args.out)


if __name__ == "__main__":
  main()
