"""Dual-metric evaluator & publication plotter for the kuavo-ros2 official 4-stage EE comparison.

Evaluates three controllers on the EXACT same 181.5 s (20 Hz, +-40 mm, 0.75 Hz,
lead=0.0, fixed quat=[0,0,0,1]) Unit00 bare-flange Real-Parity official benchmark:
  1. Real MPC + WBC (official tuned task.info, ArmOnly mode=1, 20 Hz /mm/two_arm_hand_pose_cmd)
  2. Strictly-Causal IK + Pure PD
  3. Strictly-Causal IK + Zero-Shot 100 Hz RL (model_4750.pt)

Outputs:
  - Suite A: Verbatim kuavo-ros2 official acceptance metrics (PREFLIGHT, HOLD,
    P2P, SINE fit/lag/raw/gain/lag_ms, COMBO 3D_fit / lag_3D / raw_3D)
  - Suite B: Unified raw unshifted 500 Hz RMSE / P95 / Peak (Position mm AND
    Orientation deg & rad), plus 3-way error decomposition for IK+RL
    (Causal 20 Hz shaper vs IK solver vs RL tracking)
  - Native MuJoCo (NoSlip=1) torque-replay integrity verification (replay_max <= 1e-8)
  - Comparison figure: ``docs/benchmarks/unit00_p5/p5_official_ee_compare.png``
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.gensong_unit00_bare_flange.p5_cartesian.evaluate import (
  fk_flanges,
  pose_errors,
  read_trace,
  replay,
  require,
  stats_1d,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.official_ee_protocol import (
  CMD_SUBSTEPS,
  build_official_stream,
  score_official_metrics,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  WINDOWS,
  plant,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  SCENE_XML,
)


def _quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
  shape = quat_wxyz.shape[:-1]
  q = quat_wxyz.reshape(-1, 4)
  xyzw = np.column_stack((q[:, 1], q[:, 2], q[:, 3], q[:, 0]))
  return Rotation.from_quat(xyzw).as_matrix().reshape(*shape, 3, 3)


def evaluate_official(official_dir: Path, p5_dir: Path, plot_path: Path) -> dict[str, Any]:
  stream = build_official_stream()
  model = plant(SCENE_XML, fixed=True, noslip=1)
  limits = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)

  n_phy = len(stream["ref_t"])
  ref_pos_phy = np.stack((stream["ref_l"], stream["ref_r"]), axis=1)  # (N, 2, 3)
  ref_rot_phy = np.broadcast_to(
    np.eye(3, dtype=np.float64), (n_phy, 2, 3, 3)
  ).copy()  # quat=[0,0,0,1] -> identity

  # Build Suite B evaluation masks (at 500 Hz, skipping official transient windows)
  seg_by_name = {s["name"]: s for s in stream["segments"]}
  t_loc_phy = stream["ref_t_local"]

  def phy_mask(seg_name: str, skip_s: float = 0.0) -> np.ndarray:
    s = seg_by_name[seg_name]
    m = np.zeros(n_phy, dtype=bool)
    lo, hi = s["phy_start"], s["phy_end"]
    m[lo:hi] = t_loc_phy[lo:hi] >= skip_s - 1e-12
    return m

  masks_b: dict[str, np.ndarray] = {
    "hold_steady": phy_mask("HOLD_STEADY", 1.0),
    "sine_z": phy_mask("SINE_Z", 0.75),
    "sine_x": phy_mask("SINE_X", 0.75),
    "sine_y": phy_mask("SINE_Y", 0.75),
    "combo": phy_mask("COMBO_TRAJ", 1.5),
  }
  masks_b["dynamic_all"] = (
    masks_b["sine_z"] | masks_b["sine_x"] | masks_b["sine_y"] | masks_b["combo"]
  )
  masks_b["eval_all"] = masks_b["hold_steady"] | masks_b["dynamic_all"]

  # Load IK reference for IK vs RL vs Shaper decomposition
  ik_ref = read_trace(official_dir / "ik_official_ref.npz")
  ik_state = np.pad(ik_ref["q"], ((0, 0), (4, 0)))
  ik_pos, ik_rot = fk_flanges(model, ik_state)
  shaped_pos = ik_ref["shaped_pos"]
  shaped_rot = _quat_wxyz_to_rotmat(ik_ref["shaped_quat"])

  ik_vs_shaped_pos, ik_vs_shaped_rot = pose_errors(ik_pos, ik_rot, shaped_pos, shaped_rot)
  shaper_vs_raw_pos, shaper_vs_raw_rot = pose_errors(
    shaped_pos, shaped_rot, ref_pos_phy, ref_rot_phy
  )

  controllers = [
    ("wbc", "wbc_official.npz"),
    ("ik_pd", "ik_pd_official.npz"),
    ("ik_rl", "ik_rl_official.npz"),
  ]
  results: dict[str, Any] = {
    "protocol": {
      "source_script": "kuavo-ros2/src/humanoid_controllers/scripts/gensong_handv2_acceptance_test.py",
      "robot_model": "unit00",
      "ee": "bare_flange",
      "sim_mode": "real_parity (scene_friction.xml, NoSlip=1)",
      "amp_m": stream["amp"],
      "freq_hz": stream["freq"],
      "rate_hz": stream["rate_hz"],
      "lead_s": 0.0,
      "total_duration_s": stream["total_duration_s"],
      "command_id": stream["command_id"],
      "fixed_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
    },
    "controllers": {},
  }

  combo_traces_for_plot: dict[str, dict[str, np.ndarray]] = {}
  csv_rows: list[dict[str, Any]] = []

  for label, fname in controllers:
    fpath = official_dir / fname
    require(fpath.is_file(), f"missing {fpath}")
    data = read_trace(fpath)
    require(str(data["command"]) == stream["command_id"], f"{label} command_id mismatch")
    require(len(data["state"]) == n_phy, f"{label} frame count mismatch")

    rep_max = replay(data, model)
    sat = int(np.sum(np.abs(data["tau"]) >= limits - 1e-9))
    max_tau_pct = float(np.max(np.abs(data["tau"]) / limits) * 100.0)
    torso_ptp_deg = np.degrees(np.ptp(data["state"][:, 4:9], axis=0)).round(2).tolist()

    act_pos, act_rot = fk_flanges(model, data["state"])

    # Suite A: exact 20 Hz official scoring
    ee_l_20 = act_pos[::CMD_SUBSTEPS, 0]
    ee_r_20 = act_pos[::CMD_SUBSTEPS, 1]
    suite_a = score_official_metrics(stream, ee_l_20, ee_r_20)

    # Suite B: raw unshifted 500 Hz pos (mm) & rot (deg, rad)
    raw_pos_mm, raw_rot_rad = pose_errors(act_pos, act_rot, ref_pos_phy, ref_rot_phy)
    raw_rot_deg = np.degrees(raw_rot_rad)

    suite_b: dict[str, Any] = {}
    decomp_b: dict[str, Any] = {}
    if label != "wbc":
      ctrl_pos_mm, ctrl_rot_rad = pose_errors(act_pos, act_rot, ik_pos, ik_rot)
      ctrl_rot_deg = np.degrees(ctrl_rot_rad)
      q_err = data["state"][:, -19:] - ik_ref["q"]
    else:
      ctrl_pos_mm = ctrl_rot_deg = q_err = None

    for wname, mask in masks_b.items():
      entry_w: dict[str, Any] = {}
      for sidx, side in enumerate(("left", "right")):
        ps = stats_1d(raw_pos_mm[mask, sidx])
        rs_d = stats_1d(raw_rot_deg[mask, sidx])
        rs_r = stats_1d(raw_rot_rad[mask, sidx])
        entry_w[f"{side}_pos_mm"] = ps
        entry_w[f"{side}_rot_deg"] = rs_d
        entry_w[f"{side}_rot_rad"] = rs_r
        csv_rows.append(
          {
            "controller": label,
            "scope": wname,
            "side": side,
            "raw_pos_rmse_mm": ps["rmse"],
            "raw_pos_p95_mm": ps["p95"],
            "raw_pos_peak_mm": ps["peak"],
            "raw_rot_rmse_deg": rs_d["rmse"],
            "raw_rot_p95_deg": rs_d["p95"],
            "raw_rot_peak_deg": rs_d["peak"],
            "raw_rot_rmse_rad": rs_r["rmse"],
          }
        )
      suite_b[wname] = entry_w

      if label != "wbc":
        assert ctrl_pos_mm is not None and ctrl_rot_deg is not None and q_err is not None
        decomp_b[wname] = {
          "shaper_pos_rmse_mm": [
            stats_1d(shaper_vs_raw_pos[mask, 0])["rmse"],
            stats_1d(shaper_vs_raw_pos[mask, 1])["rmse"],
          ],
          "ik_pos_rmse_mm": [
            stats_1d(ik_vs_shaped_pos[mask, 0])["rmse"],
            stats_1d(ik_vs_shaped_pos[mask, 1])["rmse"],
          ],
          "ctrl_pos_rmse_mm": [
            stats_1d(ctrl_pos_mm[mask, 0])["rmse"],
            stats_1d(ctrl_pos_mm[mask, 1])["rmse"],
          ],
          "ctrl_rot_rmse_deg": [
            stats_1d(ctrl_rot_deg[mask, 0])["rmse"],
            stats_1d(ctrl_rot_deg[mask, 1])["rmse"],
          ],
          "ik_rot_rmse_deg": [
            stats_1d(np.degrees(ik_vs_shaped_rot[mask, 0]))["rmse"],
            stats_1d(np.degrees(ik_vs_shaped_rot[mask, 1]))["rmse"],
          ],
          "q_rmse_mrad": float(np.sqrt(np.mean(q_err[mask] ** 2)) * 1e3),
        }

    # Save COMBO slice for plotting
    sc = seg_by_name["COMBO_TRAJ"]
    sl_c = slice(sc["phy_start"], sc["phy_end"])
    combo_traces_for_plot[label] = {
      "t": t_loc_phy[sl_c],
      "pos_l": act_pos[sl_c, 0],
      "ref_l": ref_pos_phy[sl_c, 0],
      "err_l_mm": raw_pos_mm[sl_c, 0],
    }

    extra_wbc: dict[str, Any] = {}
    if label == "wbc":
      extra_wbc = {
        "control_mode": 1,
        "mode_name": "ArmOnly",
        "policy_updates": int(data["policy_updates"]),
        "policy_age_mean_ms": float(data["policy_age_mean_ms"]),
        "policy_age_p95_ms": float(data["policy_age_p95_ms"]),
        "policy_age_max_ms": float(data["policy_age_max_ms"]),
      }

    results["controllers"][label] = {
      "replay_max": rep_max,
      "saturated_samples": sat,
      "max_torque_pct": max_tau_pct,
      "torso_ptp_deg": torso_ptp_deg,
      **extra_wbc,
      "suite_a_official": suite_a,
      "suite_b_raw_500hz": suite_b,
      **({"decomposition": decomp_b} if decomp_b else {}),
    }

  # Also load P5 18 s before/after tuned task.info comparison for Panel D & summary
  p5_ref = read_trace(p5_dir / "reference.npz")
  p5_compare: dict[str, Any] = {}
  p5_scopes = [("all", np.ones(len(p5_ref["t"]), dtype=bool))]
  for w in WINDOWS:
    p5_scopes.append((w, p5_ref["trajectory"] == w))
  p5_scopes.append(("static_hold_1_3s", (p5_ref["t"] >= 1.0) & (p5_ref["t"] <= 3.0)))
  for tag, path in (
    ("wbc_stock", p5_dir / "wbc.npz"),
    ("wbc_tuned", p5_dir / "wbc_tuned_p5/wbc.npz"),
    ("ik_pd", p5_dir / "ik_pd.npz"),
    ("ik_rl", p5_dir / "ik_rl.npz"),
  ):
    if not path.is_file():
      continue
    d_p5 = read_trace(path)
    p_a, r_a = fk_flanges(model, d_p5["state"])
    pe, re = pose_errors(p_a, r_a, p5_ref["pos"], p5_ref["rot"])
    rd = np.degrees(re)
    p5_compare[tag] = {
      sname: {
        "left_pos_mm": stats_1d(pe[m, 0]),
        "right_pos_mm": stats_1d(pe[m, 1]),
        "left_rot_deg": stats_1d(rd[m, 0]),
        "right_rot_deg": stats_1d(rd[m, 1]),
      }
      for sname, m in p5_scopes
    }
  results["p5_18s_before_after"] = p5_compare

  (official_dir / "summary_official_ee.json").write_text(
    json.dumps(results, indent=2) + "\n"
  )
  with (official_dir / "official_ee_metrics.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(csv_rows)

  _make_plot(results, combo_traces_for_plot, plot_path)
  _print_summary(results)
  return results


def _make_plot(
  results: dict[str, Any],
  combo_traces: dict[str, dict[str, np.ndarray]],
  plot_path: Path,
) -> None:
  plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})
  fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=180)
  colors = {"ik_pd": "#8c8c8c", "wbc": "#d95f02", "ik_rl": "#1b9e77"}
  labels = {
    "ik_pd": "IK + Pure PD (Causal 20Hz)",
    "wbc": "MPC + WBC (Official Tuned, ArmOnly)",
    "ik_rl": "IK + 100Hz RL (Zero-Shot, Causal 20Hz)",
  }

  # Panel A: Official kuavo-ros2 Metric Suite A (HOLD, P2P end, SINE fit, COMBO 3D fit)
  ax = axes[0, 0]
  cats_a = ["HOLD\nRMS", "P2P\nMaxEnd", "SINE-z\nFit", "SINE-x\nFit", "SINE-y\nFit", "COMBO\n3D Fit"]
  x = np.arange(len(cats_a))
  width = 0.25
  for idx, key in enumerate(("ik_pd", "wbc", "ik_rl")):
    sa = results["controllers"][key]["suite_a_official"]
    vals = [
      0.5 * (sa["hold"]["steady_abs_rms_l_mm"] + sa["hold"]["steady_abs_rms_r_mm"]),
      sa["p2p"]["max_end_err_mm"],
      0.5 * (sa["sine"]["axes"]["z"]["arms"]["L"]["rmse_fit_mm"] + sa["sine"]["axes"]["z"]["arms"]["R"]["rmse_fit_mm"]),
      0.5 * (sa["sine"]["axes"]["x"]["arms"]["L"]["rmse_fit_mm"] + sa["sine"]["axes"]["x"]["arms"]["R"]["rmse_fit_mm"]),
      0.5 * (sa["sine"]["axes"]["y"]["arms"]["L"]["rmse_fit_mm"] + sa["sine"]["axes"]["y"]["arms"]["R"]["rmse_fit_mm"]),
      0.5 * (sa["combo"]["arms"]["L"]["rmse_3d_mm"] + sa["combo"]["arms"]["R"]["rmse_3d_mm"]),
    ]
    bars = ax.bar(x + (idx - 1) * width, vals, width, label=labels[key], color=colors[key], edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals, strict=True):
      ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=45)
  ax.set_xticks(x)
  ax.set_xticklabels(cats_a)
  ax.set_ylim(0, 7.6)
  ax.set_ylabel("Position Error (mm)")
  ax.set_title("(A) Official kuavo-ros2 Metrics (Suite A: Lag/Gain-Fitted)")
  ax.legend(loc="upper right", fontsize=8)

  # Panel B: Unified Raw Unshifted 500 Hz RMSE (Suite B: Pos mm + Lag annotation)
  ax = axes[0, 1]
  cats_b = ["HOLD\nRaw", "SINE-z\nRaw", "SINE-x\nRaw", "SINE-y\nRaw", "COMBO\nRaw 3D", "COMBO\nRot (deg)"]
  xb = np.arange(len(cats_b))
  for idx, key in enumerate(("ik_pd", "wbc", "ik_rl")):
    sb = results["controllers"][key]["suite_b_raw_500hz"]
    vals = [
      0.5 * (sb["hold_steady"]["left_pos_mm"]["rmse"] + sb["hold_steady"]["right_pos_mm"]["rmse"]),
      0.5 * (sb["sine_z"]["left_pos_mm"]["rmse"] + sb["sine_z"]["right_pos_mm"]["rmse"]),
      0.5 * (sb["sine_x"]["left_pos_mm"]["rmse"] + sb["sine_x"]["right_pos_mm"]["rmse"]),
      0.5 * (sb["sine_y"]["left_pos_mm"]["rmse"] + sb["sine_y"]["right_pos_mm"]["rmse"]),
      0.5 * (sb["combo"]["left_pos_mm"]["rmse"] + sb["combo"]["right_pos_mm"]["rmse"]),
      0.5 * (sb["combo"]["left_rot_deg"]["rmse"] + sb["combo"]["right_rot_deg"]["rmse"]),
    ]
    bars = ax.bar(xb + (idx - 1) * width, vals, width, label=labels[key], color=colors[key], edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals, strict=True):
      ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=45)
  ax.set_xticks(xb)
  ax.set_xticklabels(cats_b)
  ax.set_ylim(0, 25.0)
  ax.set_ylabel("Raw Unshifted RMSE (mm  |  last col: deg)")
  ax.set_title("(B) Unified Raw Unshifted 500 Hz RMSE (Suite B: Zero Lag Removal)")

  # Panel C: COMBO Z-axis Tracking Time Series (zoomed 4-10 s showing phase lag!)
  ax = axes[1, 0]
  t_c = combo_traces["wbc"]["t"]
  m_zoom = (t_c >= 4.0) & (t_c <= 10.0)
  ax.plot(t_c[m_zoom], (combo_traces["wbc"]["ref_l"][m_zoom, 2] - 1.0) * 1e3, "k--", linewidth=1.6, label="Target Cmd (20Hz, lead=0)")
  for key in ("wbc", "ik_pd", "ik_rl"):
    tr = combo_traces[key]
    sa = results["controllers"][key]["suite_a_official"]["combo"]["arms"]["L"]["axes"]["z"]
    lbl = f"{key.upper()} (lag={sa['lag_ms']:.0f}ms, fit={sa['rmse_fit_mm']:.2f}mm, raw={sa['raw_rmse_mm']:.2f}mm)"
    ax.plot(tr["t"][m_zoom], (tr["pos_l"][m_zoom, 2] - 1.0) * 1e3, color=colors[key], linewidth=1.5 if key != "ik_pd" else 1.1, alpha=0.9, label=lbl)
  ax.set_ylim(-39, 32)
  ax.set_xlabel("COMBO Local Time (s)")
  ax.set_ylabel("Left Flange dZ from Sweetspot (mm)")
  ax.set_title("(C) Official COMBO Z-Axis Tracking Zoom (4-10 s): Phase Lag & Amplitude")
  ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

  # Panel D: P5 18 s 6-DoF Benchmark Before vs After Official task.info Fix
  ax = axes[1, 1]
  p5c = results.get("p5_18s_before_after", {})
  if p5c:
    wins = ["all", "static_hold_1_3s", "single_arm", "dual_wholebody", "heldout_dynamic"]
    wnames = ["All 18s", "StaticHold\n(1-3s)", "SingleArm\n(3-7s)", "DualWB\n(7-13s)", "HeldoutDyn\n(13-18s)"]
    xd = np.arange(len(wins))
    series = [
      ("wbc_stock", "MPC+WBC (Stock task.info)", "#e7298a"),
      ("wbc_tuned", "MPC+WBC (Official Tuned task.info)", "#d95f02"),
      ("ik_rl", "IK + 100Hz RL (Zero-Shot)", "#1b9e77"),
    ]
    for idx, (k, lbl, col) in enumerate(series):
      if k not in p5c:
        continue
      vals = [
        0.5 * (p5c[k][w]["left_pos_mm"]["rmse"] + p5c[k][w]["right_pos_mm"]["rmse"])
        for w in wins
      ]
      bars = ax.bar(xd + (idx - 1) * width, vals, width, label=lbl, color=col, edgecolor="black", linewidth=0.5)
      for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xd)
    ax.set_xticklabels(wnames)
    ax.set_ylim(0, 11.8)
    ax.set_ylabel("Mean Dual-Flange Raw Pos RMSE (mm)")
    ax.set_title("(D) P5 18 s 6-DoF Benchmark: Impact of Official task.info Weights")
    ax.legend(loc="upper left", fontsize=8)

  fig.suptitle(
    "Unit-00 Bare-Flange Real-Parity (NoSlip=1): Official kuavo-ros2 4-Stage EE Test & P5 Audit",
    fontsize=12,
    fontweight="bold",
  )
  fig.tight_layout(rect=(0, 0, 1, 0.965))
  plot_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(plot_path)
  plt.close(fig)


def _print_summary(results: dict[str, Any]) -> None:
  print("\n================ OFFICIAL kuavo-ros2 4-STAGE EE COMPARISON ================")
  for label, c in results["controllers"].items():
    sa = c["suite_a_official"]
    sb = c["suite_b_raw_500hz"]
    print(
      f"\n[{label.upper()}] replay={c['replay_max']:.1e} sat={c['saturated_samples']} "
      f"max_tau={c['max_torque_pct']:.1f}% torso_ptp={c['torso_ptp_deg']} PASS={sa['overall_pass']}"
    )
    print(
      f"  Suite A | PREFLIGHT={sa['preflight']['err_l_mm']:.3f}/{sa['preflight']['err_r_mm']:.3f}mm | "
      f"HOLD_RMS={sa['hold']['steady_abs_rms_l_mm']:.3f}/{sa['hold']['steady_abs_rms_r_mm']:.3f}mm "
      f"(drift={sa['hold']['drift_l_mm']:.3f}/{sa['hold']['drift_r_mm']:.3f}mm)"
    )
    print(
      f"          | P2P max_end={sa['p2p']['max_end_err_mm']:.3f}mm "
      f"max_over={sa['p2p']['max_overshoot_mm']:.3f}mm max_settle={sa['p2p']['max_settle_s']:.2f}s"
    )
    for ax_n in ("z", "x", "y"):
      al = sa["sine"]["axes"][ax_n]["arms"]["L"]
      ar = sa["sine"]["axes"][ax_n]["arms"]["R"]
      print(
        f"          | SINE-{ax_n}: fit={al['rmse_fit_mm']:.2f}/{ar['rmse_fit_mm']:.2f}mm "
        f"lag_rmse={al['rmse_lag_mm']:.2f}/{ar['rmse_lag_mm']:.2f}mm "
        f"raw={al['raw_rmse_mm']:.2f}/{ar['raw_rmse_mm']:.2f}mm "
        f"gain={al['gain']:.3f}/{ar['gain']:.3f} lag={al['lag_ms']:.0f}/{ar['lag_ms']:.0f}ms"
      )
    cl, cr = sa["combo"]["arms"]["L"], sa["combo"]["arms"]["R"]
    print(
      f"          | COMBO 3D: fit={cl['rmse_3d_mm']:.2f}/{cr['rmse_3d_mm']:.2f}mm "
      f"lag_3D={cl['lag_3d_mm']:.2f}/{cr['lag_3d_mm']:.2f}mm "
      f"raw_3D={cl['raw_3d_mm']:.2f}/{cr['raw_3d_mm']:.2f}mm"
    )
    for wn in ("hold_steady", "sine_z", "sine_x", "sine_y", "combo", "dynamic_all", "eval_all"):
      w = sb[wn]
      print(
        f"  Suite B ({wn:11s}) | pos RMSE=[{w['left_pos_mm']['rmse']:.3f},{w['right_pos_mm']['rmse']:.3f}] "
        f"P95=[{w['left_pos_mm']['p95']:.3f},{w['right_pos_mm']['p95']:.3f}] "
        f"Peak=[{w['left_pos_mm']['peak']:.3f},{w['right_pos_mm']['peak']:.3f}] mm | "
        f"rot RMSE=[{w['left_rot_deg']['rmse']:.3f},{w['right_rot_deg']['rmse']:.3f}] deg"
      )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--official-dir", type=Path, default=Path("docs/benchmarks/unit00_p5/official_ee")
  )
  parser.add_argument(
    "--p5-dir", type=Path, default=Path("docs/benchmarks/unit00_p5")
  )
  parser.add_argument(
    "--plot",
    type=Path,
    default=Path("docs/benchmarks/unit00_p5/p5_official_ee_compare.png"),
  )
  args = parser.parse_args()
  evaluate_official(args.official_dir, args.p5_dir, args.plot)


if __name__ == "__main__":
  main()
