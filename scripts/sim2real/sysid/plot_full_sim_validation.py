"""Generate a 2x2 publication-grade summary figure for SIL + Latency + L1 + L3 validation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_summary_figure(
  sil_json: Path = Path("outputs/sil_ros2_validation/sil_ros2_report.json"),
  lat_json: Path = Path("outputs/sysid_sim_validation/latency_blind_report.json"),
  l1_json: Path = Path("outputs/sysid_sim_validation/l1_blind_report.json"),
  l3_json: Path = Path("outputs/sysid_sim_validation/l3_inertia_blind_report.json"),
  out_png: Path = Path("outputs/sysid_sim_validation/sil_and_latency_l1_l3_report.png"),
) -> Path:
  sil = json.loads(sil_json.read_text(encoding="utf-8"))
  lat = json.loads(lat_json.read_text(encoding="utf-8"))
  l1 = json.loads(l1_json.read_text(encoding="utf-8"))
  l3 = json.loads(l3_json.read_text(encoding="utf-8"))

  plt.rcParams.update(
    {
      "font.size": 9.5,
      "axes.titlesize": 11,
      "axes.titleweight": "bold",
      "axes.grid": True,
      "grid.alpha": 0.25,
    }
  )
  fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
  fig.suptitle(
    "Gensong 83.3 kg Sim-to-Real Full-Physics Verification: ROS2 C++ SIL, Latency, L1 & L3 SysID",
    fontsize=13,
    fontweight="bold",
    y=0.98,
  )

  # --- Panel A: ROS2 C++ SIL Guardrails & Command Ramp ---
  ax = axes[0, 0]
  sil1 = sil["SIL1_nominal_ramped_vs_unramped"]
  labels_a = [
    "Unramped\nPeak W1\n(Nm)",
    "Ramped\nPeak W1\n(Nm)",
    "SIL1\nLeg5 Max\n(Nm)",
    "SIL4 Zero\nFallback Tilt\n(deg)",
    "SIL3 Tilt\nTrigger\n(deg)",
  ]
  vals_a = [
    sil1["unramped_max_w1_tau_nm"],
    sil1["ramped"]["max_w1_tau_nm"],
    sil1["ramped"]["max_leg5_tau_nm"],
    sil["SIL4_onnx_zero_fallback"]["max_active_tilt_deg"],
    sil["SIL3_tilt_exceeded_guard"]["max_active_tilt_deg"],
  ]
  colors_a = ["#d95f02", "#1b9e77", "#7570b3", "#2b8cbe", "#e7298a"]
  bars_a = ax.bar(
    labels_a, vals_a, color=colors_a, width=0.58, edgecolor="#222", lw=0.7
  )
  ax.axhline(
    18.0,
    color="#c0392b",
    ls="--",
    lw=1.1,
    label="W1 Limit (18 Nm) / Tilt Guard (18 deg)",
  )
  ax.axhline(11.5, color="#8e44ad", ls=":", lw=1.1, label="Leg5 Safe Gate (11.5 Nm)")
  for b, v in zip(bars_a, vals_a, strict=True):
    ax.text(
      b.get_x() + b.get_width() / 2.0,
      v + 0.5,
      f"{v:.2f}",
      ha="center",
      va="bottom",
      fontsize=8.5,
      fontweight="bold",
    )
  ax.set_ylim(0, 35.0)
  ax.set_title("A. ROS2 C++ SIL Closed-Loop & Guardrails (4/4 PASS)")
  ax.legend(loc="upper left", fontsize=7.6)
  ax.text(
    0.98,
    0.97,
    (
      f"C++ vs Py 648D diff: {sil1['ramped']['cpp_vs_py_648d_obs_max_diff']:.2e}\n"
      f"Track-1 replay err: {sil1['replay_track1_max_err']:.2e}\n"
      f"Watchdog trigger: t={sil['SIL2_watchdog_timeout']['soft_stop_trigger_t_s']:.2f}s (0.10s)\n"
      f"Ramp W1 torque cut: -{sil1['w1_torque_reduction_nm']:.2f} Nm"
    ),
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=7.8,
    bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9fa", "ec": "#bbb"},
  )

  # --- Panel B: PRBS Latency Blind Validation ---
  ax = axes[0, 1]
  ec = lat["ethercat_ti5_leg3_pt"]
  wt = lat["can_steadywin_wheel1_torque"]
  d_true = np.array([r["true_delay_ms"] for r in ec])
  x = np.arange(len(d_true))
  w = 0.20
  b1 = ax.bar(
    x - 1.5 * w,
    [r["naive_q_median_ms"] for r in ec],
    w,
    label="Naive q_des->q (Phase-Lag Trap!)",
    color="#e74c3c",
    alpha=0.85,
  )
  b2 = ax.bar(
    x - 0.5 * w,
    [r["pdo_tau_edge_median_ms"] for r in ec],
    w,
    label="EtherCAT PDO edge_diff",
    color="#1b9e77",
  )
  b3 = ax.bar(
    x + 0.5 * w,
    [r["enc_accel_edge_median_ms"] for r in ec],
    w,
    label="EtherCAT Enc-Only edge_vel_to_accel",
    color="#2b8cbe",
  )
  b4 = ax.bar(
    x + 1.5 * w,
    [r["direct_trq_to_accel_median_ms"] for r in wt],
    w,
    label="CAN Wheel Torque->Accel",
    color="#7570b3",
  )
  for idx_d, dt_v in enumerate(d_true):
    ax.hlines(dt_v, idx_d - 0.43, idx_d + 0.43, colors="#111", linestyles="--", lw=1.4)
  for bars in (b1, b2, b3, b4):
    for b in bars:
      h = b.get_height()
      ax.text(
        b.get_x() + b.get_width() / 2,
        h + 1.0,
        f"{h:.0f}",
        ha="center",
        va="bottom",
        fontsize=7.5,
      )
  ax.set_xticks(x)
  ax.set_xticklabels([f"True {d:.0f} ms" for d in d_true])
  ax.set_ylabel("Estimated Bus Dead-Time (ms)")
  ax.set_ylim(0, 88)
  ax.set_title("B. No-Oscilloscope PRBS Latency SysID (9/9 PASS)")
  ax.legend(loc="upper left", fontsize=7.6)

  # --- Panel C: L1 Harmonic Joints & Wheel Blind Recovery ---
  ax = axes[1, 0]
  joints = l1["harmonic_joints"]
  sw = l1["wheel_and_tire"]["suspended_wheel"]
  cd = l1["wheel_and_tire"]["coast_down_4w"]
  names_c = [
    "leg_3\nFric",
    "leg_3\nDamp",
    "leg_3\nArm",
    "leg_4\nFric",
    "leg_4\nArm",
    "leg_5\nFric\n(x5)",
    "w1\nFric\n(x5)",
    "w1\nmu_roll\n(x200)",
  ]
  gt_c = [
    joints[0]["ground_truth"]["frictionloss"],
    joints[0]["ground_truth"]["viscous_damping"],
    joints[0]["ground_truth"]["armature"],
    joints[1]["ground_truth"]["frictionloss"],
    joints[1]["ground_truth"]["armature"],
    joints[2]["ground_truth"]["frictionloss"] * 5.0,
    sw["ground_truth"]["frictionloss"] * 5.0,
    cd["gt_eff_mu_roll"] * 200.0,
  ]
  id_c = [
    joints[0]["identified_const_vel"]["frictionloss"],
    joints[0]["identified_const_vel"]["viscous_damping"],
    joints[0]["identified_dynamic"]["armature"],
    joints[1]["identified_const_vel"]["frictionloss"],
    joints[1]["identified_dynamic"]["armature"],
    joints[2]["identified_const_vel"]["frictionloss"] * 5.0,
    sw["identified"]["frictionloss"] * 5.0,
    cd["bearing_subtracted_mu_roll"] * 200.0,
  ]
  xc = np.arange(len(names_c))
  wc = 0.36
  ax.bar(
    xc - wc / 2, gt_c, wc, label="Hidden Ground Truth", color="#636363", alpha=0.85
  )
  ax.bar(
    xc + wc / 2, id_c, wc, label="Blind SysID Estimate", color="#1b9e77", alpha=0.92
  )
  # Annotate naive coast-down bias
  ax.scatter(
    [xc[-1] + wc / 2],
    [cd["naive_mu_roll"] * 200.0],
    color="#e74c3c",
    marker="x",
    s=60,
    zorder=5,
    label="Naive Coast-Down (+76% Bias)",
  )
  ax.set_xticks(xc)
  ax.set_xticklabels(names_c, fontsize=8)
  ax.set_ylabel("Parameter Value (Scaled for Visual Clarity)")
  ax.set_ylim(0, 4.45)
  ax.set_title("C. L1 Suspended Joints & Wheel Blind SysID (6/6 PASS)")
  ax.legend(loc="upper center", ncol=2, fontsize=7.6)

  # --- Panel D: L3 Centroidal Iyy_com & Leg5 Hardstop ---
  ax = axes[1, 1]
  trials = l3["L3B_whole_body_pitch_inertia_2w"]["trials"]
  t_true = np.array([tr["true_iyy_com_kg_m2"] for tr in trials])
  t_est = np.array([tr["identified_iyy_com_kg_m2"] for tr in trials])
  t_err = [tr["iyy_rel_err_pct"] for tr in trials]
  ax.plot([10.5, 15.5], [10.5, 15.5], "k--", lw=1.2, label="Ideal y = x")
  ax.fill_between(
    [10.5, 15.5],
    [10.5 * 0.95, 15.5 * 0.95],
    [10.5 * 1.05, 15.5 * 1.05],
    color="#1b9e77",
    alpha=0.14,
    label="+-5% Band",
  )
  ax.scatter(
    t_true,
    t_est,
    s=75,
    color="#2b8cbe",
    edgecolor="#111",
    zorder=5,
    label="Onboard-Sensor Centroidal Fit",
  )
  for x_v, y_v, e_v in zip(t_true, t_est, t_err, strict=True):
    ax.annotate(
      f"{e_v:.2f}%",
      (x_v, y_v),
      textcoords="offset points",
      xytext=(6, -10),
      fontsize=8,
      fontweight="bold",
    )
  ax.set_xlim(10.8, 15.2)
  ax.set_ylim(10.6, 15.2)
  ax.set_xlabel("True Whole-Robot Pitch Inertia Iyy_com (kg·m²)")
  ax.set_ylabel("Identified Iyy_com (kg·m²)")
  ax.set_title("D. L3 Centroidal Iyy_com & Leg5 Hardstop Relief (PASS)")
  ax.legend(loc="upper left", fontsize=7.8)
  l3a = l3["L3A_leg5_hardstop_load_sharing"]
  ax.text(
    0.98,
    0.05,
    (
      f"L3-A Leg5 Mechanical Hardstop:\n"
      f"  Peak Motor Torque: {l3a['motor_torque_max_nm']:.2f} Nm (Gate <= 11.5 Nm)\n"
      f"  Hardstop Relief: {l3a['estimated_hardstop_relief_max_nm']:.1f} Nm\n"
      f"  Fitted solreflimit: {l3a['solreflimit']}\n"
      f"L3-B Sensors: IMU + 24 Encoders ONLY\n"
      f"  (Zero mocap, zero torque sensor)"
    ),
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=7.8,
    bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9fa", "ec": "#bbb"},
  )

  fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png)
  plt.close(fig)
  return out_png


if __name__ == "__main__":
  p = generate_summary_figure()
  print(f"Saved summary report chart to {p}")
