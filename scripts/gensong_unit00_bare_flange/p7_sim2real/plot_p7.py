"""Generate P7 Sim2Real stress-matrix and safety-guard fallback visualization figures.

Outputs:
  - ``docs/benchmarks/unit00_p7/p7_stress_matrix.png``
  - ``docs/benchmarks/unit00_p7/p7_safety_fallback.png``
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np


def _setup_cjk() -> None:
  for fp in (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
  ):
    if os.path.isfile(fp):
      fm.fontManager.addfont(fp)
      prop = fm.FontProperties(fname=fp)
      plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
      break
  plt.rcParams["axes.unicode_minus"] = False


SHORT_LABELS = {
  "S1_nominal": "S1 标称\nNominal",
  "S2a_delay_4ms": "S2a 延迟\n4 ms",
  "S2b_delay_10ms": "S2b 延迟\n10 ms",
  "S3_sensor_noise": "S3 噪声\nEnc+IMU",
  "S4_gain_friction": "S4 失配\nKp-15% F+30%",
  "S5_payload_0p8kg": "S5 负载\n+0.8 kg/侧",
  "S6_worst_cocktail": "S6 极限组合\nCocktail",
}


def plot_stress_matrix(summary: dict, out_png: Path) -> None:
  _setup_cjk()
  keys = [s["key"] for s in summary["scenarios"]]
  x_labels = [SHORT_LABELS.get(k, k) for k in keys]
  x = np.arange(len(keys))
  w = 0.25

  mob = summary["mobile_20s"]
  off = summary.get("official_181s_locked_leg", {})

  c_pd = "#94A3B8"
  c_p6 = "#F59E0B"
  c_p7 = "#0284C7"

  fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), dpi=160)
  fig.patch.set_facecolor("#FFFFFF")
  fig.suptitle(
    "Unit00 V2.2 P7 Sim2Real 压力测试矩阵（原生 MuJoCo NoSlip=1 · 纯 PD vs P6 基线 vs P7 Sim2Real）",
    fontsize=15,
    fontweight="bold",
    y=0.98,
  )

  # --- Panel A: P6 20s Mobile Benchmark Local Flange RMSE (mm) ---
  ax = axes[0, 0]
  pd_v = [mob[k]["pd"]["flange_mean_rmse_mm"] for k in keys]
  p6_v = [mob[k]["p6"]["flange_mean_rmse_mm"] for k in keys]
  p7_v = [mob[k]["p7"]["flange_mean_rmse_mm"] for k in keys]

  b1 = ax.bar(x - w, pd_v, width=w, label="纯 PD (0-residual)", color=c_pd, edgecolor="#475569", linewidth=0.6)
  b2 = ax.bar(x, p6_v, width=w, label="P6 基线 (model_3999)", color=c_p6, edgecolor="#92400E", linewidth=0.6)
  b3 = ax.bar(x + w, p7_v, width=w, label="P7 Sim2Real (ONNX)", color=c_p7, edgecolor="#075985", linewidth=0.6)

  for bars, vals, col in ((b1, pd_v, "#475569"), (b2, p6_v, "#B45309"), (b3, p7_v, "#0369A1")):
    for rect, val in zip(bars, vals, strict=True):
      ax.text(
        rect.get_x() + rect.get_width() / 2,
        val + max(pd_v) * 0.015,
        f"{val:.2f}",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold" if col == "#0369A1" else "normal",
        color=col,
      )
  ax.set_title("(A) 20 s 移动全身基准：双裸法兰局部位置均值 RMSE (mm，越低越好)", fontsize=11.5, fontweight="bold")
  ax.set_ylabel("局部位置 RMSE (mm)")
  ax.set_xticks(x)
  ax.set_xticklabels(x_labels, fontsize=8.5)
  ax.set_ylim(0, max(max(pd_v), max(p6_v), max(p7_v)) * 1.18)
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(loc="upper left", fontsize=8.8, frameon=True)

  # --- Panel B: P6 20s Zoom on RL-only (P6 vs P7) Local Flange RMSE & Peak ---
  ax = axes[0, 1]
  w2 = 0.34
  p6_peak = [0.5 * (mob[k]["p6"]["flange_l_peak_mm"] + mob[k]["p6"]["flange_r_peak_mm"]) for k in keys]
  p7_peak = [0.5 * (mob[k]["p7"]["flange_l_peak_mm"] + mob[k]["p7"]["flange_r_peak_mm"]) for k in keys]

  ax.bar(x - w2 / 2, p6_v, width=w2, label="P6 基线 RMSE (mm)", color=c_p6, alpha=0.88, edgecolor="#92400E", linewidth=0.6)
  ax.bar(x + w2 / 2, p7_v, width=w2, label="P7 Sim2Real RMSE (mm)", color=c_p7, alpha=0.92, edgecolor="#075985", linewidth=0.6)
  ax.plot(x - w2 / 2, p6_peak, "o--", color="#D97706", markersize=5, linewidth=1.3, label="P6 峰值均值 (mm)")
  ax.plot(x + w2 / 2, p7_peak, "s-", color="#0369A1", markersize=5.5, linewidth=1.6, label="P7 峰值均值 (mm)")

  ymax_b = max(max(p6_peak), max(p7_peak), max(p6_v), max(p7_v)) * 1.22
  for i in range(len(keys)):
    ratio = p6_v[i] / max(p7_v[i], 1e-6)
    tag = f"{ratio:.2f}×" if ratio >= 1.05 else (f"{ratio:.2f}×" if ratio <= 0.95 else "≈持平")
    ax.text(
      x[i] + w2 / 2,
      p7_v[i] + ymax_b * 0.012,
      f"{p7_v[i]:.2f}\n({tag})",
      ha="center",
      va="bottom",
      fontsize=7.6,
      fontweight="bold",
      color="#0369A1",
    )
  ax.set_title("(B) P6 vs P7 细粒度放大对比：移动基准局部 RMSE 与峰值 (mm)", fontsize=11.5, fontweight="bold")
  ax.set_ylabel("位置误差 (mm)")
  ax.set_xticks(x)
  ax.set_xticklabels(x_labels, fontsize=8.5)
  ax.set_ylim(0, ymax_b)
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(loc="upper left", fontsize=8.4, ncol=2, frameon=True)

  # --- Panel C: Official 181.5s Locked-Leg COMBO 3D RMSE (mm) ---
  ax = axes[1, 0]
  if off and all(k in off for k in keys):
    pd_c = [off[k]["pd"]["combo_mean_3d_rmse_mm"] for k in keys]
    p6_c = [off[k]["p6"]["combo_mean_3d_rmse_mm"] for k in keys]
    p7_c = [off[k]["p7"]["combo_mean_3d_rmse_mm"] for k in keys]
    ax.bar(x - w, pd_c, width=w, label="纯 PD", color=c_pd, edgecolor="#475569", linewidth=0.6)
    ax.bar(x, p6_c, width=w, label="P6 基线", color=c_p6, edgecolor="#92400E", linewidth=0.6)
    ax.bar(x + w, p7_c, width=w, label="P7 Sim2Real", color=c_p7, edgecolor="#075985", linewidth=0.6)
    ax.axhline(2.53, color="#DC2626", linestyle=":", linewidth=1.6, label="实机 WBC develop 参考 (2.53 mm)")
    ymax_c = max(max(pd_c), max(p6_c), max(p7_c)) * 1.18
    for i in range(len(keys)):
      ax.text(x[i], p6_c[i] + ymax_c * 0.012, f"{p6_c[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color="#B45309")
      ax.text(x[i] + w, p7_c[i] + ymax_c * 0.012, f"{p7_c[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0369A1")
    ax.set_ylim(0, ymax_c)
    ax.set_ylabel("COMBO 3D RMSE (mm)")
    ax.set_title("(C) 官方 181.5 s 锁腿平稳上身基准：COMBO 3D RMSE (mm)", fontsize=11.5, fontweight="bold")
  else:
    ax.text(0.5, 0.5, "未运行 181.5 s 锁腿基准", ha="center", va="center", transform=ax.transAxes)
  ax.set_xticks(x)
  ax.set_xticklabels(x_labels, fontsize=8.5)
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(loc="upper left", fontsize=8.4, frameon=True)

  # --- Panel D: Torque Peak Ratio (%) & Dynamic ZMP Margin (m) ---
  ax = axes[1, 1]
  p6_tau = [mob[k]["p6"]["peak_tau_pct"] for k in keys]
  p7_tau = [mob[k]["p7"]["peak_tau_pct"] for k in keys]
  p6_zmp = [mob[k]["p6"]["zmp_min_margin_m"] * 100.0 for k in keys]  # cm
  p7_zmp = [mob[k]["p7"]["zmp_min_margin_m"] * 100.0 for k in keys]  # cm

  ax.bar(x - w2 / 2, p6_tau, width=w2, color=c_p6, alpha=0.75, label="P6 峰值力矩占比 (%)")
  ax.bar(x + w2 / 2, p7_tau, width=w2, color=c_p7, alpha=0.85, label="P7 峰值力矩占比 (%)")
  ax.axhline(95.0, color="#DC2626", linestyle="--", linewidth=1.2, label="95% 软保护阈值")
  ax.set_ylabel("19 轴峰值力矩占比 (%)")
  ax.set_ylim(0, 115)
  ax.set_xticks(x)
  ax.set_xticklabels(x_labels, fontsize=8.5)
  ax.grid(axis="y", linestyle="--", alpha=0.35)

  ax2 = ax.twinx()
  ax2.plot(x, p6_zmp, "o--", color="#B45309", linewidth=1.4, markersize=5, label="P6 最小 ZMP 裕度 (cm)")
  ax2.plot(x, p7_zmp, "D-", color="#059669", linewidth=1.8, markersize=5.5, label="P7 最小 ZMP 裕度 (cm)")
  ax2.set_ylabel("动态 ZMP 最小防倾覆裕度 (cm)", color="#059669")
  ax2.set_ylim(0, 24)
  ax.set_title("(D) 动力学安全裕度：19 轴峰值力矩占比与动态 ZMP 裕度（零发散）", fontsize=11.5, fontweight="bold")

  h1, l1 = ax.get_legend_handles_labels()
  h2, l2 = ax2.get_legend_handles_labels()
  ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.0, ncol=2, frameon=True)

  fig.tight_layout(rect=[0, 0, 1, 0.955])
  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png, dpi=160)
  plt.close(fig)


def plot_safety_fallback(summary: dict, traces_path: Path, out_png: Path) -> None:
  _setup_cjk()
  tr = np.load(traces_path)
  t = tr["t"]
  sg = summary["safety_guard_fault_injection"]

  fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8), dpi=160)
  fig.patch.set_facecolor("#FFFFFF")
  fig.suptitle(
    "Unit00 V2.2 P7 真机安全护栏闭环故障注入实测（原生 MuJoCo NoSlip=1 · 无扰平滑降级 vs 无保护硬切）",
    fontsize=14.5,
    fontweight="bold",
    y=0.98,
  )

  # --- Panel A: F1 (t=5.0s NaN Obs) Alpha Ramp & Residual Norm ---
  ax = axes[0, 0]
  m1 = (t >= 4.6) & (t <= 5.8)
  ax.plot(t[m1], tr["f1_b_alpha"][m1], color="#0284C7", linewidth=2.4, label="护栏混合系数 α (1 → 0 余弦平滑)")
  ax.axvline(5.0, color="#DC2626", linestyle="--", linewidth=1.4, label="t=5.00 s 注入 NaN 观测")
  ax.axvspan(5.0, 5.25, color="#FEF3C7", alpha=0.55, label="无扰降级窗口 (0.25 s)")
  ax.set_ylabel("残差权重 α", color="#0284C7")
  ax.set_ylim(-0.08, 1.15)
  ax.set_xlabel("时间 (s)")
  ax.grid(True, linestyle="--", alpha=0.35)

  ax2 = ax.twinx()
  ax2.plot(t[m1], tr["f1_b_dqnorm"][m1] * 1000.0, color="#059669", linewidth=1.8, linestyle="-.", label="||Δq_RL|| 残差范数 (mrad)")
  ax2.set_ylabel("||Δq_RL|| (mrad)", color="#059669")
  ax.set_title("(A) F1 制动期 NaN 观测注入：C¹ 无扰降级斜坡与残差平滑退零", fontsize=11.2, fontweight="bold")
  h1, l1 = ax.get_legend_handles_labels()
  h2, l2 = ax2.get_legend_handles_labels()
  ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.3, frameon=True)

  # --- Panel B: F1 Single-Step Torque Discontinuity (Bumpless vs Hard-Cut) ---
  ax = axes[0, 1]
  ax.plot(
    t[m1],
    tr["f1_h_dtau_pct"][m1],
    color="#EF4444",
    linewidth=1.7,
    alpha=0.9,
    label=f"无保护硬切 0 s (峰值 Δτ={sg['F1_nan_obs_hardcut']['max_dtau_pct_in_window']:.1f}%)",
  )
  ax.plot(
    t[m1],
    tr["f1_b_dtau_pct"][m1],
    color="#0284C7",
    linewidth=2.2,
    label=f"护栏无扰降级 0.25 s (峰值 Δτ={sg['F1_nan_obs_bumpless']['max_dtau_pct_in_window']:.1f}%)",
  )
  ax.axvline(5.0, color="#DC2626", linestyle="--", linewidth=1.2)
  ax.set_title("(B) F1 单拍力矩跳变对比：消除硬切力矩冲击尖峰", fontsize=11.2, fontweight="bold")
  ax.set_xlabel("时间 (s)")
  ax.set_ylabel("单拍最大力矩跳变 max|Δτ/τ_lim| (%)")
  ax.grid(True, linestyle="--", alpha=0.35)
  ax.legend(loc="upper right", fontsize=8.8, frameon=True)

  # --- Panel C: F2 (t=6.2s Peak Braking Reversal Sensor Timeout > 80ms) ---
  ax = axes[1, 0]
  m2 = (t >= 5.8) & (t <= 7.4)
  ax.plot(t[m2], tr["f2_b_pos_l"][m2], color="#0284C7", linewidth=2.0, label="左法兰局部误差 (mm)")
  ax.plot(t[m2], tr["f2_b_pos_r"][m2], color="#7C3AED", linewidth=2.0, linestyle="--", label="右法兰局部误差 (mm)")
  ax.axvline(6.2, color="#DC2626", linestyle="--", linewidth=1.4, label="t=6.20 s 断帧超时 (>80 ms)")
  ax.axvspan(6.2, 6.45, color="#FEF3C7", alpha=0.5, label="平滑切至纯 PD (0.25 s)")
  ax2 = ax.twinx()
  ax2.plot(t[m2], tr["f2_b_dtau_pct"][m2], color="#10B981", linewidth=1.3, alpha=0.75, label="无扰降级单拍 Δτ (%)")
  ax2.plot(t[m2], tr["f2_h_dtau_pct"][m2], color="#F97316", linewidth=1.1, alpha=0.65, linestyle=":", label="硬切对照 Δτ (%)")
  ax2.set_ylabel("单拍 Δτ/τ_lim (%)", color="#059669")
  ax.set_title("(C) F2 急刹反转峰值期断帧超时 (>80 ms)：平稳过渡至纯 PD 零发散", fontsize=11.2, fontweight="bold")
  ax.set_xlabel("时间 (s)")
  ax.set_ylabel("双裸法兰局部位置误差 (mm)")
  ax.grid(True, linestyle="--", alpha=0.35)
  h1, l1 = ax.get_legend_handles_labels()
  h2, l2 = ax2.get_legend_handles_labels()
  ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True)

  # --- Panel D: F3 (t=10.5s Policy Spike -> PD Fallback, t=14.0s E-Stop Hold) ---
  ax = axes[1, 1]
  m3 = (t >= 10.0) & (t <= 17.5)
  leg_labels = ("ankle 踝", "knee 膝", "hip_pitch 髋俯仰", "hip_roll 髋横滚", "waist 腰")
  leg_cols = ("#0284C7", "#059669", "#D97706", "#7C3AED", "#EC4899")
  leg_deg = tr["f3_b_leg_deg"]
  for j in range(5):
    ax.plot(t[m3], leg_deg[m3, j], color=leg_cols[j], linewidth=1.8, label=leg_labels[j])
  ax.axvline(10.5, color="#F59E0B", linestyle="--", linewidth=1.4, label="t=10.5 s 策略异常 → 纯 PD")
  ax.axvline(14.0, color="#DC2626", linestyle="-.", linewidth=1.6, label="t=14.0 s E-Stop 锁姿")
  sag = sg["F3_spike_estop_bumpless"]["estop_leg_sag_max_deg"]
  ax.text(
    14.2,
    float(np.max(leg_deg[m3])) * 0.85,
    f"E-Stop 保持 (hold_kp=2200..900)\n腿部最大下沉: {sag:.3f}° (零塌陷)",
    fontsize=8.8,
    fontweight="bold",
    color="#B91C1C",
    bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"},
  )
  ax.set_title("(D) F3 策略跳变降级 + E-Stop 原地锁姿保持（对齐 HAL hold_kp/kd）", fontsize=11.2, fontweight="bold")
  ax.set_xlabel("时间 (s)")
  ax.set_ylabel("下肢/躯干 5 轴关节角 (°)")
  ax.grid(True, linestyle="--", alpha=0.35)
  ax.legend(loc="lower left", fontsize=8.0, ncol=2, frameon=True)

  fig.tight_layout(rect=[0, 0, 1, 0.955])
  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png, dpi=160)
  plt.close(fig)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--p7-dir", type=Path, default=Path("docs/benchmarks/unit00_p7"))
  args = ap.parse_args()

  summary = json.loads((args.p7_dir / "stress_matrix_summary.json").read_text(encoding="utf-8"))
  plot_stress_matrix(summary, args.p7_dir / "p7_stress_matrix.png")
  plot_safety_fallback(
    summary,
    args.p7_dir / "safety_fallback_traces.npz",
    args.p7_dir / "p7_safety_fallback.png",
  )
  print(
    f"[Plot] Wrote {args.p7_dir / 'p7_stress_matrix.png'} and "
    f"{args.p7_dir / 'p7_safety_fallback.png'}"
  )


if __name__ == "__main__":
  main()
