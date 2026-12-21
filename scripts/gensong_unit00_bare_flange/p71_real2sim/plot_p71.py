"""Generate P7 vs P7.1 Real2Sim comparison charts (native MuJoCo dual-env & stress matrix).

Outputs:
  - ``docs/benchmarks/unit00_p71/p71_real2sim_comparison.png``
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
  "S_REAL_SYSID": "S_REAL_SYSID\n真机摩擦/阻尼",
  "S_REAL_STRESS": "S_REAL_STRESS\n真机+8ms+噪声+0.5kg",
  "S_REAL_MARGIN15": "S_REAL_MARGIN15\n真机×1.15+6ms",
  "S6_p7_cocktail": "S6 原P7组合\nCocktail",
}


def plot_p71_comparison(summary: dict, out_png: Path) -> None:
  _setup_cjk()
  keys = [s["key"] for s in summary["scenarios"]]
  x_labels = [SHORT_LABELS.get(k, k) for k in keys]
  x = np.arange(len(keys))
  w = 0.25

  fix = summary["official_181s_fixed"]
  mob = summary["mobile_20s"]

  c_pd = "#94A3B8"
  c_p7 = "#F59E0B"
  c_p71 = "#0284C7"

  fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.4), dpi=160)
  fig.patch.set_facecolor("#FFFFFF")
  fig.suptitle(
    "Unit-00 (bot001) P7.1 Real2Sim 微调双环境与压力矩阵对比（原生 MuJoCo NoSlip=1 · 纯 PD vs P7 原版 vs P7.1 微调）",
    fontsize=14.2,
    fontweight="bold",
    y=0.98,
  )

  # --- Panel A: 181.5s Fixed-Base COMBO 3D RMSE & HOLD RMSE ---
  ax = axes[0, 0]
  pd_c = [fix[k]["pd"]["combo_mean_3d_rmse_mm"] for k in keys]
  p7_c = [fix[k]["p7"]["combo_mean_3d_rmse_mm"] for k in keys]
  p71_c = [fix[k]["p71"]["combo_mean_3d_rmse_mm"] for k in keys]

  ax.bar(x - w, pd_c, width=w, label="纯 PD (COMBO)", color=c_pd, edgecolor="#475569", linewidth=0.6)
  ax.bar(x, p7_c, width=w, label="P7 原版 (COMBO)", color=c_p7, edgecolor="#92400E", linewidth=0.6)
  ax.bar(x + w, p71_c, width=w, label="P7.1 微调 (COMBO)", color=c_p71, edgecolor="#075985", linewidth=0.6)
  ax.axhline(1.0, color="#059669", linestyle="--", linewidth=1.3, label="1.0 mm 亚毫米目标线")
  ax.axhline(2.53, color="#DC2626", linestyle=":", linewidth=1.4, label="真机 WBC 参考 (2.53 mm)")

  ymax_a = max(max(pd_c), max(p7_c), max(p71_c), 3.0) * 1.22
  for i in range(len(keys)):
    ax.text(x[i] - w, pd_c[i] + ymax_a * 0.012, f"{pd_c[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color="#475569")
    ax.text(x[i], p7_c[i] + ymax_a * 0.012, f"{p7_c[i]:.2f}", ha="center", va="bottom", fontsize=7.8, color="#B45309")
    ax.text(x[i] + w, p71_c[i] + ymax_a * 0.012, f"{p71_c[i]:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0369A1")
  ax.set_title("(A) 固定基座 181.5 s 官方四段：COMBO 3D RMSE (mm，越低越好)", fontsize=11.3, fontweight="bold")
  ax.set_ylabel("COMBO 3D RMSE (mm)")
  ax.set_xticks(x)
  ax.set_xticklabels(x_labels, fontsize=8.4)
  ax.set_ylim(0, ymax_a)
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(loc="upper left", fontsize=8.2, ncol=2, frameon=True)

  # --- Panel B: 181.5s SINE 500 Hz Phase Lag (ms) ---
  ax = axes[0, 1]
  pd_l = [fix[k]["pd"]["sine_mean_lag_ms"] for k in keys]
  p7_l = [fix[k]["p7"]["sine_mean_lag_ms"] for k in keys]
  p71_l = [fix[k]["p71"]["sine_mean_lag_ms"] for k in keys]

  ax.bar(x - w, pd_l, width=w, label="纯 PD", color=c_pd, edgecolor="#475569", linewidth=0.6)
  ax.bar(x, p7_l, width=w, label="P7 原版", color=c_p7, edgecolor="#92400E", linewidth=0.6)
  ax.bar(x + w, p71_l, width=w, label="P7.1 微调", color=c_p71, edgecolor="#075985", linewidth=0.6)
  ax.axhline(0.0, color="#334155", linewidth=0.8)

  ymin_b = min(min(pd_l), min(p7_l), min(p71_l), 0.0) - 4.0
  ymax_b = max(max(pd_l), max(p7_l), max(p71_l), 10.0) * 1.24
  span_b = ymax_b - ymin_b
  for i in range(len(keys)):
    ax.text(x[i] - w, pd_l[i] + span_b * 0.015, f"{pd_l[i]:+.1f}", ha="center", va="bottom", fontsize=7.5, color="#475569")
    ax.text(x[i], p7_l[i] + span_b * 0.015, f"{p7_l[i]:+.1f}", ha="center", va="bottom", fontsize=7.8, color="#B45309")
    va_71 = "bottom" if p71_l[i] >= 0 else "top"
    off_71 = span_b * 0.015 if p71_l[i] >= 0 else -span_b * 0.015
    ax.text(x[i] + w, p71_l[i] + off_71, f"{p71_l[i]:+.1f}", ha="center", va=va_71, fontsize=8.0, fontweight="bold", color="#0369A1")
  ax.set_title("(B) 官方 181.5 s SINE 三轴均值相位滞后 (500 Hz 谐波相移，ms，越接近 0 越好)", fontsize=11.3, fontweight="bold")
  ax.set_ylabel("相位滞后 lag (ms)")
  ax.set_xticks(x)
  ax.set_xticklabels(x_labels, fontsize=8.4)
  ax.set_ylim(ymin_b, ymax_b)
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(loc="upper left", fontsize=8.5, frameon=True)

  # --- Panel C: 20s Mobile 11A Dual-Flange Local RMSE (mm) ---
  ax = axes[1, 0]
  pd_m = [mob[k]["pd"]["flange_mean_rmse_mm"] for k in keys]
  p7_m = [mob[k]["p7"]["flange_mean_rmse_mm"] for k in keys]
  p71_m = [mob[k]["p71"]["flange_mean_rmse_mm"] for k in keys]

  ax.bar(x - w, pd_m, width=w, label="纯 PD", color=c_pd, edgecolor="#475569", linewidth=0.6)
  ax.bar(x, p7_m, width=w, label="P7 原版", color=c_p7, edgecolor="#92400E", linewidth=0.6)
  ax.bar(x + w, p71_m, width=w, label="P7.1 微调", color=c_p71, edgecolor="#075985", linewidth=0.6)

  ymax_c = max(max(pd_m), max(p7_m), max(p71_m)) * 1.22
  for i in range(len(keys)):
    ax.text(x[i] - w, pd_m[i] + ymax_c * 0.012, f"{pd_m[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color="#475569")
    ax.text(x[i], p7_m[i] + ymax_c * 0.012, f"{p7_m[i]:.2f}", ha="center", va="bottom", fontsize=7.8, color="#B45309")
    ax.text(x[i] + w, p71_m[i] + ymax_c * 0.012, f"{p71_m[i]:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0369A1")
  ax.set_title("(C) 移动 11A (20 s)：双裸法兰局部位置均值 RMSE (mm，越低越好)", fontsize=11.3, fontweight="bold")
  ax.set_ylabel("双法兰局部位置 RMSE (mm)")
  ax.set_xticks(x)
  ax.set_xticklabels(x_labels, fontsize=8.4)
  ax.set_ylim(0, ymax_c)
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(loc="upper left", fontsize=8.5, frameon=True)

  # --- Panel D: Peak Torque Margin (%) across Fixed & Mobile ---
  ax = axes[1, 1]
  w2 = 0.19
  p7_tf = [fix[k]["p7"]["peak_tau_pct"] for k in keys]
  p71_tf = [fix[k]["p71"]["peak_tau_pct"] for k in keys]
  p7_tm = [mob[k]["p7"]["peak_tau_pct"] for k in keys]
  p71_tm = [mob[k]["p71"]["peak_tau_pct"] for k in keys]

  ax.bar(x - 1.5 * w2, p7_tf, width=w2, color="#F59E0B", alpha=0.85, label="P7 固定峰值 (%)")
  ax.bar(x - 0.5 * w2, p71_tf, width=w2, color="#0284C7", alpha=0.92, label="P7.1 固定峰值 (%)")
  ax.bar(x + 0.5 * w2, p7_tm, width=w2, color="#FCD34D", edgecolor="#B45309", linewidth=0.6, label="P7 移动峰值 (%)")
  ax.bar(x + 1.5 * w2, p71_tm, width=w2, color="#38BDF8", edgecolor="#0369A1", linewidth=0.6, label="P7.1 移动峰值 (%)")
  ax.axhline(85.0, color="#DC2626", linestyle="--", linewidth=1.4, label="85% 门禁红线")
  ax.axhline(98.0, color="#7F1D1D", linestyle=":", linewidth=1.1, label="98% 硬件保护上限")

  for i in range(len(keys)):
    ax.text(x[i] - 0.5 * w2, p71_tf[i] + 1.5, f"{p71_tf[i]:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0369A1")
    ax.text(x[i] + 1.5 * w2, p71_tm[i] + 1.5, f"{p71_tm[i]:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0284C7")

  ax.set_title("(D) 19 轴峰值力矩安全裕度对比（对齐部署 78% 运行包络 + 98% 硬件保护，均 <85%）", fontsize=11.0, fontweight="bold")
  ax.set_ylabel("峰值力矩占比 max|τ/τ_lim| (%)")
  ax.set_xticks(x)
  ax.set_xticklabels(x_labels, fontsize=8.4)
  ax.set_ylim(0, 118)
  ax.grid(axis="y", linestyle="--", alpha=0.35)
  ax.legend(loc="upper right", fontsize=7.8, ncol=2, frameon=True)

  fig.tight_layout(rect=[0, 0, 1, 0.955])
  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png, dpi=160)
  plt.close(fig)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--summary",
    type=Path,
    default=Path("docs/benchmarks/unit00_p71/p71_comparison_summary.json"),
  )
  ap.add_argument(
    "--out-png",
    type=Path,
    default=Path("docs/benchmarks/unit00_p71/p71_real2sim_comparison.png"),
  )
  args = ap.parse_args()
  summary = json.loads(args.summary.read_text(encoding="utf-8"))
  plot_p71_comparison(summary, args.out_png)
  print(f"[Plot] Wrote {args.out_png}")


if __name__ == "__main__":
  main()
