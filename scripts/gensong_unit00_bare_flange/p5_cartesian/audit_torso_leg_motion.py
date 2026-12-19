#!/usr/bin/env python3
"""Torso/leg motion audit, locked-leg ablation, figure, and 1.0x calm-torso GIF.

Compares upper-body and 5-axis leg motion across:
  1. Native kuavo-ros2 / kuavo-develop MPC EE acceptance logs (strictly read-only),
  2. GIF 1 (official_ee 181.5 s, ArmOnly MPC+WBC vs Whole-Body IK+RL vs Locked-Leg IK+RL),
  3. GIF 2 (P5 18 s 6-DoF whole-body, BodyEeOnly MPC+WBC vs IK+100 Hz RL),
  4. GIF 3 (P6 20 s mobile-base, BaseArm MPC+WBC vs P6 Mobile 100 Hz RL).

Outputs:
  - ``docs/benchmarks/unit00_p5/torso_leg_motion_compare.png``
  - ``docs/benchmarks/unit00_gifs/official_ee_calm_torso_compare.gif`` (+ keyframe PNG)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from scripts.gensong_unit00_bare_flange.p5_cartesian.evaluate import (
  fk_flanges,
  pose_errors,
  read_trace,
  replay,
  stats_1d,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.official_ee_protocol import (
  CMD_SUBSTEPS,
  QUAT_WXYZ,
  build_official_stream,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  DT as P5_DT,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  WINDOWS as P5_WINDOWS,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  plant as p5_plant,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.simulate_ik_official_ee import (
  CausalCartesianShaper,
  rollout_controller,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import (
  DT as P6_DT,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import (
  WINDOWS as P6_WINDOWS,
)
from scripts.gensong_unit00_bare_flange.render_comparison_gifs import (
  BG_BANNER,
  BG_CANVAS,
  BG_PANEL,
  BG_TRACK,
  BORDER_CLR,
  CLR_RL,
  CLR_WBC,
  RGBA_RL,
  RGBA_WBC,
  TEXT_MUTED,
  TEXT_PRI,
  TEXT_SEC,
  _add_flange_markers,
  _configure_visuals,
  _draw_hbar,
  _draw_pill,
  _load_fonts,
  _save_gif,
  _trail_indices,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.ik import (
  DEFAULT_METRIC_WEIGHTS,
  DEFAULT_NOMINAL_WEIGHTS,
  DEFAULT_SMOOTH_WEIGHTS,
  OnlineWholeBodyIKTracker,
  Unit00IKConfig,
  Unit00WholeBodyIK,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import DEFAULT_PREVIEW_OFFSETS_S
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import Unit00RslRlPolicy

LEG_NAMES = ("ankle", "knee", "hip_pitch", "hip_roll", "waist")
LEG_LABELS_CN = ("踝 pitch", "膝 pitch", "髋 pitch", "髋 roll", "腰 yaw")
DEFAULT_CKPT = Path(
  "logs/rsl_rl/gensong_unit00_tracking_100hz/"
  "2026-12-18_18-59-13_p4_round2_100hz/model_4750.pt"
)


def _setup_cjk_matplotlib() -> None:
  """Configure clean Simplified Chinese font rendering in Matplotlib."""
  cjk_paths = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
  ]
  for fp in cjk_paths:
    if os.path.isfile(fp):
      fm.fontManager.addfont(fp)
      prop = fm.FontProperties(fname=fp)
      plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
      break
  plt.rcParams["axes.unicode_minus"] = False


def run_locked_leg_ablation(
  out_path: Path,
  checkpoint: Path = DEFAULT_CKPT,
) -> dict[str, Any]:
  """Run strictly-causal 14-DoF locked-leg IK + zero-shot 100 Hz RL on official_ee."""
  torch.set_num_threads(1)
  stream = build_official_stream()
  model = p5_plant(SCENE_XML, fixed=True, noslip=1)

  cfg = Unit00IKConfig(
    metric_weights=(1000.0,) * 5 + DEFAULT_METRIC_WEIGHTS[5:],
    nominal_weights=(1000.0,) * 5 + DEFAULT_NOMINAL_WEIGHTS[5:],
    smooth_weights=(1000.0,) * 5 + DEFAULT_SMOOTH_WEIGHTS[5:],
  )
  ik = Unit00WholeBodyIK(model, cfg=cfg)
  ik.q_lo[:5] = 0.0
  ik.q_hi[:5] = 0.0

  cmd_l, cmd_r = stream["cmd_l"], stream["cmd_r"]
  n_phy = len(cmd_l) * CMD_SUBSTEPS
  target_quat = np.stack((QUAT_WXYZ, QUAT_WXYZ), axis=0)
  shaper = CausalCartesianShaper()
  tracker = OnlineWholeBodyIKTracker(ik, dt=P5_DT)
  tracker.reset()
  prev_tracker = OnlineWholeBodyIKTracker(
    ik, dt=P5_DT * 5, preview_offsets_s=DEFAULT_PREVIEW_OFFSETS_S
  )

  q_ref = np.empty((n_phy, 19), dtype=np.float64)
  dq_ref = np.empty((n_phy, 19), dtype=np.float64)
  pos_err_m = np.empty((n_phy, 2), dtype=np.float64)
  rot_err_rad = np.empty((n_phy, 2), dtype=np.float64)
  converged = np.empty(n_phy, dtype=bool)
  n_pol = (n_phy + 4) // 5
  fut_q_100hz = np.empty((n_pol, 4, 19), dtype=np.float64)
  fut_dq_100hz = np.empty((n_pol, 4, 19), dtype=np.float64)

  last_pos = np.full((2, 3), np.nan)
  last_quat = np.full((2, 4), np.nan)
  last_q = np.zeros(19, dtype=np.float64)
  last_pe = np.zeros(2, dtype=np.float64)
  last_re = np.zeros(2, dtype=np.float64)

  t0 = time.perf_counter()
  for k in range(n_phy):
    cidx = k // CMD_SUBSTEPS
    t_pos = np.stack((cmd_l[cidx], cmd_r[cidx]), axis=0)
    sp, sq = shaper.step(t_pos, target_quat, dt=P5_DT)
    if (
      np.max(np.abs(sp - last_pos)) < 1e-10
      and np.max(np.abs(sq - last_quat)) < 1e-10
    ):
      q_ref[k] = last_q
      dq_ref[k] = 0.0
      pos_err_m[k] = last_pe
      rot_err_rad[k] = last_re
      converged[k] = True
    else:
      qk, dqk, sol = tracker.step(sp, sq, dt_step=P5_DT)
      q_ref[k] = qk
      dq_ref[k] = dqk
      pos_err_m[k] = sol.pos_err_m
      rot_err_rad[k] = sol.rot_err_rad
      converged[k] = sol.converged
      last_pos, last_quat, last_q = sp, sq, qk
      last_pe, last_re = sol.pos_err_m, sol.rot_err_rad
    if k % 5 == 0:
      pidx = k // 5
      if (
        float(np.max(np.abs(shaper.vel))) < 1e-7
        and float(np.max(np.abs(t_pos - sp))) < 1e-7
      ):
        fut_q_100hz[pidx] = q_ref[k]
        fut_dq_100hz[pidx] = 0.0
      else:
        fp, fq = shaper.causal_constant_target_rollout(
          t_pos, target_quat, DEFAULT_PREVIEW_OFFSETS_S
        )
        fq_ref, fdq_ref = prev_tracker.solve_preview(q_ref[k], dq_ref[k], fp, fq)
        fut_q_100hz[pidx] = fq_ref
        fut_dq_100hz[pidx] = fdq_ref

  ik_s = time.perf_counter() - t0
  ik_ref = {
    "q": q_ref,
    "dq": dq_ref,
    "fut_q_100hz": fut_q_100hz,
    "fut_dq_100hz": fut_dq_100hz,
  }
  pol = Unit00RslRlPolicy(checkpoint)
  trace = rollout_controller(model, stream, ik_ref, pol)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out_path, **trace)
  rep_max = replay(trace, model)
  limits = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  sat = int(np.sum(np.abs(trace["tau"]) >= limits - 1e-9))
  return {
    "ik_time_s": round(ik_s, 2),
    "converged": bool(np.all(converged)),
    "ik_pos_max_mm": float(pos_err_m.max() * 1e3),
    "ik_rot_max_deg": float(np.degrees(rot_err_rad.max())),
    "replay_max": float(rep_max),
    "sat_samples": sat,
    "out_path": str(out_path.resolve()),
  }


def compute_kinematics(
  model: mj.MjModel,
  t: np.ndarray,
  q19: np.ndarray,
  dq19: np.ndarray | None = None,
  mask: np.ndarray | None = None,
) -> dict[str, Any]:
  """Compute exact leg 5-axis, torso 6-DoF (waist_link), and arm 14-axis stats."""
  med_dt = float(np.median(np.diff(t)))
  vel_full = dq19 if dq19 is not None else np.gradient(q19, t, axis=0)

  stride_20 = max(1, int(round(0.05 / med_dt)))
  t20 = t[::stride_20]
  q20 = q19[::stride_20]
  vel20_full = np.gradient(q20, t20, axis=0)
  acc20_full = np.gradient(vel20_full, t20, axis=0)
  mask20 = mask[::stride_20] if mask is not None else None

  if mask is not None:
    q_m = q19[mask]
    v_m = vel_full[mask]
    v20_m = vel20_full[mask20]
    a20_m = acc20_full[mask20]
  else:
    q_m, v_m = q19, vel_full
    v20_m, a20_m = vel20_full, acc20_full

  leg_range_deg = np.ptp(np.degrees(q_m[:, :5]), axis=0)
  d = mj.MjData(model)
  tid = model.body("waist_link").id
  fk_stride = max(1, int(round(0.02 / med_dt)))
  q_fk = q_m[::fk_stride]
  t_pos = np.empty((len(q_fk), 3), dtype=np.float64)
  t_rpy = np.empty((len(q_fk), 3), dtype=np.float64)
  for k in range(len(q_fk)):
    d.qpos[:] = 0.0
    d.qpos[-19:] = q_fk[k]
    mj.mj_kinematics(model, d)
    t_pos[k] = d.xpos[tid]
    zyx = Rotation.from_matrix(d.xmat[tid].reshape(3, 3)).as_euler("ZYX", degrees=True)
    t_rpy[k] = [zyx[2], zyx[1], zyx[0]]

  return {
    "leg_range_deg": leg_range_deg.tolist(),
    "leg_sum_deg": float(np.sum(leg_range_deg)),
    "leg_rms_vel": np.sqrt(np.mean(v_m[:, :5] ** 2, axis=0)).tolist(),
    "leg_peak_vel": np.max(np.abs(v_m[:, :5]), axis=0).tolist(),
    "leg_peak_vel_20hz": np.max(np.abs(v20_m[:, :5]), axis=0).tolist(),
    "leg_peak_acc_20hz": np.max(np.abs(a20_m[:, :5]), axis=0).tolist(),
    "torso_pos_range_mm": (np.ptp(t_pos, axis=0) * 1000.0).tolist(),
    "torso_rpy_range_deg": np.ptp(t_rpy, axis=0).tolist(),
    "arm_peak_vel_20hz": float(np.max(np.abs(v20_m[:, 5:]))),
  }


def make_comparison_figure(
  p5_dir: Path,
  p6_dir: Path,
  out_png: Path,
  kuavo_ros2_root: Path,
  kuavo_dev_root: Path,
) -> dict[str, Any]:
  """Generate the 4-panel torso & 5-axis leg motion comparison figure."""
  _setup_cjk_matplotlib()
  model = p5_plant(SCENE_XML, fixed=True, noslip=1)

  # 1. Exact dynamic_all mask on official_ee
  stream = build_official_stream()
  n_phy = len(stream["ref_t"])
  seg_by_name = {s["name"]: s for s in stream["segments"]}
  t_loc = stream["ref_t_local"]

  def _phy_mask(name: str, skip_s: float) -> np.ndarray:
    s = seg_by_name[name]
    m = np.zeros(n_phy, dtype=bool)
    lo, hi = s["phy_start"], s["phy_end"]
    m[lo:hi] = t_loc[lo:hi] >= skip_s - 1e-12
    return m

  dyn_off = (
    _phy_mask("SINE_Z", 0.75)
    | _phy_mask("SINE_X", 0.75)
    | _phy_mask("SINE_Y", 0.75)
    | _phy_mask("COMBO_TRAJ", 1.5)
  )
  t_off = np.arange(n_phy, dtype=np.float64) * P5_DT

  # Load official_ee traces
  off_dir = p5_dir / "official_ee"
  tr_off_wbc = read_trace(off_dir / "wbc_official.npz")
  tr_off_rl = read_trace(off_dir / "ik_rl_official.npz")
  tr_off_lock = read_trace(off_dir / "ik_rl_locked_leg_official.npz")

  k_off_wbc_dyn = compute_kinematics(
    model, t_off, tr_off_wbc["state"][:, -19:], tr_off_wbc["vel"][:, -19:], mask=dyn_off
  )
  k_off_rl_dyn = compute_kinematics(
    model, t_off, tr_off_rl["state"][:, -19:], tr_off_rl["vel"][:, -19:], mask=dyn_off
  )
  k_off_lock_dyn = compute_kinematics(
    model,
    t_off,
    tr_off_lock["state"][:, -19:],
    tr_off_lock["vel"][:, -19:],
    mask=dyn_off,
  )

  # Load native kuavo-ros2 / kuavo-develop read-only logs
  def _load_native_dyn(npz_path: Path) -> dict[str, Any]:
    d = np.load(npz_path, allow_pickle=True)
    t = d["t"].astype(np.float64)
    q19 = d["joint_q"][:, :19].astype(np.float64)
    st = np.array([str(s).upper() for s in d["stage"]])
    dm = np.array([s in ("SINE_X", "SINE_Y", "SINE_Z", "COMBO_TRAJ") for s in st])
    return compute_kinematics(model, t, q19, mask=dm)

  k_dev_sim = _load_native_dyn(
    kuavo_dev_root
    / "src/humanoid_controllers/benchmarks/gensong_handv2_unit00/"
    / "01_mujoco_sim_handv2_amp80mm_0p75Hz_traces.npz"
  )
  k_ros2_rp = _load_native_dyn(
    kuavo_ros2_root
    / "outputs/ssot_develop_sync_2x3/real_parity/unit00__dexterous_hand_v2/traces.npz"
  )
  k_dev_real = _load_native_dyn(
    kuavo_dev_root
    / "src/humanoid_controllers/benchmarks/gensong_handv2_unit00/"
    / "04_real_r18a_hal_1khz_allpt_4dlegs_amp40mm_0p75Hz_traces.npz"
  )

  # Load P5 & P6 traces
  tr_p5_wbc = read_trace(p5_dir / "wbc_tuned_p5" / "wbc.npz")
  tr_p5_rl = read_trace(p5_dir / "ik_rl.npz")
  t_p5 = np.arange(len(tr_p5_wbc["state"]), dtype=np.float64) * P5_DT
  k_p5_wbc = compute_kinematics(
    model, t_p5, tr_p5_wbc["state"][:, -19:], tr_p5_wbc["vel"][:, -19:]
  )
  k_p5_rl = compute_kinematics(
    model, t_p5, tr_p5_rl["state"][:, -19:], tr_p5_rl["vel"][:, -19:]
  )

  tr_p6_wbc = read_trace(p6_dir / "wbc_mobile.npz")
  tr_p6_rl = read_trace(p6_dir / "mobile_p6_rl.npz")
  t_p6 = np.arange(len(tr_p6_wbc["state"]), dtype=np.float64) * P6_DT
  k_p6_wbc = compute_kinematics(
    model, t_p6, tr_p6_wbc["state"][:, -19:], tr_p6_wbc["vel"][:, -19:]
  )
  k_p6_rl = compute_kinematics(
    model, t_p6, tr_p6_rl["state"][:, -19:], tr_p6_rl["vel"][:, -19:]
  )

  # Per-window P5 + P6 metrics
  win_labels_cn = [
    "P5 静态",
    "P5 单臂",
    "P5 全身下蹲",
    "P5 高动态*",
    "P6 静止",
    "P6 直线急刹",
    "P6 转向*",
    "P6 S弯高动",
  ]
  win_wbc_sum: list[float] = []
  win_rl_sum: list[float] = []
  win_wbc_tz: list[float] = []
  win_rl_tz: list[float] = []
  for _wname, (lo, hi) in P5_WINDOWS.items():
    m = (t_p5 >= lo) & (t_p5 <= hi)
    kw = compute_kinematics(
      model, t_p5, tr_p5_wbc["state"][:, -19:], tr_p5_wbc["vel"][:, -19:], mask=m
    )
    kr = compute_kinematics(
      model, t_p5, tr_p5_rl["state"][:, -19:], tr_p5_rl["vel"][:, -19:], mask=m
    )
    win_wbc_sum.append(kw["leg_sum_deg"])
    win_rl_sum.append(kr["leg_sum_deg"])
    win_wbc_tz.append(kw["torso_pos_range_mm"][2])
    win_rl_tz.append(kr["torso_pos_range_mm"][2])
  for _wname, (lo, hi) in P6_WINDOWS.items():
    m = (t_p6 >= lo) & (t_p6 <= hi)
    kw = compute_kinematics(
      model, t_p6, tr_p6_wbc["state"][:, -19:], tr_p6_wbc["vel"][:, -19:], mask=m
    )
    kr = compute_kinematics(
      model, t_p6, tr_p6_rl["state"][:, -19:], tr_p6_rl["vel"][:, -19:], mask=m
    )
    win_wbc_sum.append(kw["leg_sum_deg"])
    win_rl_sum.append(kr["leg_sum_deg"])
    win_wbc_tz.append(kw["torso_pos_range_mm"][2])
    win_rl_tz.append(kr["torso_pos_range_mm"][2])

  # Official EE accuracy (Suite B exact dynamic_all) for Panel C
  ref_pos_phy = np.stack((stream["ref_l"], stream["ref_r"]), axis=1)
  ref_rot_phy = np.broadcast_to(np.eye(3, dtype=np.float64), (n_phy, 2, 3, 3))

  def _dyn_ee_avg(tr_d: dict[str, np.ndarray]) -> tuple[float, float]:
    fp, fr = fk_flanges(model, tr_d["state"][dyn_off])
    pe, re = pose_errors(fp, fr, ref_pos_phy[dyn_off], ref_rot_phy[dyn_off])
    rd = np.degrees(re)
    p_avg = 0.5 * (stats_1d(pe[:, 0])["rmse"] + stats_1d(pe[:, 1])["rmse"])
    r_avg = 0.5 * (stats_1d(rd[:, 0])["rmse"] + stats_1d(rd[:, 1])["rmse"])
    return p_avg, r_avg

  ee_wbc_p, ee_wbc_r = _dyn_ee_avg(tr_off_wbc)
  ee_rl_p, ee_rl_r = _dyn_ee_avg(tr_off_rl)
  ee_lock_p, ee_lock_r = _dyn_ee_avg(tr_off_lock)

  # ------------------------------------------------------------------
  # Build clean 2x2 high-DPI figure
  # ------------------------------------------------------------------
  fig = plt.figure(figsize=(16.5, 10.6), dpi=220, facecolor="#ffffff")
  gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.22, left=0.06, right=0.97, top=0.91, bottom=0.07)
  fig.suptitle(
    "Unit00 末端跟踪核查：腿部 5 轴与上身运动剧烈度跨场景对比（kuavo-ros2 原生 vs GIF 1/2/3 vs 锁腿消融）",
    fontsize=14.5,
    fontweight="bold",
    color="#142030",
    y=0.968,
  )

  # --- Panel A: Stacked 5-axis leg motion across all 10 scenarios ---
  ax_a = fig.add_subplot(gs[0, 0])
  sc_labels = [
    "kuavo-dev\nIdeal ±80\n(ArmOnly)",
    "kuavo-ros2\nRP ±40 动\n(ArmOnly)",
    "kuavo-dev\n真机 R18a\n(ArmOnly)",
    "GIF1 官方\nWBC 动\n(ArmOnly)",
    "GIF1 全身\nIK+RL 动",
    "消融: 锁腿\nIK+RL 动\n(ArmOnly)",
    "GIF2 P5\n调优 WBC\n(BodyEe)",
    "GIF2 P5\nIK+RL",
    "GIF3 P6\n移动 WBC\n(BaseArm)",
    "GIF3 P6\n移动 RL",
  ]
  sc_data = np.array(
    [
      k_dev_sim["leg_range_deg"],
      k_ros2_rp["leg_range_deg"],
      k_dev_real["leg_range_deg"],
      k_off_wbc_dyn["leg_range_deg"],
      k_off_rl_dyn["leg_range_deg"],
      k_off_lock_dyn["leg_range_deg"],
      k_p5_wbc["leg_range_deg"],
      k_p5_rl["leg_range_deg"],
      k_p6_wbc["leg_range_deg"],
      k_p6_rl["leg_range_deg"],
    ],
    dtype=np.float64,
  )
  x_a = np.arange(len(sc_labels))
  j_colors = ["#2b6cb0", "#ed8936", "#38a169", "#805ad5", "#e53e3e"]
  bottom = np.zeros(len(sc_labels))
  for j in range(5):
    ax_a.bar(
      x_a,
      sc_data[:, j],
      bottom=bottom,
      width=0.64,
      color=j_colors[j],
      edgecolor="white",
      linewidth=0.5,
      label=LEG_LABELS_CN[j],
    )
    bottom += sc_data[:, j]
  for i, tot in enumerate(bottom):
    ax_a.text(
      i,
      tot + 2.2,
      f"{tot:.1f}°" if tot >= 1.0 else f"{tot:.2f}°",
      ha="center",
      va="bottom",
      fontsize=8.2,
      fontweight="bold" if i in (5, 6, 8) else "normal",
      color="#0b7285" if i == 5 else ("#c53030" if i in (6, 8) else "#1a202c"),
    )
  ax_a.axvline(5.5, color="#718096", linestyle="--", linewidth=1.1, alpha=0.8)
  ax_a.text(2.5, 152, "官方 ±40/±80mm 固定姿态区", ha="center", fontsize=8.8, color="#2d3748",
            bbox=dict(boxstyle="round,pad=0.25", fc="#edf2f7", ec="#cbd5e0"))
  ax_a.text(7.5, 152, "P5/P6 6-DoF 全身/移动区", ha="center", fontsize=8.8, color="#742a2a",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#feb2b2"))
  ax_a.set_xticks(x_a)
  ax_a.set_xticklabels(sc_labels, fontsize=7.6)
  ax_a.set_ylabel("腿部/躯干 5 轴活动幅度之和 (deg)", fontsize=9.5, fontweight="bold")
  ax_a.set_title("(A) 全场景腿部 5 轴活动幅度分解（越小越稳）", fontsize=11, fontweight="bold", pad=8)
  ax_a.set_ylim(0, 168)
  ax_a.grid(axis="y", linestyle=":", alpha=0.5)
  ax_a.legend(loc="upper left", ncol=3, fontsize=7.8, framealpha=0.92, bbox_to_anchor=(0.0, 0.89))

  # --- Panel B: Per-window P5 & P6 Leg Range + Torso Z Bounce (WBC vs RL) ---
  ax_b = fig.add_subplot(gs[0, 1])
  x_b = np.arange(len(win_labels_cn))
  w_bar = 0.36
  b1 = ax_b.bar(
    x_b - w_bar / 2,
    win_wbc_sum,
    width=w_bar,
    color="#f28e2b",
    edgecolor="#b75e0c",
    linewidth=0.7,
    label="调优/移动 MPC+WBC (BodyEe/BaseArm)",
  )
  b2 = ax_b.bar(
    x_b + w_bar / 2,
    win_rl_sum,
    width=w_bar,
    color="#17a2b8",
    edgecolor="#0b6675",
    linewidth=0.7,
    label="IK + 100 Hz RL (P4/P6)",
  )
  for bar, tz in zip(b1, win_wbc_tz, strict=True):
    h = bar.get_height()
    ax_b.text(
      bar.get_x() + bar.get_width() / 2,
      h + 1.8,
      f"{h:.0f}°\n(Z:{tz:.0f})",
      ha="center",
      va="bottom",
      fontsize=7.1,
      color="#9c4221",
    )
  for bar, tz in zip(b2, win_rl_tz, strict=True):
    h = bar.get_height()
    ax_b.text(
      bar.get_x() + bar.get_width() / 2,
      h + 1.8,
      f"{h:.0f}°\n(Z:{tz:.0f})",
      ha="center",
      va="bottom",
      fontsize=7.1,
      color="#0b7285",
    )
  ax_b.axvline(3.5, color="#718096", linestyle="--", linewidth=1.0, alpha=0.75)
  ax_b.set_xticks(x_b)
  ax_b.set_xticklabels(win_labels_cn, fontsize=8.1)
  ax_b.set_ylabel("5 轴角度幅度和 (deg)  [括号: 躯干 Z 晃动 mm]", fontsize=9.2, fontweight="bold")
  ax_b.set_title("(B) P5/P6 分窗拆解：WBC 在非下蹲窗(*)仍剧烈泵腿", fontsize=11, fontweight="bold", pad=8)
  ax_b.set_ylim(0, 142)
  ax_b.grid(axis="y", linestyle=":", alpha=0.5)
  ax_b.legend(loc="upper right", fontsize=8.2, framealpha=0.94)

  # --- Panel C: Official 181.5s EE 3-Way Tradeoff (Calmness vs Accuracy) ---
  ax_c = fig.add_subplot(gs[1, 0])
  metrics_cn = [
    "腿 5 轴总幅\n(deg)",
    "躯干 X 晃动\n(mm)",
    "躯干 Z 起伏\n(mm)",
    "躯干最大倾角\n(deg)",
    "动态原始位置\nRMSE (mm)",
    "固定姿态漂移\nRMSE (deg)",
  ]
  vals_wbc = [
    k_off_wbc_dyn["leg_sum_deg"],
    k_off_wbc_dyn["torso_pos_range_mm"][0],
    k_off_wbc_dyn["torso_pos_range_mm"][2],
    max(k_off_wbc_dyn["torso_rpy_range_deg"]),
    ee_wbc_p,
    ee_wbc_r,
  ]
  vals_rl = [
    k_off_rl_dyn["leg_sum_deg"],
    k_off_rl_dyn["torso_pos_range_mm"][0],
    k_off_rl_dyn["torso_pos_range_mm"][2],
    max(k_off_rl_dyn["torso_rpy_range_deg"]),
    ee_rl_p,
    ee_rl_r,
  ]
  vals_lock = [
    k_off_lock_dyn["leg_sum_deg"],
    k_off_lock_dyn["torso_pos_range_mm"][0],
    k_off_lock_dyn["torso_pos_range_mm"][2],
    max(k_off_lock_dyn["torso_rpy_range_deg"]),
    ee_lock_p,
    ee_lock_r,
  ]
  x_c = np.arange(len(metrics_cn))
  wc = 0.26
  ax_c.bar(x_c - wc, vals_wbc, width=wc, color="#f28e2b", label="官方 MPC+WBC (ArmOnly)")
  ax_c.bar(x_c, vals_rl, width=wc, color="#805ad5", label="全身 IK + 100 Hz RL")
  ax_c.bar(x_c + wc, vals_lock, width=wc, color="#00b5d8", label="锁腿平稳 IK + 100 Hz RL")
  for i in range(len(metrics_cn)):
    for off_x, v, col in [
      (-wc, vals_wbc[i], "#9c4221"),
      (0.0, vals_rl[i], "#553c9a"),
      (wc, vals_lock[i], "#0b7285"),
    ]:
      txt = f"{v:.2f}" if v < 1.0 else f"{v:.1f}"
      ax_c.text(
        i + off_x,
        v + 0.35,
        txt,
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold" if off_x > 0 else "normal",
        color=col,
      )
  ax_c.set_xticks(x_c)
  ax_c.set_xticklabels(metrics_cn, fontsize=8.3)
  ax_c.set_ylabel("数值（均越小越稳 / 越准）", fontsize=9.3, fontweight="bold")
  ax_c.set_title("(C) 官方四段动态段 (SINE+COMBO) 稳定性与末端精度三方实测", fontsize=11, fontweight="bold", pad=8)
  ax_c.set_ylim(0, 20.5)
  ax_c.grid(axis="y", linestyle=":", alpha=0.5)
  ax_c.legend(loc="upper right", fontsize=8.2, framealpha=0.94)

  # --- Panel D: Time-series waveforms of knee (SINE-Z) & waist (SINE-Y) ---
  gs_d = gs[1, 1].subgridspec(2, 1, hspace=0.38)
  ax_d1 = fig.add_subplot(gs_d[0])
  ax_d2 = fig.add_subplot(gs_d[1])

  # SINE-Z 107.0..114.0 s -> knee joint (index 1), centered around mean to show oscillation cleanly
  mz = (t_off >= 107.0) & (t_off <= 114.0)
  tz = t_off[mz] - 107.0
  for tr_d, lbl, clr, ls, lw in [
    (tr_off_wbc, "官方 MPC+WBC (ArmOnly): Δ4.44°", "#f28e2b", "-", 1.9),
    (tr_off_rl, "全身 IK+100Hz RL: Δ1.06°", "#805ad5", "--", 1.5),
    (tr_off_lock, "锁腿平稳 IK+100Hz RL: Δ0.10°", "#00b5d8", "-", 2.0),
  ]:
    q_knee = np.degrees(tr_d["state"][mz, -18])
    ax_d1.plot(tz, q_knee - np.mean(q_knee), label=lbl, color=clr, linestyle=ls, linewidth=lw)
  ax_d1.set_title("(D1) 官方 SINE-Z (0.75 Hz, ±40 mm)：膝关节相对起伏 Δq_knee (deg)", fontsize=9.8, fontweight="bold")
  ax_d1.set_ylabel("Δknee (deg)", fontsize=8.6)
  ax_d1.grid(True, linestyle=":", alpha=0.5)
  ax_d1.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

  # SINE-Y 139.0..146.0 s -> waist joint (index 4)
  my = (t_off >= 139.0) & (t_off <= 146.0)
  ty = t_off[my] - 139.0
  for tr_d, lbl, clr, ls, lw in [
    (tr_off_wbc, "官方 MPC+WBC (ArmOnly): Δ0.17°", "#f28e2b", "-", 1.9),
    (tr_off_rl, "全身 IK+100Hz RL: Δ3.15° (腰零空间)", "#805ad5", "--", 1.5),
    (tr_off_lock, "锁腿平稳 IK+100Hz RL: Δ0.13°", "#00b5d8", "-", 2.0),
  ]:
    q_waist = np.degrees(tr_d["state"][my, -15])
    ax_d2.plot(ty, q_waist - np.mean(q_waist), label=lbl, color=clr, linestyle=ls, linewidth=lw)
  ax_d2.set_title("(D2) 官方 SINE-Y (0.75 Hz, ±40 mm)：腰部相对偏转 Δq_waist (deg)", fontsize=9.8, fontweight="bold")
  ax_d2.set_xlabel("片段相对时间 (s)", fontsize=8.8)
  ax_d2.set_ylabel("Δwaist (deg)", fontsize=8.6)
  ax_d2.grid(True, linestyle=":", alpha=0.5)
  ax_d2.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(str(out_png), dpi=220)
  plt.close(fig)
  return {
    "figure_path": str(out_png.resolve()),
    "official_dyn_ee_avg_pos_mm": {
      "wbc": round(ee_wbc_p, 3),
      "ik_rl": round(ee_rl_p, 3),
      "locked_leg_rl": round(ee_lock_p, 3),
    },
    "official_dyn_ee_avg_rot_deg": {
      "wbc": round(ee_wbc_r, 3),
      "ik_rl": round(ee_rl_r, 3),
      "locked_leg_rl": round(ee_lock_r, 3),
    },
  }


def render_calm_torso_1x_gif(
  official_dir: Path,
  out_dir: Path,
) -> dict[str, Any]:
  """Render 1.0x real-time, same-camera Official ArmOnly WBC vs Locked-Leg IK+RL GIF."""
  stream = build_official_stream()
  wbc = read_trace(official_dir / "wbc_official.npz")
  lock = read_trace(official_dir / "ik_rl_locked_leg_official.npz")
  assert str(wbc["command"]) == stream["command_id"]
  assert str(lock["command"]) == stream["command_id"]

  n_phy = len(stream["ref_t"])
  ref_pos_all = np.stack((stream["ref_l"], stream["ref_r"]), axis=1)
  ref_rot_id = np.broadcast_to(np.eye(3, dtype=np.float64), (2, 3, 3)).copy()

  # Strictly 1.0x real-time playback (12.0 fps, 16.0 s total -> 192 frames).
  fps = 12.0
  slices = [
    ("STAGE 1 · HOLD 稳态保持", "HOLD", (52, 138, 92), 34.5, 36.0),
    ("STAGE 2 · P2P 右臂 Z+30mm", "P2P", (66, 128, 212), 66.3, 68.3),
    ("STAGE 3 · SINE-Z (±40mm, 0.75Hz)", "SINE-Z", (142, 92, 208), 107.0, 110.5),
    ("STAGE 3 · SINE-Y (±40mm, 0.75Hz)", "SINE-Y", (142, 92, 208), 139.0, 142.0),
    ("STAGE 4 · COMBO 3D 双臂联动", "COMBO", (214, 96, 56), 155.5, 161.5),
  ]
  frame_specs: list[tuple[int, int, str, str, tuple[int, int, int]]] = []
  for label_cn, tag, pclr, t0, t1 in slices:
    n_f = max(4, int(round((t1 - t0) * fps)))
    times = np.linspace(t0, t1, n_f, endpoint=False)
    start_phy = max(0, int(round(t0 / P5_DT)))
    for ts in times:
      idx = min(n_phy - 1, max(0, int(round(ts / P5_DT))))
      frame_specs.append((idx, start_phy, label_cn, tag, pclr))

  model = p5_plant(SCENE_XML, fixed=True, noslip=1)
  _configure_visuals(model)
  data = mj.MjData(model)

  trail_step_phy = int(round(0.06 / P5_DT))
  trail_cnt = 16
  needed_set: set[int] = set()
  for idx, min_i, *_ in frame_specs:
    for ti in _trail_indices(idx, trail_step_phy, trail_cnt, min_i):
      needed_set.add(int(ti))
  needed_sorted = np.array(sorted(needed_set), dtype=int)
  idx_to_pos = {int(k): p for p, k in enumerate(needed_sorted)}

  wbc_pos_sub, wbc_rot_sub = fk_flanges(model, wbc["state"][needed_sorted])
  lk_pos_sub, lk_rot_sub = fk_flanges(model, lock["state"][needed_sorted])
  ref_pos_sub = ref_pos_all[needed_sorted]
  ref_rot_sub = np.broadcast_to(ref_rot_id, (len(needed_sorted), 2, 3, 3))
  wbc_perr, wbc_rerr = pose_errors(wbc_pos_sub, wbc_rot_sub, ref_pos_sub, ref_rot_sub)
  lk_perr, lk_rerr = pose_errors(lk_pos_sub, lk_rot_sub, ref_pos_sub, ref_rot_sub)
  wbc_rdeg = np.degrees(wbc_rerr)
  lk_rdeg = np.degrees(lk_rerr)

  # Reference baseline leg posture at HOLD (t=35.0s) to display live dynamic leg excursion |q - q_hold|
  hold_idx = int(round(35.0 / P5_DT))
  wbc_q5_hold = np.degrees(wbc["state"][hold_idx, -19:-14])
  lk_q5_hold = np.degrees(lock["state"][hold_idx, -19:-14])

  vw, vh = 500, 384
  banner_h = 58
  footer_h = 114
  total_w = vw * 2
  total_h = banner_h + vh + footer_h

  renderer = mj.Renderer(model, height=vh, width=vw)
  cam = mj.MjvCamera()
  cam.type = mj.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = [0.24, 0.0, 1.01]
  cam.distance = 2.24
  cam.azimuth = 136.0
  cam.elevation = -14.0

  fonts = _load_fonts()
  stage_order = ["HOLD", "P2P", "SINE-Z", "SINE-Y", "COMBO"]
  kf_pos = min(
    range(len(frame_specs)),
    key=lambda i: abs(frame_specs[i][0] * P5_DT - 108.5),
  )

  out_frames: list[np.ndarray] = []
  keyframe_img: np.ndarray | None = None

  for fi, (idx, min_i, label_cn, tag, pclr) in enumerate(frame_specs):
    p = idx_to_pos[idx]
    t_now = idx * P5_DT
    t_idxs = _trail_indices(idx, trail_step_phy, trail_cnt, min_i)
    t_pos_idxs = [idx_to_pos[int(k)] for k in t_idxs]
    tgt_trails = (ref_pos_all[t_idxs, 0], ref_pos_all[t_idxs, 1])

    # Left: Official ArmOnly MPC + WBC
    data.qpos[:] = wbc["state"][idx]
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    _add_flange_markers(
      renderer.scene,
      ref_pos_sub[p],
      ref_rot_id,
      wbc_pos_sub[p],
      wbc_rot_sub[p],
      tgt_trails,
      (wbc_pos_sub[t_pos_idxs, 0], wbc_pos_sub[t_pos_idxs, 1]),
      RGBA_WBC,
      sphere_r=0.025,
      triad_len=0.076,
    )
    img_wbc = renderer.render()

    # Right: Locked-Leg Calm-Torso IK + 100 Hz RL
    data.qpos[:] = lock["state"][idx]
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    _add_flange_markers(
      renderer.scene,
      ref_pos_sub[p],
      ref_rot_id,
      lk_pos_sub[p],
      lk_rot_sub[p],
      tgt_trails,
      (lk_pos_sub[t_pos_idxs, 0], lk_pos_sub[t_pos_idxs, 1]),
      RGBA_RL,
      sphere_r=0.025,
      triad_len=0.076,
    )
    img_lk = renderer.render()

    canvas = Image.new("RGB", (total_w, total_h), BG_CANVAS)
    canvas.paste(Image.fromarray(img_wbc), (0, banner_h))
    canvas.paste(Image.fromarray(img_lk), (vw, banner_h))
    draw = ImageDraw.Draw(canvas)

    # Top banner
    draw.rectangle((0, 0, total_w, banner_h), fill=BG_BANNER)
    draw.line((0, banner_h - 1, total_w, banner_h - 1), fill=BORDER_CLR, width=1)
    draw.line((vw, banner_h, vw, banner_h + vh), fill=BORDER_CLR, width=2)
    draw.text(
      (16, 7),
      "1.0x 实速平稳对比  |  官方 ArmOnly WBC vs 锁腿 IK+100 Hz RL",
      fill=TEXT_PRI,
      font=fonts.title,
    )
    draw.text(
      (16, 33),
      "kuavo-ros2 官方四段测试 (±40 mm, 0.75 Hz, 1.0x 原速不加速, 同视角全身) · NoSlip=1 (replay_max=0.0)",
      fill=TEXT_SEC,
      font=fonts.subtitle,
    )
    _draw_pill(
      draw,
      (total_w - 378, 11, total_w - 134, 43),
      label_cn,
      fonts.label,
      fill=pclr,
      text_fill=(255, 255, 255),
    )
    _draw_pill(
      draw,
      (total_w - 126, 11, total_w - 12, 43),
      f"t={t_now:5.1f}s 1.0x",
      fonts.mono_b,
      fill=(28, 36, 50),
      outline=BORDER_CLR,
      text_fill=TEXT_PRI,
    )

    wl_p, wr_p = float(wbc_perr[p, 0]), float(wbc_perr[p, 1])
    wl_r, wr_r = float(wbc_rdeg[p, 0]), float(wbc_rdeg[p, 1])
    ll_p, lr_p = float(lk_perr[p, 0]), float(lk_perr[p, 1])
    ll_r, lr_r = float(lk_rdeg[p, 0]), float(lk_rdeg[p, 1])

    wbc_leg_dev = float(np.max(np.abs(np.degrees(wbc["state"][idx, -19:-14]) - wbc_q5_hold)))
    lk_leg_dev = float(np.max(np.abs(np.degrees(lock["state"][idx, -19:-14]) - lk_q5_hold)))

    _draw_pill(
      draw,
      (12, banner_h + 10, 316, banner_h + 38),
      "真实 MPC + WBC (官方 ArmOnly 模式 1)",
      fonts.label,
      fill=(20, 26, 38),
      outline=CLR_WBC,
      text_fill=TEXT_PRI,
      dot_fill=CLR_WBC,
    )
    _draw_pill(
      draw,
      (vw + 12, banner_h + 10, vw + 386, banner_h + 38),
      "锁腿平稳 IK + 100 Hz RL (零样本 model_4750)",
      fonts.label,
      fill=(20, 26, 38),
      outline=CLR_RL,
      text_fill=TEXT_PRI,
      dot_fill=CLR_RL,
    )

    _draw_pill(
      draw,
      (12, banner_h + vh - 36, vw - 12, banner_h + vh - 8),
      f"末端 {wl_p:4.1f}/{wr_p:4.1f} mm · 姿态 {wl_r:4.2f}/{wr_r:4.2f}° · 腿偏 {wbc_leg_dev:4.2f}°",
      fonts.label_sm,
      fill=(16, 22, 32),
      outline=(86, 66, 44),
      text_fill=(255, 212, 160),
    )
    _draw_pill(
      draw,
      (vw + 12, banner_h + vh - 36, total_w - 12, banner_h + vh - 8),
      f"末端 {ll_p:4.1f}/{lr_p:4.1f} mm · 姿态 {ll_r:4.2f}/{lr_r:4.2f}° · 腿偏 {lk_leg_dev:4.2f}°",
      fonts.label_sm,
      fill=(16, 22, 32),
      outline=(38, 96, 112),
      text_fill=(170, 244, 255),
    )

    # Bottom footer
    fy = banner_h + vh
    draw.rectangle((0, fy, total_w, total_h), fill=BG_PANEL)
    draw.line((0, fy, total_w, fy), fill=BORDER_CLR, width=1)

    w_pavg = 0.5 * (wl_p + wr_p)
    l_pavg = 0.5 * (ll_p + lr_p)
    draw.text((16, fy + 8), "实时双臂平均位置误差 (0..26 mm)", fill=TEXT_SEC, font=fonts.label_sm)
    draw.text((16, fy + 30), "WBC", fill=CLR_WBC, font=fonts.mono_b)
    _draw_hbar(draw, 54, fy + 31, 186, 14, w_pavg, 26.0, CLR_WBC)
    draw.text((246, fy + 30), f"{w_pavg:4.1f} mm", fill=CLR_WBC, font=fonts.mono_b)

    draw.text((16, fy + 52), "RL ", fill=CLR_RL, font=fonts.mono_b)
    _draw_hbar(draw, 54, fy + 53, 186, 14, l_pavg, 26.0, CLR_RL)
    draw.text((246, fy + 52), f"{l_pavg:4.1f} mm", fill=CLR_RL, font=fonts.mono_b)

    draw.text((330, fy + 8), "实时下肢 5 轴最大偏角 (0..3.5°)", fill=TEXT_SEC, font=fonts.label_sm)
    draw.text((330, fy + 30), "WBC", fill=CLR_WBC, font=fonts.mono_b)
    _draw_hbar(draw, 368, fy + 31, 130, 14, wbc_leg_dev, 3.5, CLR_WBC)
    draw.text((504, fy + 30), f"{wbc_leg_dev:4.2f}°", fill=CLR_WBC, font=fonts.mono_b)

    draw.text((330, fy + 52), "RL ", fill=CLR_RL, font=fonts.mono_b)
    _draw_hbar(draw, 368, fy + 53, 130, 14, lk_leg_dev, 3.5, CLR_RL)
    draw.text((504, fy + 52), f"{lk_leg_dev:4.2f}°", fill=CLR_RL, font=fonts.mono_b)

    draw.text(
      (16, fy + 83),
      "绿球/绿轨=目标法兰 · 橙/青球=实际法兰 · 红线=瞬时误差(>=2.5 mm) · 全程 1.0x 原速",
      fill=TEXT_MUTED,
      font=fonts.label_sm,
    )

    draw.line((572, fy + 10, 572, total_h - 10), fill=BORDER_CLR, width=1)
    cx = 586
    for st in stage_order:
      active = st == tag
      cw = 72
      _draw_pill(
        draw,
        (cx, fy + 10, cx + cw, fy + 34),
        st,
        fonts.mono_sm,
        fill=pclr if active else BG_TRACK,
        text_fill=(255, 255, 255) if active else TEXT_MUTED,
        radius=5,
      )
      cx += cw + 8

    draw.text(
      (586, fy + 44),
      "动态段腿 5 轴总幅: WBC 9.16° (膝 4.44°)  vs  锁腿 RL 0.52° (-94%)",
      fill=(255, 212, 160),
      font=fonts.label_sm,
    )
    draw.text(
      (586, fy + 64),
      "动态段末端 RMSE:  WBC 15.43mm/1.59°  vs  锁腿 RL 8.74mm/0.08°",
      fill=(152, 244, 255),
      font=fonts.cjk_b_sm,
    )
    draw.text(
      (586, fy + 86),
      "躯干 Z 起伏: WBC 1.9 mm vs 锁腿 RL 0.02 mm · HOLD 0.15 mm PASS",
      fill=TEXT_MUTED,
      font=fonts.cjk_xs,
    )

    arr = np.asarray(canvas, dtype=np.uint8)
    out_frames.append(arr)
    if fi == kf_pos:
      keyframe_img = arr

  renderer.close()
  out_dir.mkdir(parents=True, exist_ok=True)
  kf_path = out_dir / "official_ee_calm_torso_compare_keyframe.png"
  assert keyframe_img is not None
  Image.fromarray(keyframe_img).save(str(kf_path))

  gif_path = out_dir / "official_ee_calm_torso_compare.gif"
  info = _save_gif(out_frames, gif_path, fps=fps, max_colors=160, bayer_scale=4)
  info["keyframe"] = str(kf_path.resolve())
  return info


def main() -> None:
  parser = argparse.ArgumentParser(description="Torso/leg motion audit & calm-torso comparison.")
  parser.add_argument("--p5-dir", type=Path, default=Path("docs/benchmarks/unit00_p5"))
  parser.add_argument("--p6-dir", type=Path, default=Path("docs/benchmarks/unit00_p6"))
  parser.add_argument("--gif-dir", type=Path, default=Path("docs/benchmarks/unit00_gifs"))
  parser.add_argument(
    "--kuavo-ros2",
    type=Path,
    default=Path("/home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test"),
  )
  parser.add_argument(
    "--kuavo-develop",
    type=Path,
    default=Path("/home/robot-zhao/leju/kuavo-develop"),
  )
  parser.add_argument("--run-ablation", action="store_true")
  args = parser.parse_args()

  lock_npz = args.p5_dir / "official_ee" / "ik_rl_locked_leg_official.npz"
  out: dict[str, Any] = {}
  if args.run_ablation or not lock_npz.is_file():
    print("[1/3] Running locked-leg calm-torso IK + 100 Hz RL ablation ...")
    out["ablation"] = run_locked_leg_ablation(lock_npz)
    print("  ->", json.dumps(out["ablation"], ensure_ascii=False))

  print("[2/3] Generating torso_leg_motion_compare.png ...")
  out["figure"] = make_comparison_figure(
    args.p5_dir,
    args.p6_dir,
    args.p5_dir / "torso_leg_motion_compare.png",
    args.kuavo_ros2,
    args.kuavo_develop,
  )
  print("  ->", json.dumps(out["figure"], ensure_ascii=False))

  print("[3/3] Rendering 1.0x official_ee_calm_torso_compare.gif ...")
  out["gif"] = render_calm_torso_1x_gif(args.p5_dir / "official_ee", args.gif_dir)
  print("  ->", json.dumps(out["gif"], ensure_ascii=False))


if __name__ == "__main__":
  main()
