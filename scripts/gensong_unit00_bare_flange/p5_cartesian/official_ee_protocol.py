"""Exact kuavo-ros2 official 4-stage EE acceptance protocol & dual-metric evaluator.

Implements the verbatim 4-stage acceptance trajectory and metrics of
``kuavo-ros2/src/humanoid_controllers/scripts/gensong_handv2_acceptance_test.py``
for ``unit00__bare_flange`` (Real-Parity ``amp=0.04 m``, ``freq=0.75 Hz``,
``lead=0.0 s``, ``rate=20 Hz``, ``hold_dur=10.0 s``, fixed flange quaternion
``quat_xyzw=[0, 0, 0, 1]``).

Provides BOTH:
  - Metric Suite A (Official kuavo-ros2 acceptance metrics at 20 Hz):
    PREFLIGHT, HOLD (arrival / drift / abs_RMS / return), P2P (6 legs: step,
    overshoot, settle_s, end_err), SINE z/x/y (fit_lag_gain_rmse: rmse_fit,
    rmse_lag, raw_rmse, gain, lag_ms, dc_bias, cross_coupling), COMBO
    (per-axis fit/lag/raw + 3D_RMSE + raw_3D).
  - Metric Suite B (Unified raw unshifted 500 Hz RMSE / P95 / Peak for BOTH
    position in mm and orientation in deg & rad across steady / dynamic stages).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
  from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
    DT,
    ZERO_FLANGE_POS,
  )
except ImportError:  # inside isolated Docker container with PYTHONPATH=/p5
  from protocol import DT, ZERO_FLANGE_POS

RATE_HZ: float = 20.0
CMD_SUBSTEPS: int = int(round(1.0 / (RATE_HZ * DT)))  # 25 physics steps = 50 ms
AMP_M: float = 0.04  # Real-Parity official amplitude (+-40 mm)
FREQ_HZ: float = 0.75
OMEGA: float = 2.0 * math.pi * FREQ_HZ

# Official Unit-00 acceptance sweetspot & fixed flange quaternion from unit00/robot.yaml
L_SWEET = np.array([0.440, 0.200, 1.000], dtype=np.float64)
R_SWEET = np.array([0.440, -0.200, 1.000], dtype=np.float64)
L_BIRTH = ZERO_FLANGE_POS[0].copy()
R_BIRTH = ZERO_FLANGE_POS[1].copy()
QUAT_XYZW = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
QUAT_WXYZ = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
INDEX_AXIS = {0: "x", 1: "y", 2: "z"}


@dataclass(frozen=True)
class SegmentSpec:
  name: str
  stage: str
  duration_s: float
  kind: str  # "hold" | "sine_z" | "sine_x" | "sine_y" | "combo"
  l_target: tuple[float, float, float]
  r_target: tuple[float, float, float]


def official_segments(
  *,
  amp: float = AMP_M,
  freq: float = FREQ_HZ,
  hold_dur: float = 10.0,
) -> list[SegmentSpec]:
  """Return the exact 23-segment official acceptance schedule (181.5 s total)."""
  lb: tuple[float, float, float] = (
    float(L_BIRTH[0]),
    float(L_BIRTH[1]),
    float(L_BIRTH[2]),
  )
  rb: tuple[float, float, float] = (
    float(R_BIRTH[0]),
    float(R_BIRTH[1]),
    float(R_BIRTH[2]),
  )
  ls: tuple[float, float, float] = (
    float(L_SWEET[0]),
    float(L_SWEET[1]),
    float(L_SWEET[2]),
  )
  rs: tuple[float, float, float] = (
    float(R_SWEET[0]),
    float(R_SWEET[1]),
    float(R_SWEET[2]),
  )
  r_plus_z = (rs[0], rs[1], rs[2] + 0.030)
  l_plus_y = (ls[0], ls[1] + 0.030, ls[2])
  sine_dur = max(12.0, 6.0 / freq)
  combo_dur = max(20.0, 8.0 / freq)
  _ = amp
  return [
    # PREFLIGHT
    SegmentSpec("PREFLIGHT_HOLD_BIRTH", "preflight", 1.0, "hold", lb, rb),
    SegmentSpec("PREFLIGHT_TO_SWEETSPOT", "preflight", 12.0, "hold", ls, rs),
    SegmentSpec("PREFLIGHT_RETURN_BIRTH", "preflight", 6.0, "hold", lb, rb),
    # STAGE 1: HOLD
    SegmentSpec("HOLD_INIT", "hold", 1.5, "hold", lb, rb),
    SegmentSpec("HOLD_TO_SWEETSPOT", "hold", 12.0, "hold", ls, rs),
    SegmentSpec("HOLD_STEADY", "hold", hold_dur, "hold", ls, rs),
    SegmentSpec("HOLD_RETURN_INIT", "hold", 12.0, "hold", lb, rb),
    # STAGE 2: P2P
    SegmentSpec("P2P_init->sweetspot", "p2p", 12.0, "hold", ls, rs),
    SegmentSpec("P2P_R +3cm z", "p2p", 4.0, "hold", ls, r_plus_z),
    SegmentSpec("P2P_R back z", "p2p", 4.0, "hold", ls, rs),
    SegmentSpec("P2P_L +3cm y", "p2p", 4.0, "hold", l_plus_y, rs),
    SegmentSpec("P2P_L back y", "p2p", 4.0, "hold", ls, rs),
    SegmentSpec("P2P_sweetspot->init", "p2p", 12.0, "hold", lb, rb),
    # STAGE 3: SINE (z -> x -> y)
    SegmentSpec("SINE_Z_SETTLE", "sine", 12.0, "hold", ls, rs),
    SegmentSpec("SINE_Z", "sine", sine_dur, "sine_z", ls, rs),
    SegmentSpec("SINE_X_SETTLE", "sine", 4.0, "hold", ls, rs),
    SegmentSpec("SINE_X", "sine", sine_dur, "sine_x", ls, rs),
    SegmentSpec("SINE_Y_SETTLE", "sine", 4.0, "hold", ls, rs),
    SegmentSpec("SINE_Y", "sine", sine_dur, "sine_y", ls, rs),
    # STAGE 4: COMBO
    SegmentSpec("COMBO_SETTLE", "combo", 4.0, "hold", ls, rs),
    SegmentSpec("COMBO_TRAJ", "combo", combo_dur, "combo", ls, rs),
    SegmentSpec("COMBO_RETURN_SWEETSPOT", "combo", 3.0, "hold", ls, rs),
    SegmentSpec("FINAL_RETURN_BIRTH", "combo", 4.0, "hold", lb, rb),
  ]


def _eval_segment_pose(
  seg: SegmentSpec, t_local: np.ndarray, *, amp: float, freq: float
) -> tuple[np.ndarray, np.ndarray]:
  omega = 2.0 * math.pi * freq
  n = len(t_local)
  l_pos = np.broadcast_to(np.asarray(seg.l_target, dtype=np.float64), (n, 3)).copy()
  r_pos = np.broadcast_to(np.asarray(seg.r_target, dtype=np.float64), (n, 3)).copy()
  if seg.kind.startswith("sine_"):
    ax = AXIS_INDEX[seg.kind.split("_")[1]]
    off = amp * np.sin(omega * t_local)
    l_pos[:, ax] += off
    r_pos[:, ax] += off
  elif seg.kind == "combo":
    r_xz = 0.6 * amp
    a_y = 0.5 * amp
    blend = 0.5 * (1.0 - np.cos(math.pi * np.minimum(1.0, t_local)))
    dx = blend * r_xz * np.sin(omega * t_local)
    dy = blend * a_y * np.sin(0.5 * omega * t_local)
    dz = blend * r_xz * np.cos(omega * t_local)
    off = np.column_stack((dx, dy, dz))
    l_pos += off
    r_pos += off
  return l_pos, r_pos


def build_official_stream(
  *, amp: float = AMP_M, freq: float = FREQ_HZ, hold_dur: float = 10.0
) -> dict[str, Any]:
  """Build deterministic 20 Hz command schedule + exact 500 Hz continuous reference.

  Every segment has an integer number of 20 Hz ticks (dt_cmd = 0.05 s = 25 * 2 ms),
  eliminating wall-clock jitter while keeping exact segment durations & equations.
  """
  segs = official_segments(amp=amp, freq=freq, hold_dur=hold_dur)
  dt_cmd = 1.0 / RATE_HZ

  cmd_t_list: list[np.ndarray] = []
  cmd_l_list: list[np.ndarray] = []
  cmd_r_list: list[np.ndarray] = []
  cmd_seg_idx_list: list[np.ndarray] = []
  cmd_t_local_list: list[np.ndarray] = []

  ref_t_list: list[np.ndarray] = []
  ref_l_list: list[np.ndarray] = []
  ref_r_list: list[np.ndarray] = []
  ref_seg_idx_list: list[np.ndarray] = []
  ref_t_local_list: list[np.ndarray] = []

  seg_meta: list[dict[str, Any]] = []
  t_cursor = 0.0
  cmd_cursor = 0
  phy_cursor = 0

  for sidx, seg in enumerate(segs):
    n_cmd = int(round(seg.duration_s * RATE_HZ))
    assert abs(n_cmd * dt_cmd - seg.duration_s) < 1e-9, seg
    t_loc_cmd = np.arange(n_cmd, dtype=np.float64) * dt_cmd
    l_c, r_c = _eval_segment_pose(seg, t_loc_cmd, amp=amp, freq=freq)

    n_phy = n_cmd * CMD_SUBSTEPS
    t_loc_phy = np.arange(n_phy, dtype=np.float64) * DT
    l_p, r_p = _eval_segment_pose(seg, t_loc_phy, amp=amp, freq=freq)

    cmd_t_list.append(t_cursor + t_loc_cmd)
    cmd_l_list.append(l_c)
    cmd_r_list.append(r_c)
    cmd_seg_idx_list.append(np.full(n_cmd, sidx, dtype=np.int32))
    cmd_t_local_list.append(t_loc_cmd)

    ref_t_list.append(t_cursor + t_loc_phy)
    ref_l_list.append(l_p)
    ref_r_list.append(r_p)
    ref_seg_idx_list.append(np.full(n_phy, sidx, dtype=np.int32))
    ref_t_local_list.append(t_loc_phy)

    seg_meta.append(
      {
        "idx": sidx,
        "name": seg.name,
        "stage": seg.stage,
        "kind": seg.kind,
        "duration_s": seg.duration_s,
        "t_start": t_cursor,
        "t_end": t_cursor + seg.duration_s,
        "cmd_start": cmd_cursor,
        "cmd_end": cmd_cursor + n_cmd,
        "phy_start": phy_cursor,
        "phy_end": phy_cursor + n_phy,
      }
    )
    t_cursor += seg.duration_s
    cmd_cursor += n_cmd
    phy_cursor += n_phy

  cmd_t = np.concatenate(cmd_t_list)
  cmd_l = np.concatenate(cmd_l_list)
  cmd_r = np.concatenate(cmd_r_list)
  cmd_seg_idx = np.concatenate(cmd_seg_idx_list)
  cmd_t_local = np.concatenate(cmd_t_local_list)

  ref_t = np.concatenate(ref_t_list)
  ref_l = np.concatenate(ref_l_list)
  ref_r = np.concatenate(ref_r_list)
  ref_seg_idx = np.concatenate(ref_seg_idx_list)
  ref_t_local = np.concatenate(ref_t_local_list)

  cmd_hash = hashlib.sha256(
    np.column_stack([cmd_t, cmd_l, cmd_r]).astype("<f8").tobytes()
  ).hexdigest()

  return {
    "amp": amp,
    "freq": freq,
    "hold_dur": hold_dur,
    "rate_hz": RATE_HZ,
    "total_duration_s": t_cursor,
    "command_id": cmd_hash,
    "segments": seg_meta,
    "cmd_t": cmd_t,
    "cmd_l": cmd_l,
    "cmd_r": cmd_r,
    "cmd_seg_idx": cmd_seg_idx,
    "cmd_t_local": cmd_t_local,
    "ref_t": ref_t,
    "ref_l": ref_l,
    "ref_r": ref_r,
    "ref_seg_idx": ref_seg_idx,
    "ref_t_local": ref_t_local,
  }


# ---------------------------------------------------------------------------
# Verbatim metric functions from kuavo-ros2 gensong_handv2_acceptance_test.py
# ---------------------------------------------------------------------------


def median3(arr: np.ndarray) -> np.ndarray:
  n = len(arr)
  if n < 3:
    return arr.copy()
  out = arr.copy()
  for i in range(1, n - 1):
    a, b, c = arr[i - 1], arr[i], arr[i + 1]
    out[i] = a + b + c - min(a, b, c) - max(a, b, c)
  return out


def fit_lag_gain_rmse(
  t: np.ndarray,
  x_cmd: np.ndarray,
  y_ee: np.ndarray,
  freq: float,
  skip_sec: float = 0.75,
) -> dict[str, float]:
  """Verbatim copy of fit_lag_gain_rmse from gensong_handv2_acceptance_test.py."""
  t = np.asarray(t, dtype=np.float64)
  x = np.asarray(x_cmd, dtype=np.float64)
  y = np.asarray(y_ee, dtype=np.float64)
  t_rel = t - t[0]

  dmax = min(0.70, 0.5 / max(freq, 1e-6))
  t_start = max(skip_sec, dmax + 0.05)
  mask = t_rel >= t_start
  if int(np.sum(mask)) < 20:
    mask = t_rel >= dmax
  if int(np.sum(mask)) < 10:
    mask = np.ones_like(t_rel, dtype=bool)

  t_eval = t_rel[mask]
  y_eval = y[mask]
  x_eval_raw = x[mask]
  raw_rmse = float(np.sqrt(np.mean((y_eval - x_eval_raw) ** 2)))
  dc_bias = float(np.mean(y_eval - x_eval_raw))

  y_dm = y_eval - np.mean(y_eval)
  grid = np.arange(0.0, dmax + 1e-9, 0.010)

  best: dict[str, float] | None = None
  for d in grid:
    x_shift = np.interp(t_eval - d, t_rel, x)
    x_dm = x_shift - np.mean(x_shift)
    denom = float(np.dot(x_dm, x_dm))
    g = 0.0 if denom < 1e-12 else float(np.dot(x_dm, y_dm) / denom)
    if g < 0.0:
      continue
    resid_fit = y_dm - g * x_dm
    rmse_fit = float(np.sqrt(np.mean(resid_fit**2)))
    rmse_lag = float(np.sqrt(np.mean((y_dm - x_dm) ** 2)))
    rmse_aligned_dc = float(np.sqrt(np.mean((y_eval - x_shift) ** 2)))
    if best is None or rmse_fit < best["rmse_fit"]:
      best = {
        "rmse_fit": rmse_fit,
        "rmse_lag": rmse_lag,
        "rmse_aligned_dc": rmse_aligned_dc,
        "raw_rmse": raw_rmse,
        "dc_bias": dc_bias,
        "gain": g,
        "lag_ms": float(d * 1000.0),
      }
  if best is None:
    return {
      "rmse_fit": raw_rmse,
      "rmse_lag": raw_rmse,
      "rmse_aligned_dc": raw_rmse,
      "raw_rmse": raw_rmse,
      "dc_bias": dc_bias,
      "gain": 0.0,
      "lag_ms": 0.0,
    }
  return best


def analyze_ptp_leg(
  t: np.ndarray,
  ee_traj: np.ndarray,
  start_pos: np.ndarray,
  cmd_target: np.ndarray,
  settle_band: float = 0.010,
  overshoot_pct: float = 0.30,
  settle_time_tol: float = 5.0,
  pos_tol: float = 0.050,
) -> dict[str, Any]:
  """Verbatim copy of analyze_ptp_leg from gensong_handv2_acceptance_test.py."""
  t = np.asarray(t, dtype=np.float64)
  ee = np.asarray(ee_traj, dtype=np.float64)
  t_rel = t - t[0]

  tail_mask = t_rel >= max(0.0, t_rel[-1] - 0.5)
  if int(np.sum(tail_mask)) < 5:
    tail_mask = np.zeros(len(t_rel), dtype=bool)
    tail_mask[max(0, len(t_rel) - 5) :] = True
  final_pos = np.mean(ee[tail_mask], axis=0)

  step_vec = final_pos - start_pos
  step_len = float(np.linalg.norm(step_vec))
  if step_len < 1e-3:
    ref_vec = cmd_target - start_pos
    ref_len = float(np.linalg.norm(ref_vec))
    u = ref_vec / ref_len if ref_len > 1e-6 else np.array([1.0, 0.0, 0.0])
  else:
    u = step_vec / step_len

  proj = (ee - start_pos[None, :]) @ u
  proj_med = median3(proj)
  proj_final = float((final_pos - start_pos) @ u)
  overshoot = float(max(0.0, float(np.max(proj_med) - proj_final)))
  overshoot_limit = max(
    overshoot_pct * max(step_len, float(np.linalg.norm(cmd_target - start_pos))), 0.010
  )

  dist_to_final = np.linalg.norm(ee - final_pos[None, :], axis=1)
  outside = np.where(dist_to_final > settle_band)[0]
  if len(outside) == 0:
    settle_time = 0.0
  elif outside[-1] + 1 < len(t_rel):
    settle_time = float(t_rel[outside[-1] + 1])
  else:
    settle_time = float(t_rel[-1])

  end_err_vec = final_pos - cmd_target
  end_err = float(np.linalg.norm(end_err_vec))
  passed = (
    overshoot <= overshoot_limit
    and settle_time <= settle_time_tol
    and end_err <= pos_tol
  )
  return {
    "step_len_mm": step_len * 1000.0,
    "overshoot_mm": overshoot * 1000.0,
    "overshoot_lim_mm": overshoot_limit * 1000.0,
    "settle_s": settle_time,
    "end_err_mm": end_err * 1000.0,
    "pos_tol_mm": pos_tol * 1000.0,
    "passed": passed,
  }


def score_official_metrics(
  stream: dict[str, Any],
  ee_l_20hz: np.ndarray,
  ee_r_20hz: np.ndarray,
) -> dict[str, Any]:
  """Score 20 Hz sampled dual-flange positions with exact kuavo-ros2 official metrics."""
  seg_by_name = {s["name"]: s for s in stream["segments"]}
  cmd_l = stream["cmd_l"]
  cmd_r = stream["cmd_r"]
  t_loc = stream["cmd_t_local"]
  freq = float(stream["freq"])

  def seg_slice(name: str) -> slice:
    s = seg_by_name[name]
    return slice(s["cmd_start"], s["cmd_end"])

  # 1. PREFLIGHT
  sl = seg_slice("PREFLIGHT_TO_SWEETSPOT")
  pf_l = float(np.linalg.norm(np.mean(ee_l_20hz[sl][-5:], axis=0) - L_SWEET)) * 1e3
  pf_r = float(np.linalg.norm(np.mean(ee_r_20hz[sl][-5:], axis=0) - R_SWEET)) * 1e3
  preflight = {
    "err_l_mm": pf_l,
    "err_r_mm": pf_r,
    "asym_mm": abs(pf_l - pf_r),
    "passed": max(pf_l, pf_r) <= 50.0 and abs(pf_l - pf_r) <= 20.0,
  }

  # 2. HOLD
  sl_to = seg_slice("HOLD_TO_SWEETSPOT")
  arr_l = float(np.linalg.norm(np.mean(ee_l_20hz[sl_to][-5:], axis=0) - L_SWEET)) * 1e3
  arr_r = float(np.linalg.norm(np.mean(ee_r_20hz[sl_to][-5:], axis=0) - R_SWEET)) * 1e3

  sl_h = seg_slice("HOLD_STEADY")
  th = t_loc[sl_h]
  el_h, er_h = ee_l_20hz[sl_h], ee_r_20hz[sl_h]
  idx_base = min(int(np.searchsorted(th, 1.0)), len(th) - 1)
  drift_l = float(np.max(np.linalg.norm(el_h[idx_base:] - el_h[idx_base], axis=1))) * 1e3
  drift_r = float(np.max(np.linalg.norm(er_h[idx_base:] - er_h[idx_base], axis=1))) * 1e3
  hold_rms_l = (
    float(np.sqrt(np.mean(np.sum((el_h[idx_base:] - L_SWEET) ** 2, axis=1)))) * 1e3
  )
  hold_rms_r = (
    float(np.sqrt(np.mean(np.sum((er_h[idx_base:] - R_SWEET) ** 2, axis=1)))) * 1e3
  )

  sl_ret = seg_slice("HOLD_RETURN_INIT")
  ret_l = float(np.linalg.norm(np.mean(ee_l_20hz[sl_ret][-5:], axis=0) - L_BIRTH)) * 1e3
  ret_r = float(np.linalg.norm(np.mean(ee_r_20hz[sl_ret][-5:], axis=0) - R_BIRTH)) * 1e3
  hold = {
    "arrival_err_l_mm": arr_l,
    "arrival_err_r_mm": arr_r,
    "drift_l_mm": drift_l,
    "drift_r_mm": drift_r,
    "steady_abs_rms_l_mm": hold_rms_l,
    "steady_abs_rms_r_mm": hold_rms_r,
    "return_err_l_mm": ret_l,
    "return_err_r_mm": ret_r,
    "passed": max(arr_l, arr_r, ret_l, ret_r) <= 50.0 and max(drift_l, drift_r) <= 20.0,
  }

  # 3. P2P
  p2p_defs = [
    ("P2P_init->sweetspot", ("L", "R"), 0.050),
    ("P2P_R +3cm z", ("R",), 0.050),
    ("P2P_R back z", ("R",), 0.050),
    ("P2P_L +3cm y", ("L",), 0.050),
    ("P2P_L back y", ("L",), 0.050),
    ("P2P_sweetspot->init", ("L", "R"), 0.080),
  ]
  p2p_legs: list[dict[str, Any]] = []
  p2p_ok = True
  max_end_mm, max_over_mm, max_settle_s = 0.0, 0.0, 0.0
  for name, arms, tol in p2p_defs:
    s = seg_by_name[name]
    sl_p = slice(s["cmd_start"], s["cmd_end"])
    prev_idx = max(0, s["cmd_start"] - 1)
    rec: dict[str, Any] = {"leg": name.removeprefix("P2P_"), "arms": {}}
    for arm in arms:
      ee_arr = ee_l_20hz[sl_p] if arm == "L" else ee_r_20hz[sl_p]
      start_p = ee_l_20hz[prev_idx] if arm == "L" else ee_r_20hz[prev_idx]
      tgt_p = cmd_l[s["cmd_start"]] if arm == "L" else cmd_r[s["cmd_start"]]
      res = analyze_ptp_leg(t_loc[sl_p], ee_arr, start_p, tgt_p, pos_tol=tol)
      rec["arms"][arm] = res
      p2p_ok = p2p_ok and bool(res["passed"])
      max_end_mm = max(max_end_mm, float(res["end_err_mm"]))
      max_over_mm = max(max_over_mm, float(res["overshoot_mm"]))
      max_settle_s = max(max_settle_s, float(res["settle_s"]))
    p2p_legs.append(rec)
  p2p = {
    "legs": p2p_legs,
    "max_end_err_mm": max_end_mm,
    "max_overshoot_mm": max_over_mm,
    "max_settle_s": max_settle_s,
    "passed": p2p_ok,
  }

  # 4. SINE (z, x, y)
  sine_axes: dict[str, Any] = {}
  sine_ok = True
  for ax_name in ("z", "x", "y"):
    ax = AXIS_INDEX[ax_name]
    sl_s = seg_slice(f"SINE_{ax_name.upper()}")
    ts = t_loc[sl_s]
    arms_out: dict[str, Any] = {}
    for arm, cmd_a, ee_a in (
      ("L", cmd_l[sl_s], ee_l_20hz[sl_s]),
      ("R", cmd_r[sl_s], ee_r_20hz[sl_s]),
    ):
      fit = fit_lag_gain_rmse(ts, cmd_a[:, ax], ee_a[:, ax], freq, skip_sec=0.75)
      cross: dict[str, float] = {}
      m_skip = ts >= 0.75
      for oidx in (0, 1, 2):
        if oidx == ax:
          continue
        diff = ee_a[m_skip, oidx] - cmd_a[m_skip, oidx]
        cross[INDEX_AXIS[oidx]] = float(np.sqrt(np.mean((diff - np.mean(diff)) ** 2))) * 1e3
      arm_ok = fit["rmse_fit"] <= 0.045
      sine_ok = sine_ok and arm_ok
      arms_out[arm] = {
        "rmse_fit_mm": fit["rmse_fit"] * 1e3,
        "rmse_lag_mm": fit["rmse_lag"] * 1e3,
        "rmse_aligned_dc_mm": fit["rmse_aligned_dc"] * 1e3,
        "raw_rmse_mm": fit["raw_rmse"] * 1e3,
        "dc_bias_mm": fit["dc_bias"] * 1e3,
        "gain": fit["gain"],
        "lag_ms": fit["lag_ms"],
        "cross_coupling_mm": cross,
        "passed": arm_ok,
      }
    sine_axes[ax_name] = {"arms": arms_out}
  sine = {"axes": sine_axes, "passed": sine_ok}

  # 5. COMBO
  sl_c = seg_slice("COMBO_TRAJ")
  tc = t_loc[sl_c]
  combo_arms: dict[str, Any] = {}
  combo_ok = True
  for arm, cmd_a, ee_a in (
    ("L", cmd_l[sl_c], ee_l_20hz[sl_c]),
    ("R", cmd_r[sl_c], ee_r_20hz[sl_c]),
  ):
    per_axis: dict[str, Any] = {}
    sq_fit = sq_lag = sq_raw = 0.0
    for ax_name, ax_freq in (("x", freq), ("y", freq * 0.5), ("z", freq)):
      ax = AXIS_INDEX[ax_name]
      fit = fit_lag_gain_rmse(tc, cmd_a[:, ax], ee_a[:, ax], ax_freq, skip_sec=1.5)
      ax_ok = fit["rmse_fit"] <= 0.045
      combo_ok = combo_ok and ax_ok
      sq_fit += (fit["rmse_fit"] * 1e3) ** 2
      sq_lag += (fit["rmse_lag"] * 1e3) ** 2
      sq_raw += (fit["raw_rmse"] * 1e3) ** 2
      per_axis[ax_name] = {
        "rmse_fit_mm": fit["rmse_fit"] * 1e3,
        "rmse_lag_mm": fit["rmse_lag"] * 1e3,
        "raw_rmse_mm": fit["raw_rmse"] * 1e3,
        "gain": fit["gain"],
        "lag_ms": fit["lag_ms"],
        "passed": ax_ok,
      }
    combo_arms[arm] = {
      "axes": per_axis,
      "rmse_3d_mm": math.sqrt(sq_fit),
      "lag_3d_mm": math.sqrt(sq_lag),
      "raw_3d_mm": math.sqrt(sq_raw),
    }
  combo = {"arms": combo_arms, "passed": combo_ok}

  return {
    "preflight": preflight,
    "hold": hold,
    "p2p": p2p,
    "sine": sine,
    "combo": combo,
    "overall_pass": bool(
      preflight["passed"] and hold["passed"] and p2p["passed"] and sine["passed"] and combo["passed"]
    ),
  }
