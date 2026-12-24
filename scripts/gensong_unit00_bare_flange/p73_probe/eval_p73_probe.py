"""Phase 1 zero-shot diagnostic probe for Unit-00 P7.2-1000 ONNX.

Evaluates the deployed P7.2-1000 ONNX policy in native MuJoCo (NoSlip=1) with
exact deployment-guard semantics (Unit00SafetyGuard watchdog + 100 Hz slew
clamp + 500 Hz 78% operational / 98% hardware cap with tau_ff spill) across:
  1. Workspace Sweep (Tier 1 / 2 / 3 MPC+WBC parity, dynamic squat, low-pick
     6-DoF arcs, mobile squat-cruise) under S1_nominal and S_REAL_SYSID.
  2. Payload Stress Matrix (L0-L8) plus empirical 5 kg/side & 10 kg/side
     bent-elbow carry probes.

Outputs JSON metrics to /tmp/unit00-item69-phase1/probe_results.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco as mj
import numpy as np
import onnx
from onnx import numpy_helper
from scipy.optimize import least_squares

_REPO_ROOT = Path(__file__).resolve().parents[3]
_P5_DIR = Path(__file__).resolve().parents[1] / "p5_cartesian"
_P6_DIR = Path(__file__).resolve().parents[1] / "p6_mobile"
_P7_DIR = Path(__file__).resolve().parents[1] / "p7_sim2real"
_P71_DIR = Path(__file__).resolve().parents[1] / "p71_real2sim"
_P72_DIR = Path(__file__).resolve().parents[1] / "p72_self_collision"
for _d in (
  str(_REPO_ROOT),
  str(_P5_DIR),
  str(_P6_DIR),
  str(_P7_DIR),
  str(_P71_DIR),
  str(_P72_DIR),
):
  if _d not in sys.path:
    sys.path.insert(0, _d)

from scripts.gensong_unit00_bare_flange.p5_cartesian.official_ee_protocol import (  # noqa: E402
  CMD_SUBSTEPS,
  score_official_metrics,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.evaluate import (  # noqa: E402
  SUPPORT_X_MAX,
  SUPPORT_X_MIN,
  SUPPORT_Y_HALF,
  extract_flange_poses,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import (  # noqa: E402
  DT,
  KD,
  KP,
  plant,
)
from scripts.gensong_unit00_bare_flange.p7_sim2real.eval_stress_matrix import (  # noqa: E402
  PolicyRunner,
  _quat_geodesic_deg,
  solve_or_load_locked_leg_official_ref,
)
from scripts.gensong_unit00_bare_flange.p71_real2sim.eval_p71_comparison import (  # noqa: E402
  _compute_ref_flanges_fixed,
  _compute_sine_phase_lag_ms_500hz,
  _guarded_body_torque_np,
)
from scripts.gensong_unit00_bare_flange.p72_self_collision.eval_p72_self_collision import (  # noqa: E402
  build_collision_monitor,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (  # noqa: E402
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.ik import (  # noqa: E402
  Unit00IKConfig,
  Unit00WholeBodyIK,
  quat_mul_np,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import (  # noqa: E402
  DEFAULT_PREVIEW_OFFSETS_S,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (  # noqa: E402
  FLANGE_OFFSET_IN_WRIST_M,
  REAL_UNIT00_DQ_MAX,
  REAL_UNIT00_PT_TAU_MAX,
  UNIT00_JOINT_Q_MAX,
  UNIT00_JOINT_Q_MIN,
  UNIT00_NOMINAL_DAMPING,
  UNIT00_NOMINAL_FRICTION_NM,
  UNIT00_REAL_SYSID_DAMPING,
  UNIT00_REAL_SYSID_FRICTION_NM,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (  # noqa: E402
  Unit00MobileActorObsBuilder,
)
from mjlab.tasks.gensong_unit00_tracking.safety_guard import (  # noqa: E402
  GuardMode,
  Unit00SafetyGuard,
  Unit00SafetyGuardCfg,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (  # noqa: E402
  DEFAULT_WHEEL_SPEC,
  compute_wheel_ctrl_np,
  world_to_body_planar_vel_np,
)

DEFAULT_ONNX_PATH = Path("docs/benchmarks/unit00_p72/unit00_sim2real_p72_100hz.onnx")
EXPECTED_SHA256_PREFIX = "76cb6c79"
EFFORT_SIM = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
EFFORT_HAL = np.asarray(REAL_UNIT00_PT_TAU_MAX, dtype=np.float64)
Q_MIN = np.asarray(UNIT00_JOINT_Q_MIN, dtype=np.float64)
Q_MAX = np.asarray(UNIT00_JOINT_Q_MAX, dtype=np.float64)
DQ_MAX = np.asarray(REAL_UNIT00_DQ_MAX, dtype=np.float64)
PREVIEW_STEPS = [int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S]

OBS_BLOCKS: tuple[tuple[str, int, int], ...] = (
  ("joint_pos", 0, 19),
  ("joint_vel", 19, 38),
  ("q_ref", 38, 57),
  ("dq_ref", 57, 76),
  ("q_err_history", 76, 152),
  ("dq_err", 152, 171),
  ("future_q_delta", 171, 247),
  ("future_dq", 247, 323),
  ("flange_pos_err", 323, 329),
  ("flange_rot_err", 329, 335),
  ("last_action", 335, 354),
  ("base_vel_body", 354, 357),
  ("base_acc_body", 357, 360),
  ("base_cmd_curr", 360, 362),
  ("future_base_cmd", 362, 370),
)


def verify_onnx_sha256(onnx_path: Path) -> str:
  sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
  if not sha.startswith(EXPECTED_SHA256_PREFIX):
    raise RuntimeError(
      f"ONNX SHA-256 mismatch: expected {EXPECTED_SHA256_PREFIX}..., got {sha}"
    )
  return sha


def load_onnx_normalizer(onnx_path: Path) -> tuple[np.ndarray, np.ndarray]:
  model = onnx.load(str(onnx_path))
  inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
  mean = inits["obs_mean"].astype(np.float64)
  denom = inits["obs_denom"].astype(np.float64)
  return mean, denom


def obs_block_label(idx: int) -> str:
  for name, s, e in OBS_BLOCKS:
    if s <= idx < e:
      offset = idx - s
      if name in ("joint_pos", "joint_vel", "q_ref", "dq_ref", "dq_err", "last_action"):
        return f"{name}[{BODY_JOINTS[offset]}]"
      if name in ("q_err_history", "future_q_delta", "future_dq"):
        step_k = offset // 19
        j_i = offset % 19
        return f"{name}[k={step_k},{BODY_JOINTS[j_i]}]"
      return f"{name}[{offset}]"
  return f"idx_{idx}"


def quintic_smooth(u: np.ndarray | float) -> np.ndarray | float:
  uc = np.clip(u, 0.0, 1.0)
  return uc * uc * uc * (10.0 + uc * (-15.0 + 6.0 * uc))


def quintic_smooth_deriv(u: np.ndarray | float, dur: float) -> np.ndarray | float:
  uc = np.clip(u, 0.0, 1.0)
  inside = (u > 0.0) & (u < 1.0) if isinstance(u, np.ndarray) else (0.0 < u < 1.0)
  val = 30.0 * uc * uc * (1.0 - uc) * (1.0 - uc) / max(dur, 1e-6)
  return (
    np.where(inside, val, 0.0)
    if isinstance(u, np.ndarray)
    else (val if inside else 0.0)
  )


def euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
  cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
  cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
  cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
  q = np.array(
    [
      cy * cp * cr + sy * sp * sr,
      cy * cp * sr - sy * sp * cr,
      cy * sp * cr + sy * cp * sr,
      sy * cp * cr - cy * sp * sr,
    ],
    dtype=np.float64,
  )
  return q / np.linalg.norm(q)


def solve_torso_pose(
  m_nom: mj.MjModel,
  dz: float,
  dx: float,
  pitch_deg: float,
  yaw_deg: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
  """Solve exact 3-DOF sagittal leg IK for target (dz, dx, pitch) of waist_link."""
  d = mj.MjData(m_nom)
  mj.mj_resetData(m_nom, d)
  mj.mj_forward(m_nom, d)
  wid = m_nom.body("waist_link").id
  p0 = d.xpos[wid].copy()
  r0 = d.xmat[wid].reshape(3, 3).copy()
  qpos_adr = np.array(
    [
      m_nom.jnt_qposadr[mj.mj_name2id(m_nom, mj.mjtObj.mjOBJ_JOINT, j)]
      for j in BODY_JOINTS
    ]
  )
  j_lo = np.array(
    [
      m_nom.jnt_range[mj.mj_name2id(m_nom, mj.mjtObj.mjOBJ_JOINT, j), 0]
      for j in BODY_JOINTS
    ]
  )
  j_hi = np.array(
    [
      m_nom.jnt_range[mj.mj_name2id(m_nom, mj.mjtObj.mjOBJ_JOINT, j), 1]
      for j in BODY_JOINTS
    ]
  )

  target_x = p0[0] + dx
  target_z = p0[2] + dz
  target_pitch = math.radians(pitch_deg)

  def res(x: np.ndarray) -> np.ndarray:
    d.qpos[:] = 0.0
    d.qpos[qpos_adr[:3]] = x
    mj.mj_kinematics(m_nom, d)
    p = d.xpos[wid]
    rr = r0.T @ d.xmat[wid].reshape(3, 3)
    pitch = math.atan2(rr[0, 2], rr[2, 2])
    return np.array([p[0] - target_x, p[2] - target_z, 0.5 * (pitch - target_pitch)])

  lo = np.maximum(j_lo[:3], Q_MIN[:3]) + 1e-4
  hi = np.minimum(j_hi[:3], Q_MAX[:3]) - 1e-4
  x0 = np.clip(np.array([0.45, 1.1, 0.55]), lo + 1e-3, hi - 1e-3)
  sol = least_squares(res, x0, bounds=(lo, hi), ftol=1e-12, xtol=1e-12)
  q = np.zeros(19, dtype=np.float64)
  q[:3] = sol.x
  q[4] = np.clip(math.radians(yaw_deg), Q_MIN[4] + 1e-3, Q_MAX[4] - 1e-3)

  d.qpos[:] = 0.0
  d.qpos[qpos_adr] = q
  mj.mj_kinematics(m_nom, d)
  p_ach = d.xpos[wid] - p0
  rr = r0.T @ d.xmat[wid].reshape(3, 3)
  pitch_ach = math.degrees(math.atan2(rr[0, 2], rr[2, 2]))
  info = {
    "target_dz_mm": dz * 1000.0,
    "target_dx_mm": dx * 1000.0,
    "target_pitch_deg": pitch_deg,
    "achieved_dz_mm": float(p_ach[2] * 1000.0),
    "achieved_dx_mm": float(p_ach[0] * 1000.0),
    "achieved_pitch_deg": float(pitch_ach),
    "q_ankle_deg": float(math.degrees(q[0])),
    "q_knee_deg": float(math.degrees(q[1])),
    "q_hip_pitch_deg": float(math.degrees(q[2])),
  }
  return q, info


def mirror_left_to_right_arm(q_l: np.ndarray) -> np.ndarray:
  """Mirror left 7-DoF arm angles to symmetric right arm in Unit-00 XML axes."""
  return -np.asarray(q_l, dtype=np.float64)


def attach_payload(
  m: mj.MjModel,
  *,
  left_kg: float = 0.0,
  right_kg: float = 0.0,
  com_forward_m: float = 0.0,
  torso_kg: float = 0.0,
) -> None:
  """Attach static payload mass(es) via exact parallel-axis theorem."""
  p_flange = np.asarray(FLANGE_OFFSET_IN_WRIST_M, dtype=np.float64)
  p_pay = p_flange + np.array([com_forward_m, 0.0, 0.0], dtype=np.float64)
  for bname, mass in (
    ("left_wrist_pitch_link", left_kg),
    ("right_wrist_pitch_link", right_kg),
  ):
    if mass <= 0.0:
      continue
    bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bname)
    m0 = float(m.body_mass[bid])
    c0 = m.body_ipos[bid].copy()
    i0 = m.body_inertia[bid].copy()
    m_new = m0 + mass
    c_new = (m0 * c0 + mass * p_pay) / m_new
    d0 = c0 - c_new
    dp = p_pay - c_new
    i_new = i0 + m0 * (np.dot(d0, d0) - d0 * d0) + mass * (np.dot(dp, dp) - dp * dp)
    m.body_mass[bid] = m_new
    m.body_ipos[bid] = c_new
    m.body_inertia[bid] = i_new

  if torso_kg > 0.0:
    bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "waist_link")
    m0 = float(m.body_mass[bid])
    i0 = m.body_inertia[bid].copy()
    # Add torso load at nominal waist_link CoM (uniform mass scaling + inertia).
    scale = (m0 + torso_kg) / m0
    m.body_mass[bid] = m0 + torso_kg
    m.body_inertia[bid] = i0 * scale

  mj.mj_setConst(m, mj.MjData(m))


def make_probe_plant(
  *,
  fixed: bool,
  use_real_sysid: bool,
  left_kg: float = 0.0,
  right_kg: float = 0.0,
  com_forward_m: float = 0.0,
  torso_kg: float = 0.0,
) -> mj.MjModel:
  m = plant(SCENE_XML, fixed=fixed, noslip=1)
  f_base = (
    UNIT00_REAL_SYSID_FRICTION_NM if use_real_sysid else UNIT00_NOMINAL_FRICTION_NM
  )
  b_base = UNIT00_REAL_SYSID_DAMPING if use_real_sysid else UNIT00_NOMINAL_DAMPING
  for idx, jname in enumerate(BODY_JOINTS):
    jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jname)
    dof = m.jnt_dofadr[jid]
    m.dof_frictionloss[dof] = float(f_base[idx])
    m.dof_damping[dof] = float(b_base[idx])
  if left_kg > 0.0 or right_kg > 0.0 or torso_kg > 0.0:
    attach_payload(
      m,
      left_kg=left_kg,
      right_kg=right_kg,
      com_forward_m=com_forward_m,
      torso_kg=torso_kg,
    )
  return m


def evaluate_self_collision(
  q_body_seq: np.ndarray, fixed: bool, stride: int = 5
) -> dict[str, Any]:
  mon_m, self_ids = build_collision_monitor(fixed)
  md = mj.MjData(mon_m)
  n_frames = 0
  hit_frames = 0
  max_pen = 0.0
  pair_hits: dict[tuple[str, str], int] = {}
  for q in q_body_seq[::stride]:
    md.qpos[-19:] = q
    mj.mj_kinematics(mon_m, md)
    mj.mj_comPos(mon_m, md)
    mj.mj_collision(mon_m, md)
    n_frames += 1
    hit = False
    for i in range(md.ncon):
      c = md.contact[i]
      g1, g2 = int(c.geom1), int(c.geom2)
      if g1 in self_ids and g2 in self_ids:
        hit = True
        pen_mm = max(0.0, -float(c.dist)) * 1000.0
        if pen_mm > max_pen:
          max_pen = pen_mm
        pair = tuple(
          sorted(
            (
              mon_m.geom(g1).name.replace("robot/", ""),
              mon_m.geom(g2).name.replace("robot/", ""),
            )
          )
        )
        pair_hits[pair] = pair_hits.get(pair, 0) + 1
    if hit:
      hit_frames += 1
  return {
    "self_collision_pct": (100.0 * hit_frames / n_frames) if n_frames else 0.0,
    "self_collision_max_pen_mm": float(max_pen),
    "self_collision_pairs": {
      f"{a} <-> {b}": v
      for (a, b), v in sorted(pair_hits.items(), key=lambda kv: -kv[1])
    },
  }


def build_torso_sweep_traj(
  m_nom: mj.MjModel,
  *,
  dz: float,
  dx: float,
  pitch_deg: float,
  yaw_sweep_deg: float = 0.0,
  ramp_s: float = 3.0,
  hold_s: float = 2.0,
  sweep_s: float = 5.0,
  arm_q_left: np.ndarray | None = None,
  arm_lift_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, slice, dict[str, float]]:
  """Build smooth C2 trajectory from q=0 to target torso pose (+ optional yaw/arm)."""
  q_tgt, ik_info = solve_torso_pose(m_nom, dz, dx, pitch_deg, yaw_deg=0.0)
  if arm_q_left is not None:
    q_tgt[5:12] = arm_q_left
    q_tgt[12:19] = mirror_left_to_right_arm(arm_q_left)

  total_s = (
    ramp_s + hold_s + (sweep_s if (yaw_sweep_deg > 0 or arm_lift_rad > 0) else 0.0)
  )
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT
  q_ref = np.zeros((n, 19), dtype=np.float64)
  dq_ref = np.zeros((n, 19), dtype=np.float64)

  w = quintic_smooth(t / ramp_s)
  dw = quintic_smooth_deriv(t / ramp_s, ramp_s)
  q_ref[:] = w[:, None] * q_tgt[None, :]
  dq_ref[:] = dw[:, None] * q_tgt[None, :]

  t_sw0 = ramp_s + hold_s
  if yaw_sweep_deg > 0.0:
    amp = math.radians(yaw_sweep_deg)
    tau = np.clip((t - t_sw0) / sweep_s, 0.0, 1.0)
    mask = (t >= t_sw0) & (t <= t_sw0 + sweep_s)
    # Smooth 1-cycle sine with quintic window at start/end.
    omega = 2.0 * math.pi / sweep_s
    q_ref[mask, 4] += amp * np.sin(omega * (t[mask] - t_sw0))
    dq_ref[mask, 4] += amp * omega * np.cos(omega * (t[mask] - t_sw0))
    # Smooth transition of velocity at t_sw0 using raised window on derivative.
    win = np.sin(math.pi * tau[mask]) ** 2
    dwin = (
      2.0
      * np.sin(math.pi * tau[mask])
      * np.cos(math.pi * tau[mask])
      * (math.pi / sweep_s)
    )
    q_ref[mask, 4] = q_tgt[4] + amp * win * np.sin(omega * (t[mask] - t_sw0))
    dq_ref[mask, 4] = amp * (
      dwin * np.sin(omega * (t[mask] - t_sw0))
      + win * omega * np.cos(omega * (t[mask] - t_sw0))
    )

  if arm_lift_rad > 0.0:
    mask = (t >= t_sw0) & (t <= t_sw0 + sweep_s)
    tau = np.clip((t - t_sw0) / sweep_s, 0.0, 1.0)
    win = np.sin(math.pi * tau[mask]) ** 2
    dwin = (
      2.0
      * np.sin(math.pi * tau[mask])
      * np.cos(math.pi * tau[mask])
      * (math.pi / sweep_s)
    )
    omega = 2.0 * math.pi / sweep_s
    # Gentle symmetric elbow+shoulder lift/lower (<=0.5 rad/s).
    s_val = arm_lift_rad * win * np.sin(omega * (t[mask] - t_sw0))
    ds_val = arm_lift_rad * (
      dwin * np.sin(omega * (t[mask] - t_sw0))
      + win * omega * np.cos(omega * (t[mask] - t_sw0))
    )
    q_ref[mask, 5] += -0.6 * s_val
    dq_ref[mask, 5] += -0.6 * ds_val
    q_ref[mask, 8] += 0.8 * s_val
    dq_ref[mask, 8] += 0.8 * ds_val
    q_ref[mask, 12] += 0.6 * s_val
    dq_ref[mask, 12] += 0.6 * ds_val
    q_ref[mask, 15] += -0.8 * s_val
    dq_ref[mask, 15] += -0.8 * ds_val

  q_ref = np.clip(q_ref, Q_MIN + 1e-4, Q_MAX - 1e-4)
  hold_slice = slice(
    int(round((ramp_s + 0.5) / DT)), int(round((ramp_s + hold_s) / DT))
  )
  return q_ref, dq_ref, hold_slice, ik_info


def build_dynamic_squat_traj(
  m_nom: mj.MjModel, dz: float = -0.40
) -> tuple[np.ndarray, np.ndarray, slice, dict[str, float]]:
  """0 -> dz (-400 mm) -> 0 smooth C2 squat trajectory (9.0 s)."""
  q_low, ik_info = solve_torso_pose(m_nom, dz, 0.0, 0.0)
  total_s = 9.0
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT
  s = np.zeros(n, dtype=np.float64)
  ds = np.zeros(n, dtype=np.float64)

  # [0, 3.0]: 0 -> 1; [3.0, 4.5]: hold 1; [4.5, 7.5]: 1 -> 0; [7.5, 9.0]: hold 0
  m1 = t <= 3.0
  s[m1] = quintic_smooth(t[m1] / 3.0)
  ds[m1] = quintic_smooth_deriv(t[m1] / 3.0, 3.0)
  m2 = (t > 3.0) & (t <= 4.5)
  s[m2] = 1.0
  m3 = (t > 4.5) & (t <= 7.5)
  s[m3] = 1.0 - quintic_smooth((t[m3] - 4.5) / 3.0)
  ds[m3] = -quintic_smooth_deriv((t[m3] - 4.5) / 3.0, 3.0)

  q_ref = s[:, None] * q_low[None, :]
  dq_ref = ds[:, None] * q_low[None, :]
  hold_slice = slice(int(round(3.3 / DT)), int(round(4.5 / DT)))
  return q_ref, dq_ref, hold_slice, ik_info


def build_low_pick_6dof_traj(
  m_nom: mj.MjModel,
) -> tuple[np.ndarray, np.ndarray, slice, dict[str, float]]:
  """Deep squat (dz=-380, dx=+180, pitch=22) + dual-arm 6-DoF IK arcs (10.0 s)."""
  q_squat, ik_info = solve_torso_pose(m_nom, -0.38, 0.18, 22.0)
  ik_cfg = Unit00IKConfig(
    metric_weights=(
      1e4,
      1e4,
      1e4,
      1e4,
      1e4,
      1.0,
      1.2,
      1.0,
      1.0,
      0.8,
      0.8,
      0.8,
      1.0,
      1.2,
      1.0,
      1.0,
      0.8,
      0.8,
      0.8,
    ),
    nominal_weights=(
      1e4,
      1e4,
      1e4,
      1e4,
      1e4,
      0.4,
      0.6,
      0.5,
      0.4,
      0.5,
      0.5,
      0.5,
      0.4,
      0.6,
      0.5,
      0.4,
      0.5,
      0.5,
      0.5,
    ),
    q_nominal=tuple(q_squat.tolist()),
  )
  ik = Unit00WholeBodyIK(model=m_nom, cfg=ik_cfg)
  p_base, quat_base = ik.forward_kinematics(q_squat)

  total_s = 10.0
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT
  q_ref = np.zeros((n, 19), dtype=np.float64)

  # [0, 3.0]: ramp 0 -> q_squat; [3.0, 4.0]: hold; [4.0, 10.0]: 6-DoF dual-arm arcs.
  w = quintic_smooth(t / 3.0)
  q_ref[:] = w[:, None] * q_squat[None, :]

  # Solve IK at 50 Hz (every 10 substeps) for t in [4.0, 10.0], then cubic-interp.
  k_start = int(round(4.0 / DT))
  arc_steps = list(range(k_start, n, 10))
  if arc_steps[-1] != n - 1:
    arc_steps.append(n - 1)
  q_arc = np.empty((len(arc_steps), 19), dtype=np.float64)
  q_prev = q_squat.copy()
  dur_arc = total_s - 4.0
  for idx, k in enumerate(arc_steps):
    tau = (t[k] - 4.0) / dur_arc
    env = math.sin(math.pi * tau) ** 2
    ang = 2.0 * math.pi * tau
    dp_l = env * np.array(
      [
        0.08 * math.sin(ang),
        0.06 * math.sin(2 * ang),
        -0.10 * (1.0 - math.cos(ang)) * 0.5,
      ]
    )
    dp_r = env * np.array(
      [
        0.08 * math.sin(ang),
        -0.06 * math.sin(2 * ang),
        -0.10 * (1.0 - math.cos(ang)) * 0.5,
      ]
    )
    dq_l = euler_xyz_to_quat_wxyz(
      env * math.radians(15.0) * math.sin(ang),
      env * math.radians(20.0) * math.sin(ang),
      env * math.radians(15.0) * math.sin(2 * ang),
    )
    dq_r = euler_xyz_to_quat_wxyz(
      -env * math.radians(15.0) * math.sin(ang),
      env * math.radians(20.0) * math.sin(ang),
      -env * math.radians(15.0) * math.sin(2 * ang),
    )
    p_tgt = np.stack([p_base[0] + dp_l, p_base[1] + dp_r], axis=0)
    quat_tgt = np.stack(
      [quat_mul_np(dq_l, quat_base[0]), quat_mul_np(dq_r, quat_base[1])], axis=0
    )
    sol = ik.solve(p_tgt, quat_tgt, q_init=q_prev, q_prev=q_prev)
    q_sol = sol.q.copy()
    q_sol[:5] = q_squat[:5]
    q_arc[idx] = q_sol
    q_prev = q_sol

  t_arc = t[arc_steps]
  for j in range(19):
    q_ref[k_start:, j] = np.interp(t[k_start:], t_arc, q_arc[:, j])
  q_ref = np.clip(q_ref, Q_MIN + 1e-4, Q_MAX - 1e-4)
  dq_ref = np.gradient(q_ref, DT, axis=0)
  hold_slice = slice(int(round(3.2 / DT)), int(round(4.0 / DT)))
  return q_ref, dq_ref, hold_slice, ik_info


def build_mobile_squat_cruise_traj(
  m_nom: mj.MjModel, dz: float = -0.25, vx_peak: float = 0.35
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, slice, dict[str, float]]:
  """Mobile squat-cruise: squat to dz=-250 mm, then vx=+0.35 -> 0 -> -0.35 -> 0."""
  q_sq, ik_info = solve_torso_pose(m_nom, dz, 0.0, 0.0)
  total_s = 12.0
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT

  w = quintic_smooth(t / 2.5)
  dw = quintic_smooth_deriv(t / 2.5, 2.5)
  q_ref = w[:, None] * q_sq[None, :]
  dq_ref = dw[:, None] * q_sq[None, :]

  vx = np.zeros(n, dtype=np.float64)
  wz = np.zeros(n, dtype=np.float64)
  # [3.0, 4.0] ramp 0 -> +vx, [4.0, 6.0] hold +vx, [6.0, 7.0] ramp +vx -> 0,
  # [7.5, 8.5] ramp 0 -> -vx, [8.5, 10.5] hold -vx, [10.5, 11.5] ramp -vx -> 0
  for k, tk in enumerate(t):
    if 3.0 <= tk < 4.0:
      vx[k] = vx_peak * float(quintic_smooth((tk - 3.0) / 1.0))
    elif 4.0 <= tk < 6.0:
      vx[k] = vx_peak
    elif 6.0 <= tk < 7.0:
      vx[k] = vx_peak * (1.0 - float(quintic_smooth((tk - 6.0) / 1.0)))
    elif 7.5 <= tk < 8.5:
      vx[k] = -vx_peak * float(quintic_smooth((tk - 7.5) / 1.0))
    elif 8.5 <= tk < 10.5:
      vx[k] = -vx_peak
    elif 10.5 <= tk < 11.5:
      vx[k] = -vx_peak * (1.0 - float(quintic_smooth((tk - 10.5) / 1.0)))

  hold_slice = slice(int(round(4.0 / DT)), int(round(11.5 / DT)))
  return q_ref, dq_ref, vx, wz, hold_slice, ik_info


def build_carry_traj(
  m_nom: mj.MjModel,
  *,
  arm_q_left: np.ndarray,
  max_vel_rad_s: float = 0.70,
  total_s: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, slice]:
  """Smooth bimanual carry trajectory with peak joint speed <= max_vel_rad_s."""
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT
  q0 = np.zeros(19, dtype=np.float64)
  q0[5:12] = arm_q_left
  q0[12:19] = mirror_left_to_right_arm(arm_q_left)

  # Ramp from 0 to q0 over 2.0 s, then smooth lift/shift/place over 8.0 s.
  w = quintic_smooth(t / 2.0)
  dw = quintic_smooth_deriv(t / 2.0, 2.0)
  q_ref = w[:, None] * q0[None, :]
  dq_ref = dw[:, None] * q0[None, :]

  mask = t >= 2.5
  tau = (t[mask] - 2.5) / (total_s - 2.5)
  env = np.sin(math.pi * tau) ** 2
  denv = (
    2.0 * np.sin(math.pi * tau) * np.cos(math.pi * tau) * (math.pi / (total_s - 2.5))
  )
  om1 = 2.0 * math.pi / (total_s - 2.5)
  s1 = env * np.sin(om1 * (t[mask] - 2.5))
  ds1 = denv * np.sin(om1 * (t[mask] - 2.5)) + env * om1 * np.cos(om1 * (t[mask] - 2.5))
  s2 = env * np.sin(2.0 * om1 * (t[mask] - 2.5))
  ds2 = denv * np.sin(2.0 * om1 * (t[mask] - 2.5)) + env * 2.0 * om1 * np.cos(
    2.0 * om1 * (t[mask] - 2.5)
  )

  # Gentle symmetric arm lift + slight reach + yaw turn (peak dq <= 0.7 rad/s).
  deltas = np.zeros((19, 2), dtype=np.float64)
  deltas[4, 0] = 0.20  # waist yaw
  deltas[5, 0] = -0.22  # L shoulder pitch
  deltas[8, 0] = 0.25  # L elbow
  deltas[10, 1] = 0.15  # L wrist yaw
  deltas[12, 0] = 0.22  # R shoulder pitch
  deltas[15, 0] = -0.25  # R elbow
  deltas[17, 1] = -0.15  # R wrist yaw

  dq_wave = s1[:, None] * deltas[None, :, 0] + s2[:, None] * deltas[None, :, 1]
  ddq_wave = ds1[:, None] * deltas[None, :, 0] + ds2[:, None] * deltas[None, :, 1]
  peak_v = float(np.max(np.abs(ddq_wave)))
  scale = min(1.0, max_vel_rad_s / max(peak_v, 1e-6))
  q_ref[mask] += scale * dq_wave
  dq_ref[mask] += scale * ddq_wave
  q_ref = np.clip(q_ref, Q_MIN + 1e-4, Q_MAX - 1e-4)
  hold_slice = slice(int(round(2.5 / DT)), n)
  return q_ref, dq_ref, hold_slice


@dataclass(frozen=True)
class RolloutConfig:
  name: str
  fixed: bool
  use_real_sysid: bool
  left_kg: float = 0.0
  right_kg: float = 0.0
  com_forward_m: float = 0.0
  torso_kg: float = 0.0
  op_torque_ratio: float = 0.78
  use_hal_leg_limits: bool = False
  dyn_pickup_kg: float = 0.0
  dyn_t_on: float = 2.0
  dyn_t_off: float = 6.0
  dyn_ramp_s: float = 0.20


def run_probe_rollout(
  cfg: RolloutConfig,
  q_ref: np.ndarray,
  dq_ref: np.ndarray,
  policy: PolicyRunner,
  obs_mean: np.ndarray,
  obs_denom: np.ndarray,
  *,
  vx_arr: np.ndarray | None = None,
  wz_arr: np.ndarray | None = None,
  hold_slice: slice | None = None,
  decimation: int = 5,
) -> dict[str, Any]:
  """Run a full 500 Hz NoSlip=1 MuJoCo rollout with deploy guard + diagnostics."""
  m_nom = plant(SCENE_XML, fixed=cfg.fixed, noslip=1)
  m = make_probe_plant(
    fixed=cfg.fixed,
    use_real_sysid=cfg.use_real_sysid,
    left_kg=cfg.left_kg,
    right_kg=cfg.right_kg,
    com_forward_m=cfg.com_forward_m,
    torso_kg=cfg.torso_kg,
  )
  d = mj.MjData(m)
  mj.mj_resetData(m, d)
  d.qpos[-19:] = q_ref[0]
  d.qvel[-19:] = dq_ref[0]
  mj.mj_forward(m, d)

  n = len(q_ref)
  if vx_arr is None:
    vx_arr = np.zeros(n, dtype=np.float64)
  if wz_arr is None:
    wz_arr = np.zeros(n, dtype=np.float64)

  effort_lim = EFFORT_SIM.copy()
  if cfg.use_hal_leg_limits:
    effort_lim[:5] = EFFORT_HAL[:5]
    # Also widen MuJoCo actuator ctrlrange on legs for this diagnostic run.
    for i in range(5):
      m.actuator_ctrlrange[2 + i] = [-EFFORT_HAL[i], EFFORT_HAL[i]]

  guard_cfg = Unit00SafetyGuardCfg(
    policy_dt_s=decimation * DT,
    effort_limit=tuple(effort_lim.tolist()),
  )
  guard = Unit00SafetyGuard(guard_cfg)
  guard.reset(q_ref[0])

  obs_builder = Unit00MobileActorObsBuilder(model=m_nom, step_dt=decimation * DT)
  obs_builder.reset()

  base_id = m.body("base_link").id
  lw_id = m.body("left_wrist_pitch_link").id
  rw_id = m.body("right_wrist_pitch_link").id
  lf_id = m.body(FLANGES[0]).id
  rf_id = m.body(FLANGES[1]).id
  p_com_off = np.array([cfg.com_forward_m, 0.0, 0.0], dtype=np.float64)

  states = np.empty((n, m.nq), dtype=np.float64)
  vels = np.empty((n, m.nv), dtype=np.float64)
  taus = np.empty((n, 19), dtype=np.float64)
  taus_raw = np.empty((n, 19), dtype=np.float64)
  com_local = np.empty((n, 3), dtype=np.float64)

  last_act = np.zeros(19, dtype=np.float32)
  delta_q_cmd = np.zeros(19, dtype=np.float64)
  diverged = False
  max_z_sigma = 0.0
  max_z_dim = 0
  op_cap_steps = 0
  sim98_steps = 0
  sim100_steps = 0
  dyn_pickup_spike_mm = 0.0
  dyn_release_spike_mm = 0.0

  for k in range(n):
    t_now = k * DT
    q_body = d.qpos[-19:].copy()
    dq_body = d.qvel[-19:].copy()
    if cfg.fixed:
      vb_true = np.zeros(3, dtype=np.float64)
    else:
      vb_true = world_to_body_planar_vel_np(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2])

    # Dynamic pickup/release external wrench (L6).
    d.xfrc_applied[:] = 0.0
    if cfg.dyn_pickup_kg > 0.0:
      if t_now < cfg.dyn_t_on:
        m_ext = 0.0
      elif t_now < cfg.dyn_t_on + cfg.dyn_ramp_s:
        m_ext = cfg.dyn_pickup_kg * (t_now - cfg.dyn_t_on) / cfg.dyn_ramp_s
      elif t_now < cfg.dyn_t_off:
        m_ext = cfg.dyn_pickup_kg
      elif t_now < cfg.dyn_t_off + cfg.dyn_ramp_s:
        m_ext = cfg.dyn_pickup_kg * (1.0 - (t_now - cfg.dyn_t_off) / cfg.dyn_ramp_s)
      else:
        m_ext = 0.0
      if m_ext > 0.0:
        f_w = np.array([0.0, 0.0, -m_ext * 9.81], dtype=np.float64)
        for bid, fid in ((lw_id, lf_id), (rw_id, rf_id)):
          p_w = d.xpos[fid] + d.xmat[fid].reshape(3, 3) @ p_com_off
          tau_w = np.cross(p_w - d.xipos[bid], f_w)
          d.xfrc_applied[bid, :3] = f_w
          d.xfrc_applied[bid, 3:] = tau_w

    if k % decimation == 0:
      p_idx = [min(k + s, n - 1) for s in PREVIEW_STEPS]
      obs = obs_builder.build(
        q=q_body,
        dq=dq_body,
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        future_q_ref=q_ref[p_idx],
        future_dq_ref=dq_ref[p_idx],
        last_action=last_act,
        base_vel_body=vb_true,
        base_cmd_curr=np.array([vx_arr[k], wz_arr[k]]),
        future_base_cmd=np.column_stack((vx_arr[p_idx], wz_arr[p_idx])),
      )
      z = np.abs((obs.astype(np.float64) - obs_mean) / obs_denom)
      z_idx = int(np.argmax(z))
      z_max = float(z[z_idx])
      if z_max > max_z_sigma:
        max_z_sigma = z_max
        max_z_dim = z_idx

      raw_act = policy.act(obs)
      res_g = guard.step(
        now_s=t_now,
        obs=obs,
        raw_action=raw_act,
        q_meas=q_body,
        dq_meas=dq_body,
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        base_vel_body=vb_true,
        sensor_stamp_s=t_now,
      )
      delta_q_cmd = res_g.delta_q_safe
      last_act = np.clip(raw_act, -2.0, 2.0).astype(np.float32)

    if guard.mode == GuardMode.ESTOP_HOLD:
      tau_raw = guard._hold_kp * (guard._hold_q - q_body) - guard._hold_kd * dq_body
      tau_b = np.clip(tau_raw, -effort_lim, effort_lim)
    else:
      dq_c = np.clip(dq_ref[k], -DQ_MAX, DQ_MAX)
      tau_raw = KP * (q_ref[k] + delta_q_cmd - q_body) + KD * (dq_c - dq_body)
      tau_b = _guarded_body_torque_np(
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        delta_q=delta_q_cmd,
        q_curr=q_body,
        dq_curr=dq_body,
        kp_eff=KP,
        kd_eff=KD,
        effort_lim=effort_lim,
        q_min=Q_MIN,
        q_max=Q_MAX,
        dq_max=DQ_MAX,
        strict_lock_legs=False,
        operational_torque_ratio=cfg.op_torque_ratio,
      )

    if cfg.fixed:
      d.ctrl[:2] = 0.0
    else:
      d.ctrl[:2] = compute_wheel_ctrl_np(
        float(vx_arr[k]), float(wz_arr[k]), d.qvel[3:5], spec=DEFAULT_WHEEL_SPEC
      )
    d.ctrl[2:] = tau_b

    states[k] = d.qpos
    vels[k] = d.qvel
    taus[k] = tau_b
    taus_raw[k] = tau_raw
    rb = d.xmat[base_id].reshape(3, 3)
    com_local[k] = rb.T @ (d.subtree_com[base_id] - d.xpos[base_id])

    ratios_sim = np.abs(tau_b) / EFFORT_SIM
    if np.any(np.abs(tau_raw) >= cfg.op_torque_ratio * effort_lim - 1e-6):
      op_cap_steps += 1
    if np.any(ratios_sim >= 0.98 - 1e-6):
      sim98_steps += 1
    if np.any(ratios_sim >= 1.0 - 1e-6):
      sim100_steps += 1
    if (
      not np.all(np.isfinite(d.qpos)) or float(np.max(np.abs(q_body - q_ref[k]))) > 1.2
    ):
      diverged = True

    if k < n - 1:
      mj.mj_step(m, d)

  # Extract flange poses (actual vs reference) in local base frame.
  ref_states = np.zeros((n, m_nom.nq), dtype=np.float64)
  ref_states[:, -19:] = q_ref
  fpos_act, fquat_act, _, _ = extract_flange_poses(m_nom, states)
  fpos_ref, fquat_ref, _, _ = extract_flange_poses(m_nom, ref_states)

  pos_err_mm = np.linalg.norm(fpos_act - fpos_ref, axis=-1) * 1000.0
  rot_err_deg = np.stack(
    (
      _quat_geodesic_deg(fquat_act[:, 0], fquat_ref[:, 0]),
      _quat_geodesic_deg(fquat_act[:, 1], fquat_ref[:, 1]),
    ),
    axis=1,
  )
  q_err_signed_deg = np.degrees(states[:, -19:] - q_ref)
  q_err_abs_deg = np.abs(q_err_signed_deg)

  if cfg.dyn_pickup_kg > 0.0:
    t_arr = np.arange(n, dtype=np.float64) * DT
    m_on = (t_arr >= cfg.dyn_t_on) & (t_arr <= cfg.dyn_t_on + 1.0)
    m_off = (t_arr >= cfg.dyn_t_off) & (t_arr <= cfg.dyn_t_off + 1.0)
    dyn_pickup_spike_mm = float(np.max(pos_err_mm[m_on]))
    dyn_release_spike_mm = float(np.max(pos_err_mm[m_off]))

  # ZMP margin (mm).
  if cfg.fixed:
    zmp_x = com_local[:, 0]
    zmp_y = com_local[:, 1]
  else:
    v_body = world_to_body_planar_vel_np(
      states[:, 2], vels[:, 0], vels[:, 1], vels[:, 2]
    )
    a_body = np.gradient(v_body, DT, axis=0)
    zmp_x = com_local[:, 0] - (com_local[:, 2] / 9.81) * a_body[:, 0]
    zmp_y = com_local[:, 1] - (com_local[:, 2] / 9.81) * a_body[:, 1]
  zmp_margin_mm = (
    np.minimum(
      np.minimum(zmp_x - SUPPORT_X_MIN, SUPPORT_X_MAX - zmp_x),
      SUPPORT_Y_HALF - np.abs(zmp_y),
    )
    * 1000.0
  )

  # Torque statistics vs SIM and vs HAL PT limits.
  sim_ratios = np.abs(taus) / EFFORT_SIM[None, :]
  hal_ratios = np.abs(taus) / EFFORT_HAL[None, :]
  raw_sim_ratios = np.abs(taus_raw) / EFFORT_SIM[None, :]
  sim_j_max = np.max(sim_ratios, axis=0)
  hal_j_max = np.max(hal_ratios, axis=0)
  raw_j_max = np.max(raw_sim_ratios, axis=0)
  sim_peak_j = int(np.argmax(sim_j_max))
  hal_peak_j = int(np.argmax(hal_j_max))
  raw_peak_j = int(np.argmax(raw_j_max))

  sl = hold_slice if hold_slice is not None else slice(0, n)
  sc_info = evaluate_self_collision(states[:, -19:], fixed=cfg.fixed, stride=5)

  fl_l_rmse = float(np.sqrt(np.mean(pos_err_mm[:, 0] ** 2)))
  fl_r_rmse = float(np.sqrt(np.mean(pos_err_mm[:, 1] ** 2)))
  fl_hold_rmse = float(
    0.5
    * (
      np.sqrt(np.mean(pos_err_mm[sl, 0] ** 2))
      + np.sqrt(np.mean(pos_err_mm[sl, 1] ** 2))
    )
  )
  rot_rmse = float(
    0.5
    * (
      np.sqrt(np.mean(rot_err_deg[:, 0] ** 2))
      + np.sqrt(np.mean(rot_err_deg[:, 1] ** 2))
    )
  )

  return {
    "name": cfg.name,
    "scenario": "S_REAL_SYSID" if cfg.use_real_sysid else "S1_nominal",
    "fixed": cfg.fixed,
    "op_torque_ratio": cfg.op_torque_ratio,
    "use_hal_leg_limits": cfg.use_hal_leg_limits,
    "duration_s": round((n - 1) * DT, 2),
    "diverged": bool(diverged),
    "flange_pos_rmse_mm": round(0.5 * (fl_l_rmse + fl_r_rmse), 3),
    "flange_l_rmse_mm": round(fl_l_rmse, 3),
    "flange_r_rmse_mm": round(fl_r_rmse, 3),
    "flange_pos_hold_rmse_mm": round(fl_hold_rmse, 3),
    "flange_pos_peak_mm": round(float(np.max(pos_err_mm)), 3),
    "flange_rot_rmse_deg": round(rot_rmse, 3),
    "flange_rot_peak_deg": round(float(np.max(rot_err_deg)), 3),
    "q19_rmse_deg": round(float(np.sqrt(np.mean(q_err_abs_deg**2))), 3),
    "ankle_sag_hold_mean_deg": round(float(np.mean(q_err_signed_deg[sl, 0])), 3),
    "ankle_sag_peak_abs_deg": round(float(np.max(q_err_abs_deg[:, 0])), 3),
    "knee_sag_hold_mean_deg": round(float(np.mean(q_err_signed_deg[sl, 1])), 3),
    "knee_sag_peak_abs_deg": round(float(np.max(q_err_abs_deg[:, 1])), 3),
    "hip_pitch_sag_hold_mean_deg": round(float(np.mean(q_err_signed_deg[sl, 2])), 3),
    "hip_pitch_sag_peak_abs_deg": round(float(np.max(q_err_abs_deg[:, 2])), 3),
    "peak_tau_pct_sim": round(float(sim_j_max[sim_peak_j] * 100.0), 2),
    "peak_tau_sim_joint": BODY_JOINTS[sim_peak_j],
    "peak_tau_pct_hal": round(float(hal_j_max[hal_peak_j] * 100.0), 2),
    "peak_tau_hal_joint": BODY_JOINTS[hal_peak_j],
    "peak_tau_raw_pct_sim": round(float(raw_j_max[raw_peak_j] * 100.0), 2),
    "peak_tau_raw_joint": BODY_JOINTS[raw_peak_j],
    "sat_steps_op_cap": int(op_cap_steps),
    "sat_steps_sim98": int(sim98_steps),
    "sat_steps_sim100": int(sim100_steps),
    "total_phy_steps": int(n),
    "zmp_min_margin_mm": round(float(np.min(zmp_margin_mm)), 2),
    "guard_trips": int(guard.diag.fault_events),
    "guard_mode_final": guard.mode.value,
    "guard_fault_reason": guard.diag.last_fault_reason,
    "slew_clamp_steps": int(guard.diag.slew_clamp_steps),
    "action_clamp_steps": int(guard.diag.action_clamp_steps),
    "obs_zscore_max_sigma": round(max_z_sigma, 2),
    "obs_zscore_max_dim": int(max_z_dim),
    "obs_zscore_max_label": obs_block_label(max_z_dim),
    "dyn_pickup_spike_mm": round(dyn_pickup_spike_mm, 3),
    "dyn_release_spike_mm": round(dyn_release_spike_mm, 3),
    **sc_info,
  }


def run_l0_official_181s(
  onnx_path: Path, use_real_sysid: bool, obs_mean: np.ndarray, obs_denom: np.ndarray
) -> dict[str, Any]:
  """L0: Official 181.5 s ±40 mm sanity check matching P7.2 baseline."""
  m_nom = plant(SCENE_XML, fixed=True, noslip=1)
  m = make_probe_plant(fixed=True, use_real_sysid=use_real_sysid)
  d = mj.MjData(m)
  mj.mj_resetData(m, d)
  mj.mj_forward(m, d)

  stream, off_ref = solve_or_load_locked_leg_official_ref(
    Path("docs/benchmarks/unit00_p7/ik_official_locked_leg_ref.npz")
  )
  q_ref = off_ref["q"]
  dq_ref = off_ref["dq"]
  fut_q = off_ref["fut_q_100hz"]
  fut_dq = off_ref["fut_dq_100hz"]
  n = len(q_ref)
  decimation = 5

  policy = PolicyRunner(onnx_path)
  guard = Unit00SafetyGuard(Unit00SafetyGuardCfg(policy_dt_s=decimation * DT))
  guard.reset(q_ref[0])
  obs_builder = Unit00MobileActorObsBuilder(model=m_nom, step_dt=decimation * DT)
  obs_builder.reset()

  l_id = m.body(FLANGES[0]).id
  r_id = m.body(FLANGES[1]).id
  ee_l = np.empty((n, 3), dtype=np.float64)
  ee_r = np.empty((n, 3), dtype=np.float64)
  q_rec = np.empty((n, 19), dtype=np.float64)
  peak_sim = 0.0
  peak_hal = 0.0
  sat_sim = 0
  op_cap = 0
  max_z = 0.0
  max_z_dim = 0
  diverged = False
  last_act = np.zeros(19, dtype=np.float32)
  delta_q_cmd = np.zeros(19, dtype=np.float64)
  zero_vb = np.zeros(3, dtype=np.float64)
  zero_cmd = np.zeros(2, dtype=np.float64)
  zero_fcmd = np.zeros((4, 2), dtype=np.float64)

  for k in range(n):
    q_body = d.qpos[-19:].copy()
    dq_body = d.qvel[-19:].copy()
    if k % decimation == 0:
      pidx = k // decimation
      obs = obs_builder.build(
        q=q_body,
        dq=dq_body,
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        future_q_ref=fut_q[pidx],
        future_dq_ref=fut_dq[pidx],
        last_action=last_act,
        base_vel_body=zero_vb,
        base_cmd_curr=zero_cmd,
        future_base_cmd=zero_fcmd,
      )
      z = np.abs((obs.astype(np.float64) - obs_mean) / obs_denom)
      zi = int(np.argmax(z))
      if float(z[zi]) > max_z:
        max_z = float(z[zi])
        max_z_dim = zi
      raw_act = policy.act(obs)
      res_g = guard.step(
        now_s=k * DT,
        obs=obs,
        raw_action=raw_act,
        q_meas=q_body,
        dq_meas=dq_body,
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        base_vel_body=zero_vb,
        sensor_stamp_s=k * DT,
      )
      delta_q_cmd = res_g.delta_q_safe
      last_act = np.clip(raw_act, -2.0, 2.0).astype(np.float32)

    dq_c = np.clip(dq_ref[k], -DQ_MAX, DQ_MAX)
    tau_raw = KP * (q_ref[k] + delta_q_cmd - q_body) + KD * (dq_c - dq_body)
    tau_b = _guarded_body_torque_np(
      q_ref=q_ref[k],
      dq_ref=dq_ref[k],
      delta_q=delta_q_cmd,
      q_curr=q_body,
      dq_curr=dq_body,
      kp_eff=KP,
      kd_eff=KD,
      effort_lim=EFFORT_SIM,
      q_min=Q_MIN,
      q_max=Q_MAX,
      dq_max=DQ_MAX,
      strict_lock_legs=False,
      operational_torque_ratio=0.78,
    )
    d.ctrl[:2] = 0.0
    d.ctrl[2:] = tau_b
    ee_l[k] = d.xpos[l_id]
    ee_r[k] = d.xpos[r_id]
    q_rec[k] = q_body
    r_sim = np.abs(tau_b) / EFFORT_SIM
    r_hal = np.abs(tau_b) / EFFORT_HAL
    peak_sim = max(peak_sim, float(np.max(r_sim)))
    peak_hal = max(peak_hal, float(np.max(r_hal)))
    if np.any(np.abs(tau_raw) >= 0.78 * EFFORT_SIM - 1e-6):
      op_cap += 1
    if np.any(r_sim >= 1.0 - 1e-6):
      sat_sim += 1
    if (
      not np.all(np.isfinite(d.qpos)) or float(np.max(np.abs(q_body - q_ref[k]))) > 1.2
    ):
      diverged = True
    if k < n - 1:
      mj.mj_step(m, d)

  scores = score_official_metrics(stream, ee_l[::CMD_SUBSTEPS], ee_r[::CMD_SUBSTEPS])
  fk_l, fk_r = _compute_ref_flanges_fixed(m_nom, q_ref)
  lags = _compute_sine_phase_lag_ms_500hz(stream, ee_l, ee_r, fk_l, fk_r)
  sc_info = evaluate_self_collision(q_rec, fixed=True, stride=5)
  return {
    "name": "L0_official_181s_0kg",
    "scenario": "S_REAL_SYSID" if use_real_sysid else "S1_nominal",
    "diverged": bool(diverged),
    "combo_mean_3d_rmse_mm": round(
      0.5
      * (
        scores["combo"]["arms"]["L"]["rmse_3d_mm"]
        + scores["combo"]["arms"]["R"]["rmse_3d_mm"]
      ),
      3,
    ),
    "hold_mean_rmse_mm": round(
      0.5
      * (scores["hold"]["steady_abs_rms_l_mm"] + scores["hold"]["steady_abs_rms_r_mm"]),
      3,
    ),
    "p2p_end_mean_mm": round(
      float(
        np.mean(
          [
            a["end_err_mm"]
            for leg in scores["p2p"]["legs"]
            for a in leg["arms"].values()
          ]
        )
      ),
      3,
    ),
    "sine_mean_lag_ms": round(float(lags["sine_mean_lag_ms"]), 2),
    "q19_rmse_deg": round(float(np.degrees(np.sqrt(np.mean((q_rec - q_ref) ** 2)))), 3),
    "peak_tau_pct_sim": round(peak_sim * 100.0, 2),
    "peak_tau_pct_hal": round(peak_hal * 100.0, 2),
    "sat_steps_op_cap": int(op_cap),
    "sat_steps_sim100": int(sat_sim),
    "guard_trips": int(guard.diag.fault_events),
    "obs_zscore_max_sigma": round(max_z, 2),
    "obs_zscore_max_label": obs_block_label(max_z_dim),
    **sc_info,
  }


def _run_job(job: dict[str, Any]) -> tuple[str, dict[str, Any]]:
  onnx_path = Path(job["onnx_path"])
  obs_mean, obs_denom = load_onnx_normalizer(onnx_path)
  kind = job["kind"]
  m_nom = plant(SCENE_XML, fixed=True, noslip=1)

  if kind == "L0":
    res = run_l0_official_181s(onnx_path, job["use_real_sysid"], obs_mean, obs_denom)
    return job["key"], res

  policy = PolicyRunner(onnx_path)
  ik_info: dict[str, float] | None = None
  vx_arr = None
  wz_arr = None
  hold_slice = None

  if kind == "workspace_pose":
    q_ref, dq_ref, hold_slice, ik_info = build_torso_sweep_traj(
      m_nom,
      dz=job["dz"],
      dx=job["dx"],
      pitch_deg=job["pitch_deg"],
      yaw_sweep_deg=job.get("yaw_sweep_deg", 0.0),
      arm_lift_rad=job.get("arm_lift_rad", 0.0),
    )
  elif kind == "dyn_squat":
    q_ref, dq_ref, hold_slice, ik_info = build_dynamic_squat_traj(m_nom, dz=-0.40)
  elif kind == "low_pick":
    q_ref, dq_ref, hold_slice, ik_info = build_low_pick_6dof_traj(m_nom)
  elif kind == "mobile_squat_cruise":
    q_ref, dq_ref, vx_arr, wz_arr, hold_slice, ik_info = build_mobile_squat_cruise_traj(
      m_nom, dz=-0.25, vx_peak=0.35
    )
  elif kind == "mobile_20s":
    ref = dict(np.load("docs/benchmarks/unit00_p6/reference.npz"))
    ik_ref = dict(np.load("docs/benchmarks/unit00_p6/ik_reference.npz"))
    q_ref = ik_ref["q_ref"]
    dq_ref = ik_ref["dq_ref"]
    vx_arr = ref["vx_cmd"]
    wz_arr = ref["wz_cmd"]
    if job.get("fixed", False):
      vx_arr = np.zeros_like(vx_arr)
      wz_arr = np.zeros_like(wz_arr)
  elif kind == "carry":
    arm_q = np.asarray(job.get("arm_q_left", [0.0] * 7), dtype=np.float64)
    q_ref, dq_ref, hold_slice = build_carry_traj(
      m_nom, arm_q_left=arm_q, max_vel_rad_s=job.get("max_vel_rad_s", 0.70)
    )
  elif kind == "dyn_pickup":
    arm_q = np.zeros(7, dtype=np.float64)
    q_ref, dq_ref, hold_slice = build_carry_traj(
      m_nom, arm_q_left=arm_q, max_vel_rad_s=0.45, total_s=10.0
    )
  else:
    raise ValueError(f"Unknown job kind: {kind}")

  rcfg = RolloutConfig(
    name=job["name"],
    fixed=job["fixed"],
    use_real_sysid=job["use_real_sysid"],
    left_kg=job.get("left_kg", 0.0),
    right_kg=job.get("right_kg", 0.0),
    com_forward_m=job.get("com_forward_m", 0.0),
    torso_kg=job.get("torso_kg", 0.0),
    op_torque_ratio=job.get("op_torque_ratio", 0.78),
    use_hal_leg_limits=job.get("use_hal_leg_limits", False),
    dyn_pickup_kg=job.get("dyn_pickup_kg", 0.0),
  )
  res = run_probe_rollout(
    rcfg,
    q_ref,
    dq_ref,
    policy,
    obs_mean,
    obs_denom,
    vx_arr=vx_arr,
    wz_arr=wz_arr,
    hold_slice=hold_slice,
  )
  if ik_info is not None:
    res["ik_info"] = ik_info
  return job["key"], res


def build_jobs(onnx_path: Path) -> list[dict[str, Any]]:
  jobs: list[dict[str, Any]] = []
  base = {"onnx_path": str(onnx_path)}

  # 1. Workspace Sweep under S1_nominal and S_REAL_SYSID
  ws_specs = [
    (
      "W1_tier1_yaw0",
      "workspace_pose",
      {"dz": -0.25, "dx": 0.15, "pitch_deg": 15.0, "yaw_sweep_deg": 0.0, "fixed": True},
    ),
    (
      "W1_tier1_yaw30",
      "workspace_pose",
      {
        "dz": -0.25,
        "dx": 0.15,
        "pitch_deg": 15.0,
        "yaw_sweep_deg": 30.0,
        "fixed": True,
      },
    ),
    (
      "W2_tier2_yaw0",
      "workspace_pose",
      {"dz": -0.40, "dx": 0.20, "pitch_deg": 25.0, "yaw_sweep_deg": 0.0, "fixed": True},
    ),
    (
      "W2_tier2_yaw30",
      "workspace_pose",
      {
        "dz": -0.40,
        "dx": 0.20,
        "pitch_deg": 25.0,
        "yaw_sweep_deg": 30.0,
        "fixed": True,
      },
    ),
    (
      "W3_tier3_full_yaw0",
      "workspace_pose",
      {"dz": -0.52, "dx": 0.25, "pitch_deg": 30.0, "yaw_sweep_deg": 0.0, "fixed": True},
    ),
    (
      "W3_tier3_full_yaw30",
      "workspace_pose",
      {
        "dz": -0.52,
        "dx": 0.25,
        "pitch_deg": 30.0,
        "yaw_sweep_deg": 30.0,
        "fixed": True,
      },
    ),
    (
      "W3_tier3_pure_squat",
      "workspace_pose",
      {"dz": -0.52, "dx": 0.0, "pitch_deg": 0.0, "yaw_sweep_deg": 0.0, "fixed": True},
    ),
    (
      "W3_tier3_mid",
      "workspace_pose",
      {"dz": -0.30, "dx": 0.15, "pitch_deg": 20.0, "yaw_sweep_deg": 0.0, "fixed": True},
    ),
    ("W4_dyn_squat_fixed", "dyn_squat", {"fixed": True}),
    ("W4_dyn_squat_mobile", "dyn_squat", {"fixed": False}),
    ("W5_low_pick_6dof", "low_pick", {"fixed": True}),
    ("W6_mobile_squat_cruise", "mobile_squat_cruise", {"fixed": False}),
  ]
  for sc_tag, sysid in (("S1_nominal", False), ("S_REAL_SYSID", True)):
    for name, kind, params in ws_specs:
      jobs.append(
        {
          **base,
          "key": f"ws::{sc_tag}::{name}",
          "name": name,
          "kind": kind,
          "use_real_sysid": sysid,
          **params,
        }
      )

  # Diagnostic sensitivity: decouple 78% op-cap vs HAL PT leg limits on Tier 2/3.
  for name, dz, dx, pitch in (
    ("W2_tier2_op98_hal", -0.40, 0.20, 25.0),
    ("W3_tier3_full_op98_hal", -0.52, 0.25, 30.0),
    ("W3_tier3_pure_squat_op98_hal", -0.52, 0.0, 0.0),
  ):
    jobs.append(
      {
        **base,
        "key": f"ws_diag::S_REAL_SYSID::{name}",
        "name": name,
        "kind": "workspace_pose",
        "use_real_sysid": True,
        "dz": dz,
        "dx": dx,
        "pitch_deg": pitch,
        "yaw_sweep_deg": 0.0,
        "fixed": True,
        "op_torque_ratio": 0.98,
        "use_hal_leg_limits": True,
      }
    )

  # 2. Payload Stress Matrix (L0-L8)
  jobs.append(
    {
      **base,
      "key": "pay::L0_official_181s_S1",
      "name": "L0_official_181s_0kg",
      "kind": "L0",
      "use_real_sysid": False,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L0_official_181s_SYSID",
      "name": "L0_official_181s_0kg",
      "kind": "L0",
      "use_real_sysid": True,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L1_mobile_20s_S1",
      "name": "L1_mobile_20s_0kg",
      "kind": "mobile_20s",
      "fixed": False,
      "use_real_sysid": False,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L1_mobile_20s_SYSID",
      "name": "L1_mobile_20s_0kg",
      "kind": "mobile_20s",
      "fixed": False,
      "use_real_sysid": True,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L2_1p5kg_fixed",
      "name": "L2_1p5kg_fixed",
      "kind": "mobile_20s",
      "fixed": True,
      "use_real_sysid": True,
      "left_kg": 1.5,
      "right_kg": 1.5,
      "com_forward_m": 0.05,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L2_1p5kg_mobile",
      "name": "L2_1p5kg_mobile",
      "kind": "mobile_20s",
      "fixed": False,
      "use_real_sysid": True,
      "left_kg": 1.5,
      "right_kg": 1.5,
      "com_forward_m": 0.05,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L3_3p0kg_carry",
      "name": "L3_3p0kg_carry",
      "kind": "carry",
      "fixed": True,
      "use_real_sysid": True,
      "left_kg": 3.0,
      "right_kg": 3.0,
      "com_forward_m": 0.05,
      "max_vel_rad_s": 0.70,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L4_asym_0L_2p5R_carry",
      "name": "L4_asym_0L_2p5R_carry",
      "kind": "carry",
      "fixed": True,
      "use_real_sysid": True,
      "left_kg": 0.0,
      "right_kg": 2.5,
      "com_forward_m": 0.05,
      "max_vel_rad_s": 0.70,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L4_asym_0L_2p5R_mobile",
      "name": "L4_asym_0L_2p5R_mobile",
      "kind": "mobile_20s",
      "fixed": False,
      "use_real_sysid": True,
      "left_kg": 0.0,
      "right_kg": 2.5,
      "com_forward_m": 0.05,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L5_ecc_1p5kg_12cm_carry",
      "name": "L5_ecc_1p5kg_12cm_carry",
      "kind": "carry",
      "fixed": True,
      "use_real_sysid": True,
      "left_kg": 1.5,
      "right_kg": 1.5,
      "com_forward_m": 0.12,
      "max_vel_rad_s": 0.70,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L5_ecc_1p5kg_12cm_mobile",
      "name": "L5_ecc_1p5kg_12cm_mobile",
      "kind": "mobile_20s",
      "fixed": False,
      "use_real_sysid": True,
      "left_kg": 1.5,
      "right_kg": 1.5,
      "com_forward_m": 0.12,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L6_dyn_pickup_2p0kg",
      "name": "L6_dyn_pickup_2p0kg",
      "kind": "dyn_pickup",
      "fixed": True,
      "use_real_sysid": True,
      "dyn_pickup_kg": 2.0,
      "com_forward_m": 0.05,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L7_deep_squat_2p0kg",
      "name": "L7_deep_squat_2p0kg",
      "kind": "workspace_pose",
      "fixed": True,
      "use_real_sysid": True,
      "dz": -0.35,
      "dx": 0.15,
      "pitch_deg": 20.0,
      "arm_lift_rad": 0.15,
      "left_kg": 2.0,
      "right_kg": 2.0,
      "com_forward_m": 0.05,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L8_torso_8kg_braking",
      "name": "L8_torso_8kg_braking",
      "kind": "mobile_20s",
      "fixed": False,
      "use_real_sysid": True,
      "torso_kg": 8.0,
    }
  )

  # 3. Empirical zero-shot P7.2-1000 bent-elbow carry at 5 kg/side and 10 kg/side.
  hug_arm = [0.30, 0.0, 0.0, 0.60, 0.0, 0.0, 0.0]
  for kg in (5.0, 10.0):
    for com_m, tag in ((0.0, "0cm"), (0.05, "5cm")):
      for op_r, otag in ((0.78, "op78"), (0.98, "op98")):
        kname = f"H_{int(kg)}kg_bent_{tag}_{otag}"
        jobs.append(
          {
            **base,
            "key": f"heavy::{kname}",
            "name": kname,
            "kind": "carry",
            "fixed": True,
            "use_real_sysid": True,
            "left_kg": kg,
            "right_kg": kg,
            "com_forward_m": com_m,
            "arm_q_left": hug_arm,
            "max_vel_rad_s": 0.45,
            "op_torque_ratio": op_r,
          }
        )
  return jobs


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX_PATH)
  ap.add_argument("--workers", type=int, default=10)
  ap.add_argument(
    "--out",
    type=Path,
    default=Path("/tmp/unit00-item69-phase1/probe_results.json"),
  )
  args = ap.parse_args()
  args.out.parent.mkdir(parents=True, exist_ok=True)

  sha = verify_onnx_sha256(args.onnx)
  print(f"[Verify] ONNX {args.onnx} SHA-256 = {sha}", flush=True)

  jobs = build_jobs(args.onnx)
  print(
    f"[Run] Launching {len(jobs)} native MuJoCo rollouts ({args.workers} workers)...",
    flush=True,
  )
  t0 = time.perf_counter()

  results: dict[str, dict[str, Any]] = {}
  with ProcessPoolExecutor(max_workers=args.workers) as ex:
    futs = {ex.submit(_run_job, j): j for j in jobs}
    for fut in as_completed(futs):
      key, res = fut.result()
      results[key] = res
      if key.startswith("pay::L0"):
        print(
          f"  [{key:32s}] COMBO={res['combo_mean_3d_rmse_mm']:.2f}mm "
          f"HOLD={res['hold_mean_rmse_mm']:.2f}mm P2P={res['p2p_end_mean_mm']:.2f}mm "
          f"tau_sim={res['peak_tau_pct_sim']:.1f}% z_max={res['obs_zscore_max_sigma']:.1f}s "
          f"div={res['diverged']}",
          flush=True,
        )
      else:
        print(
          f"  [{key:38s}] pos={res['flange_pos_rmse_mm']:6.2f}mm "
          f"(pk={res['flange_pos_peak_mm']:6.1f}) rot={res['flange_rot_rmse_deg']:5.2f}deg "
          f"knee_sag={res['knee_sag_hold_mean_deg']:+6.2f}deg "
          f"tau_sim={res['peak_tau_pct_sim']:5.1f}%({res['peak_tau_sim_joint'][:10]}) "
          f"raw={res['peak_tau_raw_pct_sim']:5.1f}% "
          f"zmp={res['zmp_min_margin_mm']:+6.1f}mm z={res['obs_zscore_max_sigma']:5.1f}s "
          f"trip={res['guard_trips']} div={res['diverged']}",
          flush=True,
        )

  elapsed = round(time.perf_counter() - t0, 1)
  payload = {
    "onnx_path": str(args.onnx),
    "onnx_sha256": sha,
    "elapsed_s": elapsed,
    "results": dict(sorted(results.items())),
  }
  args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
  print(f"\n[Done] Wrote {args.out} in {elapsed} s", flush=True)


if __name__ == "__main__":
  main()
