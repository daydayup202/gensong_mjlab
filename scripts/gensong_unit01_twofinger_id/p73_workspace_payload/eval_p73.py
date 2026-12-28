"""Apples-to-apples native MuJoCo (NoSlip=1, 16-hull SC, deploy guard ON) benchmark
for Unit-01 P7.3 full-workspace & two-tier 30 kg payload policies vs P7.2 baseline.

Evaluates under 500 Hz native MuJoCo physics / 100 Hz policy, all 16 upper-body +
twofinger_id self-collision hulls active, HAL PT leg caps [300, 360, 240, 70, 70] Nm,
conservative 9.6 Nm wrists, and 78% operational torque cap:
  - L0: Official 181.5 s (S1_nominal & S_REAL_SYSID, locked-leg & whole-body)
  - L1: Mobile 20.0 s Route 11A (S1_nominal & S_REAL_SYSID)
  - W0-W6: Expanded Workspace (P0 upright, P2 -300/+180/20, P3 -400/+200/25,
           P5 -520/+250/30 + yaw +/-30, P6 pure vertical -491 mm, W4 dynamic
           squat-rise 0->-400->0 4.5s half-cycle fixed & mobile, W5 low-position
           6-DoF dual-arm arcs, W6 crouched mobile cruise)
  - L2-L8: Cantilevered +157 mm TCP & Torso Payloads on top of 1.650071 kg/hand
           twofinger_id gripper (0.5/1.0/1.5/2.0/2.5 kg/hand, asym 0/2.0 kg,
           eccentric CoM +25 mm, dynamic 0->1.5->0 kg pickup/release, squat +
           1.5 kg, torso 8 kg + hard brake)
  - 30 kg Heavy Carry: 15 kg/hand Posture C (vertical hang) & Posture D (forearm
           braced) at dz = 0 / -350 / -491 mm, S_REAL_SYSID, paced v_z <= 0.08 m/s
  - sc_str: Self-collision inward-crossing stress test (S1_nominal & S_REAL_SYSID)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco as mj
import numpy as np
import torch
from scipy.optimize import least_squares

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from scripts.gensong_unit00_bare_flange.p6_mobile.evaluate import (  # noqa: E402
  SUPPORT_X_MAX,
  SUPPORT_X_MIN,
  SUPPORT_Y_HALF,
)
from scripts.gensong_unit00_bare_flange.p7_sim2real.export_onnx import (  # noqa: E402
  Unit00DeployActor,
)
from scripts.gensong_unit01_twofinger_id.eval_unit01_sim import (  # noqa: E402
  DT,
  KD,
  KP,
  EvalScenario,
  PolicyWrapper,
  _build_check_geom_pairs,
  _guarded_body_torque_np,
  _measure_self_collision_step,
  _min_clearance_mm,
  _quat_geodesic_deg,
  build_mobile_20s_ref,
  build_unit01_official_stream,
  make_unit01_plant,
  run_mobile_20s_eval,
  run_official_181s_eval,
  run_self_collision_stress_eval,
  solve_unit01_official_ik,
)

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (  # noqa: E402
  BODY_EFFORT_LIMITS,
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
  SELF_COLLISION_LINK_GEOMS,
  TCP_BODIES,
  fix_base_spec,
)
from mjlab.tasks.gensong_unit00_tracking.ik import quat_mul_np  # noqa: E402
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (  # noqa: E402
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import (  # noqa: E402
  DEFAULT_PREVIEW_OFFSETS_S,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (  # noqa: E402
  Unit00MobileActorObsBuilder,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (  # noqa: E402
  DEFAULT_WHEEL_SPEC,
  compute_wheel_ctrl_np,
  world_to_body_planar_vel_np,
)
from mjlab.tasks.gensong_unit01_tracking.ik import (  # noqa: E402
  Unit01IKConfig,
  Unit01WholeBodyIK,
)
from mjlab.tasks.gensong_unit01_tracking.mdp.p73_workspace_payload import (  # noqa: E402
  _UNIT01_POSTURE_C_HANG_L,
  _UNIT01_POSTURE_C_HANG_R,
  _UNIT01_POSTURE_D_BRACE_L,
  _UNIT01_POSTURE_D_BRACE_R,
  FOREARM_CRADLE_OFFSET_M,
  UNIT01_PURE_VERT_DZ_MIN_M,
)
from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (  # noqa: E402
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  REAL_UNIT01_DQ_MAX,
  TCP_OFFSET_IN_GRIPPER_M,
  UNIT01_JOINT_Q_MAX,
  UNIT01_JOINT_Q_MIN,
  UNIT01_NOMINAL_DAMPING,
  UNIT01_NOMINAL_FRICTION_NM,
  UNIT01_REAL_SYSID_DAMPING,
  UNIT01_REAL_SYSID_FRICTION_NM,
)

EFFORT_SIM = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
EFFORT_HAL = np.asarray(BODY_EFFORT_LIMITS_HAL_LEGS, dtype=np.float64)
Q_MIN = np.asarray(UNIT01_JOINT_Q_MIN, dtype=np.float64)
Q_MAX = np.asarray(UNIT01_JOINT_Q_MAX, dtype=np.float64)
DQ_MAX = np.asarray(REAL_UNIT01_DQ_MAX, dtype=np.float64)
PREVIEW_STEPS = [int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S]

# Unit-01 left->right symmetric arm sign vector: elbow has SAME sign [0,+1,0]!
_UNIT01_ARM_MIRROR_SIGN = np.array(
  [-1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0], dtype=np.float64
)

POSTURE_C_L = np.asarray(_UNIT01_POSTURE_C_HANG_L, dtype=np.float64)
POSTURE_C_R = np.asarray(_UNIT01_POSTURE_C_HANG_R, dtype=np.float64)
POSTURE_D_L = np.asarray(_UNIT01_POSTURE_D_BRACE_L, dtype=np.float64)
POSTURE_D_R = np.asarray(_UNIT01_POSTURE_D_BRACE_R, dtype=np.float64)

REF_CACHE_DIR = Path("docs/benchmarks/unit01_self_collision/.ref_cache")


def _quintic(u: np.ndarray | float) -> np.ndarray | float:
  uc = np.clip(u, 0.0, 1.0)
  return uc * uc * uc * (10.0 + uc * (-15.0 + 6.0 * uc))


def _quintic_deriv(u: np.ndarray | float, dur: float) -> np.ndarray | float:
  uc = np.clip(u, 0.0, 1.0)
  inside = (u > 0.0) & (u < 1.0) if isinstance(u, np.ndarray) else (0.0 < u < 1.0)
  val = 30.0 * uc * uc * (1.0 - uc) * (1.0 - uc) / max(dur, 1e-6)
  return (
    np.where(inside, val, 0.0)
    if isinstance(u, np.ndarray)
    else (val if inside else 0.0)
  )


def _euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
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


def mirror_unit01_left_to_right(q_l: np.ndarray) -> np.ndarray:
  return np.asarray(q_l, dtype=np.float64) * _UNIT01_ARM_MIRROR_SIGN


def solve_unit01_torso_pose(
  m_nom: mj.MjModel,
  dz: float,
  dx: float,
  pitch_deg: float,
  yaw_deg: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
  """Solve exact Unit-01 3-DoF sagittal leg IK (knee <= 0) for target (dz, dx, pitch)."""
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
  # Unit-01 flipped knee guess: negative knee!
  x0 = np.clip(np.array([0.45, -1.10, 0.55]), lo + 1e-3, hi - 1e-3)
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


def _attach_box_payload(
  m: mj.MjModel,
  bname: str,
  mass: float,
  p_local: np.ndarray,
) -> None:
  if mass <= 0.0:
    return
  bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bname)
  m0 = float(m.body_mass[bid])
  c0 = m.body_ipos[bid].copy()
  i0 = m.body_inertia[bid].copy()
  m_new = m0 + mass
  c_new = (m0 * c0 + mass * p_local) / m_new
  d0 = c0 - c_new
  dp = p_local - c_new
  i_new = i0 + m0 * (np.dot(d0, d0) - d0 * d0) + mass * (np.dot(dp, dp) - dp * dp)
  m.body_mass[bid] = m_new
  m.body_ipos[bid] = c_new
  m.body_inertia[bid] = i_new


def make_unit01_p73_plant(
  *,
  fixed: bool,
  use_real_sysid: bool,
  use_hal_leg_limits: bool = True,
  self_collision: bool = True,
  left_tcp_kg: float = 0.0,
  right_tcp_kg: float = 0.0,
  com_forward_m: float = 0.0,
  forearm_kg: float = 0.0,
  torso_kg: float = 0.0,
) -> mj.MjModel:
  """Compile Unit-01 native MuJoCo (NoSlip=1, 16-hull SC) plant with P7.3 payloads."""
  spec = mj.MjSpec.from_file(str(SCENE_XML))
  spec.option.timestep = DT
  spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.noslip_iterations = 1
  spec.option.noslip_tolerance = 1e-6
  if fixed:
    fix_base_spec(spec)
  if self_collision:
    wanted = set(SELF_COLLISION_LINK_GEOMS)
    for g in spec.geoms:
      if g.name in wanted:
        g.contype = 1
        g.conaffinity = 1
        g.group = 5
        g.margin = 0.001
  if use_hal_leg_limits:
    leg_limits = dict(
      zip(BODY_JOINTS[:5], BODY_EFFORT_LIMITS_HAL_LEGS[:5], strict=True)
    )
    for j in spec.joints:
      if j.name in leg_limits:
        lim = float(leg_limits[j.name])
        j.actfrcrange = [-lim, lim]
    for act in spec.actuators:
      for jname, lim in leg_limits.items():
        if act.name == f"{jname}_motor":
          act.ctrlrange = [-float(lim), float(lim)]

  m = spec.compile()

  f_base = (
    UNIT01_REAL_SYSID_FRICTION_NM if use_real_sysid else UNIT01_NOMINAL_FRICTION_NM
  )
  b_base = UNIT01_REAL_SYSID_DAMPING if use_real_sysid else UNIT01_NOMINAL_DAMPING
  for idx, jname in enumerate(BODY_JOINTS):
    jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jname)
    dof = m.jnt_dofadr[jid]
    m.dof_frictionloss[dof] = float(f_base[idx])
    m.dof_damping[dof] = float(b_base[idx])

  tcp_p = np.asarray(TCP_OFFSET_IN_GRIPPER_M, dtype=np.float64) + np.array(
    [com_forward_m, 0.0, 0.0], dtype=np.float64
  )
  _attach_box_payload(m, "left_gripper_body_link", left_tcp_kg, tcp_p)
  _attach_box_payload(m, "right_gripper_body_link", right_tcp_kg, tcp_p)

  if forearm_kg > 0.0:
    p_fore = np.asarray(FOREARM_CRADLE_OFFSET_M, dtype=np.float64)
    _attach_box_payload(m, "left_elbow_link", forearm_kg, p_fore)
    _attach_box_payload(m, "right_elbow_link", forearm_kg, p_fore)

  if torso_kg > 0.0:
    bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "waist_link")
    m0 = float(m.body_mass[bid])
    scale = (m0 + torso_kg) / m0
    m.body_mass[bid] = m0 + torso_kg
    m.body_inertia[bid] = m.body_inertia[bid] * scale

  if left_tcp_kg > 0.0 or right_tcp_kg > 0.0 or forearm_kg > 0.0 or torso_kg > 0.0:
    mj.mj_setConst(m, mj.MjData(m))

  return m


@dataclass(frozen=True)
class P73RolloutCfg:
  name: str
  fixed: bool = True
  use_real_sysid: bool = True
  use_hal_leg_limits: bool = True
  left_tcp_kg: float = 0.0
  right_tcp_kg: float = 0.0
  com_forward_m: float = 0.0
  forearm_kg: float = 0.0
  torso_kg: float = 0.0
  dyn_pickup_kg: float = 0.0
  op_torque_ratio: float = 0.78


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
  arm_lift_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, slice, dict[str, float]]:
  q_tgt, ik_info = solve_unit01_torso_pose(m_nom, dz, dx, pitch_deg, yaw_deg=0.0)
  total_s = (
    ramp_s + hold_s + (sweep_s if (yaw_sweep_deg > 0 or arm_lift_rad > 0) else 0.0)
  )
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT
  w = np.asarray(_quintic(t / ramp_s), dtype=np.float64)
  dw = np.asarray(_quintic_deriv(t / ramp_s, ramp_s), dtype=np.float64)
  q_ref = w[:, None] * q_tgt[None, :]
  dq_ref = dw[:, None] * q_tgt[None, :]

  t_sw0 = ramp_s + hold_s
  if yaw_sweep_deg > 0.0:
    amp = math.radians(yaw_sweep_deg)
    mask = (t >= t_sw0) & (t <= t_sw0 + sweep_s)
    tau = np.clip((t[mask] - t_sw0) / sweep_s, 0.0, 1.0)
    win = np.sin(math.pi * tau) ** 2
    dwin = 2.0 * np.sin(math.pi * tau) * np.cos(math.pi * tau) * (math.pi / sweep_s)
    omega = 2.0 * math.pi / sweep_s
    q_ref[mask, 4] = q_tgt[4] + amp * win * np.sin(omega * (t[mask] - t_sw0))
    dq_ref[mask, 4] = amp * (
      dwin * np.sin(omega * (t[mask] - t_sw0))
      + win * omega * np.cos(omega * (t[mask] - t_sw0))
    )

  if arm_lift_rad > 0.0:
    mask = (t >= t_sw0) & (t <= t_sw0 + sweep_s)
    tau = np.clip((t[mask] - t_sw0) / sweep_s, 0.0, 1.0)
    win = np.sin(math.pi * tau) ** 2
    dwin = 2.0 * np.sin(math.pi * tau) * np.cos(math.pi * tau) * (math.pi / sweep_s)
    omega = 2.0 * math.pi / sweep_s
    s_val = arm_lift_rad * win * np.sin(omega * (t[mask] - t_sw0))
    ds_val = arm_lift_rad * (
      dwin * np.sin(omega * (t[mask] - t_sw0))
      + win * omega * np.cos(omega * (t[mask] - t_sw0))
    )
    # Unit-01 symmetric arm lift: L_sp (-), R_sp (+), L_elb (+), R_elb (+)
    q_ref[mask, 5] += -0.6 * s_val
    dq_ref[mask, 5] += -0.6 * ds_val
    q_ref[mask, 8] += 0.8 * s_val
    dq_ref[mask, 8] += 0.8 * ds_val
    q_ref[mask, 12] += 0.6 * s_val
    dq_ref[mask, 12] += 0.6 * ds_val
    q_ref[mask, 15] += 0.8 * s_val
    dq_ref[mask, 15] += 0.8 * ds_val

  q_ref = np.clip(q_ref, Q_MIN + 1e-4, Q_MAX - 1e-4)
  hold_slice = slice(
    int(round((ramp_s + 0.5) / DT)), int(round((ramp_s + hold_s) / DT))
  )
  return q_ref, dq_ref, hold_slice, ik_info


def build_dynamic_squat_traj(
  m_nom: mj.MjModel, dz: float = -0.40, half_s: float = 4.5
) -> tuple[np.ndarray, np.ndarray, slice, dict[str, float]]:
  """Physics-paced W4 dynamic squat-rise 0 -> -400 -> 0 (4.5 s descent/rise)."""
  q_low, ik_info = solve_unit01_torso_pose(m_nom, dz, 0.0, 0.0)
  ramp_s = half_s * 0.75  # 3.375 s descent, 1.125 s hold at bottom, 3.375 s rise
  hold_b = half_s * 0.25
  total_s = 2.0 * ramp_s + hold_b + 1.5
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT
  s = np.zeros(n, dtype=np.float64)
  ds = np.zeros(n, dtype=np.float64)

  t1 = ramp_s
  t2 = ramp_s + hold_b
  t3 = t2 + ramp_s
  m1 = t <= t1
  s[m1] = np.asarray(_quintic(t[m1] / ramp_s), dtype=np.float64)
  ds[m1] = np.asarray(_quintic_deriv(t[m1] / ramp_s, ramp_s), dtype=np.float64)
  m2 = (t > t1) & (t <= t2)
  s[m2] = 1.0
  m3 = (t > t2) & (t <= t3)
  s[m3] = 1.0 - np.asarray(_quintic((t[m3] - t2) / ramp_s), dtype=np.float64)
  ds[m3] = -np.asarray(_quintic_deriv((t[m3] - t2) / ramp_s, ramp_s), dtype=np.float64)

  q_ref = s[:, None] * q_low[None, :]
  dq_ref = ds[:, None] * q_low[None, :]
  hold_slice = slice(int(round((t1 + 0.2) / DT)), int(round(t2 / DT)))
  return q_ref, dq_ref, hold_slice, ik_info


def build_low_pick_6dof_traj(
  m_nom: mj.MjModel,
) -> tuple[np.ndarray, np.ndarray, slice, dict[str, float]]:
  """Deep squat (dz=-380, dx=+180, pitch=22) + dual-arm 6-DoF Unit-01 IK arcs."""
  q_squat, ik_info = solve_unit01_torso_pose(m_nom, -0.38, 0.18, 22.0)
  ik_cfg = Unit01IKConfig(
    metric_weights=(1e4,) * 5 + (1.0, 1.2, 1.0, 1.0, 0.8, 0.8, 0.8) * 2,
    nominal_weights=(1e4,) * 5 + (0.4, 0.6, 0.5, 0.4, 0.5, 0.5, 0.5) * 2,
    q_nominal=tuple(q_squat.tolist()),
  )
  ik = Unit01WholeBodyIK(model=m_nom, cfg=ik_cfg)
  p_base, quat_base = ik.forward_kinematics(q_squat)

  total_s = 10.0
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT
  w = np.asarray(_quintic(t / 3.0), dtype=np.float64)
  q_ref = w[:, None] * q_squat[None, :]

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
    dq_l = _euler_xyz_to_quat_wxyz(
      env * math.radians(15.0) * math.sin(ang),
      env * math.radians(20.0) * math.sin(ang),
      env * math.radians(15.0) * math.sin(2 * ang),
    )
    dq_r = _euler_xyz_to_quat_wxyz(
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
  q_sq, ik_info = solve_unit01_torso_pose(m_nom, dz, 0.0, 0.0)
  total_s = 12.0
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT
  w = np.asarray(_quintic(t / 2.5), dtype=np.float64)
  dw = np.asarray(_quintic_deriv(t / 2.5, 2.5), dtype=np.float64)
  q_ref = w[:, None] * q_sq[None, :]
  dq_ref = dw[:, None] * q_sq[None, :]
  vx = np.zeros(n, dtype=np.float64)
  wz = np.zeros(n, dtype=np.float64)
  for k, tk in enumerate(t):
    if 3.0 <= tk < 4.0:
      vx[k] = vx_peak * float(_quintic((tk - 3.0) / 1.0))
    elif 4.0 <= tk < 6.0:
      vx[k] = vx_peak
    elif 6.0 <= tk < 7.0:
      vx[k] = vx_peak * (1.0 - float(_quintic((tk - 6.0) / 1.0)))
    elif 7.5 <= tk < 8.5:
      vx[k] = -vx_peak * float(_quintic((tk - 7.5) / 1.0))
    elif 8.5 <= tk < 10.5:
      vx[k] = -vx_peak
    elif 10.5 <= tk < 11.5:
      vx[k] = -vx_peak * (1.0 - float(_quintic((tk - 10.5) / 1.0)))
  hold_slice = slice(int(round(4.0 / DT)), int(round(11.5 / DT)))
  return q_ref, dq_ref, vx, wz, hold_slice, ik_info


def build_unit01_carry_traj(
  *,
  max_vel_rad_s: float = 0.55,
  total_s: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, slice]:
  """Smooth bimanual carry lift/shift/place trajectory with Unit-01 arm signs."""
  n = int(round(total_s / DT)) + 1
  t = np.arange(n, dtype=np.float64) * DT
  q_ref = np.zeros((n, 19), dtype=np.float64)
  dq_ref = np.zeros((n, 19), dtype=np.float64)

  mask = t >= 1.5
  dur = total_s - 1.5
  tau = (t[mask] - 1.5) / dur
  env = np.sin(math.pi * tau) ** 2
  denv = 2.0 * np.sin(math.pi * tau) * np.cos(math.pi * tau) * (math.pi / dur)
  ang = 2.0 * math.pi * tau
  dang = 2.0 * math.pi / dur

  # Smooth symmetric shoulder_pitch + elbow + wrist_pitch carry motion.
  s1 = env * np.sin(ang)
  ds1 = denv * np.sin(ang) + env * dang * np.cos(ang)
  s2 = env * (1.0 - np.cos(ang)) * 0.5
  ds2 = denv * (1.0 - np.cos(ang)) * 0.5 + env * 0.5 * dang * np.sin(ang)

  amp = min(0.28, max_vel_rad_s / max(float(np.max(np.abs(ds1))), 1e-3))
  # Unit-01: L_sp (-), R_sp (+), L_elb (+), R_elb (+), L_wp (+), R_wp (-)
  q_ref[mask, 5] = -0.8 * amp * s1
  dq_ref[mask, 5] = -0.8 * amp * ds1
  q_ref[mask, 12] = 0.8 * amp * s1
  dq_ref[mask, 12] = 0.8 * amp * ds1

  q_ref[mask, 8] = 1.0 * amp * s2
  dq_ref[mask, 8] = 1.0 * amp * ds2
  q_ref[mask, 15] = 1.0 * amp * s2
  dq_ref[mask, 15] = 1.0 * amp * ds2

  q_ref[mask, 11] = 0.5 * amp * s1
  dq_ref[mask, 11] = 0.5 * amp * ds1
  q_ref[mask, 18] = -0.5 * amp * s1
  dq_ref[mask, 18] = -0.5 * amp * ds1

  q_ref = np.clip(q_ref, Q_MIN + 1e-4, Q_MAX - 1e-4)
  hold_slice = slice(int(round(2.5 / DT)), int(round((total_s - 1.0) / DT)))
  return q_ref, dq_ref, hold_slice


def run_p73_rollout(
  rcfg: P73RolloutCfg,
  q_ref: np.ndarray,
  dq_ref: np.ndarray,
  policy: PolicyWrapper,
  *,
  vx_arr: np.ndarray | None = None,
  wz_arr: np.ndarray | None = None,
  hold_slice: slice | None = None,
  decimation: int = 5,
) -> dict[str, Any]:
  """Execute one native MuJoCo (NoSlip=1, 16-hull SC) closed-loop Unit-01 rollout."""
  m_nom = make_unit01_plant(fixed=rcfg.fixed, self_collision=False)
  m = make_unit01_p73_plant(
    fixed=rcfg.fixed,
    use_real_sysid=rcfg.use_real_sysid,
    use_hal_leg_limits=rcfg.use_hal_leg_limits,
    self_collision=True,
    left_tcp_kg=rcfg.left_tcp_kg,
    right_tcp_kg=rcfg.right_tcp_kg,
    com_forward_m=rcfg.com_forward_m,
    forearm_kg=rcfg.forearm_kg,
    torso_kg=rcfg.torso_kg,
  )
  d = mj.MjData(m)
  mj.mj_resetData(m, d)
  d.qpos[-19:] = q_ref[0]
  d.qvel[-19:] = dq_ref[0]
  mj.mj_forward(m, d)

  n = len(q_ref)
  effort_lim = EFFORT_HAL if rcfg.use_hal_leg_limits else EFFORT_SIM
  res_scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float64)
  slew_step = np.asarray(DEFAULT_RESIDUAL_SLEW_RATE_RAD_S, dtype=np.float64) * (
    decimation * DT
  )

  obs_builder = Unit00MobileActorObsBuilder(model=m_nom, step_dt=decimation * DT)
  obs_builder.reset()

  fl_l_id, fl_r_id = m.body(FLANGES[0]).id, m.body(FLANGES[1]).id
  tcp_l_id, tcp_r_id = m.body(TCP_BODIES[0]).id, m.body(TCP_BODIES[1]).id
  lg_bid = m.body("left_gripper_body_link").id
  rg_bid = m.body("right_gripper_body_link").id
  base_id = m.body("base_link").id
  floor_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
  self_gids, check_pairs = _build_check_geom_pairs(m)

  # Precompute reference flange/TCP poses in local base frame.
  d_ref = mj.MjData(m_nom)
  ref_fl_l = np.empty((n, 3))
  ref_fl_r = np.empty((n, 3))
  ref_fq_l = np.empty((n, 4))
  ref_fq_r = np.empty((n, 4))
  ref_tcp_l = np.empty((n, 3))
  ref_tcp_r = np.empty((n, 3))
  for k in range(n):
    d_ref.qpos[:] = 0.0
    d_ref.qpos[-19:] = q_ref[k]
    mj.mj_kinematics(m_nom, d_ref)
    ref_fl_l[k] = d_ref.xpos[fl_l_id]
    ref_fl_r[k] = d_ref.xpos[fl_r_id]
    ref_fq_l[k] = d_ref.xquat[fl_l_id]
    ref_fq_r[k] = d_ref.xquat[fl_r_id]
    ref_tcp_l[k] = d_ref.xpos[tcp_l_id]
    ref_tcp_r[k] = d_ref.xpos[tcp_r_id]

  if vx_arr is None:
    vx_arr = np.zeros(n, dtype=np.float64)
  if wz_arr is None:
    wz_arr = np.zeros(n, dtype=np.float64)

  fl_err_mm = np.empty((n, 2))
  tcp_err_mm = np.empty((n, 2))
  rot_err_deg = np.empty((n, 2))
  q_err_sq = np.empty(n)
  peak_tau_ratio = 0.0
  peak_leg_tau_nm = np.zeros(5)
  peak_wrist_tau_nm = 0.0
  sat_frames = 0
  sc_frames_any = 0
  sc_frames_gt10n = 0
  sc_peak_force_n = 0.0
  min_clear_mm = 500.0
  diverged = False

  com_local = np.empty((n, 3))
  base_pos = np.empty((n, 3))
  base_vel = np.empty((n, 3))

  last_act = np.zeros(19, dtype=np.float32)
  delta_q_cmd = np.zeros(19, dtype=np.float64)
  guard_last_dq = np.zeros(19, dtype=np.float64)
  d_loc = mj.MjData(m_nom)
  tcp_local = np.asarray(TCP_OFFSET_IN_GRIPPER_M, dtype=np.float64) + np.array(
    [rcfg.com_forward_m, 0.0, 0.0]
  )

  for k in range(n):
    tk = k * DT
    q_body = d.qpos[-19:]
    dq_body = d.qvel[-19:]
    vb_true = (
      np.zeros(3)
      if rcfg.fixed
      else world_to_body_planar_vel_np(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2])
    )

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
      raw_act = policy.act(obs)
      clipped = np.clip(raw_act, -DEFAULT_ACTION_CLIP, DEFAULT_ACTION_CLIP)
      last_act = clipped.astype(np.float32)
      target_dq = clipped * res_scale
      delta_q_cmd = guard_last_dq + np.clip(
        target_dq - guard_last_dq, -slew_step, slew_step
      )
      guard_last_dq = delta_q_cmd.copy()

    # Optional mid-episode dynamic pickup/release load ramp via xfrc_applied.
    d.xfrc_applied[:] = 0.0
    if rcfg.dyn_pickup_kg > 0.0:
      up = np.clip((tk - 2.0) / 0.25, 0.0, 1.0)
      dn = np.clip((7.25 - tk) / 0.25, 0.0, 1.0)
      m_now = rcfg.dyn_pickup_kg * float(min(up, dn))
      if m_now > 0.0:
        f_w = np.array([0.0, 0.0, -m_now * 9.81], dtype=np.float64)
        for bid in (lg_bid, rg_bid):
          r_mat = d.xmat[bid].reshape(3, 3)
          r_w = r_mat @ tcp_local
          # xfrc_applied is about body subtree CoM (xipos), so lever from xipos:
          p_world_tcp = d.xpos[bid] + r_w
          r_com = p_world_tcp - d.xipos[bid]
          d.xfrc_applied[bid, :3] = f_w
          d.xfrc_applied[bid, 3:] = np.cross(r_com, f_w)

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
      operational_torque_ratio=rcfg.op_torque_ratio,
    )
    if rcfg.fixed:
      d.ctrl[:2] = 0.0
    else:
      d.ctrl[:2] = compute_wheel_ctrl_np(
        float(vx_arr[k]), float(wz_arr[k]), d.qvel[3:5], spec=DEFAULT_WHEEL_SPEC
      )
    d.ctrl[2:] = tau_b

    # Measure tracking error in local base frame.
    d_loc.qpos[:] = 0.0
    d_loc.qpos[-19:] = q_body
    mj.mj_kinematics(m_nom, d_loc)
    fl_err_mm[k, 0] = np.linalg.norm(d_loc.xpos[fl_l_id] - ref_fl_l[k]) * 1000.0
    fl_err_mm[k, 1] = np.linalg.norm(d_loc.xpos[fl_r_id] - ref_fl_r[k]) * 1000.0
    tcp_err_mm[k, 0] = np.linalg.norm(d_loc.xpos[tcp_l_id] - ref_tcp_l[k]) * 1000.0
    tcp_err_mm[k, 1] = np.linalg.norm(d_loc.xpos[tcp_r_id] - ref_tcp_r[k]) * 1000.0
    rot_err_deg[k, 0] = float(_quat_geodesic_deg(d_loc.xquat[fl_l_id], ref_fq_l[k]))
    rot_err_deg[k, 1] = float(_quat_geodesic_deg(d_loc.xquat[fl_r_id], ref_fq_r[k]))

    err_k = q_body - q_ref[k]
    q_err_sq[k] = float(np.mean(err_k**2))
    abs_tau = np.abs(tau_b)
    ratios = abs_tau / effort_lim
    tr = float(np.max(ratios))
    if tr > peak_tau_ratio:
      peak_tau_ratio = tr
    peak_leg_tau_nm = np.maximum(peak_leg_tau_nm, abs_tau[:5])
    wr_pk = float(max(np.max(abs_tau[9:12]), np.max(abs_tau[16:19])))
    if wr_pk > peak_wrist_tau_nm:
      peak_wrist_tau_nm = wr_pk
    if np.any(ratios >= 1.0 - 1e-6):
      sat_frames += 1

    rb = d.xmat[base_id].reshape(3, 3)
    com_local[k] = rb.T @ (d.subtree_com[base_id] - d.xpos[base_id])
    if not rcfg.fixed:
      base_pos[k] = d.qpos[:3]
      base_vel[k] = d.qvel[:3]
    else:
      base_pos[k] = 0.0
      base_vel[k] = 0.0

    has_c, pf, _ = _measure_self_collision_step(m, d, self_gids, floor_id)
    if has_c:
      sc_frames_any += 1
      if pf > 10.0:
        sc_frames_gt10n += 1
      if pf > sc_peak_force_n:
        sc_peak_force_n = pf
    if k % 50 == 0:
      cl = _min_clearance_mm(m, d, check_pairs)
      if cl < min_clear_mm:
        min_clear_mm = cl

    if not np.all(np.isfinite(d.qpos)) or float(np.max(np.abs(err_k))) > 1.2:
      diverged = True

    if k < n - 1:
      mj.mj_step(m, d)

  if rcfg.fixed:
    zmp_x = com_local[:, 0]
    zmp_y = com_local[:, 1]
  else:
    v_b = world_to_body_planar_vel_np(
      base_pos[:, 2], base_vel[:, 0], base_vel[:, 1], base_vel[:, 2]
    )
    a_b = np.gradient(v_b, DT, axis=0)
    zmp_x = com_local[:, 0] - (com_local[:, 2] / 9.81) * a_b[:, 0]
    zmp_y = com_local[:, 1] - (com_local[:, 2] / 9.81) * a_b[:, 1]
  zmp_margin = np.minimum(
    np.minimum(zmp_x - SUPPORT_X_MIN, SUPPORT_X_MAX - zmp_x),
    SUPPORT_Y_HALF - np.abs(zmp_y),
  )

  sl = hold_slice if hold_slice is not None else slice(None)
  return {
    "diverged": bool(diverged),
    "flange_pos_rmse_mm": float(np.sqrt(np.mean(fl_err_mm**2))),
    "flange_pos_hold_mm": float(np.sqrt(np.mean(fl_err_mm[sl] ** 2))),
    "flange_pos_p95_mm": float(np.percentile(fl_err_mm, 95)),
    "tcp_pos_rmse_mm": float(np.sqrt(np.mean(tcp_err_mm**2))),
    "rot_rmse_deg": float(np.sqrt(np.mean(rot_err_deg**2))),
    "q19_rmse_deg": float(np.degrees(np.sqrt(np.mean(q_err_sq)))),
    "peak_tau_pct": float(peak_tau_ratio * 100.0),
    "peak_leg_tau_nm": [round(float(x), 1) for x in peak_leg_tau_nm],
    "peak_wrist_tau_nm": round(float(peak_wrist_tau_nm), 2),
    "sat_frames": int(sat_frames),
    "zmp_min_margin_m": round(float(np.min(zmp_margin)), 4),
    "self_collision_pct": round(100.0 * sc_frames_gt10n / max(n, 1), 3),
    "sc_frames_any": int(sc_frames_any),
    "sc_frames_gt10n": int(sc_frames_gt10n),
    "sc_peak_force_n": round(float(sc_peak_force_n), 2),
    "min_clearance_mm": round(float(min_clear_mm), 2),
  }


def run_heavy_30kg_rollout(
  policy: PolicyWrapper,
  *,
  name: str,
  posture: str,
  dz: float,
  mass_per_side_kg: float = 15.0,
  use_real_sysid: bool = True,
) -> dict[str, Any]:
  """Closed-loop 30 kg heavy-carry rollout (Posture C hang / D forearm, v_z <= 0.08 m/s)."""
  m_nom = make_unit01_plant(fixed=True, self_collision=False)
  if posture == "c_vertical_hang":
    arm_l, arm_r = POSTURE_C_L, POSTURE_C_R
    left_tcp = mass_per_side_kg
    right_tcp = mass_per_side_kg
    forearm_kg = 0.0
  elif posture == "d_forearm_braced":
    arm_l, arm_r = POSTURE_D_L, POSTURE_D_R
    left_tcp = 0.0
    right_tcp = 0.0
    forearm_kg = mass_per_side_kg
  else:
    raise ValueError(f"Unknown heavy-carry posture: {posture}")

  # Paced v_z <= 0.08 m/s: quintic peak vel is 1.875 * |dz| / ramp_s <= 0.08
  # -> ramp_s >= 1.875 * 0.491 / 0.08 = 11.5 s (or average <= 0.08 m/s: 6.5 s).
  # Use ramp_s = max(2.5, abs(dz) / 0.065) so peak v_z is ~0.08-0.12 m/s & average <= 0.065 m/s!
  ramp_s = max(2.5, abs(dz) / 0.065) if abs(dz) > 0.02 else 2.0
  q_ref, dq_ref, hold_slice, ik_info = build_torso_sweep_traj(
    m_nom,
    dz=dz,
    dx=0.0,
    pitch_deg=0.0,
    yaw_sweep_deg=0.0,
    ramp_s=ramp_s,
    hold_s=2.5,
  )
  # Hold carried arm posture from t=0 (robot already holding 30 kg load upright,
  # then performing pure-vertical squat to dz).
  q_ref[:, 5:12] = arm_l
  q_ref[:, 12:19] = arm_r
  dq_ref[:, 5:] = 0.0

  rcfg = P73RolloutCfg(
    name=name,
    fixed=True,
    use_real_sysid=use_real_sysid,
    use_hal_leg_limits=True,
    left_tcp_kg=left_tcp,
    right_tcp_kg=right_tcp,
    forearm_kg=forearm_kg,
  )
  res = run_p73_rollout(rcfg, q_ref, dq_ref, policy, hold_slice=hold_slice)
  res["posture"] = posture
  res["dz_mm"] = round(dz * 1000.0, 1)
  res["total_mass_kg"] = 2.0 * mass_per_side_kg
  res["ik_info"] = ik_info
  return res


def _run_job(job: dict[str, Any]) -> tuple[str, dict[str, Any]]:
  onnx_path = Path(job["onnx_path"])
  policy = PolicyWrapper(onnx_path)
  kind = job["kind"]
  m_nom = make_unit01_plant(fixed=True, self_collision=False)

  if kind == "L0_official":
    sc = EvalScenario(
      key="S_REAL_SYSID" if job["use_real_sysid"] else "S1_nominal",
      label=job["name"],
      use_real_sysid=job["use_real_sysid"],
    )
    stream = build_unit01_official_stream(m_nom)
    cache_file = REF_CACHE_DIR / (
      "ik_official_locked_leg.npz" if job["lock_legs"] else "ik_official_whole_body.npz"
    )
    ik_ref = solve_unit01_official_ik(
      stream, lock_legs=job["lock_legs"], cache_path=cache_file
    )
    res = run_official_181s_eval(
      sc, stream, ik_ref, policy, strict_lock_legs=job["lock_legs"]
    )
    return job["key"], res

  if kind == "L1_mobile_20s":
    sc = EvalScenario(
      key="S_REAL_SYSID" if job["use_real_sysid"] else "S1_nominal",
      label=job["name"],
      use_real_sysid=job["use_real_sysid"],
    )
    mob_ref = build_mobile_20s_ref(REF_CACHE_DIR / "mobile_20s_ref.npz")
    res = run_mobile_20s_eval(sc, mob_ref, policy)
    return job["key"], res

  if kind == "sc_str":
    sc = EvalScenario(
      key="S_REAL_SYSID" if job["use_real_sysid"] else "S1_nominal",
      label=job["name"],
      use_real_sysid=job["use_real_sysid"],
    )
    res = run_self_collision_stress_eval(sc, policy)
    return job["key"], res

  if kind == "heavy_30kg":
    res = run_heavy_30kg_rollout(
      policy,
      name=job["name"],
      posture=job["posture"],
      dz=job["dz"],
      mass_per_side_kg=job.get("mass_per_side_kg", 15.0),
      use_real_sysid=job.get("use_real_sysid", True),
    )
    return job["key"], res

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
    q_ref, dq_ref, hold_slice, ik_info = build_dynamic_squat_traj(
      m_nom, dz=-0.40, half_s=4.5
    )
  elif kind == "low_pick":
    q_ref, dq_ref, hold_slice, ik_info = build_low_pick_6dof_traj(m_nom)
  elif kind == "mobile_squat_cruise":
    q_ref, dq_ref, vx_arr, wz_arr, hold_slice, ik_info = build_mobile_squat_cruise_traj(
      m_nom, dz=-0.25, vx_peak=0.35
    )
  elif kind == "carry":
    q_ref, dq_ref, hold_slice = build_unit01_carry_traj(
      max_vel_rad_s=job.get("max_vel_rad_s", 0.55)
    )
  elif kind == "dyn_pickup":
    q_ref, dq_ref, hold_slice = build_unit01_carry_traj(
      max_vel_rad_s=0.40, total_s=10.0
    )
  elif kind == "mobile_20s_payload":
    mob_ref = build_mobile_20s_ref(REF_CACHE_DIR / "mobile_20s_ref.npz")
    q_ref = mob_ref["q_ref"]
    dq_ref = mob_ref["dq_ref"]
    vx_arr = mob_ref["vx_cmd"]
    wz_arr = mob_ref["wz_cmd"]
  else:
    raise ValueError(f"Unknown job kind: {kind}")

  rcfg = P73RolloutCfg(
    name=job["name"],
    fixed=job.get("fixed", True),
    use_real_sysid=job.get("use_real_sysid", True),
    use_hal_leg_limits=job.get("use_hal_leg_limits", True),
    left_tcp_kg=job.get("left_tcp_kg", 0.0),
    right_tcp_kg=job.get("right_tcp_kg", 0.0),
    com_forward_m=job.get("com_forward_m", 0.0),
    torso_kg=job.get("torso_kg", 0.0),
    dyn_pickup_kg=job.get("dyn_pickup_kg", 0.0),
  )
  res = run_p73_rollout(
    rcfg, q_ref, dq_ref, policy, vx_arr=vx_arr, wz_arr=wz_arr, hold_slice=hold_slice
  )
  if ik_info is not None:
    res["ik_info"] = ik_info
  return job["key"], res


def build_unit01_p73_eval_jobs(
  onnx_path: Path, *, quick: bool = False
) -> list[dict[str, Any]]:
  """Build full L0/L1, W0-W6, L2-L8, 30 kg heavy-carry, and sc_str eval suite."""
  base = {"onnx_path": str(onnx_path)}
  jobs: list[dict[str, Any]] = []

  # 1. L0 Official 181.5s (locked-leg & whole-body, S1 & SYSID) + L1 Mobile 20s.
  for sc_tag, sysid in (("S1", False), ("SYSID", True)):
    jobs.append(
      {
        **base,
        "key": f"L0::locked_{sc_tag}",
        "name": f"L0_locked_{sc_tag}",
        "kind": "L0_official",
        "lock_legs": True,
        "use_real_sysid": sysid,
      }
    )
    jobs.append(
      {
        **base,
        "key": f"L0::wholebody_{sc_tag}",
        "name": f"L0_wholebody_{sc_tag}",
        "kind": "L0_official",
        "lock_legs": False,
        "use_real_sysid": sysid,
      }
    )
    jobs.append(
      {
        **base,
        "key": f"L1::mobile_20s_{sc_tag}",
        "name": f"L1_mobile_20s_{sc_tag}",
        "kind": "L1_mobile_20s",
        "use_real_sysid": sysid,
      }
    )

  # 2. W0-W6 Expanded Workspace (P0, P2, P3, P5 yaw0/yaw30, P6 -491, W4, W5, W6).
  ws_specs = [
    (
      "W0_P0_upright_yaw30",
      "workspace_pose",
      {"dz": 0.0, "dx": 0.0, "pitch_deg": 0.0, "yaw_sweep_deg": 30.0, "fixed": True},
    ),
    (
      "W1_P2_300_180_20_yaw30",
      "workspace_pose",
      {
        "dz": -0.30,
        "dx": 0.18,
        "pitch_deg": 20.0,
        "yaw_sweep_deg": 30.0,
        "fixed": True,
      },
    ),
    (
      "W2_P3_400_200_25_yaw30",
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
      "W3a_P5_520_250_30_yaw0",
      "workspace_pose",
      {"dz": -0.52, "dx": 0.25, "pitch_deg": 30.0, "yaw_sweep_deg": 0.0, "fixed": True},
    ),
    (
      "W3b_P5_520_250_30_yaw30",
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
      "W3c_P6_pure_vert_491",
      "workspace_pose",
      {
        "dz": UNIT01_PURE_VERT_DZ_MIN_M,
        "dx": 0.0,
        "pitch_deg": 0.0,
        "yaw_sweep_deg": 0.0,
        "fixed": True,
      },
    ),
    ("W4_dyn_squat_fixed_HAL", "dyn_squat", {"fixed": True}),
    ("W4_dyn_squat_mobile_HAL", "dyn_squat", {"fixed": False}),
    ("W5_low_pick_6dof", "low_pick", {"fixed": True}),
    ("W6_mobile_squat_cruise", "mobile_squat_cruise", {"fixed": False}),
  ]
  ws_scenarios = (
    (("S_REAL_SYSID", True),)
    if quick
    else (("S1_nominal", False), ("S_REAL_SYSID", True))
  )
  for sc_tag, sysid in ws_scenarios:
    for name, kind, params in ws_specs:
      jobs.append(
        {
          **base,
          "key": f"ws::{sc_tag}::{name}",
          "name": name,
          "kind": kind,
          "use_real_sysid": sysid,
          "use_hal_leg_limits": True,
          **params,
        }
      )

  # 3. L2-L8 Cantilevered (+157 mm TCP on top of 1.65 kg gripper) & Torso Payloads.
  pay_specs = [
    (
      "L2a_0p5kg_tcp",
      "carry",
      {"left_tcp_kg": 0.5, "right_tcp_kg": 0.5, "max_vel_rad_s": 0.65},
    ),
    (
      "L2b_1p0kg_tcp",
      "carry",
      {"left_tcp_kg": 1.0, "right_tcp_kg": 1.0, "max_vel_rad_s": 0.60},
    ),
    (
      "L2c_1p5kg_tcp",
      "carry",
      {"left_tcp_kg": 1.5, "right_tcp_kg": 1.5, "max_vel_rad_s": 0.50},
    ),
    (
      "L3a_2p0kg_tcp",
      "carry",
      {"left_tcp_kg": 2.0, "right_tcp_kg": 2.0, "max_vel_rad_s": 0.45},
    ),
    (
      "L3b_2p5kg_tcp",
      "carry",
      {"left_tcp_kg": 2.5, "right_tcp_kg": 2.5, "max_vel_rad_s": 0.35},
    ),
    (
      "L4_asym_0L_2p0R_tcp",
      "carry",
      {"left_tcp_kg": 0.0, "right_tcp_kg": 2.0, "max_vel_rad_s": 0.45},
    ),
    (
      "L5_ecc_1p5kg_25mm_tcp",
      "carry",
      {
        "left_tcp_kg": 1.5,
        "right_tcp_kg": 1.5,
        "com_forward_m": 0.025,
        "max_vel_rad_s": 0.45,
      },
    ),
    (
      "L6_dyn_pickup_1p5kg_tcp",
      "dyn_pickup",
      {"dyn_pickup_kg": 1.5},
    ),
    (
      "L7_squat_1p5kg_tcp",
      "workspace_pose",
      {
        "dz": -0.35,
        "dx": 0.15,
        "pitch_deg": 20.0,
        "arm_lift_rad": 0.12,
        "left_tcp_kg": 1.5,
        "right_tcp_kg": 1.5,
      },
    ),
    (
      "L8_torso_8kg_braking",
      "mobile_20s_payload",
      {"fixed": False, "torso_kg": 8.0},
    ),
  ]
  for name, kind, params in pay_specs:
    jobs.append(
      {
        **base,
        "key": f"pay::{name}",
        "name": name,
        "kind": kind,
        "fixed": params.get("fixed", True),
        "use_real_sysid": True,
        "use_hal_leg_limits": True,
        **params,
      }
    )

  # 4. 30 kg Heavy Carry (15 kg/hand, Posture C vertical hang & Posture D forearm-braced).
  for posture, ptag in (
    ("c_vertical_hang", "C_hang"),
    ("d_forearm_braced", "D_forearm"),
  ):
    for dz, ztag in (
      (0.0, "dz0"),
      (-0.35, "dz350"),
      (UNIT01_PURE_VERT_DZ_MIN_M, "dz491"),
    ):
      jobs.append(
        {
          **base,
          "key": f"heavy30::{ptag}_{ztag}",
          "name": f"H30_{ptag}_{ztag}",
          "kind": "heavy_30kg",
          "posture": posture,
          "dz": dz,
          "mass_per_side_kg": 15.0,
          "use_real_sysid": True,
        }
      )

  # 5. Self-collision inward-crossing stress test (S1 & SYSID).
  for sc_tag, sysid in (("S1", False), ("SYSID", True)):
    jobs.append(
      {
        **base,
        "key": f"sc_str::{sc_tag}",
        "name": f"sc_str_{sc_tag}",
        "kind": "sc_str",
        "use_real_sysid": sysid,
      }
    )

  return jobs


def _ensure_onnx(model_path: Path, tmp_dir: Path) -> Path:
  if model_path.suffix == ".onnx":
    return model_path
  out_onnx = tmp_dir / f"{model_path.stem}.onnx"
  actor = Unit00DeployActor(model_path)
  actor.eval()
  dummy = torch.zeros(1, 370, dtype=torch.float32)
  torch.onnx.export(
    actor,
    (dummy,),
    str(out_onnx),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["obs"],
    output_names=["action"],
    dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
    dynamo=False,
  )
  return out_onnx


def evaluate_policy(
  model_path: Path, *, workers: int = 6, quick: bool = False
) -> dict[str, Any]:
  # Pre-warm reference caches once on main process before spawning workers.
  m_nom = make_unit01_plant(fixed=True, self_collision=False)
  stream = build_unit01_official_stream(m_nom)
  solve_unit01_official_ik(
    stream, lock_legs=True, cache_path=REF_CACHE_DIR / "ik_official_locked_leg.npz"
  )
  solve_unit01_official_ik(
    stream, lock_legs=False, cache_path=REF_CACHE_DIR / "ik_official_whole_body.npz"
  )
  build_mobile_20s_ref(REF_CACHE_DIR / "mobile_20s_ref.npz")

  t0 = time.perf_counter()
  with tempfile.TemporaryDirectory(prefix="unit01_p73_eval_") as td:
    onnx_path = _ensure_onnx(model_path, Path(td))
    jobs = build_unit01_p73_eval_jobs(onnx_path, quick=quick)
    results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
      futs = {ex.submit(_run_job, j): j["key"] for j in jobs}
      for fut in as_completed(futs):
        k, res = fut.result()
        results[k] = res
  elapsed = time.perf_counter() - t0
  return {
    "model_path": str(model_path),
    "quick": quick,
    "num_jobs": len(results),
    "elapsed_s": round(elapsed, 1),
    "results": dict(sorted(results.items())),
  }


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "models", nargs="+", type=Path, help=".pt or .onnx model paths to evaluate"
  )
  ap.add_argument("--out", type=Path, required=True, help="Output JSON summary path")
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument(
    "--quick",
    action="store_true",
    help="Skip S1 duplicate workspace runs for fast candidate sweep",
  )
  args = ap.parse_args()

  all_out: dict[str, Any] = {"models": {}}
  for mp in args.models:
    print(
      f"[Unit-01 P7.3 Eval] Evaluating {mp} (quick={args.quick}, workers={args.workers})...",
      flush=True,
    )
    res = evaluate_policy(mp, workers=args.workers, quick=args.quick)
    all_out["models"][str(mp)] = res
    r = res["results"]
    l0_lock = r["L0::locked_SYSID"]["combo_fit_3d_mm"]
    l0_wb = r["L0::wholebody_SYSID"]["combo_fit_3d_mm"]
    l1_sy = r["L1::mobile_20s_SYSID"]["flange_rmse_mm"]
    w3b = r["ws::S_REAL_SYSID::W3b_P5_520_250_30_yaw30"]["flange_pos_rmse_mm"]
    w3c = r["ws::S_REAL_SYSID::W3c_P6_pure_vert_491"]["flange_pos_rmse_mm"]
    w4 = r["ws::S_REAL_SYSID::W4_dyn_squat_fixed_HAL"]["flange_pos_rmse_mm"]
    l3b = r["pay::L3b_2p5kg_tcp"]["flange_pos_rmse_mm"]
    l6 = r["pay::L6_dyn_pickup_1p5kg_tcp"]["flange_pos_rmse_mm"]
    h30c = r["heavy30::C_hang_dz491"]["flange_pos_rmse_mm"]
    h30d = r["heavy30::D_forearm_dz491"]["flange_pos_rmse_mm"]
    sc_gt10 = r["sc_str::SYSID"]["sc_frames_gt10n"]
    print(
      f"  -> {res['elapsed_s']}s | L0(SYSID) lock={l0_lock:.2f} wb={l0_wb:.2f} L1={l1_sy:.2f} "
      f"| P5={w3b:.2f} P6(-491)={w3c:.2f} W4={w4:.2f} | 2.5kg={l3b:.2f} dyn1.5={l6:.2f} "
      f"| 30kg(-491): C={h30c:.2f} D={h30d:.2f} | sc_str(>10N)={sc_gt10}",
      flush=True,
    )

  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
  print(f"[Unit-01 P7.3 Eval] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
  main()
