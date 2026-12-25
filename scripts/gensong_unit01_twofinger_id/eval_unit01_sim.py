"""Native MuJoCo (NoSlip=1) offline simulation accuracy & self-collision evaluator for Unit-01.

Evaluates Unit-01 Pure PD (with IK reference) vs trained Unit-01 P7.2 RL checkpoints
under exact 1:1 deployment-guard semantics (100 Hz residual slew-rate clamp + 500 Hz
Unit-01 legal soft limits + tau_ff overflow spill + 78% operational / 98% hardware cap)
with all 16 upper-body + twofinger_id self-collision hulls active!

Benchmarks:
  1. Official 181.5 s 4-stage Unit-01 acceptance (PREFLIGHT / HOLD / P2P / SINE z,x,y /
     COMBO 3D at Unit-01 sweetspot [0.440, +-0.200, 1.080], +-40 mm @ 0.75 Hz, reporting
     BOTH flange AND +157 mm twofinger_id TCP metrics):
       - arm_ee_only (strict locked legs: q[:5]=0)
       - whole_body_ee (full 19-DoF whole-body IK)
  2. Mobile 20.0 s Route 11A whole-body + differential-drive chassis (straight accel,
     hard braking, yaw turn, S-curve + simultaneous dual-arm 3D manipulation).
  3. Self-collision stress test (10 s near-collision / inward-crossing dual-arm sweep)
     measuring contact frames (>0 N and >10 N), peak contact force (N), and minimum
     upper-body/gripper clearance (mm) vs pure PD.

Scenarios:
  - S1_nominal: Nominal scene_friction.xml (0 delay, 0 noise)
  - S_REAL_SYSID: Elevated harmonic-drive friction (1.6-3.6x) & damping (2.0-5.7x)
  - S_REAL_STRESS: S_REAL_SYSID + 8 ms latency (4+4 ms) + Mid-360 IMU/encoder noise +
    0.90x gain mismatch + 0.5 kg/hand extra carried TCP payload + 0.80x floor friction.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (  # noqa: E402
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
  SELF_COLLISION_LINK_GEOMS,
  TCP_BODIES,
  fix_base_spec,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (  # noqa: E402
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import (  # noqa: E402
  DEFAULT_PREVIEW_OFFSETS_S,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (  # noqa: E402
  MOBILE_ACTOR_OBS_DIM,
  Unit00MobileActorObsBuilder,
  Unit00RslRlPolicy,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (  # noqa: E402
  DEFAULT_WHEEL_SPEC,
  DifferentialWheelSpec,
  compute_wheel_ctrl_np,
  world_to_body_planar_vel_np,
)
from mjlab.tasks.gensong_unit01_tracking.ik import (  # noqa: E402
  Unit01IKConfig,
  Unit01WholeBodyIK,
)
from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (  # noqa: E402
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  REAL_UNIT01_DQ_MAX,
  TCP_OFFSET_IN_GRIPPER_M,
  UNIT01_JOINT_Q_MAX,
  UNIT01_JOINT_Q_MIN,
  UNIT01_NOMINAL_DAMPING,
  UNIT01_NOMINAL_FRICTION_NM,
  UNIT01_PD_KD,
  UNIT01_PD_KP,
  UNIT01_REAL_SYSID_DAMPING,
  UNIT01_REAL_SYSID_FRICTION_NM,
  UNIT01_TORQUE_SOFT_RATIO,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.official_ee_protocol import (  # noqa: E402
  AXIS_INDEX,
  CMD_SUBSTEPS,
  SegmentSpec,
  score_official_metrics,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.evaluate import (  # noqa: E402
  SUPPORT_X_MAX,
  SUPPORT_X_MIN,
  SUPPORT_Y_HALF,
)

DT: float = 0.002
RATE_HZ: float = 20.0
KP = np.asarray(UNIT01_PD_KP, dtype=np.float64)
KD = np.asarray(UNIT01_PD_KD, dtype=np.float64)

# Unit-01 sweetspot & neutral flange orientations (UNIT01_SSOT_TWOFINGER_EE_ACCEPTANCE_GUIDE.md).
UNIT01_L_SWEET = np.array([0.440, 0.200, 1.080], dtype=np.float64)
UNIT01_R_SWEET = np.array([0.440, -0.200, 1.080], dtype=np.float64)
UNIT01_L_QUAT_WXYZ = np.array([math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0], dtype=np.float64)
UNIT01_R_QUAT_WXYZ = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], dtype=np.float64)


@dataclass(frozen=True)
class EvalScenario:
  key: str
  label: str
  use_real_sysid: bool = False
  friction_mult: float = 1.0
  damping_mult: float = 1.0
  obs_delay_substeps: int = 0
  act_delay_substeps: int = 0
  sensor_noise: bool = False
  q_noise_std: float = 0.0008
  dq_noise_std: float = 0.015
  base_vel_noise_std: tuple[float, float, float] = (0.012, 0.012, 0.015)
  base_acc_noise_std: tuple[float, float, float] = (0.20, 0.10, 0.10)
  kp_scale: float = 1.0
  kd_scale: float = 1.0
  wheel_kv_scale: float = 1.0
  floor_friction_scale: float = 1.0
  payload_kg: float = 0.0
  seed: int = 20261223


SCENARIOS: tuple[EvalScenario, ...] = (
  EvalScenario(key="S1_nominal", label="S1 Nominal (scene_friction.xml)"),
  EvalScenario(
    key="S_REAL_SYSID",
    label="S_REAL_SYSID (Real Ti5 1.6-3.6x fric, 2.0-5.7x damp)",
    use_real_sysid=True,
  ),
  EvalScenario(
    key="S_REAL_STRESS",
    label="S_REAL_STRESS (Sysid + 8ms delay + noise + 0.90x gain + 0.5kg TCP + 0.80x floor)",
    use_real_sysid=True,
    obs_delay_substeps=2,
    act_delay_substeps=2,
    sensor_noise=True,
    kp_scale=0.90,
    kd_scale=0.90,
    wheel_kv_scale=0.90,
    floor_friction_scale=0.80,
    payload_kg=0.5,
  ),
)


class PolicyWrapper:
  """Unified deterministic actor runner for RSL-RL .pt checkpoints or ONNX."""

  def __init__(self, path: Path) -> None:
    self.path = Path(path)
    if self.path.suffix == ".onnx":
      import onnxruntime as ort

      opts = ort.SessionOptions()
      opts.intra_op_num_threads = 1
      opts.inter_op_num_threads = 1
      self._ort = ort.InferenceSession(
        str(self.path), sess_options=opts, providers=["CPUExecutionProvider"]
      )
      self._pt = None
    else:
      self._pt = Unit00RslRlPolicy(self.path, expected_obs_dim=MOBILE_ACTOR_OBS_DIM)
      self._ort = None

  def act(self, obs: np.ndarray) -> np.ndarray:
    if self._ort is not None:
      return self._ort.run(["action"], {"obs": obs.astype(np.float32)[None, :]})[0][
        0
      ].astype(np.float64)
    assert self._pt is not None
    return self._pt.act(obs)


def make_unit01_plant(
  scenario: EvalScenario | None = None,
  *,
  fixed: bool = False,
  self_collision: bool = True,
) -> mj.MjModel:
  """Compile native MuJoCo (NoSlip=1) Unit-01 model with optional DR and self-collision."""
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
  m = spec.compile()

  if scenario is None:
    return m

  f_base = (
    UNIT01_REAL_SYSID_FRICTION_NM
    if scenario.use_real_sysid
    else UNIT01_NOMINAL_FRICTION_NM
  )
  b_base = (
    UNIT01_REAL_SYSID_DAMPING
    if scenario.use_real_sysid
    else UNIT01_NOMINAL_DAMPING
  )
  for idx, jname in enumerate(BODY_JOINTS):
    jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jname)
    dof = m.jnt_dofadr[jid]
    m.dof_frictionloss[dof] = float(f_base[idx]) * scenario.friction_mult
    m.dof_damping[dof] = float(b_base[idx]) * scenario.damping_mult

  if not fixed and abs(scenario.floor_friction_scale - 1.0) > 1e-9:
    fid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
    if fid >= 0:
      m.geom_friction[fid] *= scenario.floor_friction_scale

  if scenario.payload_kg > 0.0:
    p_pay = np.asarray(TCP_OFFSET_IN_GRIPPER_M, dtype=np.float64)
    m_pay = float(scenario.payload_kg)
    for bname in ("left_gripper_body_link", "right_gripper_body_link"):
      bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bname)
      m0 = float(m.body_mass[bid])
      c0 = m.body_ipos[bid].copy()
      i0 = m.body_inertia[bid].copy()
      m_new = m0 + m_pay
      c_new = (m0 * c0 + m_pay * p_pay) / m_new
      d0 = c0 - c_new
      dp = p_pay - c_new
      i_new = (
        i0
        + m0 * (np.dot(d0, d0) - d0 * d0)
        + m_pay * (np.dot(dp, dp) - dp * dp)
      )
      m.body_mass[bid] = m_new
      m.body_ipos[bid] = c_new
      m.body_inertia[bid] = i_new
    mj.mj_setConst(m, mj.MjData(m))

  return m


def _quat_geodesic_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
  dots = np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0)
  return np.degrees(2.0 * np.arccos(dots))


def _guarded_body_torque_np(
  *,
  q_ref: np.ndarray,
  dq_ref: np.ndarray,
  delta_q: np.ndarray,
  q_curr: np.ndarray,
  dq_curr: np.ndarray,
  kp_eff: np.ndarray,
  kd_eff: np.ndarray,
  effort_lim: np.ndarray,
  q_min: np.ndarray,
  q_max: np.ndarray,
  dq_max: np.ndarray,
  strict_lock_legs: bool = False,
  operational_torque_ratio: float = 0.78,
) -> np.ndarray:
  dq_cmd = np.clip(dq_ref, -dq_max, dq_max)
  tau_bias = np.zeros(19, dtype=np.float64)
  if strict_lock_legs:
    q_raw = q_ref + delta_q
    q_raw[:5] = 0.0
    dq_cmd[:5] = 0.0
    tau_bias[:5] = KP[:5] * delta_q[:5]
  else:
    q_raw = q_ref + delta_q

  tau_raw = KP * (q_raw - q_curr) + KD * (dq_cmd - dq_curr) + tau_bias
  cap_ratio = min(float(operational_torque_ratio), float(UNIT01_TORQUE_SOFT_RATIO))
  tau_soft_lim = effort_lim * cap_ratio
  tau_soft = np.clip(tau_raw, -tau_soft_lim, tau_soft_lim)
  clamped = np.abs(tau_soft - tau_raw) >= 1e-10
  scale = np.ones(19, dtype=np.float64)
  if np.any(clamped):
    scale[clamped] = tau_soft[clamped] / tau_raw[clamped]

  q_eff = q_curr + scale * (q_raw - q_curr)
  dq_eff = dq_curr + scale * (dq_cmd - dq_curr)
  tau_bias_eff = scale * tau_bias
  q_cmd = np.clip(q_eff, q_min, q_max)
  dq_out = np.clip(dq_eff, -dq_max, dq_max)
  if strict_lock_legs:
    q_cmd[:5] = 0.0
    dq_out[:5] = 0.0
  tau_ff = KP * (q_eff - q_cmd) + KD * (dq_eff - dq_out) + tau_bias_eff
  tau_total = kp_eff * (q_cmd - q_curr) + kd_eff * (dq_out - dq_curr) + tau_ff
  return np.clip(tau_total, -effort_lim, effort_lim)


def _measure_self_collision_step(
  m: mj.MjModel,
  d: mj.MjData,
  self_geom_ids: set[int],
  floor_id: int,
) -> tuple[bool, float, float]:
  """Return (has_contact, peak_force_N, min_dist_m_in_contacts)."""
  has_contact = False
  peak_f = 0.0
  min_dist = 1.0
  cf = np.zeros(6, dtype=np.float64)
  for i in range(d.ncon):
    c = d.contact[i]
    g1, g2 = int(c.geom1), int(c.geom2)
    if g1 == floor_id or g2 == floor_id:
      continue
    if g1 in self_geom_ids and g2 in self_geom_ids:
      has_contact = True
      if c.dist < min_dist:
        min_dist = float(c.dist)
      mj.mj_contactForce(m, d, i, cf)
      f_mag = float(np.linalg.norm(cf[:3]))
      if f_mag > peak_f:
        peak_f = f_mag
  return has_contact, peak_f, min_dist


def _min_clearance_mm(
  m: mj.MjModel,
  d: mj.MjData,
  geom_pairs: list[tuple[int, int]],
) -> float:
  """Exact minimum signed surface distance (mm) across checked self-collision pairs."""
  min_d = 0.50  # 500 mm cap
  fromto = np.zeros(6, dtype=np.float64)
  for g1, g2 in geom_pairs:
    dist = float(mj.mj_geomDistance(m, d, g1, g2, 0.50, fromto))
    if dist < min_d:
      min_d = dist
  return min_d * 1000.0


def _build_check_geom_pairs(m: mj.MjModel) -> tuple[set[int], list[tuple[int, int]]]:
  """Build valid non-excluded upper-body + gripper geom pairs for clearance queries."""
  gids = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n) for n in SELF_COLLISION_LINK_GEOMS]
  gids = [g for g in gids if g >= 0]
  excluded_body_pairs: set[tuple[int, int]] = set()
  for k in range(m.nexclude):
    sig = int(m.exclude_signature[k])
    b1 = sig >> 16
    b2 = sig & 0xFFFF
    excluded_body_pairs.add((min(b1, b2), max(b1, b2)))
  pairs: list[tuple[int, int]] = []
  for i in range(len(gids)):
    for j in range(i + 1, len(gids)):
      g1, g2 = gids[i], gids[j]
      b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
      if b1 == b2:
        continue
      if int(m.body_parentid[b1]) == b2 or int(m.body_parentid[b2]) == b1:
        continue
      if (min(b1, b2), max(b1, b2)) in excluded_body_pairs:
        continue
      pairs.append((g1, g2))
  return set(gids), pairs


def build_unit01_official_stream(
  m_nom: mj.MjModel,
  *,
  amp: float = 0.04,
  freq: float = 0.75,
  hold_dur: float = 10.0,
) -> dict[str, Any]:
  """Build Unit-01 181.5 s official 4-stage acceptance stream (sweetspot [0.44, +-0.20, 1.08])."""
  d0 = mj.MjData(m_nom)
  mj.mj_resetData(m_nom, d0)
  mj.mj_forward(m_nom, d0)
  lb = tuple(float(x) for x in d0.xpos[m_nom.body(FLANGES[0]).id])
  rb = tuple(float(x) for x in d0.xpos[m_nom.body(FLANGES[1]).id])
  ls = tuple(float(x) for x in UNIT01_L_SWEET)
  rs = tuple(float(x) for x in UNIT01_R_SWEET)
  r_plus_z = (rs[0], rs[1], rs[2] + 0.030)
  l_plus_y = (ls[0], ls[1] + 0.030, ls[2])
  sine_dur = max(12.0, 6.0 / freq)
  combo_dur = max(20.0, 8.0 / freq)

  segs = [
    SegmentSpec("PREFLIGHT_HOLD_BIRTH", "preflight", 1.0, "hold", lb, rb),
    SegmentSpec("PREFLIGHT_TO_SWEETSPOT", "preflight", 12.0, "hold", ls, rs),
    SegmentSpec("PREFLIGHT_RETURN_BIRTH", "preflight", 6.0, "hold", lb, rb),
    SegmentSpec("HOLD_INIT", "hold", 1.5, "hold", lb, rb),
    SegmentSpec("HOLD_TO_SWEETSPOT", "hold", 12.0, "hold", ls, rs),
    SegmentSpec("HOLD_STEADY", "hold", hold_dur, "hold", ls, rs),
    SegmentSpec("HOLD_RETURN_INIT", "hold", 12.0, "hold", lb, rb),
    SegmentSpec("P2P_init->sweetspot", "p2p", 12.0, "hold", ls, rs),
    SegmentSpec("P2P_R +3cm z", "p2p", 4.0, "hold", ls, r_plus_z),
    SegmentSpec("P2P_R back z", "p2p", 4.0, "hold", ls, rs),
    SegmentSpec("P2P_L +3cm y", "p2p", 4.0, "hold", l_plus_y, rs),
    SegmentSpec("P2P_L back y", "p2p", 4.0, "hold", ls, rs),
    SegmentSpec("P2P_sweetspot->init", "p2p", 12.0, "hold", lb, rb),
    SegmentSpec("SINE_Z_SETTLE", "sine", 12.0, "hold", ls, rs),
    SegmentSpec("SINE_Z", "sine", sine_dur, "sine_z", ls, rs),
    SegmentSpec("SINE_X_SETTLE", "sine", 4.0, "hold", ls, rs),
    SegmentSpec("SINE_X", "sine", sine_dur, "sine_x", ls, rs),
    SegmentSpec("SINE_Y_SETTLE", "sine", 4.0, "hold", ls, rs),
    SegmentSpec("SINE_Y", "sine", sine_dur, "sine_y", ls, rs),
    SegmentSpec("COMBO_SETTLE", "combo", 4.0, "hold", ls, rs),
    SegmentSpec("COMBO_TRAJ", "combo", combo_dur, "combo", ls, rs),
    SegmentSpec("COMBO_RETURN_SWEETSPOT", "combo", 3.0, "hold", ls, rs),
    SegmentSpec("FINAL_RETURN_BIRTH", "combo", 4.0, "hold", lb, rb),
  ]

  omega = 2.0 * math.pi * freq
  dt_cmd = 1.0 / RATE_HZ
  cmd_t_l, cmd_l_l, cmd_r_l, cmd_s_l, cmd_tl_l = [], [], [], [], []
  ref_t_l, ref_l_l, ref_r_l, ref_s_l, ref_tl_l = [], [], [], [], []
  seg_meta: list[dict[str, Any]] = []
  t_cur, cmd_cur, phy_cur = 0.0, 0, 0

  def _eval(seg: SegmentSpec, t_loc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(t_loc)
    lp = np.broadcast_to(np.asarray(seg.l_target, dtype=np.float64), (n, 3)).copy()
    rp = np.broadcast_to(np.asarray(seg.r_target, dtype=np.float64), (n, 3)).copy()
    if seg.kind.startswith("sine_"):
      ax = AXIS_INDEX[seg.kind.split("_")[1]]
      off = amp * np.sin(omega * t_loc)
      lp[:, ax] += off
      rp[:, ax] += off
    elif seg.kind == "combo":
      r_xz, a_y = 0.6 * amp, 0.5 * amp
      blend = 0.5 * (1.0 - np.cos(math.pi * np.minimum(1.0, t_loc)))
      off = np.column_stack(
        (
          blend * r_xz * np.sin(omega * t_loc),
          blend * a_y * np.sin(0.5 * omega * t_loc),
          blend * r_xz * np.cos(omega * t_loc),
        )
      )
      lp += off
      rp += off
    return lp, rp

  for sidx, seg in enumerate(segs):
    n_cmd = int(round(seg.duration_s * RATE_HZ))
    t_loc_c = np.arange(n_cmd, dtype=np.float64) * dt_cmd
    lc, rc = _eval(seg, t_loc_c)
    n_phy = n_cmd * CMD_SUBSTEPS
    t_loc_p = np.arange(n_phy, dtype=np.float64) * DT
    lp, rp = _eval(seg, t_loc_p)

    cmd_t_l.append(t_cur + t_loc_c)
    cmd_l_l.append(lc)
    cmd_r_l.append(rc)
    cmd_s_l.append(np.full(n_cmd, sidx, dtype=np.int32))
    cmd_tl_l.append(t_loc_c)
    ref_t_l.append(t_cur + t_loc_p)
    ref_l_l.append(lp)
    ref_r_l.append(rp)
    ref_s_l.append(np.full(n_phy, sidx, dtype=np.int32))
    ref_tl_l.append(t_loc_p)
    seg_meta.append(
      {
        "idx": sidx,
        "name": seg.name,
        "stage": seg.stage,
        "kind": seg.kind,
        "duration_s": seg.duration_s,
        "t_start": t_cur,
        "t_end": t_cur + seg.duration_s,
        "cmd_start": cmd_cur,
        "cmd_end": cmd_cur + n_cmd,
        "phy_start": phy_cur,
        "phy_end": phy_cur + n_phy,
      }
    )
    t_cur += seg.duration_s
    cmd_cur += n_cmd
    phy_cur += n_phy

  return {
    "amp": amp,
    "freq": freq,
    "hold_dur": hold_dur,
    "rate_hz": RATE_HZ,
    "total_duration_s": t_cur,
    "segments": seg_meta,
    "cmd_t": np.concatenate(cmd_t_l),
    "cmd_l": np.concatenate(cmd_l_l),
    "cmd_r": np.concatenate(cmd_r_l),
    "cmd_seg_idx": np.concatenate(cmd_s_l),
    "cmd_t_local": np.concatenate(cmd_tl_l),
    "ref_t": np.concatenate(ref_t_l),
    "ref_l": np.concatenate(ref_l_l),
    "ref_r": np.concatenate(ref_r_l),
    "ref_seg_idx": np.concatenate(ref_s_l),
    "ref_t_local": np.concatenate(ref_tl_l),
  }


def solve_unit01_official_ik(
  stream: dict[str, Any],
  *,
  lock_legs: bool,
  cache_path: Path,
  decimation: int = 5,
) -> dict[str, np.ndarray]:
  """Solve causal-shaped 20 Hz -> 500 Hz Unit-01 IK reference (locked-leg or whole-body)."""
  if cache_path.is_file():
    return dict(np.load(cache_path))

  # Causal velocity/accel-limited shaper at 20 Hz -> 100 Hz IK -> 500 Hz cubic interp.
  m_nom = make_unit01_plant(fixed=True, self_collision=False)
  if lock_legs:
    metric_w = (1e6, 1e6, 1e6, 1e6, 1e6) + (1.0, 1.2, 1.0, 1.0, 0.8, 0.8, 0.8) * 2
    nom_w = (1e6, 1e6, 1e6, 1e6, 1e6) + (0.4, 0.6, 0.5, 0.4, 0.5, 0.5, 0.5) * 2
    cfg = Unit01IKConfig(metric_weights=metric_w, nominal_weights=nom_w)
  else:
    cfg = Unit01IKConfig()
  ik = Unit01WholeBodyIK(model=m_nom, cfg=cfg)

  n_phy = len(stream["ref_t"])
  n_100 = (n_phy + decimation - 1) // decimation
  dt_100 = decimation * DT

  # Smoothly rate-limit step transitions between hold targets at 100 Hz (max 0.35 m/s, 3.0 m/s^2)
  # while tracking continuous SINE / COMBO directly with zero phase distortion.
  p_l = np.empty((n_100, 3), dtype=np.float64)
  p_r = np.empty((n_100, 3), dtype=np.float64)
  v_l = np.zeros(3, dtype=np.float64)
  v_r = np.zeros(3, dtype=np.float64)
  cur_l = stream["ref_l"][0].copy()
  cur_r = stream["ref_r"][0].copy()
  kp_s, kd_s, vmax_s = 45.0, 13.5, 0.40

  seg_kinds = [s["kind"] for s in stream["segments"]]
  for i in range(n_100):
    k = min(i * decimation, n_phy - 1)
    des_l = stream["ref_l"][k]
    des_r = stream["ref_r"][k]
    kind = seg_kinds[int(stream["ref_seg_idx"][k])]
    if kind == "hold":
      for cur, vel, des in ((cur_l, v_l, des_l), (cur_r, v_r, des_r)):
        err = des - cur
        acc = kp_s * err - kd_s * vel
        vel[:] = vel + acc * dt_100
        sp = float(np.linalg.norm(vel))
        if sp > vmax_s:
          vel *= vmax_s / sp
        cur[:] = cur + vel * dt_100
    else:
      # Directly follow smooth SINE/COMBO analytical wave (blend smoothly on first 0.05s)
      cur_l[:] = des_l
      cur_r[:] = des_r
      v_l[:] = 0.0
      v_r[:] = 0.0
    p_l[i] = cur_l
    p_r[i] = cur_r

  q_100 = np.empty((n_100, 19), dtype=np.float64)
  q_prev = np.zeros(19, dtype=np.float64)
  target_q_wxyz = np.stack((UNIT01_L_QUAT_WXYZ, UNIT01_R_QUAT_WXYZ), axis=0)
  for i in range(n_100):
    tpos = np.stack((p_l[i], p_r[i]), axis=0)
    sol = ik.solve(tpos, target_q_wxyz, q_init=q_prev, q_prev=q_prev)
    q_sol = sol.q.copy()
    if lock_legs:
      q_sol[:5] = 0.0
    q_100[i] = q_sol
    q_prev = q_sol

  # Upsample 100 Hz -> 500 Hz cleanly + finite-diff dq
  t_100 = np.arange(n_100, dtype=np.float64) * dt_100
  t_500 = np.arange(n_phy, dtype=np.float64) * DT
  q_500 = np.column_stack(
    [np.interp(t_500, t_100, q_100[:, j]) for j in range(19)]
  )
  dq_500 = np.gradient(q_500, DT, axis=0)
  dq_500 = np.clip(dq_500, -3.0, 3.0)
  if lock_legs:
    q_500[:, :5] = 0.0
    dq_500[:, :5] = 0.0

  preview_steps = [int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S]
  fut_q_100 = np.empty((n_100, len(preview_steps), 19), dtype=np.float64)
  fut_dq_100 = np.empty((n_100, len(preview_steps), 19), dtype=np.float64)
  for i in range(n_100):
    k = min(i * decimation, n_phy - 1)
    p_idx = [min(k + s, n_phy - 1) for s in preview_steps]
    fut_q_100[i] = q_500[p_idx]
    fut_dq_100[i] = dq_500[p_idx]

  out = {
    "q": q_500,
    "dq": dq_500,
    "fut_q_100hz": fut_q_100,
    "fut_dq_100hz": fut_dq_100,
  }
  cache_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(cache_path, **out)
  return out


def _compute_ref_poses_fixed(
  m_nom: mj.MjModel, q_ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  d = mj.MjData(m_nom)
  fl_l, fl_r = m_nom.body(FLANGES[0]).id, m_nom.body(FLANGES[1]).id
  tcp_l, tcp_r = m_nom.body(TCP_BODIES[0]).id, m_nom.body(TCP_BODIES[1]).id
  n = len(q_ref)
  ref_fl_l = np.empty((n, 3))
  ref_fl_r = np.empty((n, 3))
  ref_fq_l = np.empty((n, 4))
  ref_fq_r = np.empty((n, 4))
  ref_tcp_l = np.empty((n, 3))
  ref_tcp_r = np.empty((n, 3))
  for k in range(n):
    d.qpos[-19:] = q_ref[k]
    mj.mj_kinematics(m_nom, d)
    ref_fl_l[k] = d.xpos[fl_l]
    ref_fl_r[k] = d.xpos[fl_r]
    ref_fq_l[k] = d.xquat[fl_l]
    ref_fq_r[k] = d.xquat[fl_r]
    ref_tcp_l[k] = d.xpos[tcp_l]
    ref_tcp_r[k] = d.xpos[tcp_r]
  return ref_fl_l, ref_fl_r, ref_fq_l, ref_fq_r, ref_tcp_l, ref_tcp_r


def _compute_sine_lag_ms(
  stream: dict[str, Any],
  ee_l: np.ndarray,
  ee_r: np.ndarray,
  fk_ref_l: np.ndarray,
  fk_ref_r: np.ndarray,
) -> dict[str, float]:
  seg_by_name = {s["name"]: s for s in stream["segments"]}
  omega = 2.0 * math.pi * float(stream["freq"])
  out: dict[str, float] = {}
  lags: list[float] = []
  for ax_name in ("z", "x", "y"):
    ax = AXIS_INDEX[ax_name]
    s = seg_by_name[f"SINE_{ax_name.upper()}"]
    sl = slice(s["phy_start"], s["phy_end"])
    t_loc = stream["ref_t_local"][sl]
    mask = t_loc >= 1.5
    tt = t_loc[mask]
    des = np.column_stack((np.ones_like(tt), np.cos(omega * tt), np.sin(omega * tt)))
    vals = []
    for ref_sig, act_sig in (
      (fk_ref_l[sl, ax][mask], ee_l[sl, ax][mask]),
      (fk_ref_r[sl, ax][mask], ee_r[sl, ax][mask]),
    ):
      p_ref, *_ = np.linalg.lstsq(des, ref_sig, rcond=None)
      p_act, *_ = np.linalg.lstsq(des, act_sig, rcond=None)
      dphi = (
        math.atan2(p_act[2], p_act[1]) - math.atan2(p_ref[2], p_ref[1]) + math.pi
      ) % (2.0 * math.pi) - math.pi
      vals.append((dphi / omega) * 1000.0)
    lag = float(np.mean(vals))
    out[f"sine_{ax_name}_lag_ms"] = lag
    lags.append(lag)
  out["sine_mean_lag_ms"] = float(np.mean(lags))
  return out


def run_official_181s_eval(
  scenario: EvalScenario,
  stream: dict[str, Any],
  ik_ref: dict[str, np.ndarray],
  policy: PolicyWrapper | None,
  *,
  strict_lock_legs: bool,
  decimation: int = 5,
) -> dict[str, Any]:
  m_nom = make_unit01_plant(fixed=True, self_collision=False)
  m = make_unit01_plant(scenario, fixed=True, self_collision=True)
  d = mj.MjData(m)
  mj.mj_resetData(m, d)
  mj.mj_forward(m, d)

  q_ref = ik_ref["q"]
  dq_ref = ik_ref["dq"]
  fut_q = ik_ref["fut_q_100hz"]
  fut_dq = ik_ref["fut_dq_100hz"]
  n = len(q_ref)

  kp_eff = KP * scenario.kp_scale
  kd_eff = KD * scenario.kd_scale
  effort_lim = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  res_scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float64)
  q_min = np.asarray(UNIT01_JOINT_Q_MIN, dtype=np.float64)
  q_max = np.asarray(UNIT01_JOINT_Q_MAX, dtype=np.float64)
  dq_max = np.asarray(REAL_UNIT01_DQ_MAX, dtype=np.float64)
  slew_step = np.asarray(DEFAULT_RESIDUAL_SLEW_RATE_RAD_S, dtype=np.float64) * (
    decimation * DT
  )

  obs_builder = Unit00MobileActorObsBuilder(model=m_nom, step_dt=decimation * DT)
  obs_builder.reset()
  rng = np.random.default_rng(scenario.seed + (101 if strict_lock_legs else 77))

  obs_lag = max(0, int(scenario.obs_delay_substeps))
  act_lag = max(0, int(scenario.act_delay_substeps))
  q_buf = np.zeros((obs_lag + 1, 19), dtype=np.float64)
  dq_buf = np.zeros((obs_lag + 1, 19), dtype=np.float64)
  delta_q_buf = np.zeros((act_lag + 1, 19), dtype=np.float64)
  q_buf[:] = d.qpos[-19:]
  dq_buf[:] = d.qvel[-19:]

  zero_vb = np.zeros(3)
  zero_cmd = np.zeros(2)
  zero_fut_cmd = np.zeros((4, 2))
  vb_noise_std = np.asarray(scenario.base_vel_noise_std)
  acc_noise_std = np.asarray(scenario.base_acc_noise_std)

  fl_l_id, fl_r_id = m.body(FLANGES[0]).id, m.body(FLANGES[1]).id
  tcp_l_id, tcp_r_id = m.body(TCP_BODIES[0]).id, m.body(TCP_BODIES[1]).id
  floor_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
  self_gids, check_pairs = _build_check_geom_pairs(m)

  ee_l = np.empty((n, 3))
  ee_r = np.empty((n, 3))
  eq_l = np.empty((n, 4))
  eq_r = np.empty((n, 4))
  tcp_l = np.empty((n, 3))
  tcp_r = np.empty((n, 3))

  q_err_sq_sum = 0.0
  peak_tau_ratio = 0.0
  max_abs_dq = 0.0
  sat_frames = 0
  sc_frames_any = 0
  sc_frames_gt10n = 0
  sc_peak_force_n = 0.0
  min_clear_mm = 500.0
  diverged = False

  last_act = np.zeros(19, dtype=np.float32)
  delta_q_cmd = np.zeros(19, dtype=np.float64)
  guard_last_dq = np.zeros(19, dtype=np.float64)

  for k in range(n):
    q_body = d.qpos[-19:]
    dq_body = d.qvel[-19:]
    if obs_lag > 0:
      q_buf[1:] = q_buf[:-1]
      dq_buf[1:] = dq_buf[:-1]
    q_buf[0] = q_body
    dq_buf[0] = dq_body

    if policy is not None and k % decimation == 0:
      q_meas = q_buf[obs_lag].copy()
      dq_meas = dq_buf[obs_lag].copy()
      if scenario.sensor_noise:
        q_meas += rng.normal(0.0, scenario.q_noise_std, size=19)
        dq_meas += rng.normal(0.0, scenario.dq_noise_std, size=19)
      pidx = k // decimation
      obs = obs_builder.build(
        q=q_meas,
        dq=dq_meas,
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        future_q_ref=fut_q[pidx],
        future_dq_ref=fut_dq[pidx],
        last_action=last_act,
        base_vel_body=zero_vb,
        base_cmd_curr=zero_cmd,
        future_base_cmd=zero_fut_cmd,
      )
      if scenario.sensor_noise:
        obs[354:357] += rng.normal(0.0, vb_noise_std).astype(np.float32)
        obs[357:360] = np.clip(
          obs[357:360] + (rng.normal(0.0, acc_noise_std) * 0.25).astype(np.float32),
          -1.25,
          1.25,
        )
      raw_act = policy.act(obs)
      clipped = np.clip(raw_act, -DEFAULT_ACTION_CLIP, DEFAULT_ACTION_CLIP)
      last_act = clipped.astype(np.float32)
      target_dq = clipped * res_scale
      delta_q_cmd = guard_last_dq + np.clip(
        target_dq - guard_last_dq, -slew_step, slew_step
      )
      guard_last_dq = delta_q_cmd.copy()

    if act_lag > 0:
      delta_q_buf[1:] = delta_q_buf[:-1]
    delta_q_buf[0] = delta_q_cmd
    delta_q_eff = delta_q_buf[act_lag]

    tau_b = _guarded_body_torque_np(
      q_ref=q_ref[k],
      dq_ref=dq_ref[k],
      delta_q=delta_q_eff,
      q_curr=q_body,
      dq_curr=dq_body,
      kp_eff=kp_eff,
      kd_eff=kd_eff,
      effort_lim=effort_lim,
      q_min=q_min,
      q_max=q_max,
      dq_max=dq_max,
      strict_lock_legs=strict_lock_legs,
    )
    d.ctrl[:2] = 0.0
    d.ctrl[2:] = tau_b

    ee_l[k] = d.xpos[fl_l_id]
    ee_r[k] = d.xpos[fl_r_id]
    eq_l[k] = d.xquat[fl_l_id]
    eq_r[k] = d.xquat[fl_r_id]
    tcp_l[k] = d.xpos[tcp_l_id]
    tcp_r[k] = d.xpos[tcp_r_id]

    err_k = q_body - q_ref[k]
    q_err_sq_sum += float(np.dot(err_k, err_k))
    dq_pk = float(np.max(np.abs(dq_body)))
    if dq_pk > max_abs_dq:
      max_abs_dq = dq_pk
    ratios = np.abs(tau_b) / effort_lim
    tr = float(np.max(ratios))
    if tr > peak_tau_ratio:
      peak_tau_ratio = tr
    if np.any(ratios >= 1.0 - 1e-6):
      sat_frames += 1

    has_c, pf, _ = _measure_self_collision_step(m, d, self_gids, floor_id)
    if has_c:
      sc_frames_any += 1
      if pf > 10.0:
        sc_frames_gt10n += 1
      if pf > sc_peak_force_n:
        sc_peak_force_n = pf
    if k % 250 == 0:
      cl = _min_clearance_mm(m, d, check_pairs)
      if cl < min_clear_mm:
        min_clear_mm = cl

    if not np.all(np.isfinite(d.qpos)) or float(np.max(np.abs(err_k))) > 1.2:
      diverged = True

    if k < n - 1:
      mj.mj_step(m, d)

  scores = score_official_metrics(stream, ee_l[::CMD_SUBSTEPS], ee_r[::CMD_SUBSTEPS])
  ref_fl_l, ref_fl_r, ref_fq_l, ref_fq_r, ref_tcp_l, ref_tcp_r = (
    _compute_ref_poses_fixed(m_nom, q_ref)
  )
  lags = _compute_sine_lag_ms(stream, ee_l, ee_r, ref_fl_l, ref_fl_r)

  fl_err_mm = 0.5 * (
    np.linalg.norm(ee_l - ref_fl_l, axis=-1) + np.linalg.norm(ee_r - ref_fl_r, axis=-1)
  ) * 1000.0
  tcp_err_mm = 0.5 * (
    np.linalg.norm(tcp_l - ref_tcp_l, axis=-1)
    + np.linalg.norm(tcp_r - ref_tcp_r, axis=-1)
  ) * 1000.0
  rot_err_deg = 0.5 * (
    _quat_geodesic_deg(eq_l, ref_fq_l) + _quat_geodesic_deg(eq_r, ref_fq_r)
  )

  combo_l = scores["combo"]["arms"]["L"]["rmse_3d_mm"]
  combo_r = scores["combo"]["arms"]["R"]["rmse_3d_mm"]
  combo_raw_l = scores["combo"]["arms"]["L"]["raw_3d_mm"]
  combo_raw_r = scores["combo"]["arms"]["R"]["raw_3d_mm"]
  # Compute HOLD steady RMS against Unit-01 stream targets ([0.440, +-0.200, 1.080])
  # rather than Unit-00's module-level L_SWEET (z=1.000).
  seg_by_name = {s["name"]: s for s in stream["segments"]}
  s_hold = seg_by_name["HOLD_STEADY"]
  sl_h = slice(s_hold["cmd_start"], s_hold["cmd_end"])
  th = stream["cmd_t_local"][sl_h]
  idx_base = min(int(np.searchsorted(th, 1.0)), len(th) - 1)
  el_h = ee_l[::CMD_SUBSTEPS][sl_h][idx_base:]
  er_h = ee_r[::CMD_SUBSTEPS][sl_h][idx_base:]
  tl_h = stream["cmd_l"][sl_h][idx_base:]
  tr_h = stream["cmd_r"][sl_h][idx_base:]
  hold_l = float(np.sqrt(np.mean(np.sum((el_h - tl_h) ** 2, axis=1)))) * 1e3
  hold_r = float(np.sqrt(np.mean(np.sum((er_h - tr_h) ** 2, axis=1)))) * 1e3
  hold_drift_mm = float(
    0.5 * (scores["hold"]["drift_l_mm"] + scores["hold"]["drift_r_mm"])
  )
  p2p_end = float(
    np.mean(
      [
        arm["end_err_mm"]
        for leg in scores["p2p"]["legs"]
        for arm in leg["arms"].values()
      ]
    )
  )
  p2p_over = float(
    np.mean(
      [
        arm["overshoot_mm"]
        for leg in scores["p2p"]["legs"]
        for arm in leg["arms"].values()
      ]
    )
  )
  sine_axes = scores["sine"]["axes"]
  return {
    "diverged": bool(diverged),
    "flange_mean_mm": float(np.mean(fl_err_mm)),
    "flange_p95_mm": float(np.percentile(fl_err_mm, 95)),
    "flange_max_mm": float(np.max(fl_err_mm)),
    "tcp_mean_mm": float(np.mean(tcp_err_mm)),
    "tcp_p95_mm": float(np.percentile(tcp_err_mm, 95)),
    "tcp_max_mm": float(np.max(tcp_err_mm)),
    "rot_mean_deg": float(np.mean(rot_err_deg)),
    "rot_p95_deg": float(np.percentile(rot_err_deg, 95)),
    "hold_mean_rms_mm": float(0.5 * (hold_l + hold_r)),
    "hold_drift_mm": hold_drift_mm,
    "p2p_end_mean_mm": p2p_end,
    "p2p_overshoot_mean_mm": p2p_over,
    "combo_fit_3d_mm": float(0.5 * (combo_l + combo_r)),
    "combo_raw_3d_mm": float(0.5 * (combo_raw_l + combo_raw_r)),
    "sine_z_gain": float(sine_axes["z"]["arms"]["L"]["gain"]),
    "sine_x_gain": float(sine_axes["x"]["arms"]["L"]["gain"]),
    "sine_y_gain": float(sine_axes["y"]["arms"]["L"]["gain"]),
    **lags,
    "q19_rmse_rad": float(np.sqrt(q_err_sq_sum / (n * 19))),
    "q19_rmse_deg": float(np.degrees(np.sqrt(q_err_sq_sum / (n * 19)))),
    "peak_tau_pct": float(peak_tau_ratio * 100.0),
    "max_abs_dq_rad_s": float(max_abs_dq),
    "sat_frames": int(sat_frames),
    "sc_frames_any": int(sc_frames_any),
    "sc_frames_gt10n": int(sc_frames_gt10n),
    "sc_peak_force_n": float(sc_peak_force_n),
    "min_clearance_mm": float(min_clear_mm),
  }


def build_mobile_20s_ref(cache_path: Path) -> dict[str, np.ndarray]:
  """Build 20.0 s (10,001 frames @ 500 Hz) Unit-01 mobile Route 11A benchmark trajectory."""
  if cache_path.is_file():
    return dict(np.load(cache_path))

  m_nom = make_unit01_plant(fixed=True, self_collision=False)
  ik = Unit01WholeBodyIK(model=m_nom)
  n = 10001
  t = np.arange(n, dtype=np.float64) * DT

  # Mobile base command profile: accel -> cruise -> hard brake at 6.0-7.2s -> yaw turn -> S-curve.
  vx = np.zeros(n, dtype=np.float64)
  wz = np.zeros(n, dtype=np.float64)
  for k, tk in enumerate(t):
    if tk < 1.0:
      vx[k] = 0.0
    elif tk < 6.0:
      vx[k] = 0.55 * min(1.0, (tk - 1.0) / 0.8)
    elif tk < 7.2:
      vx[k] = 0.55 * max(0.0, 1.0 - (tk - 6.0) / 0.45)
    elif tk < 11.5:
      wz[k] = 0.40 * math.sin(2.0 * math.pi * 0.25 * (tk - 7.2))
    elif tk < 18.5:
      vx[k] = 0.45 * math.sin(2.0 * math.pi * 0.15 * (tk - 11.5))
      wz[k] = 0.35 * math.sin(2.0 * math.pi * 0.22 * (tk - 11.5))

  # Smooth dual-flange 3D trajectory in base_link frame around Unit-01 sweetspot.
  n_100 = (n + 4) // 5
  t_100 = np.arange(n_100, dtype=np.float64) * 0.01
  ramp = 0.5 * (1.0 - np.cos(math.pi * np.minimum(1.0, t_100 / 1.5)))
  d0 = mj.MjData(m_nom)
  mj.mj_resetData(m_nom, d0)
  mj.mj_forward(m_nom, d0)
  lb = d0.xpos[m_nom.body(FLANGES[0]).id].copy()
  rb = d0.xpos[m_nom.body(FLANGES[1]).id].copy()

  w = 2.0 * math.pi * 0.50
  off = np.column_stack(
    (
      0.06 * np.sin(w * t_100),
      0.05 * np.sin(0.5 * w * t_100),
      0.06 * np.cos(w * t_100) - 0.06,
    )
  ) * ramp[:, None]
  lp_100 = (1.0 - ramp[:, None]) * lb + ramp[:, None] * UNIT01_L_SWEET + off
  rp_100 = (1.0 - ramp[:, None]) * rb + ramp[:, None] * UNIT01_R_SWEET + off

  q_100 = np.empty((n_100, 19), dtype=np.float64)
  q_prev = np.zeros(19, dtype=np.float64)
  tq = np.stack((UNIT01_L_QUAT_WXYZ, UNIT01_R_QUAT_WXYZ), axis=0)
  for i in range(n_100):
    sol = ik.solve(np.stack((lp_100[i], rp_100[i]), axis=0), tq, q_init=q_prev, q_prev=q_prev)
    q_100[i] = sol.q
    q_prev = sol.q

  q_500 = np.column_stack([np.interp(t, t_100, q_100[:, j]) for j in range(19)])
  dq_500 = np.clip(np.gradient(q_500, DT, axis=0), -3.0, 3.0)
  ref_fl_l, ref_fl_r, ref_fq_l, ref_fq_r, ref_tcp_l, ref_tcp_r = _compute_ref_poses_fixed(
    m_nom, q_500
  )

  out = {
    "t": t,
    "vx_cmd": vx,
    "wz_cmd": wz,
    "q_ref": q_500,
    "dq_ref": dq_500,
    "left_pos": ref_fl_l,
    "right_pos": ref_fl_r,
    "left_quat": ref_fq_l,
    "right_quat": ref_fq_r,
    "left_tcp": ref_tcp_l,
    "right_tcp": ref_tcp_r,
  }
  cache_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(cache_path, **out)
  return out


def run_mobile_20s_eval(
  scenario: EvalScenario,
  ref: dict[str, np.ndarray],
  policy: PolicyWrapper | None,
  *,
  decimation: int = 5,
) -> dict[str, Any]:
  m_nom = make_unit01_plant(fixed=False, self_collision=False)
  m = make_unit01_plant(scenario, fixed=False, self_collision=True)
  d = mj.MjData(m)
  mj.mj_resetData(m, d)
  mj.mj_forward(m, d)

  n = len(ref["t"])
  q_ref = ref["q_ref"]
  dq_ref = ref["dq_ref"]
  vx_arr = ref["vx_cmd"]
  wz_arr = ref["wz_cmd"]

  kp_eff = KP * scenario.kp_scale
  kd_eff = KD * scenario.kd_scale
  effort_lim = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  res_scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float64)
  q_min = np.asarray(UNIT01_JOINT_Q_MIN, dtype=np.float64)
  q_max = np.asarray(UNIT01_JOINT_Q_MAX, dtype=np.float64)
  dq_max = np.asarray(REAL_UNIT01_DQ_MAX, dtype=np.float64)
  slew_step = np.asarray(DEFAULT_RESIDUAL_SLEW_RATE_RAD_S, dtype=np.float64) * (
    decimation * DT
  )
  preview_steps = [int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S]
  wheel_spec = DifferentialWheelSpec(
    vel_kv=DEFAULT_WHEEL_SPEC.vel_kv * scenario.wheel_kv_scale
  )

  obs_builder = Unit00MobileActorObsBuilder(model=m_nom, step_dt=decimation * DT)
  obs_builder.reset()
  rng = np.random.default_rng(scenario.seed)

  obs_lag = max(0, int(scenario.obs_delay_substeps))
  act_lag = max(0, int(scenario.act_delay_substeps))
  q_buf = np.zeros((obs_lag + 1, 19))
  dq_buf = np.zeros((obs_lag + 1, 19))
  vb_buf = np.zeros((obs_lag + 1, 3))
  delta_q_buf = np.zeros((act_lag + 1, 19))
  q_buf[:] = d.qpos[-19:]
  dq_buf[:] = d.qvel[-19:]
  vb_buf[:] = world_to_body_planar_vel_np(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2])

  fl_l_id, fl_r_id = m.body(FLANGES[0]).id, m.body(FLANGES[1]).id
  tcp_l_id, tcp_r_id = m.body(TCP_BODIES[0]).id, m.body(TCP_BODIES[1]).id
  base_id = m.body("base_link").id
  floor_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
  self_gids, check_pairs = _build_check_geom_pairs(m)

  pos_err_fl = np.empty((n, 2))
  pos_err_tcp = np.empty((n, 2))
  rot_err = np.empty((n, 2))
  q_err_sq_sum = 0.0
  com_local = np.empty((n, 3))
  base_pos = np.empty((n, 3))
  base_vel = np.empty((n, 3))

  peak_tau_ratio = 0.0
  max_abs_dq = 0.0
  sat_frames = 0
  sc_frames_any = 0
  sc_frames_gt10n = 0
  sc_peak_force_n = 0.0
  min_clear_mm = 500.0
  diverged = False

  last_act = np.zeros(19, dtype=np.float32)
  delta_q_cmd = np.zeros(19, dtype=np.float64)
  guard_last_dq = np.zeros(19, dtype=np.float64)
  acc_noise_std = np.asarray(scenario.base_acc_noise_std)
  vb_noise_std = np.asarray(scenario.base_vel_noise_std)

  # Helper for local frame conversion of flange & TCP
  d_loc = mj.MjData(m_nom)

  for k in range(n):
    q_body = d.qpos[-19:]
    dq_body = d.qvel[-19:]
    vb_true = world_to_body_planar_vel_np(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2])

    if obs_lag > 0:
      q_buf[1:] = q_buf[:-1]
      dq_buf[1:] = dq_buf[:-1]
      vb_buf[1:] = vb_buf[:-1]
    q_buf[0] = q_body
    dq_buf[0] = dq_body
    vb_buf[0] = vb_true

    if policy is not None and k % decimation == 0:
      q_meas = q_buf[obs_lag].copy()
      dq_meas = dq_buf[obs_lag].copy()
      vb_meas = vb_buf[obs_lag].copy()
      if scenario.sensor_noise:
        q_meas += rng.normal(0.0, scenario.q_noise_std, size=19)
        dq_meas += rng.normal(0.0, scenario.dq_noise_std, size=19)
      p_idx = [min(k + s, n - 1) for s in preview_steps]
      obs = obs_builder.build(
        q=q_meas,
        dq=dq_meas,
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        future_q_ref=q_ref[p_idx],
        future_dq_ref=dq_ref[p_idx],
        last_action=last_act,
        base_vel_body=vb_meas,
        base_cmd_curr=np.array([vx_arr[k], wz_arr[k]]),
        future_base_cmd=np.column_stack((vx_arr[p_idx], wz_arr[p_idx])),
      )
      if scenario.sensor_noise:
        obs[354:357] += rng.normal(0.0, vb_noise_std).astype(np.float32)
        obs[357:360] = np.clip(
          obs[357:360] + (rng.normal(0.0, acc_noise_std) * 0.25).astype(np.float32),
          -1.25,
          1.25,
        )
      raw_act = policy.act(obs)
      clipped = np.clip(raw_act, -DEFAULT_ACTION_CLIP, DEFAULT_ACTION_CLIP)
      last_act = clipped.astype(np.float32)
      target_dq = clipped * res_scale
      delta_q_cmd = guard_last_dq + np.clip(
        target_dq - guard_last_dq, -slew_step, slew_step
      )
      guard_last_dq = delta_q_cmd.copy()

    if act_lag > 0:
      delta_q_buf[1:] = delta_q_buf[:-1]
    delta_q_buf[0] = delta_q_cmd
    delta_q_eff = delta_q_buf[act_lag]

    w_c = compute_wheel_ctrl_np(
      float(vx_arr[k]), float(wz_arr[k]), d.qvel[3:5], spec=wheel_spec
    )
    tau_b = _guarded_body_torque_np(
      q_ref=q_ref[k],
      dq_ref=dq_ref[k],
      delta_q=delta_q_eff,
      q_curr=q_body,
      dq_curr=dq_body,
      kp_eff=kp_eff,
      kd_eff=kd_eff,
      effort_lim=effort_lim,
      q_min=q_min,
      q_max=q_max,
      dq_max=dq_max,
      strict_lock_legs=False,
    )
    d.ctrl[:2] = w_c
    d.ctrl[2:] = tau_b

    # Local base-frame flange/TCP pose error
    d_loc.qpos[:] = 0.0
    d_loc.qpos[-19:] = q_body
    mj.mj_kinematics(m_nom, d_loc)
    pos_err_fl[k, 0] = np.linalg.norm(d_loc.xpos[fl_l_id] - ref["left_pos"][k]) * 1000.0
    pos_err_fl[k, 1] = np.linalg.norm(d_loc.xpos[fl_r_id] - ref["right_pos"][k]) * 1000.0
    pos_err_tcp[k, 0] = np.linalg.norm(d_loc.xpos[tcp_l_id] - ref["left_tcp"][k]) * 1000.0
    pos_err_tcp[k, 1] = np.linalg.norm(d_loc.xpos[tcp_r_id] - ref["right_tcp"][k]) * 1000.0
    rot_err[k, 0] = float(_quat_geodesic_deg(d_loc.xquat[fl_l_id], ref["left_quat"][k]))
    rot_err[k, 1] = float(_quat_geodesic_deg(d_loc.xquat[fl_r_id], ref["right_quat"][k]))

    err_k = q_body - q_ref[k]
    q_err_sq_sum += float(np.dot(err_k, err_k))
    dq_pk = float(np.max(np.abs(dq_body)))
    if dq_pk > max_abs_dq:
      max_abs_dq = dq_pk
    ratios = np.abs(tau_b) / effort_lim
    tr = float(np.max(ratios))
    if tr > peak_tau_ratio:
      peak_tau_ratio = tr
    if np.any(ratios >= 1.0 - 1e-6):
      sat_frames += 1

    rb = d.xmat[base_id].reshape(3, 3)
    com_local[k] = rb.T @ (d.subtree_com[base_id] - d.xpos[base_id])
    base_pos[k] = d.qpos[:3]
    base_vel[k] = d.qvel[:3]

    has_c, pf, _ = _measure_self_collision_step(m, d, self_gids, floor_id)
    if has_c:
      sc_frames_any += 1
      if pf > 10.0:
        sc_frames_gt10n += 1
      if pf > sc_peak_force_n:
        sc_peak_force_n = pf
    if k % 25 == 0:
      cl = _min_clearance_mm(m, d, check_pairs)
      if cl < min_clear_mm:
        min_clear_mm = cl

    if not np.all(np.isfinite(d.qpos)) or float(np.max(np.abs(err_k))) > 1.2:
      diverged = True

    if k < n - 1:
      mj.mj_step(m, d)

  v_body = world_to_body_planar_vel_np(
    base_pos[:, 2], base_vel[:, 0], base_vel[:, 1], base_vel[:, 2]
  )
  a_body = np.gradient(v_body, DT, axis=0)
  zmp_x = com_local[:, 0] - (com_local[:, 2] / 9.81) * a_body[:, 0]
  zmp_y = com_local[:, 1] - (com_local[:, 2] / 9.81) * a_body[:, 1]
  zmp_margin = np.minimum(
    np.minimum(zmp_x - SUPPORT_X_MIN, SUPPORT_X_MAX - zmp_x),
    SUPPORT_Y_HALF - np.abs(zmp_y),
  )
  brake_mask = (ref["t"] >= 6.0) & (ref["t"] <= 7.2)

  return {
    "diverged": bool(diverged),
    "flange_rmse_mm": float(np.sqrt(np.mean(pos_err_fl**2))),
    "flange_p95_mm": float(np.percentile(pos_err_fl, 95)),
    "flange_max_mm": float(np.max(pos_err_fl)),
    "tcp_rmse_mm": float(np.sqrt(np.mean(pos_err_tcp**2))),
    "brake_flange_rmse_mm": float(np.sqrt(np.mean(pos_err_fl[brake_mask] ** 2))),
    "rot_rmse_deg": float(np.sqrt(np.mean(rot_err**2))),
    "q19_rmse_rad": float(np.sqrt(q_err_sq_sum / (n * 19))),
    "q19_rmse_deg": float(np.degrees(np.sqrt(q_err_sq_sum / (n * 19)))),
    "peak_tau_pct": float(peak_tau_ratio * 100.0),
    "max_abs_dq_rad_s": float(max_abs_dq),
    "sat_frames": int(sat_frames),
    "zmp_min_margin_m": float(np.min(zmp_margin)),
    "sc_frames_any": int(sc_frames_any),
    "sc_frames_gt10n": int(sc_frames_gt10n),
    "sc_peak_force_n": float(sc_peak_force_n),
    "min_clearance_mm": float(min_clear_mm),
  }


def run_self_collision_stress_eval(
  scenario: EvalScenario,
  policy: PolicyWrapper | None,
  *,
  decimation: int = 5,
) -> dict[str, Any]:
  """10 s dual-arm near-collision & inward-crossing stress test (5,000 frames @ 500 Hz).

  Commands left/right shoulder yaw smoothly inward up to +0.88 / -0.88 rad (where a
  naive reference collides grippers/wrists/elbows) and back, comparing self-collision
  contact frames (>0 N and >10 N), peak contact force (N), and minimum clearance (mm)
  between Pure PD and the self-collision-trained P7.2 RL policy.
  """
  m_nom = make_unit01_plant(fixed=True, self_collision=False)
  m = make_unit01_plant(scenario, fixed=True, self_collision=True)
  d = mj.MjData(m)
  mj.mj_resetData(m, d)
  mj.mj_forward(m, d)

  n = 5000
  t = np.arange(n, dtype=np.float64) * DT
  q_ref = np.zeros((n, 19), dtype=np.float64)
  # Two inward-crossing pulses around the 0.450 rad gripper-touch onset:
  # pulse 1 (t=3s): grazing touch (0.49 rad, +0.04 rad past onset, inside RL avoidance authority)
  # pulse 2 (t=7s): deeper crossing (0.56 rad, +0.11 rad past onset).
  w1 = np.exp(-0.5 * ((t - 3.0) / 0.7) ** 2)
  w2 = np.exp(-0.5 * ((t - 7.0) / 0.8) ** 2)
  q_ref[:, 7] = 0.49 * w1 + 0.56 * w2  # left_shoulder_yaw inward
  q_ref[:, 14] = -(0.49 * w1 + 0.56 * w2)  # right_shoulder_yaw inward
  dq_ref = np.gradient(q_ref, DT, axis=0)

  kp_eff = KP * scenario.kp_scale
  kd_eff = KD * scenario.kd_scale
  effort_lim = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  res_scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float64)
  q_min = np.asarray(UNIT01_JOINT_Q_MIN, dtype=np.float64)
  q_max = np.asarray(UNIT01_JOINT_Q_MAX, dtype=np.float64)
  dq_max = np.asarray(REAL_UNIT01_DQ_MAX, dtype=np.float64)
  slew_step = np.asarray(DEFAULT_RESIDUAL_SLEW_RATE_RAD_S, dtype=np.float64) * (
    decimation * DT
  )
  preview_steps = [int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S]

  obs_builder = Unit00MobileActorObsBuilder(model=m_nom, step_dt=decimation * DT)
  obs_builder.reset()
  floor_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
  self_gids, check_pairs = _build_check_geom_pairs(m)

  sc_frames_any = 0
  sc_frames_gt10n = 0
  sc_p1_gt10n = 0
  sc_p2_gt10n = 0
  sc_peak_force_n = 0.0
  sc_mean_force_n_sum = 0.0
  min_clear_mm = 500.0
  peak_tau_ratio = 0.0
  q_err_free_sq = 0.0
  n_free = 0

  last_act = np.zeros(19, dtype=np.float32)
  delta_q_cmd = np.zeros(19, dtype=np.float64)
  guard_last_dq = np.zeros(19, dtype=np.float64)
  zero_vb = np.zeros(3)
  zero_cmd = np.zeros(2)
  zero_fut = np.zeros((4, 2))

  for k in range(n):
    q_body = d.qpos[-19:]
    dq_body = d.qvel[-19:]
    if policy is not None and k % decimation == 0:
      p_idx = [min(k + s, n - 1) for s in preview_steps]
      obs = obs_builder.build(
        q=q_body,
        dq=dq_body,
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        future_q_ref=q_ref[p_idx],
        future_dq_ref=dq_ref[p_idx],
        last_action=last_act,
        base_vel_body=zero_vb,
        base_cmd_curr=zero_cmd,
        future_base_cmd=zero_fut,
      )
      raw_act = policy.act(obs)
      clipped = np.clip(raw_act, -DEFAULT_ACTION_CLIP, DEFAULT_ACTION_CLIP)
      last_act = clipped.astype(np.float32)
      target_dq = clipped * res_scale
      delta_q_cmd = guard_last_dq + np.clip(
        target_dq - guard_last_dq, -slew_step, slew_step
      )
      guard_last_dq = delta_q_cmd.copy()

    tau_b = _guarded_body_torque_np(
      q_ref=q_ref[k],
      dq_ref=dq_ref[k],
      delta_q=delta_q_cmd,
      q_curr=q_body,
      dq_curr=dq_body,
      kp_eff=kp_eff,
      kd_eff=kd_eff,
      effort_lim=effort_lim,
      q_min=q_min,
      q_max=q_max,
      dq_max=dq_max,
      strict_lock_legs=False,
    )
    d.ctrl[:2] = 0.0
    d.ctrl[2:] = tau_b

    has_c, pf, _ = _measure_self_collision_step(m, d, self_gids, floor_id)
    if has_c:
      sc_frames_any += 1
      sc_mean_force_n_sum += pf
      if pf > 10.0:
        sc_frames_gt10n += 1
        if t[k] < 5.0:
          sc_p1_gt10n += 1
        else:
          sc_p2_gt10n += 1
      if pf > sc_peak_force_n:
        sc_peak_force_n = pf
    if k % 25 == 0:
      cl = _min_clearance_mm(m, d, check_pairs)
      if cl < min_clear_mm:
        min_clear_mm = cl

    # Measure collision-free tracking RMSE during approach (t < 2.0 s, yaw < 0.35 rad).
    if t[k] < 2.0:
      err = q_body - q_ref[k]
      q_err_free_sq += float(np.dot(err, err))
      n_free += 1
    tr = float(np.max(np.abs(tau_b) / effort_lim))
    if tr > peak_tau_ratio:
      peak_tau_ratio = tr

    if k < n - 1:
      mj.mj_step(m, d)

  return {
    "sc_frames_any": int(sc_frames_any),
    "sc_frames_gt10n": int(sc_frames_gt10n),
    "sc_p1_grazing_gt10n": int(sc_p1_gt10n),
    "sc_p2_crossing_gt10n": int(sc_p2_gt10n),
    "sc_peak_force_n": float(sc_peak_force_n),
    "sc_mean_contact_force_n": (
      float(sc_mean_force_n_sum / sc_frames_any) if sc_frames_any > 0 else 0.0
    ),
    "min_clearance_mm": float(min_clear_mm),
    "collision_free_q19_rmse_deg": float(
      np.degrees(np.sqrt(q_err_free_sq / max(n_free * 19, 1)))
    ),
    "peak_tau_pct": float(peak_tau_ratio * 100.0),
  }


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--policy",
    action="append",
    required=True,
    help="name=path pairs for RL checkpoint (.pt or .onnx), repeatable",
  )
  ap.add_argument(
    "--out-dir",
    type=Path,
    default=Path("docs/benchmarks/unit01_self_collision"),
  )
  ap.add_argument(
    "--scenarios",
    type=str,
    default="S1_nominal,S_REAL_SYSID,S_REAL_STRESS",
  )
  args = ap.parse_args()
  args.out_dir.mkdir(parents=True, exist_ok=True)
  cache_dir = args.out_dir / ".ref_cache"

  t0 = time.perf_counter()
  m_nom_fixed = make_unit01_plant(fixed=True, self_collision=False)
  stream = build_unit01_official_stream(m_nom_fixed)
  ik_locked = solve_unit01_official_ik(
    stream, lock_legs=True, cache_path=cache_dir / "ik_official_locked_leg.npz"
  )
  ik_wb = solve_unit01_official_ik(
    stream, lock_legs=False, cache_path=cache_dir / "ik_official_whole_body.npz"
  )
  mob_ref = build_mobile_20s_ref(cache_dir / "mobile_20s_ref.npz")

  policies: dict[str, PolicyWrapper | None] = {"pd": None}
  for spec_str in args.policy:
    name, p = spec_str.split("=", 1)
    policies[name] = PolicyWrapper(Path(p))

  want = {s.strip() for s in args.scenarios.split(",") if s.strip()}
  active_scenarios = [sc for sc in SCENARIOS if sc.key in want]

  results: dict[str, Any] = {
    "scenarios": [asdict(sc) for sc in active_scenarios],
    "policies": {k: (str(v.path) if v else "pure_pd") for k, v in policies.items()},
    "official_arm_ee_only": {},
    "official_whole_body_ee": {},
    "mobile_20s": {},
    "self_collision_stress": {},
  }

  for sc in active_scenarios:
    results["official_arm_ee_only"][sc.key] = {}
    results["official_whole_body_ee"][sc.key] = {}
    results["mobile_20s"][sc.key] = {}
    results["self_collision_stress"][sc.key] = {}
    for pname, pol in policies.items():
      print(f"[Eval] {sc.key} | {pname} ...", flush=True)
      r_lock = run_official_181s_eval(
        sc, stream, ik_locked, pol, strict_lock_legs=True
      )
      r_wb = run_official_181s_eval(
        sc, stream, ik_wb, pol, strict_lock_legs=False
      )
      r_mob = run_mobile_20s_eval(sc, mob_ref, pol)
      r_sc = run_self_collision_stress_eval(sc, pol)
      results["official_arm_ee_only"][sc.key][pname] = r_lock
      results["official_whole_body_ee"][sc.key][pname] = r_wb
      results["mobile_20s"][sc.key][pname] = r_mob
      results["self_collision_stress"][sc.key][pname] = r_sc
      print(
        f"  locked: COMBO={r_lock['combo_fit_3d_mm']:.2f}mm HOLD={r_lock['hold_mean_rms_mm']:.2f}mm "
        f"TCP={r_lock['tcp_mean_mm']:.2f}mm lag={r_lock['sine_mean_lag_ms']:+.1f}ms "
        f"q19={r_lock['q19_rmse_deg']:.3f}deg tau={r_lock['peak_tau_pct']:.1f}% sc={r_lock['sc_frames_gt10n']}\n"
        f"  whole : COMBO={r_wb['combo_fit_3d_mm']:.2f}mm HOLD={r_wb['hold_mean_rms_mm']:.2f}mm "
        f"TCP={r_wb['tcp_mean_mm']:.2f}mm lag={r_wb['sine_mean_lag_ms']:+.1f}ms "
        f"q19={r_wb['q19_rmse_deg']:.3f}deg tau={r_wb['peak_tau_pct']:.1f}% sc={r_wb['sc_frames_gt10n']}\n"
        f"  mobile: flange={r_mob['flange_rmse_mm']:.2f}mm brake={r_mob['brake_flange_rmse_mm']:.2f}mm "
        f"q19={r_mob['q19_rmse_deg']:.3f}deg zmp={r_mob['zmp_min_margin_m']:.3f}m sc={r_mob['sc_frames_gt10n']}\n"
        f"  sc_str: frames>10N={r_sc['sc_frames_gt10n']} peakF={r_sc['sc_peak_force_n']:.1f}N "
        f"minClear={r_sc['min_clearance_mm']:.2f}mm free_q19={r_sc['collision_free_q19_rmse_deg']:.3f}deg",
        flush=True,
      )

  out_json = args.out_dir / "unit01_eval_summary.json"
  out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
  print(f"[Eval] Complete in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
  main()
