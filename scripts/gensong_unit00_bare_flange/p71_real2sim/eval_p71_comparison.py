"""Native MuJoCo (NoSlip=1) head-to-head P7 vs P7.1 Real2Sim comparison evaluator.

Evaluates Pure PD, Original P7 ONNX (``docs/benchmarks/unit00_p7/unit00_sim2real_100hz.onnx``),
and Fine-tuned P7.1 ONNX (``docs/benchmarks/unit00_p71/unit00_sim2real_p71_100hz.onnx``)
under exact 1:1 deployment-guard semantics (100 Hz slew clamp + 500 Hz legal soft limits
with ``tau_ff`` overflow spill + 98% hardware cap; NO 78% runtime clamp so raw policy peak
torque margins are measured honestly) across:
  1. S1_nominal: Nominal scene_friction.xml (verifying zero regression).
  2. S_REAL_SYSID: Exact 19-axis real Unit-00 (bot001) identified Coulomb friction &
     viscous damping from REAL2SIM_SHADOW_REPORT.md / real2sim_sysid.json.
  3. S_REAL_STRESS: S_REAL_SYSID + 8 ms delay (4+4 ms) + Mid-360 IMU/encoder noise +
     gain mismatch (0.90x) + 0.5 kg/side payload + 0.80x floor friction.
  4. S_REAL_MARGIN15: 1.15x S_REAL_SYSID + 6 ms delay (upper robustness margin).
  5. S6_p7_cocktail: Original P7 S6 worst-case cocktail (direct P7 bridge).

Benchmarks run per scenario:
  - Official 181.5 s fixed-base 4-stage acceptance (90,750 frames @ 500 Hz, fixed 19-axis)
  - Official 181.5 s strict locked-leg 4-stage acceptance (q_cmd[:5]=0 + anti-sag tau_ff)
  - Mobile 20.0 s Route 11A whole-body + differential base (10,001 frames @ 500 Hz)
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

_REPO_ROOT = Path(__file__).resolve().parents[3]
_P5_DIR = Path(__file__).resolve().parents[1] / "p5_cartesian"
_P6_DIR = Path(__file__).resolve().parents[1] / "p6_mobile"
_P7_DIR = Path(__file__).resolve().parents[1] / "p7_sim2real"
for _d in (str(_REPO_ROOT), str(_P5_DIR), str(_P6_DIR), str(_P7_DIR)):
  if _d not in sys.path:
    sys.path.insert(0, _d)

from scripts.gensong_unit00_bare_flange.p5_cartesian.official_ee_protocol import (  # noqa: E402
  AXIS_INDEX,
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

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (  # noqa: E402
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (  # noqa: E402
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import (  # noqa: E402
  DEFAULT_PREVIEW_OFFSETS_S,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (  # noqa: E402
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  FLANGE_OFFSET_IN_WRIST_M,
  REAL_UNIT00_DQ_MAX,
  UNIT00_JOINT_Q_MAX,
  UNIT00_JOINT_Q_MIN,
  UNIT00_NOMINAL_DAMPING,
  UNIT00_NOMINAL_FRICTION_NM,
  UNIT00_REAL_SYSID_DAMPING,
  UNIT00_REAL_SYSID_FRICTION_NM,
  UNIT00_TORQUE_SOFT_RATIO,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (  # noqa: E402
  Unit00MobileActorObsBuilder,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (  # noqa: E402
  DEFAULT_WHEEL_SPEC,
  DifferentialWheelSpec,
  compute_wheel_ctrl_np,
  world_to_body_planar_vel_np,
)


@dataclass(frozen=True)
class Real2SimScenario:
  key: str
  label_cn: str
  use_real_sysid: bool = False
  friction_mult: float = 1.0
  damping_mult: float = 1.0
  obs_delay_substeps: int = 0  # 2 ms each
  act_delay_substeps: int = 0  # 2 ms each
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
  seed: int = 20261221


SCENARIOS: tuple[Real2SimScenario, ...] = (
  Real2SimScenario(
    key="S1_nominal",
    label_cn="S1 标称环境 (Nominal)",
  ),
  Real2SimScenario(
    key="S_REAL_SYSID",
    label_cn="S_REAL_SYSID 真机辨识摩擦/阻尼",
    use_real_sysid=True,
  ),
  Real2SimScenario(
    key="S_REAL_STRESS",
    label_cn="S_REAL_STRESS 真机摩擦阻尼+8ms延迟+Mid360噪声+增益失配+0.5kg",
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
  Real2SimScenario(
    key="S_REAL_MARGIN15",
    label_cn="S_REAL_MARGIN15 真机摩擦阻尼×1.15 + 6ms延迟",
    use_real_sysid=True,
    friction_mult=1.15,
    damping_mult=1.15,
    obs_delay_substeps=1,
    act_delay_substeps=2,
  ),
  Real2SimScenario(
    key="S6_p7_cocktail",
    label_cn="S6 原P7组合极限 (8ms+噪声+Kp-15%+F+30%+0.6kg)",
    use_real_sysid=False,
    friction_mult=1.30,
    damping_mult=1.20,
    obs_delay_substeps=2,
    act_delay_substeps=2,
    sensor_noise=True,
    base_acc_noise_std=(0.25, 0.25, 0.30),
    kp_scale=0.85,
    kd_scale=0.85,
    wheel_kv_scale=0.85,
    floor_friction_scale=0.75,
    payload_kg=0.6,
  ),
)


def make_real2sim_plant(
  scenario: Real2SimScenario, *, fixed: bool = False
) -> mj.MjModel:
  """Build native MuJoCo (NoSlip=1) model with nominal or exact real-sysid dynamics."""
  m = plant(SCENE_XML, fixed=fixed, noslip=1)

  f_base = (
    UNIT00_REAL_SYSID_FRICTION_NM
    if scenario.use_real_sysid
    else UNIT00_NOMINAL_FRICTION_NM
  )
  b_base = (
    UNIT00_REAL_SYSID_DAMPING
    if scenario.use_real_sysid
    else UNIT00_NOMINAL_DAMPING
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
    p_pay = np.asarray(FLANGE_OFFSET_IN_WRIST_M, dtype=np.float64)
    m_pay = float(scenario.payload_kg)
    for bname in ("left_wrist_pitch_link", "right_wrist_pitch_link"):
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
  """1:1 mirror of deployed C++ Unit00RlController (78% operational + 98% hardware cap + tau_ff spill)."""
  dq_cmd = np.clip(dq_ref, -dq_max, dq_max)
  tau_bias = np.zeros(19, dtype=np.float64)
  if strict_lock_legs:
    # Deployed strict lock_legs semantics: q_cmd[:5]=0, dq_ref[:5]=0,
    # anti-sag RL feedforward applied as tau_bias[:5] = KP[:5] * delta_q[:5].
    q_raw = q_ref + delta_q
    q_raw[:5] = 0.0
    dq_cmd[:5] = 0.0
    tau_bias[:5] = KP[:5] * delta_q[:5]
  else:
    q_raw = q_ref + delta_q

  tau_raw = KP * (q_raw - q_curr) + KD * (dq_cmd - dq_curr) + tau_bias
  # Operational torque envelope (0.78) nested strictly inside hardware cap (0.98).
  cap_ratio = min(float(operational_torque_ratio), float(UNIT00_TORQUE_SOFT_RATIO))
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


def _compute_ref_flanges_fixed(
  m_nom: mj.MjModel, q_ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Compute exact nominal FK dual-flange trajectories for fixed-base reference q_ref."""
  d = mj.MjData(m_nom)
  l_id = m_nom.body(FLANGES[0]).id
  r_id = m_nom.body(FLANGES[1]).id
  n = len(q_ref)
  ref_l = np.empty((n, 3), dtype=np.float64)
  ref_r = np.empty((n, 3), dtype=np.float64)
  for k in range(n):
    d.qpos[-19:] = q_ref[k]
    mj.mj_kinematics(m_nom, d)
    ref_l[k] = d.xpos[l_id]
    ref_r[k] = d.xpos[r_id]
  return ref_l, ref_r


def _compute_sine_phase_lag_ms_500hz(
  stream: dict[str, Any],
  ee_l: np.ndarray,
  ee_r: np.ndarray,
  fk_ref_l: np.ndarray,
  fk_ref_r: np.ndarray,
) -> dict[str, float]:
  """Sub-millisecond harmonic phase lag (ms) on 500 Hz SINE_Z, SINE_X, SINE_Y.

  Computes BOTH:
    - ``sine_*_lag_ms``: closed-loop control tracking lag vs ``FK(q_ref)``
      (positive = robot lags behind reference, ~0 ms in nominal S1);
    - ``sine_e2e_mean_lag_ms``: total end-to-end lag vs raw 20 Hz command stream
      (includes causal shaper latency).
  """
  seg_by_name = {s["name"]: s for s in stream["segments"]}
  freq = float(stream["freq"])
  omega = 2.0 * math.pi * freq
  out: dict[str, float] = {}
  track_lags: list[float] = []
  e2e_lags: list[float] = []
  def _pair_lag(
    des: np.ndarray,
    r_l: np.ndarray,
    r_r: np.ndarray,
    a_l: np.ndarray,
    a_r: np.ndarray,
  ) -> float:
    vals = []
    for ref_sig, act_sig in ((r_l, a_l), (r_r, a_r)):
      p_ref, *_ = np.linalg.lstsq(des, ref_sig, rcond=None)
      p_act, *_ = np.linalg.lstsq(des, act_sig, rcond=None)
      phi_ref = math.atan2(p_ref[2], p_ref[1])
      phi_act = math.atan2(p_act[2], p_act[1])
      # For A*sin(wt - w*lag) = A*cos(w*lag)*sin(wt) - A*sin(w*lag)*cos(wt),
      # atan2(sin_coef, cos_coef) = pi/2 + w*lag -> lag = (phi_act - phi_ref) / omega.
      dphi = (phi_act - phi_ref + math.pi) % (2.0 * math.pi) - math.pi
      vals.append((dphi / omega) * 1000.0)
    return float(np.mean(vals))

  for ax_name in ("z", "x", "y"):
    ax = AXIS_INDEX[ax_name]
    s = seg_by_name[f"SINE_{ax_name.upper()}"]
    sl = slice(s["phy_start"], s["phy_end"])
    t_loc = stream["ref_t_local"][sl]
    mask = t_loc >= 1.5
    tt = t_loc[mask]
    c = np.cos(omega * tt)
    sn = np.sin(omega * tt)
    design = np.column_stack((np.ones_like(tt), c, sn))
    act_l = ee_l[sl, ax][mask]
    act_r = ee_r[sl, ax][mask]

    t_lag = _pair_lag(design, fk_ref_l[sl, ax][mask], fk_ref_r[sl, ax][mask], act_l, act_r)
    e_lag = _pair_lag(
      design, stream["ref_l"][sl, ax][mask], stream["ref_r"][sl, ax][mask], act_l, act_r
    )
    out[f"sine_{ax_name}_lag_ms"] = t_lag
    track_lags.append(t_lag)
    e2e_lags.append(e_lag)
  out["sine_mean_lag_ms"] = float(np.mean(track_lags))
  out["sine_e2e_mean_lag_ms"] = float(np.mean(e2e_lags))
  return out


def run_official_181s_eval(
  scenario: Real2SimScenario,
  stream: dict[str, Any],
  ik_ref: dict[str, np.ndarray],
  policy: PolicyRunner | None,
  *,
  strict_lock_legs: bool = False,
  decimation: int = 5,
) -> dict[str, Any]:
  """Run 181.5 s (90,750 frames @ 500 Hz) fixed-base or strict-locked-leg rollout."""
  m_nom = plant(SCENE_XML, fixed=True, noslip=1)
  m = make_real2sim_plant(scenario, fixed=True)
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
  q_min = np.asarray(UNIT00_JOINT_Q_MIN, dtype=np.float64)
  q_max = np.asarray(UNIT00_JOINT_Q_MAX, dtype=np.float64)
  dq_max = np.asarray(REAL_UNIT00_DQ_MAX, dtype=np.float64)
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

  zero_vb = np.zeros(3, dtype=np.float64)
  zero_cmd = np.zeros(2, dtype=np.float64)
  zero_fut_cmd = np.zeros((4, 2), dtype=np.float64)
  vb_noise_std = np.asarray(scenario.base_vel_noise_std, dtype=np.float64)
  acc_noise_std = np.asarray(scenario.base_acc_noise_std, dtype=np.float64)

  l_id = m.body(FLANGES[0]).id
  r_id = m.body(FLANGES[1]).id
  ee_l = np.empty((n, 3), dtype=np.float64)
  ee_r = np.empty((n, 3), dtype=np.float64)
  leg_q_max_deg = 0.0
  q_err_sq_sum = 0.0
  peak_tau_ratio = 0.0
  sat_frames = 0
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

    ee_l[k] = d.xpos[l_id]
    ee_r[k] = d.xpos[r_id]
    err_k = q_body - q_ref[k]
    q_err_sq_sum += float(np.dot(err_k, err_k))
    leg_deg = float(np.max(np.abs(np.degrees(q_body[:5]))))
    if leg_deg > leg_q_max_deg:
      leg_q_max_deg = leg_deg
    ratios = np.abs(tau_b) / effort_lim
    tr = float(np.max(ratios))
    if tr > peak_tau_ratio:
      peak_tau_ratio = tr
    if np.any(ratios >= 1.0 - 1e-6):
      sat_frames += 1
    if not np.all(np.isfinite(d.qpos)) or float(np.max(np.abs(err_k))) > 1.2:
      diverged = True

    if k < n - 1:
      mj.mj_step(m, d)

  ee_l_20 = ee_l[::CMD_SUBSTEPS]
  ee_r_20 = ee_r[::CMD_SUBSTEPS]
  scores = score_official_metrics(stream, ee_l_20, ee_r_20)
  fk_ref_l, fk_ref_r = _compute_ref_flanges_fixed(m_nom, q_ref)
  lags_500hz = _compute_sine_phase_lag_ms_500hz(stream, ee_l, ee_r, fk_ref_l, fk_ref_r)

  combo_l = scores["combo"]["arms"]["L"]["rmse_3d_mm"]
  combo_r = scores["combo"]["arms"]["R"]["rmse_3d_mm"]
  combo_raw_l = scores["combo"]["arms"]["L"]["raw_3d_mm"]
  combo_raw_r = scores["combo"]["arms"]["R"]["raw_3d_mm"]
  hold_l = scores["hold"]["steady_abs_rms_l_mm"]
  hold_r = scores["hold"]["steady_abs_rms_r_mm"]
  p2p_end = float(
    np.mean(
      [
        arm_res["end_err_mm"]
        for leg in scores["p2p"]["legs"]
        for arm_res in leg["arms"].values()
      ]
    )
  )
  sine_axes = scores["sine"]["axes"]
  return {
    "diverged": bool(diverged),
    "hold_l_rmse_mm": float(hold_l),
    "hold_r_rmse_mm": float(hold_r),
    "hold_mean_rmse_mm": float(0.5 * (hold_l + hold_r)),
    "combo_l_3d_rmse_mm": float(combo_l),
    "combo_r_3d_rmse_mm": float(combo_r),
    "combo_mean_3d_rmse_mm": float(0.5 * (combo_l + combo_r)),
    "combo_raw_mean_3d_rmse_mm": float(0.5 * (combo_raw_l + combo_raw_r)),
    "p2p_end_mean_mm": p2p_end,
    "sine_z_gain": float(sine_axes["z"]["arms"]["L"]["gain"]),
    "sine_x_gain": float(sine_axes["x"]["arms"]["L"]["gain"]),
    "sine_y_gain": float(sine_axes["y"]["arms"]["L"]["gain"]),
    "sine_z_raw_mm": float(
      0.5 * (sine_axes["z"]["arms"]["L"]["raw_rmse_mm"] + sine_axes["z"]["arms"]["R"]["raw_rmse_mm"])
    ),
    "sine_x_raw_mm": float(
      0.5 * (sine_axes["x"]["arms"]["L"]["raw_rmse_mm"] + sine_axes["x"]["arms"]["R"]["raw_rmse_mm"])
    ),
    "sine_y_raw_mm": float(
      0.5 * (sine_axes["y"]["arms"]["L"]["raw_rmse_mm"] + sine_axes["y"]["arms"]["R"]["raw_rmse_mm"])
    ),
    **lags_500hz,
    "leg_max_abs_deg": float(leg_q_max_deg),
    "q19_rmse_deg": float(np.degrees(np.sqrt(q_err_sq_sum / (n * 19)))),
    "peak_tau_pct": float(peak_tau_ratio * 100.0),
    "sat_frames": int(sat_frames),
  }


def run_mobile_20s_eval(
  scenario: Real2SimScenario,
  ref: dict[str, np.ndarray],
  ik_ref: dict[str, np.ndarray],
  policy: PolicyRunner | None,
  *,
  decimation: int = 5,
) -> dict[str, Any]:
  """Run 20.0 s (10,001 frames @ 500 Hz) mobile-base 11A rollout with deploy guard."""
  m_nom = plant(SCENE_XML, fixed=False, noslip=1)
  m = make_real2sim_plant(scenario, fixed=False)
  d = mj.MjData(m)
  mj.mj_resetData(m, d)
  mj.mj_forward(m, d)

  n = len(ref["t"])
  q_ref = ik_ref["q_ref"]
  dq_ref = ik_ref["dq_ref"]
  vx_arr = ref["vx_cmd"]
  wz_arr = ref["wz_cmd"]

  kp_eff = KP * scenario.kp_scale
  kd_eff = KD * scenario.kd_scale
  effort_lim = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  res_scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float64)
  q_min = np.asarray(UNIT00_JOINT_Q_MIN, dtype=np.float64)
  q_max = np.asarray(UNIT00_JOINT_Q_MAX, dtype=np.float64)
  dq_max = np.asarray(REAL_UNIT00_DQ_MAX, dtype=np.float64)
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
  q_buf = np.zeros((obs_lag + 1, 19), dtype=np.float64)
  dq_buf = np.zeros((obs_lag + 1, 19), dtype=np.float64)
  vb_buf = np.zeros((obs_lag + 1, 3), dtype=np.float64)
  delta_q_buf = np.zeros((act_lag + 1, 19), dtype=np.float64)
  q_buf[:] = d.qpos[-19:]
  dq_buf[:] = d.qvel[-19:]
  vb_buf[:] = world_to_body_planar_vel_np(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2])

  states = np.empty((n, m.nq), dtype=np.float64)
  vels = np.empty((n, m.nv), dtype=np.float64)
  taus = np.empty((n, 19), dtype=np.float64)
  com_local = np.empty((n, 3), dtype=np.float64)

  last_act = np.zeros(19, dtype=np.float32)
  delta_q_cmd = np.zeros(19, dtype=np.float64)
  guard_last_dq = np.zeros(19, dtype=np.float64)
  base_id = m.body("base_link").id
  diverged = False
  acc_noise_std = np.asarray(scenario.base_acc_noise_std, dtype=np.float64)
  vb_noise_std = np.asarray(scenario.base_vel_noise_std, dtype=np.float64)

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

    states[k] = d.qpos
    vels[k] = d.qvel
    taus[k] = tau_b
    rb = d.xmat[base_id].reshape(3, 3)
    com_local[k] = rb.T @ (d.subtree_com[base_id] - d.xpos[base_id])

    if not np.all(np.isfinite(d.qpos)) or float(np.max(np.abs(q_body - q_ref[k]))) > 1.2:
      diverged = True

    if k < n - 1:
      mj.mj_step(m, d)

  fpos_loc, fquat_loc, _, _ = extract_flange_poses(m_nom, states)
  ref_pos_loc = np.stack((ref["left_pos"], ref["right_pos"]), axis=1)
  ref_quat_loc = np.stack((ref["left_quat"], ref["right_quat"]), axis=1)
  pos_err_mm = np.linalg.norm(fpos_loc - ref_pos_loc, axis=-1) * 1000.0
  rot_err_deg = np.stack(
    (
      _quat_geodesic_deg(fquat_loc[:, 0], ref_quat_loc[:, 0]),
      _quat_geodesic_deg(fquat_loc[:, 1], ref_quat_loc[:, 1]),
    ),
    axis=1,
  )
  q_err_deg = np.degrees(np.abs(states[:, -19:] - q_ref))

  v_body = world_to_body_planar_vel_np(
    states[:, 2], vels[:, 0], vels[:, 1], vels[:, 2]
  )
  a_body = np.gradient(v_body, DT, axis=0)
  zmp_x = com_local[:, 0] - (com_local[:, 2] / 9.81) * a_body[:, 0]
  zmp_y = com_local[:, 1] - (com_local[:, 2] / 9.81) * a_body[:, 1]
  zmp_margin = np.minimum(
    np.minimum(zmp_x - SUPPORT_X_MIN, SUPPORT_X_MAX - zmp_x),
    SUPPORT_Y_HALF - np.abs(zmp_y),
  )
  t = ref["t"]
  brake_mask = (t >= 6.0) & (t <= 7.2)

  peak_tau_ratio = float(np.max(np.abs(taus) / effort_lim[None, :]))
  sat_frames = int(np.sum(np.any(np.abs(taus) >= effort_lim[None, :] - 1e-6, axis=1)))
  fl_l = float(np.sqrt(np.mean(pos_err_mm[:, 0] ** 2)))
  fl_r = float(np.sqrt(np.mean(pos_err_mm[:, 1] ** 2)))

  return {
    "diverged": bool(diverged),
    "flange_l_rmse_mm": fl_l,
    "flange_r_rmse_mm": fl_r,
    "flange_mean_rmse_mm": float(0.5 * (fl_l + fl_r)),
    "flange_l_peak_mm": float(np.max(pos_err_mm[:, 0])),
    "flange_r_peak_mm": float(np.max(pos_err_mm[:, 1])),
    "brake_l_rmse_mm": float(np.sqrt(np.mean(pos_err_mm[brake_mask, 0] ** 2))),
    "brake_r_rmse_mm": float(np.sqrt(np.mean(pos_err_mm[brake_mask, 1] ** 2))),
    "rot_l_rmse_deg": float(np.sqrt(np.mean(rot_err_deg[:, 0] ** 2))),
    "rot_r_rmse_deg": float(np.sqrt(np.mean(rot_err_deg[:, 1] ** 2))),
    "q19_rmse_deg": float(np.sqrt(np.mean(q_err_deg**2))),
    "peak_tau_pct": float(peak_tau_ratio * 100.0),
    "sat_frames": sat_frames,
    "zmp_min_margin_m": float(np.min(zmp_margin)),
  }


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--p7-model",
    type=Path,
    default=Path("docs/benchmarks/unit00_p7/unit00_sim2real_100hz.onnx"),
  )
  ap.add_argument(
    "--p71-model",
    type=Path,
    default=Path("docs/benchmarks/unit00_p71/unit00_sim2real_p71_100hz.onnx"),
  )
  ap.add_argument("--p6-dir", type=Path, default=Path("docs/benchmarks/unit00_p6"))
  ap.add_argument(
    "--official-ref-cache",
    type=Path,
    default=Path("docs/benchmarks/unit00_p7/ik_official_locked_leg_ref.npz"),
  )
  ap.add_argument(
    "--out-dir",
    type=Path,
    default=Path("docs/benchmarks/unit00_p71"),
  )
  args = ap.parse_args()
  args.out_dir.mkdir(parents=True, exist_ok=True)

  t0 = time.perf_counter()
  ref = dict(np.load(args.p6_dir / "reference.npz"))
  ik_ref = dict(np.load(args.p6_dir / "ik_reference.npz"))
  stream, off_ref = solve_or_load_locked_leg_official_ref(args.official_ref_cache)

  policies: dict[str, PolicyRunner | None] = {
    "pd": None,
    "p7": PolicyRunner(args.p7_model),
    "p71": PolicyRunner(args.p71_model),
  }

  summary: dict[str, Any] = {
    "p7_model": str(args.p7_model),
    "p71_model": str(args.p71_model),
    "scenarios": [asdict(s) for s in SCENARIOS],
    "mobile_20s": {},
    "official_181s_fixed": {},
    "official_181s_strict": {},
  }

  print("\n=== [1/3] 20 s Mobile 11A Benchmark (Native MuJoCo NoSlip=1, deploy guard) ===", flush=True)
  for sc in SCENARIOS:
    summary["mobile_20s"][sc.key] = {}
    for pname, pol in policies.items():
      res = run_mobile_20s_eval(sc, ref, ik_ref, pol)
      summary["mobile_20s"][sc.key][pname] = res
    r_pd = summary["mobile_20s"][sc.key]["pd"]
    r_p7 = summary["mobile_20s"][sc.key]["p7"]
    r_p71 = summary["mobile_20s"][sc.key]["p71"]
    print(
      f"  {sc.key:16s} | PD={r_pd['flange_mean_rmse_mm']:.2f} mm | "
      f"P7={r_p7['flange_mean_rmse_mm']:.2f} mm (tau={r_p7['peak_tau_pct']:.1f}%) | "
      f"P7.1={r_p71['flange_mean_rmse_mm']:.2f} mm (tau={r_p71['peak_tau_pct']:.1f}%, "
      f"sat={r_p71['sat_frames']}, div={r_p71['diverged']})",
      flush=True,
    )

  print("\n=== [2/3] 181.5 s Official 4-Stage Fixed-Base (Native MuJoCo NoSlip=1) ===", flush=True)
  for sc in SCENARIOS:
    summary["official_181s_fixed"][sc.key] = {}
    for pname, pol in policies.items():
      res = run_official_181s_eval(sc, stream, off_ref, pol, strict_lock_legs=False)
      summary["official_181s_fixed"][sc.key][pname] = res
    r_pd = summary["official_181s_fixed"][sc.key]["pd"]
    r_p7 = summary["official_181s_fixed"][sc.key]["p7"]
    r_p71 = summary["official_181s_fixed"][sc.key]["p71"]
    print(
      f"  {sc.key:16s} | COMBO PD={r_pd['combo_mean_3d_rmse_mm']:.2f} / "
      f"P7={r_p7['combo_mean_3d_rmse_mm']:.2f} (HOLD={r_p7['hold_mean_rmse_mm']:.2f}, "
      f"P2P={r_p7['p2p_end_mean_mm']:.2f}, lag={r_p7['sine_mean_lag_ms']:+.1f}ms, tau={r_p7['peak_tau_pct']:.1f}%) | "
      f"P7.1={r_p71['combo_mean_3d_rmse_mm']:.2f} (HOLD={r_p71['hold_mean_rmse_mm']:.2f}, "
      f"P2P={r_p71['p2p_end_mean_mm']:.2f}, lag={r_p71['sine_mean_lag_ms']:+.1f}ms, tau={r_p71['peak_tau_pct']:.1f}%)",
      flush=True,
    )

  print("\n=== [3/3] 181.5 s Official 4-Stage Strict Locked-Leg (Native MuJoCo NoSlip=1) ===", flush=True)
  for sc in SCENARIOS:
    summary["official_181s_strict"][sc.key] = {}
    for pname, pol in policies.items():
      res = run_official_181s_eval(sc, stream, off_ref, pol, strict_lock_legs=True)
      summary["official_181s_strict"][sc.key][pname] = res
    r_p7 = summary["official_181s_strict"][sc.key]["p7"]
    r_p71 = summary["official_181s_strict"][sc.key]["p71"]
    print(
      f"  {sc.key:16s} | P7 COMBO={r_p7['combo_mean_3d_rmse_mm']:.2f} HOLD={r_p7['hold_mean_rmse_mm']:.2f} "
      f"P2P={r_p7['p2p_end_mean_mm']:.2f} lag={r_p7['sine_mean_lag_ms']:+.1f}ms tau={r_p7['peak_tau_pct']:.1f}% | "
      f"P7.1 COMBO={r_p71['combo_mean_3d_rmse_mm']:.2f} HOLD={r_p71['hold_mean_rmse_mm']:.2f} "
      f"P2P={r_p71['p2p_end_mean_mm']:.2f} lag={r_p71['sine_mean_lag_ms']:+.1f}ms tau={r_p71['peak_tau_pct']:.1f}%",
      flush=True,
    )

  summary["elapsed_s"] = float(time.perf_counter() - t0)
  out_json = args.out_dir / "p71_comparison_summary.json"
  out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  print(f"\n[Done] Wrote {out_json} in {summary['elapsed_s']:.1f} s", flush=True)


if __name__ == "__main__":
  main()
