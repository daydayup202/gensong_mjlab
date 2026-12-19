"""Native MuJoCo (NoSlip=1) Sim2Real stress matrix & safety-guard fault-injection evaluator.

Evaluates Pure PD, P6 Baseline (model_3999.pt), and P7 Sim2Real (PyTorch or ONNX) on:
  A. P6 20.0 s Mobile-Base Benchmark (fixed=False, NoSlip=1, 10,001 frames @ 500 Hz)
     across 7 Sim2Real scenarios (Nominal, 4 ms Delay, 10 ms Delay, Sensor Noise,
     Gain/Friction Mismatch, +0.8 kg Dual Flange Payload, Worst-Case Cocktail).
  B. Official 181.5 s Locked-Leg Upper-Body Acceptance Benchmark (fixed=True, NoSlip=1,
     90,750 frames @ 500 Hz, strictly causal 14-DoF locked-leg IK) across the same
     Sim2Real stress matrix.
  C. Closed-Loop Safety Guard Fault-Injection Suite in Native MuJoCo (fixed=False,
     NoSlip=1): NaN observation at t=5.0 s, Sensor Timeout (>80 ms) at t=6.2 s peak
     braking reversal, and Policy Action Spike at t=10.5 s + E-Stop Hold at t=14.0 s,
     quantifying bumpless ramp-down torque continuity vs unguarded hard cut.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import onnxruntime as ort
import torch

# Allow imports of sibling P5/P6 protocols.
_P5_DIR = Path(__file__).resolve().parents[1] / "p5_cartesian"
_P6_DIR = Path(__file__).resolve().parents[1] / "p6_mobile"
for _d in (str(_P5_DIR), str(_P6_DIR)):
  if _d not in sys.path:
    sys.path.insert(0, _d)

from scripts.gensong_unit00_bare_flange.p5_cartesian.official_ee_protocol import (  # noqa: E402
  CMD_SUBSTEPS,
  QUAT_WXYZ,
  build_official_stream,
  score_official_metrics,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.simulate_ik_official_ee import (  # noqa: E402
  CausalCartesianShaper,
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
  wheel_ctrl,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (  # noqa: E402
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.ik import (  # noqa: E402
  DEFAULT_METRIC_WEIGHTS,
  DEFAULT_NOMINAL_WEIGHTS,
  DEFAULT_SMOOTH_WEIGHTS,
  OnlineWholeBodyIKTracker,
  Unit00IKConfig,
  Unit00WholeBodyIK,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (  # noqa: E402
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import (  # noqa: E402
  DEFAULT_PREVIEW_OFFSETS_S,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (  # noqa: E402
  FLANGE_OFFSET_IN_WRIST_M,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (  # noqa: E402
  MOBILE_ACTOR_OBS_DIM,
  Unit00MobileActorObsBuilder,
  Unit00RslRlPolicy,
)
from mjlab.tasks.gensong_unit00_tracking.safety_guard import (  # noqa: E402
  GuardMode,
  Unit00SafetyGuard,
  Unit00SafetyGuardCfg,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (  # noqa: E402
  DEFAULT_WHEEL_SPEC,
  DifferentialWheelSpec,
  compute_wheel_ctrl_np,
  world_to_body_planar_vel_np,
)


@dataclass(frozen=True)
class StressScenario:
  """One deterministic Sim2Real stress condition in native MuJoCo."""

  key: str
  label_cn: str
  obs_delay_substeps: int = 0  # 2 ms per substep @ 500 Hz
  act_delay_substeps: int = 0  # 2 ms per substep @ 500 Hz
  sensor_noise: bool = False
  q_noise_std: float = 0.0008
  dq_noise_std: float = 0.015
  base_vel_noise_std: tuple[float, float, float] = (0.012, 0.012, 0.015)
  base_acc_noise_std: tuple[float, float, float] = (0.25, 0.25, 0.30)
  kp_scale: float = 1.0
  kd_scale: float = 1.0
  friction_scale: float = 1.0
  damping_scale: float = 1.0
  wheel_kv_scale: float = 1.0
  floor_friction_scale: float = 1.0
  payload_kg: float = 0.0  # Attached to BOTH bare flanges at [0.046, 0, -0.04] m
  seed: int = 20261219


STRESS_SCENARIOS: tuple[StressScenario, ...] = (
  StressScenario(
    key="S1_nominal",
    label_cn="S1 标称工况 (Nominal)",
  ),
  StressScenario(
    key="S2a_delay_4ms",
    label_cn="S2a 通信/执行延迟 4 ms (2+2 ms)",
    obs_delay_substeps=1,
    act_delay_substeps=1,
  ),
  StressScenario(
    key="S2b_delay_10ms",
    label_cn="S2b 通信/执行延迟 10 ms (4+6 ms, 1 整拍)",
    obs_delay_substeps=2,
    act_delay_substeps=3,
  ),
  StressScenario(
    key="S3_sensor_noise",
    label_cn="S3 传感器噪声 (编码器+IMU+里程计)",
    sensor_noise=True,
  ),
  StressScenario(
    key="S4_gain_friction",
    label_cn="S4 伺服增益 -15% + 静摩擦 +30%",
    kp_scale=0.85,
    kd_scale=0.85,
    friction_scale=1.30,
    damping_scale=1.20,
    wheel_kv_scale=0.85,
    floor_friction_scale=0.75,
  ),
  StressScenario(
    key="S5_payload_0p8kg",
    label_cn="S5 双裸法兰未知负载 +0.8 kg/侧",
    payload_kg=0.8,
  ),
  StressScenario(
    key="S6_worst_cocktail",
    label_cn="S6 组合极限工况 (8ms延迟+噪声+增益摩擦+0.6kg)",
    obs_delay_substeps=2,
    act_delay_substeps=2,
    sensor_noise=True,
    kp_scale=0.85,
    kd_scale=0.85,
    friction_scale=1.30,
    damping_scale=1.20,
    wheel_kv_scale=0.85,
    floor_friction_scale=0.75,
    payload_kg=0.6,
  ),
)


class PolicyRunner:
  """Unified callable wrapper for PyTorch .pt checkpoints or ONNX .onnx models."""

  def __init__(self, path: Path | None) -> None:
    self.path = path
    self._pt: Unit00RslRlPolicy | None = None
    self._ort: ort.InferenceSession | None = None
    if path is None:
      return
    if path.suffix == ".onnx":
      opts = ort.SessionOptions()
      opts.intra_op_num_threads = 1
      opts.inter_op_num_threads = 1
      opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
      self._ort = ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
      )
    else:
      self._pt = Unit00RslRlPolicy(path, expected_obs_dim=MOBILE_ACTOR_OBS_DIM)

  def act(self, obs: np.ndarray) -> np.ndarray:
    if self._ort is not None:
      out = self._ort.run(["action"], {"obs": obs[None, :].astype(np.float32)})[0][0]
      return out.astype(np.float64)
    if self._pt is not None:
      return self._pt.act(obs)
    return np.zeros(19, dtype=np.float64)


def make_perturbed_plant(
  scenario: StressScenario, *, fixed: bool = False
) -> mj.MjModel:
  """Build native MuJoCo (NoSlip=1) model with exact Sim2Real physical perturbations."""
  m = plant(SCENE_XML, fixed=fixed, noslip=1)

  # 1. Joint frictionloss & viscous damping scaling on all 19 body joints.
  for jname in BODY_JOINTS:
    jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jname)
    dof = m.jnt_dofadr[jid]
    m.dof_frictionloss[dof] *= scenario.friction_scale
    m.dof_damping[dof] *= scenario.damping_scale

  # 2. Floor geom friction scaling (floor has priority=1).
  if not fixed and abs(scenario.floor_friction_scale - 1.0) > 1e-9:
    fid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
    if fid >= 0:
      m.geom_friction[fid] *= scenario.floor_friction_scale

  # 3. Unknown bare-flange point payload on BOTH wrist_pitch links via parallel-axis theorem.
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


def _quat_geodesic_deg(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
  dots = np.clip(np.abs(np.sum(q1_wxyz * q2_wxyz, axis=-1)), 0.0, 1.0)
  return np.degrees(2.0 * np.arccos(dots))


def run_mobile_stress_rollout(
  scenario: StressScenario,
  ref: dict[str, np.ndarray],
  ik_ref: dict[str, np.ndarray],
  policy: PolicyRunner | None,
  *,
  decimation: int = 5,
) -> dict[str, Any]:
  """Run one 20.0 s (10,001-frame) mobile-base rollout under ``scenario`` & return metrics."""
  m_nom = plant(SCENE_XML, fixed=False, noslip=1)
  m = make_perturbed_plant(scenario, fixed=False)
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
  preview_steps = [int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S]
  wheel_spec = DifferentialWheelSpec(
    vel_kv=DEFAULT_WHEEL_SPEC.vel_kv * scenario.wheel_kv_scale
  )

  obs_builder = Unit00MobileActorObsBuilder(model=m_nom, step_dt=decimation * DT)
  obs_builder.reset()
  rng = np.random.default_rng(scenario.seed)

  # Substep shift buffers for sensor & action latency.
  obs_lag = max(0, int(scenario.obs_delay_substeps))
  act_lag = max(0, int(scenario.act_delay_substeps))
  q_buf = np.zeros((obs_lag + 1, 19), dtype=np.float64)
  dq_buf = np.zeros((obs_lag + 1, 19), dtype=np.float64)
  vb_buf = np.zeros((obs_lag + 1, 3), dtype=np.float64)
  delta_q_buf = np.zeros((act_lag + 1, 19), dtype=np.float64)

  # Initialize sensor buffer with initial state.
  q0 = d.qpos[-19:].copy()
  dq0 = d.qvel[-19:].copy()
  vb0 = world_to_body_planar_vel_np(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2])
  q_buf[:] = q0
  dq_buf[:] = dq0
  vb_buf[:] = vb0

  states = np.empty((n, m.nq), dtype=np.float64)
  vels = np.empty((n, m.nv), dtype=np.float64)
  taus = np.empty((n, 19), dtype=np.float64)
  com_local = np.empty((n, 3), dtype=np.float64)

  last_act = np.zeros(19, dtype=np.float32)
  delta_q_cmd = np.zeros(19, dtype=np.float64)
  base_id = m.body("base_link").id
  diverged = False
  acc_noise_std = np.asarray(scenario.base_acc_noise_std, dtype=np.float64)
  vb_noise_std = np.asarray(scenario.base_vel_noise_std, dtype=np.float64)

  for k in range(n):
    q_body = d.qpos[-19:]
    dq_body = d.qvel[-19:]
    vb_true = world_to_body_planar_vel_np(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2])

    # Push current sensor state to delay buffer.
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
        vb_obs_in = vb_meas  # Keep clean finite-diff base_acc, then corrupt acc & vel cleanly
      else:
        vb_obs_in = vb_meas

      p_idx = [min(k + s, n - 1) for s in preview_steps]
      obs = obs_builder.build(
        q=q_meas,
        dq=dq_meas,
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        future_q_ref=q_ref[p_idx],
        future_dq_ref=dq_ref[p_idx],
        last_action=last_act,
        base_vel_body=vb_obs_in,
        base_cmd_curr=np.array([vx_arr[k], wz_arr[k]]),
        future_base_cmd=np.column_stack((vx_arr[p_idx], wz_arr[p_idx])),
      )
      if scenario.sensor_noise:
        # Inject realistic odometry/IMU velocity + acceleration noise (actor slice 354..360).
        obs[354:357] += rng.normal(0.0, vb_noise_std).astype(np.float32)
        obs[357:360] = np.clip(
          obs[357:360] + (rng.normal(0.0, acc_noise_std) * 0.25).astype(np.float32),
          -1.25,
          1.25,
        )

      raw_act = policy.act(obs)
      clipped = np.clip(raw_act, -DEFAULT_ACTION_CLIP, DEFAULT_ACTION_CLIP)
      last_act = clipped.astype(np.float32)
      delta_q_cmd = clipped * res_scale

    # Push residual command into execution delay buffer.
    if act_lag > 0:
      delta_q_buf[1:] = delta_q_buf[:-1]
    delta_q_buf[0] = delta_q_cmd
    delta_q_eff = delta_q_buf[act_lag]

    w_c = compute_wheel_ctrl_np(
      float(vx_arr[k]), float(wz_arr[k]), d.qvel[3:5], spec=wheel_spec
    )
    q_cmd = q_ref[k] + delta_q_eff
    tau_b = np.clip(
      kp_eff * (q_cmd - q_body) + kd_eff * (dq_ref[k] - dq_body),
      -effort_lim,
      effort_lim,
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

  # Score local flange pose, 19-axis joint error, torque peak ratio, and dynamic ZMP margin.
  fpos_loc, fquat_loc, _, _ = extract_flange_poses(m_nom, states)
  ref_pos_loc = np.stack((ref["left_pos"], ref["right_pos"]), axis=1)
  ref_quat_loc = np.stack((ref["left_quat"], ref["right_quat"]), axis=1)

  pos_err_mm = np.linalg.norm(fpos_loc - ref_pos_loc, axis=-1) * 1000.0  # (N, 2)
  rot_err_deg = np.stack(
    (
      _quat_geodesic_deg(fquat_loc[:, 0], ref_quat_loc[:, 0]),
      _quat_geodesic_deg(fquat_loc[:, 1], ref_quat_loc[:, 1]),
    ),
    axis=1,
  )
  q_err_deg = np.degrees(np.abs(states[:, -19:] - q_ref))

  # Dynamic ZMP margin using body-frame base planar acceleration.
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

  # Sub-window: brake_reversal (6.0-7.2 s).
  t = ref["t"]
  brake_mask = (t >= 6.0) & (t <= 7.2)

  peak_tau_ratio = float(np.max(np.abs(taus) / effort_lim[None, :]))
  sat_frames = int(np.sum(np.any(np.abs(taus) >= effort_lim[None, :] - 1e-6, axis=1)))

  return {
    "diverged": bool(diverged),
    "flange_l_rmse_mm": float(np.sqrt(np.mean(pos_err_mm[:, 0] ** 2))),
    "flange_r_rmse_mm": float(np.sqrt(np.mean(pos_err_mm[:, 1] ** 2))),
    "flange_mean_rmse_mm": float(
      0.5
      * (
        np.sqrt(np.mean(pos_err_mm[:, 0] ** 2))
        + np.sqrt(np.mean(pos_err_mm[:, 1] ** 2))
      )
    ),
    "flange_l_p95_mm": float(np.percentile(pos_err_mm[:, 0], 95)),
    "flange_r_p95_mm": float(np.percentile(pos_err_mm[:, 1], 95)),
    "flange_l_peak_mm": float(np.max(pos_err_mm[:, 0])),
    "flange_r_peak_mm": float(np.max(pos_err_mm[:, 1])),
    "brake_l_rmse_mm": float(np.sqrt(np.mean(pos_err_mm[brake_mask, 0] ** 2))),
    "brake_r_rmse_mm": float(np.sqrt(np.mean(pos_err_mm[brake_mask, 1] ** 2))),
    "rot_l_rmse_deg": float(np.sqrt(np.mean(rot_err_deg[:, 0] ** 2))),
    "rot_r_rmse_deg": float(np.sqrt(np.mean(rot_err_deg[:, 1] ** 2))),
    "q19_rmse_deg": float(np.sqrt(np.mean(q_err_deg**2))),
    "q19_max_deg": float(np.max(q_err_deg)),
    "peak_tau_pct": float(peak_tau_ratio * 100.0),
    "sat_frames": sat_frames,
    "zmp_min_margin_m": float(np.min(zmp_margin)),
  }


def solve_or_load_locked_leg_official_ref(cache_path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
  """Solve (or load cached) strictly-causal 14-DoF locked-leg IK reference for 181.5 s official EE."""
  stream = build_official_stream()
  if cache_path.is_file():
    z = np.load(cache_path)
    return stream, {
      "q": z["q"],
      "dq": z["dq"],
      "fut_q_100hz": z["fut_q_100hz"],
      "fut_dq_100hz": z["fut_dq_100hz"],
    }

  model = plant(SCENE_XML, fixed=True, noslip=1)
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
  tracker = OnlineWholeBodyIKTracker(ik, dt=DT)
  tracker.reset()
  prev_tracker = OnlineWholeBodyIKTracker(
    ik, dt=DT * 5, preview_offsets_s=DEFAULT_PREVIEW_OFFSETS_S
  )

  q_ref = np.empty((n_phy, 19), dtype=np.float64)
  dq_ref = np.empty((n_phy, 19), dtype=np.float64)
  n_pol = (n_phy + 4) // 5
  fut_q_100hz = np.empty((n_pol, 4, 19), dtype=np.float64)
  fut_dq_100hz = np.empty((n_pol, 4, 19), dtype=np.float64)

  last_pos = np.full((2, 3), np.nan)
  last_quat = np.full((2, 4), np.nan)
  last_q = np.zeros(19, dtype=np.float64)

  for k in range(n_phy):
    cidx = k // CMD_SUBSTEPS
    t_pos = np.stack((cmd_l[cidx], cmd_r[cidx]), axis=0)
    sp, sq = shaper.step(t_pos, target_quat, dt=DT)
    if (
      np.max(np.abs(sp - last_pos)) < 1e-10
      and np.max(np.abs(sq - last_quat)) < 1e-10
    ):
      q_ref[k] = last_q
      dq_ref[k] = 0.0
    else:
      qk, dqk, _ = tracker.step(sp, sq, dt_step=DT)
      q_ref[k] = qk
      dq_ref[k] = dqk
      last_pos, last_quat, last_q = sp, sq, qk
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

  cache_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    cache_path,
    q=q_ref,
    dq=dq_ref,
    fut_q_100hz=fut_q_100hz,
    fut_dq_100hz=fut_dq_100hz,
  )
  return stream, {
    "q": q_ref,
    "dq": dq_ref,
    "fut_q_100hz": fut_q_100hz,
    "fut_dq_100hz": fut_dq_100hz,
  }


def run_official_181s_stress_rollout(
  scenario: StressScenario,
  stream: dict[str, Any],
  ik_ref: dict[str, np.ndarray],
  policy: PolicyRunner | None,
  *,
  decimation: int = 5,
) -> dict[str, Any]:
  """Run 181.5 s (90,750-frame) locked-leg official EE acceptance under ``scenario``."""
  m_nom = plant(SCENE_XML, fixed=True, noslip=1)
  m = make_perturbed_plant(scenario, fixed=True)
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

  obs_builder = Unit00MobileActorObsBuilder(model=m_nom, step_dt=decimation * DT)
  obs_builder.reset()
  rng = np.random.default_rng(scenario.seed + 77)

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
  diverged = False

  last_act = np.zeros(19, dtype=np.float32)
  delta_q_cmd = np.zeros(19, dtype=np.float64)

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
      delta_q_cmd = clipped * res_scale

    if act_lag > 0:
      delta_q_buf[1:] = delta_q_buf[:-1]
    delta_q_buf[0] = delta_q_cmd
    delta_q_eff = delta_q_buf[act_lag]

    q_cmd = q_ref[k] + delta_q_eff
    tau_b = np.clip(
      kp_eff * (q_cmd - q_body) + kd_eff * (dq_ref[k] - dq_body),
      -effort_lim,
      effort_lim,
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
    tr = float(np.max(np.abs(tau_b) / effort_lim))
    if tr > peak_tau_ratio:
      peak_tau_ratio = tr
    if not np.all(np.isfinite(d.qpos)) or float(np.max(np.abs(err_k))) > 1.2:
      diverged = True

    if k < n - 1:
      mj.mj_step(m, d)

  # Score with official_ee_protocol (20 Hz subsampled metrics matching kuavo-ros2).
  stride = CMD_SUBSTEPS
  ee_l_20 = ee_l[::stride]
  ee_r_20 = ee_r[::stride]
  scores = score_official_metrics(stream, ee_l_20, ee_r_20)
  combo_l = scores["combo"]["arms"]["L"]["rmse_3d_mm"]
  combo_r = scores["combo"]["arms"]["R"]["rmse_3d_mm"]
  hold_l = scores["hold"]["steady_abs_rms_l_mm"]
  hold_r = scores["hold"]["steady_abs_rms_r_mm"]
  sine_z_gain = scores["sine"]["axes"]["z"]["arms"]["L"]["gain"]
  sine_x_gain = scores["sine"]["axes"]["x"]["arms"]["L"]["gain"]
  sine_y_gain = scores["sine"]["axes"]["y"]["arms"]["L"]["gain"]
  p2p_end = float(
    np.mean(
      [
        arm_res["end_err_mm"]
        for leg in scores["p2p"]["legs"]
        for arm_res in leg["arms"].values()
      ]
    )
  )
  return {
    "diverged": bool(diverged),
    "hold_l_rmse_mm": float(hold_l),
    "hold_r_rmse_mm": float(hold_r),
    "combo_l_3d_rmse_mm": float(combo_l),
    "combo_r_3d_rmse_mm": float(combo_r),
    "combo_mean_3d_rmse_mm": float(0.5 * (combo_l + combo_r)),
    "p2p_end_mean_mm": p2p_end,
    "sine_z_gain": float(sine_z_gain),
    "sine_x_gain": float(sine_x_gain),
    "sine_y_gain": float(sine_y_gain),
    "leg_max_abs_deg": float(leg_q_max_deg),
    "q19_rmse_deg": float(np.degrees(np.sqrt(q_err_sq_sum / (n * 19)))),
    "peak_tau_pct": float(peak_tau_ratio * 100.0),
  }


def run_safety_guard_fault_injection(
  ref: dict[str, np.ndarray],
  ik_ref: dict[str, np.ndarray],
  policy: PolicyRunner,
  out_dir: Path,
  *,
  decimation: int = 5,
) -> dict[str, Any]:
  """Closed-loop fault-injection verification of Unit00SafetyGuard in native MuJoCo.

  Tests 3 realistic real-robot fault scenarios on the 20 s mobile benchmark:
    F1 (t=5.0 s, braking): Sudden NaN observation -> bumpless ramp-down vs hard cut;
    F2 (t=6.2 s, peak braking reversal): Sensor timeout >80 ms -> bumpless ramp-down;
    F3 (t=10.5 s yaw turn + t=14.0 s E-Stop): Policy action NaN/spike -> PD fallback,
       then E-Stop posture hold with Unit00 All-19 PT hold gains (zero leg collapse).
  """
  m = plant(SCENE_XML, fixed=False, noslip=1)
  n = len(ref["t"])
  t = ref["t"]
  q_ref = ik_ref["q_ref"]
  dq_ref = ik_ref["dq_ref"]
  vx_arr = ref["vx_cmd"]
  wz_arr = ref["wz_cmd"]
  preview_steps = [int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S]
  effort_lim = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  res_scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float64)

  def _sim_fault(fault_case: str, *, ramp_down_sec: float) -> dict[str, Any]:
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)

    guard = Unit00SafetyGuard(
      Unit00SafetyGuardCfg(ramp_down_sec=ramp_down_sec)
    )
    guard.reset(q_init=d.qpos[-19:])
    obs_builder = Unit00MobileActorObsBuilder(model=m, step_dt=decimation * DT)
    obs_builder.reset()

    states = np.empty((n, m.nq), dtype=np.float64)
    taus = np.empty((n, 19), dtype=np.float64)
    alphas = np.empty(n, dtype=np.float64)
    delta_q_norm = np.empty(n, dtype=np.float64)
    modes = np.empty(n, dtype=np.int32)
    mode_map = {
      GuardMode.NOMINAL: 0,
      GuardMode.RAMPING_DOWN: 1,
      GuardMode.PD_FALLBACK: 2,
      GuardMode.ESTOP_HOLD: 3,
    }

    last_act = np.zeros(19, dtype=np.float32)
    q_cmd_hold = q_ref[0].copy()
    kp_cur = KP.copy()
    kd_cur = KD.copy()
    delta_q_cur = np.zeros(19, dtype=np.float64)
    estop_q_latch: np.ndarray | None = None

    for k in range(n):
      now_s = float(t[k])
      q_body = d.qpos[-19:]
      dq_body = d.qvel[-19:]
      vb = world_to_body_planar_vel_np(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2])

      if k % decimation == 0:
        p_idx = [min(k + s, n - 1) for s in preview_steps]
        obs = obs_builder.build(
          q=q_body,
          dq=dq_body,
          q_ref=q_ref[k],
          dq_ref=dq_ref[k],
          future_q_ref=q_ref[p_idx],
          future_dq_ref=dq_ref[p_idx],
          last_action=last_act,
          base_vel_body=vb,
          base_cmd_curr=np.array([vx_arr[k], wz_arr[k]]),
          future_base_cmd=np.column_stack((vx_arr[p_idx], wz_arr[p_idx])),
        )
        raw_act = policy.act(obs)
        obs_in = obs.copy()
        sensor_stamp = now_s

        # Inject fault cleanly at designated time.
        if fault_case == "F1_nan_obs" and now_s >= 5.0 and now_s < 5.05:
          obs_in[10] = np.nan
        elif fault_case == "F2_timeout" and now_s >= 6.2 and now_s < 6.35:
          sensor_stamp = now_s - 0.12  # 120 ms stale (> 80 ms HAL watchdog)
        elif fault_case == "F3_spike_estop":
          if now_s >= 10.5 and now_s < 10.55:
            raw_act = np.full(19, np.nan, dtype=np.float64)
          if now_s >= 14.0 and guard.mode != GuardMode.ESTOP_HOLD:
            guard.trigger_estop("operator_estop", now_s=now_s, q_meas=q_body)
            estop_q_latch = q_body.copy()

        res = guard.step(
          now_s=now_s,
          obs=obs_in,
          raw_action=raw_act,
          q_meas=q_body,
          dq_meas=dq_body,
          q_ref=q_ref[k],
          dq_ref=dq_ref[k],
          base_vel_body=vb,
          sensor_stamp_s=sensor_stamp,
        )
        delta_q_cur = res.delta_q_safe
        q_cmd_hold = res.q_cmd_safe
        kp_cur = res.kp_safe
        kd_cur = res.kd_safe
        last_act = np.clip(delta_q_cur / res_scale, -DEFAULT_ACTION_CLIP, DEFAULT_ACTION_CLIP).astype(
          np.float32
        )

      # At 500 Hz, track latest reference + guarded residual (or latched E-Stop hold).
      if guard.mode == GuardMode.ESTOP_HOLD:
        q_cmd = q_cmd_hold
        dq_r = np.zeros(19, dtype=np.float64)
        w_c = wheel_ctrl(0.0, 0.0, d.qvel[3:5])
      else:
        q_cmd = np.clip(q_ref[k] + delta_q_cur, guard._q_min, guard._q_max)
        dq_r = np.clip(dq_ref[k], -guard._dq_ref_max, guard._dq_ref_max)
        w_c = wheel_ctrl(float(vx_arr[k]), float(wz_arr[k]), d.qvel[3:5])

      tau_b = guard.compute_safe_torque(
        q_cmd_safe=q_cmd,
        dq_ref_safe=dq_r,
        q_meas=q_body,
        dq_meas=dq_body,
        kp=kp_cur,
        kd=kd_cur,
      )
      d.ctrl[:2] = w_c
      d.ctrl[2:] = tau_b

      states[k] = d.qpos
      taus[k] = tau_b
      alphas[k] = guard.alpha
      delta_q_norm[k] = float(np.linalg.norm(delta_q_cur))
      modes[k] = mode_map[guard.mode]

      if k < n - 1:
        mj.mj_step(m, d)

    # Compute local flange error & torque discontinuity around the fault window.
    fpos_loc, _, _, _ = extract_flange_poses(m, states)
    ref_pos_loc = np.stack((ref["left_pos"], ref["right_pos"]), axis=1)
    pos_err_mm = np.linalg.norm(fpos_loc - ref_pos_loc, axis=-1) * 1000.0
    dtau = np.abs(np.diff(taus, axis=0))
    dtau_norm = np.max(dtau / effort_lim[None, :], axis=1)

    t_fault = {"F1_nan_obs": 5.0, "F2_timeout": 6.2, "F3_spike_estop": 10.5}[fault_case]
    win = (t[:-1] >= t_fault - 0.05) & (t[:-1] <= t_fault + 0.50)
    pre_win = (t >= t_fault - 1.0) & (t < t_fault)
    post_win = (t >= t_fault + 0.35) & (t <= t_fault + 1.5)

    estop_sag_deg = 0.0
    if estop_q_latch is not None:
      estop_mask = t >= 14.0
      estop_sag_deg = float(
        np.max(np.abs(np.degrees(states[estop_mask, -19:-14] - estop_q_latch[:5])))
      )

    return {
      "fault_case": fault_case,
      "ramp_down_sec": ramp_down_sec,
      "fault_reason": guard.diag.last_fault_reason,
      "fault_events": guard.diag.fault_events,
      "max_dtau_nm_in_window": float(np.max(dtau[win])),
      "max_dtau_pct_in_window": float(np.max(dtau_norm[win]) * 100.0),
      "peak_tau_pct_all": float(np.max(np.abs(taus) / effort_lim[None, :]) * 100.0),
      "pre_flange_rmse_mm": float(np.sqrt(np.mean(pos_err_mm[pre_win] ** 2))),
      "post_flange_rmse_mm": float(np.sqrt(np.mean(pos_err_mm[post_win] ** 2))),
      "estop_leg_sag_max_deg": estop_sag_deg,
      "all_finite": bool(np.all(np.isfinite(states)) and np.all(np.isfinite(taus))),
      # Traces for plotting
      "trace": {
        "t": t,
        "alpha": alphas,
        "mode": modes,
        "delta_q_norm": delta_q_norm,
        "pos_err_l_mm": pos_err_mm[:, 0],
        "pos_err_r_mm": pos_err_mm[:, 1],
        "tau": taus,
        "dtau_pct": np.concatenate(([0.0], dtau_norm * 100.0)),
        "leg_q_deg": np.degrees(states[:, -19:-14]),
      },
    }

  f1_bumpless = _sim_fault("F1_nan_obs", ramp_down_sec=0.25)
  f1_hardcut = _sim_fault("F1_nan_obs", ramp_down_sec=0.0)
  f2_bumpless = _sim_fault("F2_timeout", ramp_down_sec=0.25)
  f2_hardcut = _sim_fault("F2_timeout", ramp_down_sec=0.0)
  f3_bumpless = _sim_fault("F3_spike_estop", ramp_down_sec=0.25)

  out_dir.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    out_dir / "safety_fallback_traces.npz",
    t=t,
    f1_b_alpha=f1_bumpless["trace"]["alpha"],
    f1_b_dtau_pct=f1_bumpless["trace"]["dtau_pct"],
    f1_b_pos_l=f1_bumpless["trace"]["pos_err_l_mm"],
    f1_b_pos_r=f1_bumpless["trace"]["pos_err_r_mm"],
    f1_b_dqnorm=f1_bumpless["trace"]["delta_q_norm"],
    f1_h_dtau_pct=f1_hardcut["trace"]["dtau_pct"],
    f1_h_pos_l=f1_hardcut["trace"]["pos_err_l_mm"],
    f2_b_alpha=f2_bumpless["trace"]["alpha"],
    f2_b_dtau_pct=f2_bumpless["trace"]["dtau_pct"],
    f2_b_pos_l=f2_bumpless["trace"]["pos_err_l_mm"],
    f2_b_pos_r=f2_bumpless["trace"]["pos_err_r_mm"],
    f2_h_dtau_pct=f2_hardcut["trace"]["dtau_pct"],
    f3_b_alpha=f3_bumpless["trace"]["alpha"],
    f3_b_mode=f3_bumpless["trace"]["mode"],
    f3_b_dtau_pct=f3_bumpless["trace"]["dtau_pct"],
    f3_b_leg_deg=f3_bumpless["trace"]["leg_q_deg"],
  )

  def _strip(d_in: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d_in.items() if k != "trace"}

  return {
    "F1_nan_obs_bumpless": _strip(f1_bumpless),
    "F1_nan_obs_hardcut": _strip(f1_hardcut),
    "F2_timeout_bumpless": _strip(f2_bumpless),
    "F2_timeout_hardcut": _strip(f2_hardcut),
    "F3_spike_estop_bumpless": _strip(f3_bumpless),
  }


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--p6-checkpoint",
    type=Path,
    default=Path(
      "logs/rsl_rl/gensong_unit00_mobile_tracking_100hz/"
      "2026-12-19_00-37-57_p6_mobile_100hz/model_3999.pt"
    ),
  )
  ap.add_argument(
    "--p7-policy",
    type=Path,
    required=True,
    help="Path to P7 Sim2Real .pt checkpoint or exported .onnx model",
  )
  ap.add_argument(
    "--p6-ref-dir",
    type=Path,
    default=Path("docs/benchmarks/unit00_p6"),
  )
  ap.add_argument(
    "--out-dir",
    type=Path,
    default=Path("docs/benchmarks/unit00_p7"),
  )
  ap.add_argument("--skip-official-181s", action="store_true")
  args = ap.parse_args()

  torch.set_num_threads(1)
  args.out_dir.mkdir(parents=True, exist_ok=True)

  ref = dict(np.load(args.p6_ref_dir / "reference.npz"))
  ik_ref = dict(np.load(args.p6_ref_dir / "ik_reference.npz"))

  controllers: dict[str, PolicyRunner | None] = {
    "pd": None,
    "p6": PolicyRunner(args.p6_checkpoint),
    "p7": PolicyRunner(args.p7_policy),
  }

  # A. P6 20 s Mobile-Base Stress Matrix
  mobile_results: dict[str, dict[str, Any]] = {}
  print("=== [A] P6 20 s Mobile-Base Sim2Real Stress Matrix (NoSlip=1) ===", flush=True)
  for sc in STRESS_SCENARIOS:
    mobile_results[sc.key] = {}
    for cname, pol in controllers.items():
      t0 = time.perf_counter()
      res = run_mobile_stress_rollout(sc, ref, ik_ref, pol)
      dt_s = time.perf_counter() - t0
      mobile_results[sc.key][cname] = res
      print(
        f"  {sc.key:18s} | {cname:3s} | L/R={res['flange_l_rmse_mm']:.3f}/{res['flange_r_rmse_mm']:.3f} mm "
        f"(peak {res['flange_l_peak_mm']:.2f}/{res['flange_r_peak_mm']:.2f}) | "
        f"brake={res['brake_l_rmse_mm']:.3f}/{res['brake_r_rmse_mm']:.3f} | "
        f"rot={res['rot_l_rmse_deg']:.3f}/{res['rot_r_rmse_deg']:.3f} deg | "
        f"q19={res['q19_rmse_deg']:.3f} deg | tau={res['peak_tau_pct']:.1f}% | "
        f"ZMP={res['zmp_min_margin_m']:.3f} m | div={res['diverged']} ({dt_s:.1f}s)",
        flush=True,
      )

  # B. Official 181.5 s Locked-Leg Upper-Body Stress Matrix
  official_results: dict[str, dict[str, Any]] = {}
  if not args.skip_official_181s:
    print(
      "\n=== [B] Official 181.5 s Locked-Leg Acceptance Stress Matrix (NoSlip=1) ===",
      flush=True,
    )
    cache_path = args.out_dir / "ik_official_locked_leg_ref.npz"
    stream, off_ik = solve_or_load_locked_leg_official_ref(cache_path)
    for sc in STRESS_SCENARIOS:
      official_results[sc.key] = {}
      for cname, pol in controllers.items():
        t0 = time.perf_counter()
        res = run_official_181s_stress_rollout(sc, stream, off_ik, pol)
        dt_s = time.perf_counter() - t0
        official_results[sc.key][cname] = res
        print(
          f"  {sc.key:18s} | {cname:3s} | COMBO L/R={res['combo_l_3d_rmse_mm']:.3f}/{res['combo_r_3d_rmse_mm']:.3f} mm | "
          f"HOLD={res['hold_l_rmse_mm']:.3f}/{res['hold_r_rmse_mm']:.3f} | "
          f"P2P_end={res['p2p_end_mean_mm']:.3f} | SINE_g={res['sine_z_gain']:.3f}/{res['sine_x_gain']:.3f}/{res['sine_y_gain']:.3f} | "
          f"leg_max={res['leg_max_abs_deg']:.3f} deg | tau={res['peak_tau_pct']:.1f}% | div={res['diverged']} ({dt_s:.1f}s)",
          flush=True,
        )

  # C. Safety Guard Fault-Injection Verification
  print("\n=== [C] Safety Guard Closed-Loop Fault Injection (NoSlip=1) ===", flush=True)
  safety_results = run_safety_guard_fault_injection(
    ref, ik_ref, controllers["p7"] if controllers["p7"] is not None else PolicyRunner(args.p7_policy), args.out_dir
  )
  for k, v in safety_results.items():
    print(
      f"  {k:26s} | reason={v['fault_reason']:30s} | "
      f"max_dtau={v['max_dtau_nm_in_window']:.2f} Nm ({v['max_dtau_pct_in_window']:.2f}%) | "
      f"peak_tau={v['peak_tau_pct_all']:.1f}% | sag={v['estop_leg_sag_max_deg']:.3f} deg | finite={v['all_finite']}",
      flush=True,
    )

  summary = {
    "p6_checkpoint": str(args.p6_checkpoint),
    "p7_policy": str(args.p7_policy),
    "scenarios": [asdict(sc) for sc in STRESS_SCENARIOS],
    "mobile_20s": mobile_results,
    "official_181s_locked_leg": official_results,
    "safety_guard_fault_injection": safety_results,
  }
  (args.out_dir / "stress_matrix_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
  )

  # Write compact CSV for easy spreadsheet/CI inspection.
  with (args.out_dir / "stress_matrix_mobile.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([
      "scenario",
      "controller",
      "flange_l_rmse_mm",
      "flange_r_rmse_mm",
      "flange_mean_rmse_mm",
      "flange_l_p95_mm",
      "flange_r_p95_mm",
      "flange_l_peak_mm",
      "flange_r_peak_mm",
      "brake_l_rmse_mm",
      "brake_r_rmse_mm",
      "rot_l_rmse_deg",
      "rot_r_rmse_deg",
      "q19_rmse_deg",
      "peak_tau_pct",
      "zmp_min_margin_m",
      "diverged",
    ])
    for sc in STRESS_SCENARIOS:
      for cname in ("pd", "p6", "p7"):
        r = mobile_results[sc.key][cname]
        w.writerow([
          sc.key,
          cname,
          f"{r['flange_l_rmse_mm']:.4f}",
          f"{r['flange_r_rmse_mm']:.4f}",
          f"{r['flange_mean_rmse_mm']:.4f}",
          f"{r['flange_l_p95_mm']:.4f}",
          f"{r['flange_r_p95_mm']:.4f}",
          f"{r['flange_l_peak_mm']:.4f}",
          f"{r['flange_r_peak_mm']:.4f}",
          f"{r['brake_l_rmse_mm']:.4f}",
          f"{r['brake_r_rmse_mm']:.4f}",
          f"{r['rot_l_rmse_deg']:.4f}",
          f"{r['rot_r_rmse_deg']:.4f}",
          f"{r['q19_rmse_deg']:.4f}",
          f"{r['peak_tau_pct']:.2f}",
          f"{r['zmp_min_margin_m']:.4f}",
          int(r["diverged"]),
        ])

  print(f"\n[P7] Saved stress matrix summary to {args.out_dir / 'stress_matrix_summary.json'}")


if __name__ == "__main__":
  main()
