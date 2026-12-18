"""Full-physics MuJoCo suspended-gantry blind validation for PRBS/Chirp latency SysID.

Tests the no-oscilloscope cross-correlation latency identification pipeline
(`fit_latency_xcorr.py`) under realistic full-robot dynamics:
  1. EtherCAT Ti5 PT position-mode joint (`joint_left_leg_3`):
     - Injected pure bus dead-times: 12 ms, 20 ms, 34 ms (+ random +/-2 ms jitter
       and realistic encoder/current sensor noise).
     - Compares:
       * Naive `q_des -> q` (demonstrates ~30-55 ms mechanical phase-lag trap!)
       * `edge_diff` `q_des -> tau_meas` (PDO current feedback, zero mechanical lag)
       * `edge_vel_to_accel` `q_des -> dq` (encoder-only fallback without PDO torque)
  2. SteadyWin CAN MIT hub wheel (`joint_left_wheel_1`):
     - Injected pure bus dead-times: 12 ms, 20 ms, 34 ms (+ jitter + encoder noise).
     - Compares:
       * Naive `dq_des -> dq` (velocity-mode inertia phase-lag trap)
       * `edge_diff` `dq_des -> tau_meas` (velocity mode with torque feedback)
       * `vel_to_accel` `tau_cmd -> dq` (direct MIT torque PRBS -> wheel accel)
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  DEFAULT_Q_SIM2REAL_4W,
  SIM2REAL_ALL_ACTIVE_JOINTS,
  build_sim2real_spec,
  get_active_joint_gains,
)
from mjlab.utils.spec import (
  create_motor_actuator,
  create_position_actuator,
  create_velocity_actuator,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_latency_xcorr import fit_bus_latency


def build_suspended_gantry_model(
  wheel_mode: str = "velocity",
) -> tuple[mujoco.MjModel, dict[str, int]]:
  """Build full-robot MuJoCo model rigidly suspended on an overhead gantry."""
  spec = build_sim2real_spec()
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
  spec.option.iterations = 50

  # Weld torso rigidly to the overhead gantry by removing the freejoint
  body = spec.body("body")
  body.pos = np.array([0.0, 0.0, 1.55], dtype=np.float64)
  for j in list(body.joints):
    if j.type == mujoco.mjtJoint.mjJNT_FREE:
      spec.delete(j)

  kp, kd, eff = get_active_joint_gains(
    "velocity" if wheel_mode == "velocity" else "torque"
  )
  for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
    if "wheel" in jn:
      if wheel_mode == "velocity":
        create_velocity_actuator(spec, jn, damping=kd[jn], effort_limit=eff[jn])
      else:
        create_motor_actuator(spec, jn, effort_limit=eff[jn])
    else:
      create_position_actuator(
        spec, jn, stiffness=kp[jn], damping=kd[jn], effort_limit=eff[jn]
      )
  create_position_actuator(
    spec, "joint_head", stiffness=40.0, damping=2.5, effort_limit=18.0
  )

  model = spec.compile()
  ids: dict[str, int] = {}
  for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
    ids[f"jnt:{jn}"] = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
    ids[f"act:{jn}"] = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn))
  return model, ids


def _generate_prbs(
  n_steps: int,
  min_hold_steps: int,
  max_hold_steps: int,
  amplitude: float,
  rng: np.random.Generator,
) -> np.ndarray:
  """Generate zero-mean pseudo-random binary sequence (PRBS) excitation."""
  u = np.zeros(n_steps, dtype=np.float64)
  idx = 0
  sign = 1.0
  while idx < n_steps:
    hold = int(rng.integers(min_hold_steps, max_hold_steps + 1))
    u[idx : min(n_steps, idx + hold)] = sign * amplitude
    sign = -sign
    idx += hold
  return u


def _simulate_delayed_prbs_trial(
  model: mujoco.MjModel,
  ids: dict[str, int],
  target_joint: str,
  true_delay_ms: float,
  jitter_steps: int,
  u_excitation: np.ndarray,
  is_position_joint: bool,
  rng: np.random.Generator,
) -> dict[str, np.ndarray]:
  """Run one 500 Hz suspended gantry PRBS trial with injected FIFO cmd+fb delay."""
  data = mujoco.MjData(model)
  # Initialize all joints to Standby pose
  for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
    jid = ids[f"jnt:{jn}"]
    aid = ids[f"act:{jn}"]
    q0 = DEFAULT_Q_SIM2REAL_4W[jn]
    data.qpos[model.jnt_qposadr[jid]] = q0
    data.ctrl[aid] = 0.0 if "wheel" in jn else q0
  mujoco.mj_forward(model, data)
  # Settle 0.3 s before excitation
  for _ in range(150):
    mujoco.mj_step(model, data)

  jid = ids[f"jnt:{target_joint}"]
  aid = ids[f"act:{target_joint}"]
  qadr = int(model.jnt_qposadr[jid])
  vadr = int(model.jnt_dofadr[jid])
  q_base = float(DEFAULT_Q_SIM2REAL_4W[target_joint]) if is_position_joint else 0.0

  # Split total loop delay into forward command delay + feedback return delay
  total_steps = int(round(true_delay_ms / (model.opt.timestep * 1000.0)))
  cmd_steps = total_steps // 2
  fb_steps = total_steps - cmd_steps
  max_buf = total_steps + jitter_steps + 4

  cmd_buf: collections.deque[float] = collections.deque(
    [q_base] * max_buf, maxlen=max_buf
  )
  fb_q_buf: collections.deque[float] = collections.deque(
    [float(data.qpos[qadr])] * max_buf, maxlen=max_buf
  )
  fb_dq_buf: collections.deque[float] = collections.deque(
    [0.0] * max_buf, maxlen=max_buf
  )
  fb_tau_buf: collections.deque[float] = collections.deque(
    [float(data.actuator_force[aid])] * max_buf, maxlen=max_buf
  )

  n = len(u_excitation)
  q_rec = np.zeros(n, dtype=np.float64)
  dq_rec = np.zeros(n, dtype=np.float64)
  tau_rec = np.zeros(n, dtype=np.float64)

  # Realistic sensor noise levels (17-bit enc ~0.0002 rad, vel ~0.015 rad/s, cur ~0.15 Nm)
  q_noise = 0.0002
  dq_noise = 0.015 if is_position_joint else 0.04
  tau_noise = 0.15 if is_position_joint else 0.03

  # Per-trial bus jitter (causal, non-reordering: EtherCAT/CAN packets arrive in FIFO order)
  trial_jit = (
    int(rng.integers(-jitter_steps, jitter_steps + 1)) if jitter_steps > 0 else 0
  )
  eff_cmd_steps = max(0, cmd_steps + trial_jit)

  for k in range(n):
    u_cmd = q_base + float(u_excitation[k])
    cmd_buf.append(u_cmd)

    c_idx = max(0, min(max_buf - 1, max_buf - 1 - eff_cmd_steps))
    data.ctrl[aid] = cmd_buf[c_idx]
    mujoco.mj_step(model, data)

    fb_q_buf.append(float(data.qpos[qadr]))
    fb_dq_buf.append(float(data.qvel[vadr]))
    fb_tau_buf.append(float(data.actuator_force[aid]))

    f_idx = max(0, min(max_buf - 1, max_buf - 1 - max(0, fb_steps)))
    q_rec[k] = fb_q_buf[f_idx] + rng.normal(0.0, q_noise)
    dq_rec[k] = fb_dq_buf[f_idx] + rng.normal(0.0, dq_noise)
    tau_rec[k] = fb_tau_buf[f_idx] + rng.normal(0.0, tau_noise)

  return {"u": u_excitation, "q": q_rec, "dq": dq_rec, "tau": tau_rec}


def run_latency_blind_validation(out_dir: Path | None = None) -> dict[str, Any]:
  """Run blind PRBS latency recovery across 12, 20, 34 ms on EtherCAT & CAN buses."""
  rng = np.random.default_rng(2026)
  delays_ms = [12.0, 20.0, 34.0]
  n_trials = 5
  n_steps = 2000  # 4.0 s @ 500 Hz
  sample_hz = 500.0

  model_vel, ids_vel = build_suspended_gantry_model(wheel_mode="velocity")
  model_trq, ids_trq = build_suspended_gantry_model(wheel_mode="motor")

  ethercat_results: list[dict[str, Any]] = []
  can_vel_results: list[dict[str, Any]] = []
  can_trq_results: list[dict[str, Any]] = []

  for d_true in delays_ms:
    # 1. EtherCAT Ti5 leg_3 PT mode (q_des PRBS +/- 0.035 rad -> safe ~2 deg)
    u_ec, q_ec, dq_ec, tau_ec = [], [], [], []
    for _ in range(n_trials):
      u = _generate_prbs(n_steps, 15, 45, amplitude=0.035, rng=rng)
      tr = _simulate_delayed_prbs_trial(
        model_vel,
        ids_vel,
        "joint_left_leg_3",
        true_delay_ms=d_true,
        jitter_steps=1,
        u_excitation=u,
        is_position_joint=True,
        rng=rng,
      )
      u_ec.append(tr["u"])
      q_ec.append(tr["q"])
      dq_ec.append(tr["dq"])
      tau_ec.append(tr["tau"])

    naive_q = fit_bus_latency(u_ec, q_ec, sample_hz=sample_hz, signal_mode="direct")
    pdo_tau = fit_bus_latency(
      u_ec, tau_ec, sample_hz=sample_hz, signal_mode="edge_diff"
    )
    enc_acc = fit_bus_latency(
      u_ec,
      dq_ec,
      sample_hz=sample_hz,
      signal_mode="edge_vel_to_accel",
    )
    ethercat_results.append(
      {
        "true_delay_ms": d_true,
        "naive_q_median_ms": naive_q["l_median_ms"],
        "naive_q_err_ms": round(naive_q["l_median_ms"] - d_true, 2),
        "pdo_tau_edge_median_ms": pdo_tau["l_median_ms"],
        "pdo_tau_edge_err_ms": round(pdo_tau["l_median_ms"] - d_true, 2),
        "pdo_tau_peak_corr": round(float(np.median(pdo_tau["peak_correlations"])), 3),
        "enc_accel_edge_median_ms": enc_acc["l_median_ms"],
        "enc_accel_edge_err_ms": round(enc_acc["l_median_ms"] - d_true, 2),
        "recommended_train_max_ms": pdo_tau["recommended_train_max_ms"],
        "pass": (
          abs(pdo_tau["l_median_ms"] - d_true) <= 2.5
          and abs(enc_acc["l_median_ms"] - d_true) <= 3.0
        ),
      }
    )

    # 2. SteadyWin CAN wheel_1 velocity mode (dq_des PRBS +/- 3.0 rad/s)
    u_wv, dq_wv, tau_wv = [], [], []
    for _ in range(n_trials):
      u = _generate_prbs(n_steps, 15, 45, amplitude=3.0, rng=rng)
      tr = _simulate_delayed_prbs_trial(
        model_vel,
        ids_vel,
        "joint_left_wheel_1",
        true_delay_ms=d_true,
        jitter_steps=1,
        u_excitation=u,
        is_position_joint=False,
        rng=rng,
      )
      u_wv.append(tr["u"])
      dq_wv.append(tr["dq"])
      tau_wv.append(tr["tau"])

    naive_dq = fit_bus_latency(u_wv, dq_wv, sample_hz=sample_hz, signal_mode="direct")
    w_tau = fit_bus_latency(u_wv, tau_wv, sample_hz=sample_hz, signal_mode="edge_diff")
    w_acc = fit_bus_latency(
      u_wv,
      dq_wv,
      sample_hz=sample_hz,
      signal_mode="edge_vel_to_accel",
    )
    can_vel_results.append(
      {
        "true_delay_ms": d_true,
        "naive_dq_median_ms": naive_dq["l_median_ms"],
        "naive_dq_err_ms": round(naive_dq["l_median_ms"] - d_true, 2),
        "tau_edge_median_ms": w_tau["l_median_ms"],
        "tau_edge_err_ms": round(w_tau["l_median_ms"] - d_true, 2),
        "enc_accel_edge_median_ms": w_acc["l_median_ms"],
        "enc_accel_edge_err_ms": round(w_acc["l_median_ms"] - d_true, 2),
        "pass": (
          abs(w_tau["l_median_ms"] - d_true) <= 2.5
          and abs(w_acc["l_median_ms"] - d_true) <= 3.0
        ),
      }
    )

    # 3. SteadyWin CAN wheel_1 direct MIT torque mode (tau_cmd PRBS +/- 1.5 Nm)
    u_wt, dq_wt = [], []
    for _ in range(n_trials):
      u = _generate_prbs(n_steps, 15, 45, amplitude=1.5, rng=rng)
      tr = _simulate_delayed_prbs_trial(
        model_trq,
        ids_trq,
        "joint_left_wheel_1",
        true_delay_ms=d_true,
        jitter_steps=1,
        u_excitation=u,
        is_position_joint=False,
        rng=rng,
      )
      u_wt.append(tr["u"])
      dq_wt.append(tr["dq"])

    trq_acc = fit_bus_latency(
      u_wt,
      dq_wt,
      sample_hz=sample_hz,
      signal_mode="vel_to_accel",
      smooth_cutoff_hz=45.0,
    )
    can_trq_results.append(
      {
        "true_delay_ms": d_true,
        "direct_trq_to_accel_median_ms": trq_acc["l_median_ms"],
        "direct_trq_to_accel_err_ms": round(trq_acc["l_median_ms"] - d_true, 2),
        "peak_corr": round(float(np.median(trq_acc["peak_correlations"])), 3),
        "pass": abs(trq_acc["l_median_ms"] - d_true) <= 2.5,
      }
    )

  report = {
    "ethercat_ti5_leg3_pt": ethercat_results,
    "can_steadywin_wheel1_vel": can_vel_results,
    "can_steadywin_wheel1_torque": can_trq_results,
    "all_passed": (
      all(r["pass"] for r in ethercat_results)
      and all(r["pass"] for r in can_vel_results)
      and all(r["pass"] for r in can_trq_results)
    ),
  }
  if out_dir is not None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latency_blind_report.json").write_text(
      json.dumps(report, indent=2), encoding="utf-8"
    )
  return report


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Full-physics MuJoCo blind validation of PRBS latency SysID."
  )
  parser.add_argument(
    "--out-dir", type=Path, default=Path("outputs/sysid_sim_validation")
  )
  args = parser.parse_args()
  rep = run_latency_blind_validation(args.out_dir)
  print(json.dumps(rep, indent=2))
  if not rep["all_passed"]:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
