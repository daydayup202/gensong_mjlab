"""Synthetic ground-truth verification tests for L1/L2/L3 + PRBS Latency SysID."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  DEFAULT_Q_SIM2REAL_4W,
  SIM2REAL_ALL_ACTIVE_JOINTS,
  build_sim2real_spec,
)

_SYSID_DIR = Path(__file__).resolve().parents[1] / "scripts" / "sim2real" / "sysid"


def _load(name: str):
  path = _SYSID_DIR / f"{name}.py"
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def test_l1_actuator_friction_and_armature_recovery() -> None:
  mod = _load("fit_l1_actuators")
  rng = np.random.default_rng(0)

  # 1. Constant-velocity sweep with gravity cancellation
  q = np.linspace(-0.5, 0.5, 400)
  dq = np.concatenate([np.full(200, 0.4), np.full(200, -0.4)])
  q_pair = np.concatenate([q[:200], q[:200]])
  grav = 12.0 * np.sin(q_pair)
  tau = grav + np.sign(dq) * 2.4 + 0.85 * dq + rng.normal(0, 0.05, size=len(dq))
  fric = mod.fit_friction_stribeck(dq=dq, tau_meas=tau, q=q_pair)
  assert abs(fric["frictionloss"] - 2.4) < 0.25

  # 2. Dynamic chirp sweep
  t = np.linspace(0.0, 5.0, 2500)
  q_dyn = 0.2 * np.sin(2.0 * np.pi * 1.2 * t) + 0.08 * np.sin(2.0 * np.pi * 3.5 * t)
  dq_dyn = np.gradient(q_dyn, t)
  ddq_dyn = np.gradient(dq_dyn, t)
  tau_dyn = 1.65 * ddq_dyn + 0.90 * dq_dyn + 2.1 * np.tanh(dq_dyn / 0.02)
  dyn = mod.fit_dynamic_armature_and_arx(
    t=t, q=q_dyn, dq=dq_dyn, ddq=ddq_dyn, tau_meas=tau_dyn
  )
  assert abs(dyn["armature"] - 1.65) < 0.05
  assert abs(dyn["viscous_damping"] - 0.90) < 0.05
  assert abs(dyn["frictionloss"] - 2.10) < 0.08
  assert not dyn["recommend_learned_actuator"]


def test_l1_wheel_deadzone_coastdown_and_solref() -> None:
  mod = _load("fit_l1_wheel")
  t = np.linspace(0.0, 4.0, 2000)
  dq = 6.0 * np.sin(2.0 * np.pi * 1.0 * t)
  ddq = np.gradient(dq, t)
  j_true = mod.WHEEL_1_LINK_IYY + 0.0075
  tau = j_true * ddq + 0.015 * dq + 0.28 * np.tanh(dq / 0.05)
  res = mod.fit_wheel_suspended(t=t, dq=dq, ddq=ddq, tau_cmd=tau)
  assert abs(res["armature"] - 0.0075) < 5e-4
  assert abs(res["frictionloss"] - 0.28) < 0.015

  # Coast-down
  tc = np.linspace(0.0, 3.0, 300)
  v_lin = np.maximum(0.0, 1.0 - (0.006 * 9.81) * tc)
  cd = mod.fit_coast_down_rolling(tc, v_lin)
  assert abs(cd["mu_roll_dimensionless"] - 0.006) < 0.001

  # Tire stiffness solref
  stiff = mod.compute_tire_solref(deflection_mm=4.0)
  assert 0.015 <= stiff["solref_timeconst_dampratio"][0] <= 0.030


def test_l2_4wheel_scale_com_and_imu_level_recovery() -> None:
  mod = _load("fit_l2_com_inertia")
  model = build_sim2real_spec().compile()
  body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body"))
  # Inject ground-truth +20 mm X CoM shift and +1.5 kg torso payload
  true_dx = 0.020
  true_dm = 1.5
  model.body_mass[body_id] += true_dm
  model.body_ipos[body_id, 0] += true_dx
  data = mujoco.MjData(model)
  mujoco.mj_setConst(model, data)

  jnames = list(SIM2REAL_ALL_ACTIVE_JOINTS)
  q_adrs = [
    int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
    for j in jnames
  ]
  wgids = [
    int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g))
    for g in (
      "left_wheel_1_collision",
      "right_wheel_1_collision",
      "left_wheel_2_collision",
      "right_wheel_2_collision",
    )
  ]

  rng = np.random.default_rng(7)
  k_poses = 24
  q_poses = np.zeros((k_poses, len(jnames)))
  forces = np.zeros((k_poses, 4))
  m_tot = float(model.body_mass.sum())

  for k in range(k_poses):
    for i, jn in enumerate(jnames):
      q_poses[k, i] = DEFAULT_Q_SIM2REAL_4W[jn]
    q_poses[k, 0] = rng.uniform(-0.8, 0.8)  # left_arm_1
    q_poses[k, 5] = rng.uniform(-0.8, 0.8)  # right_arm_1
    q_poses[k, 11] = rng.uniform(-0.15, 0.15)  # waist2

    mujoco.mj_resetData(model, data)
    data.qpos[2] = 1.40
    for i, adr in enumerate(q_adrs):
      data.qpos[adr] = q_poses[k, i]
    mujoco.mj_forward(model, data)

    w_xy = np.array([data.geom_xpos[g][:2] for g in wgids])
    com_xy = data.subtree_com[body_id][:2]
    # Solve 4-wheel static vertical forces reproducing exact CoP = com_xy
    x_rear = float(0.5 * (w_xy[0, 0] + w_xy[1, 0]))
    x_front = float(0.5 * (w_xy[2, 0] + w_xy[3, 0]))
    y_left = float(0.5 * (w_xy[0, 1] + w_xy[2, 1]))
    y_right = float(0.5 * (w_xy[1, 1] + w_xy[3, 1]))
    fx = float(np.clip((com_xy[0] - x_rear) / (x_front - x_rear), 0.0, 1.0))
    fy = float(np.clip((com_xy[1] - y_right) / (y_left - y_right), 0.0, 1.0))
    w_n = m_tot * 9.81
    forces[k] = [
      w_n * (1.0 - fx) * fy,
      w_n * (1.0 - fx) * (1.0 - fy),
      w_n * fx * fy,
      w_n * fx * (1.0 - fy),
    ]

  res = mod.fit_body_com_from_4wheel_scales(q_poses, jnames, forces, reg_weight=1e-4)
  assert abs(res["delta_com_mm"][0] - 20.0) < 2.0
  assert res["cop_rmse_after_mm"][0] < 1.0

  # IMU level mount pitch bias recovery (1.5 deg)
  pitch = math.radians(1.5)
  acc = np.tile(
    np.array([-9.81 * math.sin(pitch), 0.0, 9.81 * math.cos(pitch)]), (100, 1)
  )
  imu_res = mod.fit_imu_level_mount(acc)
  assert abs(imu_res["static_pitch_bias_deg"] - 1.5) < 0.05


def test_l3_leg5_and_prbs_latency_xcorr() -> None:
  mod_l3 = _load("fit_l3_leg5_contact")
  res_l3 = mod_l3.analyze_leg5_hardstop_and_load(
    f_wheel1_n=np.array([350.0, 360.0, 345.0]),
    f_wheel2_n=np.array([55.0, 48.0, 62.0]),
    leg5_current_a=np.array([0.8, 0.7, 0.9]),
    leg5_q_rad=np.array([1.312, 1.312, 1.312]),
  )
  assert res_l3["motor_within_11_5_nm_gate"]
  assert res_l3["estimated_hardstop_relief_max_nm"] > 0.0

  mod_lat = _load("fit_latency_xcorr")
  rng = np.random.default_rng(11)
  n = 2000
  u = rng.choice([-1.0, 1.0], size=(5, n))
  true_lag_steps = 8  # 16 ms at 500 Hz
  y = np.zeros_like(u)
  y[:, true_lag_steps:] = u[:, :-true_lag_steps] + rng.normal(
    0, 0.1, size=(5, n - true_lag_steps)
  )
  lat_res = mod_lat.fit_bus_latency(u_trials=u, y_trials=y, sample_hz=500.0)
  assert abs(lat_res["l_median_ms"] - 16.0) <= 2.0
  assert lat_res["recommended_train_max_ms"] >= 50.0
