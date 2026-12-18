"""Full-physics MuJoCo blind validation for L1 harmonic joints & SteadyWin wheel SysID.

Tests both L1 pipelines end-to-end against unknown randomized ground-truth parameters
under realistic sensor noise and full multi-body dynamics:
  1. L1 Harmonic Joints (`leg_3`, `leg_4`, `leg_5` on suspended overhead gantry):
     - Injects unknown ground-truth `(armature, viscous_damping, frictionloss)`.
     - Runs constant-velocity +/- sweeps (symmetric gravity cancellation) and
       multi-sine dynamic chirps (zero-phase filtering + CAD link inertia subtraction).
     - Verifies zero self-collision / joint-limit contacts during excitation.
  2. L1 SteadyWin Main Wheel (`wheel_1`) & Honeycomb Rubber Tire:
     - Suspended torque chirp -> recovers dead-zone Coulomb friction (+/-0.02 Nm),
       viscous damping, and rotor armature.
     - Flat-ground 4W coast-down (with rear honeycomb + front passive omni-wheel)
       -> compares naive vs bearing-subtracted rolling resistance `mu_roll`.
     - Static axle deflection under known vertical wheel load -> verifies MuJoCo
       `solref` time constant recovery.
"""

from __future__ import annotations

import argparse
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
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_l1_actuators import fit_dynamic_armature_and_arx, fit_friction_stribeck
from fit_l1_wheel import (
  WHEEL_1_RADIUS,
  compute_tire_solref,
  fit_coast_down_rolling,
  fit_wheel_suspended,
)
from sim_validate_latency import build_suspended_gantry_model


def _compute_cad_link_inertia(
  model: mujoco.MjModel,
  q_pose: dict[str, float],
  target_joint: str,
) -> float:
  """Compute effective link inertia M_ii [kg*m^2] at q_pose with joint armature zeroed."""
  jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, target_joint))
  vadr = int(model.jnt_dofadr[jid])
  orig_arm = float(model.dof_armature[vadr])
  data = mujoco.MjData(model)
  try:
    model.dof_armature[vadr] = 0.0
    for jn, qv in q_pose.items():
      j = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
      data.qpos[model.jnt_qposadr[j]] = qv
    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, M, data.qM)
    return float(M[vadr, vadr])
  finally:
    model.dof_armature[vadr] = orig_arm


def _validate_single_harmonic_joint(
  joint_name: str,
  gt_armature: float,
  gt_damping: float,
  gt_friction: float,
  q_center: float,
  q_half_span: float,
  vel_levels: list[float],
  rng: np.random.Generator,
) -> dict[str, Any]:
  """Blind L1 validation for one suspended harmonic joint."""
  model, ids = build_suspended_gantry_model(wheel_mode="velocity")
  jid = ids[f"jnt:{joint_name}"]
  aid = ids[f"act:{joint_name}"]
  qadr = int(model.jnt_qposadr[jid])
  vadr = int(model.jnt_dofadr[jid])

  # Compute known CAD link inertia BEFORE injecting unknown ground-truth armature
  q_pose = dict(DEFAULT_Q_SIM2REAL_4W)
  q_pose[joint_name] = q_center
  i_link_cad = _compute_cad_link_inertia(model, q_pose, joint_name)

  # Blindly overwrite physical joint parameters with unknown ground truth
  model.dof_armature[vadr] = gt_armature
  model.dof_damping[vadr] = gt_damping
  model.dof_frictionloss[vadr] = gt_friction

  # 1. Constant-velocity +/- sweeps across multiple speeds (symmetric gravity cancel)
  q_cv_list: list[float] = []
  dq_cv_list: list[float] = []
  tau_cv_list: list[float] = []
  n_contacts_total = 0

  dt = float(model.opt.timestep)
  for spd in vel_levels:
    for direction in (1.0, -1.0):
      data = mujoco.MjData(model)
      for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
        j_i = ids[f"jnt:{jn}"]
        a_i = ids[f"act:{jn}"]
        q0 = q_center if jn == joint_name else DEFAULT_Q_SIM2REAL_4W[jn]
        data.qpos[model.jnt_qposadr[j_i]] = q0
        data.ctrl[a_i] = 0.0 if "wheel" in jn else q0
      q_start = q_center - direction * q_half_span
      q_end = q_center + direction * q_half_span
      data.qpos[qadr] = q_start
      data.ctrl[aid] = q_start
      mujoco.mj_forward(model, data)
      for _ in range(150):
        mujoco.mj_step(model, data)

      # Smooth trapezoidal velocity profile (0.25 s accel + steady cruise + 0.25 s decel)
      # so ddq ~ 0 during the interior cruise segment (eliminates inertial transient bias!)
      t_acc = 0.25
      cruise_dist = max(0.15, 2.0 * q_half_span - spd * t_acc)
      t_cruise = cruise_dist / spd
      t_total = 2.0 * t_acc + t_cruise
      n_steps = int(round(t_total / dt))
      q_cmd = q_start
      for k in range(n_steps):
        ts = k * dt
        if ts < t_acc:
          v_cmd = direction * spd * (ts / t_acc)
        elif ts < t_acc + t_cruise:
          v_cmd = direction * spd
        else:
          v_cmd = direction * spd * max(0.0, (t_total - ts) / t_acc)
        q_cmd = float(
          np.clip(q_cmd + v_cmd * dt, min(q_start, q_end), max(q_start, q_end))
        )
        data.ctrl[aid] = q_cmd
        q_pre = float(data.qpos[qadr])
        dq_pre = float(data.qvel[vadr])
        mujoco.mj_step(model, data)
        n_contacts_total += int(data.ncon)
        # Keep only steady constant-velocity cruise window (0.15 s after accel completes)
        if (t_acc + 0.15) <= ts <= (t_acc + t_cruise - 0.05) and abs(
          float(data.qacc[vadr])
        ) < 0.08:
          q_cv_list.append(q_pre + rng.normal(0.0, 0.0002))
          dq_cv_list.append(dq_pre + rng.normal(0.0, 0.005))
          tau_cv_list.append(float(data.actuator_force[aid]) + rng.normal(0.0, 0.08))

  fric_fit = fit_friction_stribeck(
    dq=np.asarray(dq_cv_list),
    tau_meas=np.asarray(tau_cv_list),
    q=np.asarray(q_cv_list),
  )

  # 2. Multi-sine dynamic chirp sweep (0.6, 1.3, 2.4 Hz) around q_center
  data = mujoco.MjData(model)
  for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
    j_i = ids[f"jnt:{jn}"]
    a_i = ids[f"act:{jn}"]
    q0 = q_center if jn == joint_name else DEFAULT_Q_SIM2REAL_4W[jn]
    data.qpos[model.jnt_qposadr[j_i]] = q0
    data.ctrl[a_i] = 0.0 if "wheel" in jn else q0
  mujoco.mj_forward(model, data)
  for _ in range(150):
    mujoco.mj_step(model, data)

  n_dyn = 3000  # 6.0 s @ 500 Hz
  t_arr = np.arange(n_dyn, dtype=np.float64) * dt
  q_dyn = np.zeros(n_dyn)
  dq_dyn = np.zeros(n_dyn)
  tau_dyn = np.zeros(n_dyn)
  q_des_arr = np.zeros(n_dyn)

  amp = min(0.18, 0.55 * q_half_span)
  for k in range(n_dyn):
    ts = t_arr[k]
    ramp = min(1.0, ts / 0.5)
    q_des = q_center + ramp * amp * (
      0.50 * np.sin(2.0 * np.pi * 0.65 * ts)
      + 0.32 * np.sin(2.0 * np.pi * 1.45 * ts)
      + 0.18 * np.sin(2.0 * np.pi * 2.75 * ts)
    )
    data.ctrl[aid] = q_des
    q_des_arr[k] = q_des
    q_dyn[k] = float(data.qpos[qadr]) + rng.normal(0.0, 0.0002)
    dq_dyn[k] = float(data.qvel[vadr]) + rng.normal(0.0, 0.012)
    mujoco.mj_step(model, data)
    n_contacts_total += int(data.ncon)
    # actuator_force is evaluated at the start of mj_step (matching pre-step q, dq)
    tau_dyn[k] = float(data.actuator_force[aid]) + rng.normal(0.0, 0.10)

  # Trim first 0.5 s ramp-in transient
  sl = slice(250, n_dyn)
  dyn_fit = fit_dynamic_armature_and_arx(
    t=t_arr[sl],
    q=q_dyn[sl],
    dq=dq_dyn[sl],
    tau_meas=tau_dyn[sl],
    q_des=q_des_arr[sl],
    link_inertia_kg_m2=i_link_cad,
    fit_gravity_affine=True,
    smooth_cutoff_hz=20.0,
  )

  arm_err_pct = 100.0 * abs(dyn_fit["armature"] - gt_armature) / max(gt_armature, 1e-6)
  damp_err_pct = (
    100.0 * abs(fric_fit["viscous_damping"] - gt_damping) / max(gt_damping, 1e-6)
  )
  fric_err_nm = abs(fric_fit["frictionloss"] - gt_friction)
  fric_err_pct = 100.0 * fric_err_nm / max(gt_friction, 1e-6)

  return {
    "joint": joint_name,
    "cad_link_inertia_kg_m2": round(i_link_cad, 4),
    "ground_truth": {
      "armature": gt_armature,
      "viscous_damping": gt_damping,
      "frictionloss": gt_friction,
    },
    "identified_const_vel": {
      "frictionloss": round(fric_fit["frictionloss"], 4),
      "viscous_damping": round(fric_fit["viscous_damping"], 4),
      "rmse_nm": round(fric_fit["rmse_nm"], 4),
    },
    "identified_dynamic": {
      "j_total_kg_m2": round(dyn_fit["j_total_kg_m2"], 4),
      "armature": round(dyn_fit["armature"], 4),
      "viscous_damping": round(dyn_fit["viscous_damping"], 4),
      "frictionloss": round(dyn_fit["frictionloss"], 4),
      "torque_rel_rmse_pct": round(dyn_fit["torque_rel_rmse_pct"], 2),
    },
    "errors": {
      "armature_rel_err_pct": round(arm_err_pct, 2),
      "const_vel_damping_rel_err_pct": round(damp_err_pct, 2),
      "const_vel_friction_abs_err_nm": round(fric_err_nm, 4),
      "const_vel_friction_rel_err_pct": round(fric_err_pct, 2),
    },
    "zero_self_collision": n_contacts_total == 0,
    "pass": (
      n_contacts_total == 0
      and arm_err_pct < 12.0
      and fric_err_pct < 12.0
      and damp_err_pct < 18.0
    ),
  }


def _validate_wheel_and_tire(rng: np.random.Generator) -> dict[str, Any]:
  """Blind L1 validation for SteadyWin wheel_1 deadzone, coast-down, and tire solref."""
  # --- Part A: Suspended wheel_1 deadzone + armature + viscous damping ---
  gt_w_arm = 0.0115
  gt_w_damp = 0.022
  gt_w_fric = 0.38

  model_s, ids_s = build_suspended_gantry_model(wheel_mode="motor")
  jid = ids_s["jnt:joint_left_wheel_1"]
  aid = ids_s["act:joint_left_wheel_1"]
  vadr = int(model_s.jnt_dofadr[jid])
  model_s.dof_armature[vadr] = gt_w_arm
  model_s.dof_damping[vadr] = gt_w_damp
  model_s.dof_frictionloss[vadr] = gt_w_fric

  data_s = mujoco.MjData(model_s)
  for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
    j_i = ids_s[f"jnt:{jn}"]
    a_i = ids_s[f"act:{jn}"]
    q0 = DEFAULT_Q_SIM2REAL_4W[jn]
    data_s.qpos[model_s.jnt_qposadr[j_i]] = q0
    data_s.ctrl[a_i] = 0.0 if "wheel" in jn else q0
  mujoco.mj_forward(model_s, data_s)

  dt = float(model_s.opt.timestep)
  n_s = 3000  # 6.0 s @ 500 Hz
  t_s = np.arange(n_s, dtype=np.float64) * dt
  dq_s = np.zeros(n_s)
  tau_s = np.zeros(n_s)
  for k in range(n_s):
    ts = t_s[k]
    tau_cmd = (
      0.85 * np.sin(2.0 * np.pi * 0.55 * ts)
      + 0.60 * np.sin(2.0 * np.pi * 1.40 * ts)
      + 0.35 * np.sin(2.0 * np.pi * 2.90 * ts)
    )
    data_s.ctrl[aid] = tau_cmd
    dq_s[k] = float(data_s.qvel[vadr]) + rng.normal(0.0, 0.025)
    mujoco.mj_step(model_s, data_s)
    tau_s[k] = float(data_s.actuator_force[aid]) + rng.normal(0.0, 0.01)

  w_fit = fit_wheel_suspended(t=t_s, dq=dq_s, tau_cmd=tau_s, smooth_cutoff_hz=20.0)
  w_arm_err_pct = 100.0 * abs(w_fit["armature"] - gt_w_arm) / gt_w_arm
  w_fric_err_nm = abs(w_fit["frictionloss"] - gt_w_fric)
  w_damp_err = abs(w_fit["viscous_damping"] - gt_w_damp)

  # --- Part B: Flat-ground 4W coast-down (with rear honeycomb + front omni-wheel) ---
  gt_mj_roll = (
    0.0080  # MuJoCo rolling friction [m] yielding ~0.010 effective tire mu_roll
  )
  gt_solref_tc = 0.024

  spec = build_sim2real_spec()
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
  spec.option.iterations = 50
  spec.option.impratio = 1.0
  kp, kd, eff = get_active_joint_gains("torque")
  for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
    if "wheel" in jn:
      create_motor_actuator(spec, jn, effort_limit=eff[jn])
    else:
      create_position_actuator(
        spec, jn, stiffness=kp[jn], damping=kd[jn], effort_limit=eff[jn]
      )
  create_position_actuator(
    spec, "joint_head", stiffness=40.0, damping=2.5, effort_limit=18.0
  )
  spec.worldbody.add_geom(
    name="flat_floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[20.0, 20.0, 0.1],
    condim=6,
    priority=1,
    friction=[1.0, 0.015, 0.002],
  )
  model_g = spec.compile()

  # Inject ground-truth wheel_1 actuator params + tire rolling friction & solref
  for side in ("left", "right"):
    w1_j = int(
      mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_JOINT, f"joint_{side}_wheel_1")
    )
    w1_v = int(model_g.jnt_dofadr[w1_j])
    model_g.dof_armature[w1_v] = gt_w_arm
    model_g.dof_damping[w1_v] = gt_w_damp
    model_g.dof_frictionloss[w1_v] = gt_w_fric
    w1_g = int(
      mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_wheel_1_collision")
    )
    model_g.geom_friction[w1_g, 2] = gt_mj_roll
    model_g.geom_solref[w1_g, 0] = gt_solref_tc
    model_g.geom_solref[w1_g, 1] = 1.0

  data_g = mujoco.MjData(model_g)
  data_g.qpos[2] = 1.40
  for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
    jid_g = int(mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_JOINT, jn))
    aid_g = int(mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_ACTUATOR, jn))
    q0 = DEFAULT_Q_SIM2REAL_4W[jn]
    data_g.qpos[model_g.jnt_qposadr[jid_g]] = q0
    data_g.ctrl[aid_g] = 0.0 if "wheel" in jn else q0
  mujoco.mj_forward(model_g, data_g)
  lw1_gid = int(
    mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_1_collision")
  )
  rw1_gid = int(
    mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_1_collision")
  )
  # Place wheels 5 mm above floor so drop is gentle and zero-bounce
  min_w_bottom = (
    min(float(data_g.geom_xpos[lw1_gid, 2]), float(data_g.geom_xpos[rw1_gid, 2]))
    - WHEEL_1_RADIUS
  )
  data_g.qpos[2] -= min_w_bottom - 0.005
  mujoco.mj_forward(model_g, data_g)
  # Lower gently to floor & settle 1.5 s
  for _ in range(750):
    mujoco.mj_step(model_g, data_g)

  # --- Part C: Static tire deflection on flat floor under Standby load ---
  # Measure true vertical tire contact penetration (-c.dist) and actual vertical load F_z
  pen_list: list[float] = []
  fz_w1_sum = 0.0
  c_f = np.zeros(6)
  for ci in range(data_g.ncon):
    c = data_g.contact[ci]
    if c.geom1 in (lw1_gid, rw1_gid) or c.geom2 in (lw1_gid, rw1_gid):
      mujoco.mj_contactForce(model_g, data_g, ci, c_f)
      fz_w1_sum += abs(float(c_f[0]))
      if c.dist < 0.0:
        pen_list.append(-float(c.dist) * 1000.0)
  dz_mm = float(np.mean(pen_list)) if pen_list else 0.1
  single_wheel_mass_eff = (0.5 * fz_w1_sum) / 9.81
  tire_fit = compute_tire_solref(
    deflection_mm=dz_mm,
    single_wheel_mass_kg=single_wheel_mass_eff,
    dampratio=1.0,
    solimp=(0.85, 0.99, 0.003),
  )

  # Gentle acceleration (+1.8 Nm) for 2.2 s (~0.6 m/s, zero wheelie, all 4 wheels planted),
  # then cut wheel torque = 0 and coast down!
  lw1_aid = int(
    mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_left_wheel_1")
  )
  rw1_aid = int(
    mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_right_wheel_1")
  )
  lw1_v = int(
    model_g.jnt_dofadr[
      mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_JOINT, "joint_left_wheel_1")
    ]
  )
  rw1_v = int(
    model_g.jnt_dofadr[
      mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_JOINT, "joint_right_wheel_1")
    ]
  )
  for _ in range(1200):
    data_g.ctrl[lw1_aid] = 1.8
    data_g.ctrl[rw1_aid] = -1.8
    mujoco.mj_step(model_g, data_g)

  # Zero-torque coast-down: skip first 0.35 s pitch-settle transient after torque cut-off,
  # and measure wheel-encoder linear speed (just like real hardware, free of torso pitch rocking).
  data_g.ctrl[lw1_aid] = 0.0
  data_g.ctrl[rw1_aid] = 0.0
  for _ in range(175):
    mujoco.mj_step(model_g, data_g)
  n_c = 2000
  t_c = np.arange(n_c, dtype=np.float64) * dt
  v_c = np.zeros(n_c)
  f_roll_gt_samples: list[float] = []
  lw2_gid = int(
    mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_2_collision")
  )
  rw2_gid = int(
    mujoco.mj_name2id(model_g, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_2_collision")
  )
  for k in range(n_c):
    mujoco.mj_step(model_g, data_g)
    v_wheel = (
      0.5 * (float(data_g.qvel[lw1_v]) - float(data_g.qvel[rw1_v])) * WHEEL_1_RADIUS
    )
    v_c[k] = v_wheel + rng.normal(0.0, 0.002)
    if v_wheel > 0.12:
      # Ground-truth physical tire rolling retarding force [N] directly from MuJoCo contact torques
      f_r = 0.0
      for ci in range(data_g.ncon):
        c = data_g.contact[ci]
        mujoco.mj_contactForce(model_g, data_g, ci, c_f)
        tau_r = float(np.hypot(c_f[4], c_f[5]))
        if c.geom1 in (lw1_gid, rw1_gid) or c.geom2 in (lw1_gid, rw1_gid):
          f_r += tau_r / WHEEL_1_RADIUS
        elif c.geom1 in (lw2_gid, rw2_gid) or c.geom2 in (lw2_gid, rw2_gid):
          f_r += tau_r / 0.075
      f_roll_gt_samples.append(f_r)

  # Compare naive coast-down vs bearing-friction-subtracted coast-down
  cd_naive = fit_coast_down_rolling(
    t=t_c, v_lin=v_c, smooth_cutoff_hz=8.0, fit_viscous=False
  )
  cd_clean = fit_coast_down_rolling(
    t=t_c,
    v_lin=v_c,
    wheel1_joint_friction_nm=w_fit["frictionloss"],
    wheel1_joint_damping_nms=w_fit["viscous_damping"],
    wheel2_joint_friction_nm=0.03,
    wheel2_joint_damping_nms=0.003,
    wheel1_j_total_kg_m2=w_fit["j_total_kg_m2"],
    smooth_cutoff_hz=8.0,
    fit_viscous=False,
  )

  total_weight_n = float(model_g.body_mass.sum()) * 9.81
  w1_share = fz_w1_sum / total_weight_n
  gt_eff_mu_roll = (
    float(np.mean(f_roll_gt_samples)) / total_weight_n if f_roll_gt_samples else 0.0
  )

  return {
    "suspended_wheel": {
      "ground_truth": {
        "armature": gt_w_arm,
        "frictionloss": gt_w_fric,
        "viscous_damping": gt_w_damp,
      },
      "identified": {
        "armature": round(w_fit["armature"], 6),
        "frictionloss": round(w_fit["frictionloss"], 4),
        "viscous_damping": round(w_fit["viscous_damping"], 5),
        "rmse_nm": round(w_fit["rmse_nm"], 4),
      },
      "errors": {
        "armature_rel_err_pct": round(w_arm_err_pct, 2),
        "friction_abs_err_nm": round(w_fric_err_nm, 4),
        "damping_abs_err": round(w_damp_err, 5),
      },
      "pass": w_arm_err_pct < 8.0 and w_fric_err_nm < 0.025 and w_damp_err < 0.005,
    },
    "coast_down_4w": {
      "gt_eff_mu_roll": round(gt_eff_mu_roll, 5),
      "w1_weight_share": round(w1_share, 3),
      "naive_mu_roll": round(cd_naive["mu_roll_dimensionless"], 5),
      "naive_err": round(cd_naive["mu_roll_dimensionless"] - gt_eff_mu_roll, 5),
      "bearing_subtracted_mu_roll": round(cd_clean["mu_roll_dimensionless"], 5),
      "bearing_subtracted_err": round(
        cd_clean["mu_roll_dimensionless"] - gt_eff_mu_roll, 5
      ),
      "bearing_coulomb_subtracted_n": round(
        cd_clean["bearing_coulomb_subtracted_n"], 2
      ),
      "pass": abs(cd_clean["mu_roll_dimensionless"] - gt_eff_mu_roll) < 0.003,
    },
    "tire_solref_static": {
      "gt_solref_tc_s": gt_solref_tc,
      "measured_axle_drop_mm": round(dz_mm, 3),
      "single_wheel_load_n": round(0.5 * fz_w1_sum, 2),
      "identified_solref": tire_fit["solref_timeconst_dampratio"],
      "identified_k_tire_n_m": tire_fit["k_tire_n_m"],
      "tc_err_s": round(tire_fit["solref_timeconst_dampratio"][0] - gt_solref_tc, 5),
      "pass": abs(tire_fit["solref_timeconst_dampratio"][0] - gt_solref_tc) < 0.008,
    },
  }


def run_l1_blind_validation(out_dir: Path | None = None) -> dict[str, Any]:
  rng = np.random.default_rng(101)
  joint_tests = [
    _validate_single_harmonic_joint(
      "joint_left_leg_3",
      gt_armature=2.35,
      gt_damping=1.45,
      gt_friction=3.60,
      q_center=0.14,
      q_half_span=0.50,
      vel_levels=[0.18, 0.45, 0.85],
      rng=rng,
    ),
    _validate_single_harmonic_joint(
      "joint_left_leg_4",
      gt_armature=1.05,
      gt_damping=1.15,
      gt_friction=1.65,
      q_center=0.78,
      q_half_span=0.50,
      vel_levels=[0.18, 0.45, 0.85],
      rng=rng,
    ),
    _validate_single_harmonic_joint(
      "joint_left_leg_5",
      gt_armature=0.16,
      gt_damping=0.14,
      gt_friction=0.42,
      q_center=-0.70,
      q_half_span=0.45,
      vel_levels=[0.25, 0.65, 1.20],
      rng=rng,
    ),
  ]
  wheel_test = _validate_wheel_and_tire(rng)
  report = {
    "harmonic_joints": joint_tests,
    "wheel_and_tire": wheel_test,
    "all_passed": (
      all(j["pass"] for j in joint_tests)
      and wheel_test["suspended_wheel"]["pass"]
      and wheel_test["coast_down_4w"]["pass"]
      and wheel_test["tire_solref_static"]["pass"]
    ),
  }
  if out_dir is not None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "l1_blind_report.json").write_text(
      json.dumps(report, indent=2), encoding="utf-8"
    )
  return report


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Full-physics MuJoCo blind validation of L1 joint & wheel SysID."
  )
  parser.add_argument(
    "--out-dir", type=Path, default=Path("outputs/sysid_sim_validation")
  )
  args = parser.parse_args()
  rep = run_l1_blind_validation(args.out_dir)
  print(json.dumps(rep, indent=2))
  if not rep["all_passed"]:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
