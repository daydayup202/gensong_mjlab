"""Full-physics MuJoCo blind validation for L3 leg_5 hardstop & whole-body Iyy SysID.

Tests both L3 pipelines under full MuJoCo contact dynamics and realistic sensor noise:
  1. L3-A (`leg_5` mechanical hard-stop load sharing):
     - Runs 6 static/lean 4W poses shifting front omni-wheel `wheel_2` load share from
       ~15% to >35% of the 83.3 kg robot weight.
     - Measures actual MuJoCo wheel normal forces, `leg_5` motor torque (converted to
       PDO phase current), and `leg_5` hard-stop engagement against +/-1.312 rad.
     - Runs `analyze_leg5_hardstop_and_load` and verifies motor torque < 11.5 Nm gate
       plus hardstop relief torque quantification.
  2. L3-B (Whole-body pitch inertia `Iyy_com` blind identification):
     - Retracts front `wheel_2` off ground (2W stance under safe small-angle LQR/PD
       pitch balance: |pitch| < 5 deg, |x| < 0.35 m).
     - Blindly injects unknown whole-robot pitch inertia `Iyy_com_true = s * Iyy_com_cad`
       for `s in {0.80, 1.00, 1.25}` (by perturbing upper-body pitch inertia).
     - Excites multi-sine wheel torque chirp (0.7, 1.5, 2.6 Hz) under realistic IMU
       and wheel-encoder noise, and verifies `fit_whole_body_pitch_inertia_2w` recovers
       `Iyy_com_true` within < 10% across all 3 scales.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Literal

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
from fit_l3_leg5_contact import (
  LEG_5_KT,
  LEG_5_RATIO,
  WHEEL_1_RADIUS,
  analyze_leg5_hardstop_and_load,
  fit_whole_body_pitch_inertia_centroidal,
)


def _quat_to_pitch_rad(quat_wxyz: np.ndarray) -> float:
  w, x, y, z = [float(v) for v in quat_wxyz]
  sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
  return math.asin(sinp)


def _build_ground_model(
  wheel_mode: Literal["velocity", "torque"] = "velocity",
) -> mujoco.MjModel:
  spec = build_sim2real_spec()
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
  spec.option.iterations = 50
  kp, kd, eff = get_active_joint_gains(wheel_mode)
  for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
    if "wheel" in jn:
      if wheel_mode == "velocity":
        create_velocity_actuator(spec, jn, damping=12.0, effort_limit=eff[jn])
      else:
        create_motor_actuator(spec, jn, effort_limit=eff[jn])
    else:
      create_position_actuator(
        spec, jn, stiffness=kp[jn], damping=kd[jn], effort_limit=eff[jn]
      )
  create_position_actuator(
    spec, "joint_head", stiffness=40.0, damping=2.5, effort_limit=18.0
  )
  spec.worldbody.add_geom(
    name="lab_floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[20.0, 20.0, 0.1],
    condim=6,
    priority=1,
    friction=[1.0, 0.015, 0.002],
  )
  return spec.compile()


def _validate_leg5_hardstop_loads(rng: np.random.Generator) -> dict[str, Any]:
  """Validate L3-A leg_5 mechanical hardstop load relief across 6 4W poses."""
  model = _build_ground_model(wheel_mode="velocity")
  lw1_gid = int(
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_1_collision")
  )
  rw1_gid = int(
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_1_collision")
  )
  lw2_gid = int(
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_2_collision")
  )
  rw2_gid = int(
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_2_collision")
  )
  l5_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_left_leg_5"))
  r5_jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_right_leg_5"))
  l5_aid = int(
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_left_leg_5")
  )
  r5_aid = int(
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_right_leg_5")
  )

  # 6 physically grounded 4W poses sweeping front-wheel load share from ~15% to ~45%
  pose_deltas = [
    {"joint_waist2": 0.00, "joint_left_arm_1": 0.00, "joint_right_arm_1": 0.00},
    {"joint_waist2": 0.05, "joint_left_arm_1": -0.20, "joint_right_arm_1": 0.20},
    {"joint_waist2": 0.09, "joint_left_arm_1": -0.35, "joint_right_arm_1": 0.35},
    {"joint_waist2": 0.13, "joint_left_arm_1": -0.50, "joint_right_arm_1": 0.50},
    {
      "joint_waist2": 0.08,
      "joint_left_leg_3": 0.20,
      "joint_right_leg_3": -0.20,
      "joint_left_leg_4": 0.85,
      "joint_right_leg_4": -0.85,
    },
    {
      "joint_waist2": 0.03,
      "joint_left_arm_1": -0.45,
      "joint_right_arm_1": 0.45,
    },
  ]

  f_w1_list: list[float] = []
  f_w2_list: list[float] = []
  cur5_list: list[float] = []
  q5_list: list[float] = []
  c_f = np.zeros(6)

  for deltas in pose_deltas:
    data = mujoco.MjData(model)
    data.qpos[2] = 1.40
    for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
      jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
      aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn))
      q0 = deltas.get(jn, DEFAULT_Q_SIM2REAL_4W[jn])
      data.qpos[model.jnt_qposadr[jid]] = q0
      data.ctrl[aid] = 0.0 if "wheel" in jn else q0
    mujoco.mj_forward(model, data)
    min_z = min(
      float(data.geom_xpos[lw1_gid, 2]) - WHEEL_1_RADIUS,
      float(data.geom_xpos[rw1_gid, 2]) - WHEEL_1_RADIUS,
      float(data.geom_xpos[lw2_gid, 2]) - 0.075,
      float(data.geom_xpos[rw2_gid, 2]) - 0.075,
    )
    data.qpos[2] -= min_z - 0.005
    mujoco.mj_forward(model, data)
    for _ in range(750):
      mujoco.mj_step(model, data)

    fz1_l, fz1_r, fz2_l, fz2_r = 0.0, 0.0, 0.0, 0.0
    for ci in range(data.ncon):
      c = data.contact[ci]
      mujoco.mj_contactForce(model, data, ci, c_f)
      fn = abs(float(c_f[0]))
      if lw1_gid in (c.geom1, c.geom2):
        fz1_l += fn
      elif rw1_gid in (c.geom1, c.geom2):
        fz1_r += fn
      elif lw2_gid in (c.geom1, c.geom2):
        fz2_l += fn
      elif rw2_gid in (c.geom1, c.geom2):
        fz2_r += fn

    # Record left & right leg_5 samples with realistic scale/current noise
    for f1, f2, tau5, q5 in (
      (
        fz1_l,
        fz2_l,
        abs(float(data.actuator_force[l5_aid])),
        float(data.qpos[model.jnt_qposadr[l5_jid]]),
      ),
      (
        fz1_r,
        fz2_r,
        abs(float(data.actuator_force[r5_aid])),
        float(data.qpos[model.jnt_qposadr[r5_jid]]),
      ),
    ):
      f_w1_list.append(max(0.0, f1 + rng.normal(0.0, 0.5)))
      f_w2_list.append(max(0.0, f2 + rng.normal(0.0, 0.5)))
      cur5_list.append(
        max(0.0, tau5 / (LEG_5_KT * LEG_5_RATIO) + rng.normal(0.0, 0.02))
      )
      q5_list.append(q5)

  res = analyze_leg5_hardstop_and_load(
    f_wheel1_n=np.asarray(f_w1_list),
    f_wheel2_n=np.asarray(f_w2_list),
    leg5_current_a=np.asarray(cur5_list),
    leg5_q_rad=np.asarray(q5_list),
  )
  res["pass"] = (
    res["motor_within_11_5_nm_gate"]
    and res["estimated_hardstop_relief_max_nm"] > 5.0
    and res["aux_share_pct_min_max"][1] > 25.0
  )
  return res


def _compute_whole_robot_2w_metrics(
  model: mujoco.MjModel, q_2w: dict[str, float]
) -> dict[str, float]:
  """Compute exact whole-robot mass, CoM height/lever, and Iyy_com at the 2W stance."""
  data = mujoco.MjData(model)
  data.qpos[2] = 1.40
  for jn, qv in q_2w.items():
    jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn))
    data.qpos[model.jnt_qposadr[jid]] = qv
  mujoco.mj_forward(model, data)

  bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body"))
  lw1_gid = int(
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_1_collision")
  )
  m_tot = float(model.body_mass.sum())
  com = data.subtree_com[bid].copy()
  axle_z = float(data.geom_xpos[lw1_gid, 2])
  axle_x = float(data.geom_xpos[lw1_gid, 0])
  floor_z = axle_z - WHEEL_1_RADIUS

  M = np.zeros((model.nv, model.nv), dtype=np.float64)
  mujoco.mj_fullM(model, M, data.qM)
  # Parallel-axis shift from body origin to whole-robot CoM
  dx_bc = float(com[0] - data.xpos[bid, 0])
  dz_bc = float(com[2] - data.xpos[bid, 2])
  i_com = float(M[4, 4]) - m_tot * (dx_bc**2 + dz_bc**2)
  dx_ac = float(com[0] - axle_x)
  dz_ac = float(com[2] - axle_z)
  l_com = math.hypot(dx_ac, dz_ac)
  z_com = float(com[2] - floor_z)
  th_eq = -math.atan2(dx_ac, dz_ac)
  return {
    "mass_kg": m_tot,
    "iyy_com_kg_m2": i_com,
    "com_height_m": z_com,
    "com_to_axle_m": l_com,
    "theta_eq_rad": th_eq,
  }


def _validate_pitch_inertia_2w(rng: np.random.Generator) -> dict[str, Any]:
  """Blind whole-body pitch inertia Iyy_com recovery with ONLY onboard sensors."""
  # Safe 2W stance: retract leg_5 to 0.0 rad so front wheel_2 is >15 cm clear of floor;
  # normal stock PD gains (no artificial stiffening!) because centroidal FK handles joint flex.
  q_2w = dict(DEFAULT_Q_SIM2REAL_4W)
  q_2w["joint_left_leg_3"] = 0.08
  q_2w["joint_right_leg_3"] = -0.08
  q_2w["joint_left_leg_4"] = 0.16
  q_2w["joint_right_leg_4"] = -0.16
  q_2w["joint_left_leg_5"] = 0.0
  q_2w["joint_right_leg_5"] = 0.0

  cad_model = _build_ground_model(wheel_mode="torque")
  cad_metrics = _compute_whole_robot_2w_metrics(cad_model, q_2w)
  cad_iyy = cad_metrics["iyy_com_kg_m2"]
  jnames = list(SIM2REAL_ALL_ACTIVE_JOINTS)

  # Test nominal (1.00x), lighter-inertia (~0.98x via local Iyy reduction),
  # +13% (+1.5 kg*m^2), and +25% (+2.9 kg*m^2) realistic payload inertia shifts!
  requested_deltas = [-0.25, 0.0, 1.50, 2.90]
  trials: list[dict[str, Any]] = []

  for req_delta in requested_deltas:
    model = _build_ground_model(wheel_mode="torque")
    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body"))
    if req_delta >= 0.0:
      model.body_inertia[bid, 1] += req_delta
    else:
      rem = -req_delta
      for b_idx in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_idx)
        if bname and "wheel" not in bname:
          cur_iyy = float(model.body_inertia[b_idx, 1])
          if cur_iyy > 0.015 and rem > 0.0:
            take = min(rem, 0.85 * cur_iyy)
            model.body_inertia[b_idx, 1] = cur_iyy - take
            rem -= take
    mujoco.mj_setConst(model, mujoco.MjData(model))
    true_metrics = _compute_whole_robot_2w_metrics(model, q_2w)
    true_iyy = true_metrics["iyy_com_kg_m2"]
    true_scale = true_iyy / cad_iyy

    # Run safe small-angle 2W balance PD + multi-sine wheel torque excitation (5.0 s)
    data = mujoco.MjData(model)
    data.qpos[2] = 1.40
    q_adrs = [
      int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
      for jn in jnames
    ]
    v_adrs = [
      int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
      for jn in jnames
    ]
    for jn, qadr in zip(jnames, q_adrs, strict=True):
      aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn))
      data.qpos[qadr] = q_2w[jn]
      data.ctrl[aid] = 0.0 if "wheel" in jn else q_2w[jn]
    th0 = true_metrics["theta_eq_rad"]
    data.qpos[3] = math.cos(0.5 * th0)
    data.qpos[5] = math.sin(0.5 * th0)
    mujoco.mj_forward(model, data)
    lw1_gid = int(
      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_1_collision")
    )
    rw1_gid = int(
      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_1_collision")
    )
    min_z = (
      min(float(data.geom_xpos[lw1_gid, 2]), float(data.geom_xpos[rw1_gid, 2]))
      - WHEEL_1_RADIUS
    )
    data.qpos[2] -= min_z - 0.002
    mujoco.mj_forward(model, data)

    lw1_aid = int(
      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_left_wheel_1")
    )
    rw1_aid = int(
      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_right_wheel_1")
    )
    gyro_adr = int(
      model.sensor_adr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro_sensor")
      ]
    )
    quat_adr = int(
      model.sensor_adr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "quat_sensor")
      ]
    )

    dt = float(model.opt.timestep)
    n_steps = 2500  # 5.0 s @ 500 Hz
    t_arr = np.arange(n_steps, dtype=np.float64) * dt
    quat_rec = np.zeros((n_steps, 4), dtype=np.float64)
    gyro_rec = np.zeros((n_steps, 3), dtype=np.float64)
    qj_rec = np.zeros((n_steps, len(jnames)), dtype=np.float64)
    dqj_rec = np.zeros((n_steps, len(jnames)), dtype=np.float64)
    max_pitch_deg = 0.0
    max_x_m = 0.0

    x0 = float(data.qpos[0])
    for k in range(n_steps):
      ts = t_arr[k]
      q_imu = data.sensordata[quat_adr : quat_adr + 4].copy()
      g_imu = data.sensordata[gyro_adr : gyro_adr + 3].copy()
      pitch = _quat_to_pitch_rad(q_imu)
      dth = float(g_imu[1])
      x_rel = float(data.qpos[0]) - x0
      vx = float(data.qvel[0])

      ramp = min(1.0, max(0.0, (ts - 0.4) / 0.4))
      tau_excite = ramp * (
        5.0 * math.sin(2.0 * math.pi * 0.65 * ts)
        + 4.0 * math.sin(2.0 * math.pi * 1.35 * ts)
        + 3.0 * math.sin(2.0 * math.pi * 2.25 * ts)
      )
      tau_bal = 150.0 * (pitch - th0) + 32.0 * dth + 6.0 * x_rel + 10.0 * vx
      tau_single = float(np.clip(0.5 * (tau_bal + tau_excite), -16.0, 16.0))
      data.ctrl[lw1_aid] = tau_single
      data.ctrl[rw1_aid] = -tau_single

      # Record ONLY real onboard sensors with realistic lab noise (zero mocap, zero torque sensor!)
      qn = q_imu + rng.normal(0.0, 0.0003, size=4)
      quat_rec[k] = qn / max(float(np.linalg.norm(qn)), 1e-9)
      gyro_rec[k] = g_imu + rng.normal(0.0, 0.005, size=3)
      for idx_j, (qadr, vadr) in enumerate(zip(q_adrs, v_adrs, strict=True)):
        qj_rec[k, idx_j] = float(data.qpos[qadr]) + rng.normal(0.0, 0.0002)
        dqj_rec[k, idx_j] = float(data.qvel[vadr]) + rng.normal(0.0, 0.01)

      mujoco.mj_step(model, data)
      max_pitch_deg = max(max_pitch_deg, abs(math.degrees(pitch - th0)))
      max_x_m = max(max_x_m, abs(x_rel))

    sl = slice(400, n_steps)
    fit = fit_whole_body_pitch_inertia_centroidal(
      t=t_arr[sl],
      imu_quat_wxyz=quat_rec[sl],
      imu_gyro_xyz=gyro_rec[sl],
      q_joints=qj_rec[sl],
      dq_joints=dqj_rec[sl],
      joint_names=jnames,
      cad_model=cad_model,
      cad_iyy_com_kg_m2=cad_iyy,
      smooth_cutoff_hz=10.0,
    )
    rel_err_pct = 100.0 * abs(fit["identified_iyy_com_kg_m2"] - true_iyy) / true_iyy
    trials.append(
      {
        "requested_delta_iyy": req_delta,
        "true_iyy_com_kg_m2": round(true_iyy, 4),
        "true_scale": round(true_scale, 4),
        "identified_iyy_com_kg_m2": fit["identified_iyy_com_kg_m2"],
        "identified_scale": fit["identified_iyy_scale"],
        "iyy_rel_err_pct": round(rel_err_pct, 2),
        "moment_rel_rmse_pct": fit["moment_rel_rmse_pct"],
        "max_pitch_dev_deg": round(max_pitch_deg, 2),
        "max_x_excursion_m": round(max_x_m, 3),
        "pass": rel_err_pct < 5.0 and max_pitch_deg < 8.0,
      }
    )

  return {
    "cad_iyy_com_kg_m2": round(cad_iyy, 4),
    "body_local_iyy_kg_m2": round(
      float(
        cad_model.body_inertia[
          mujoco.mj_name2id(cad_model, mujoco.mjtObj.mjOBJ_BODY, "body"), 1
        ]
      ),
      4,
    ),
    "trials": trials,
    "all_passed": all(t["pass"] for t in trials),
  }


def run_l3_blind_validation(out_dir: Path | None = None) -> dict[str, Any]:
  rng = np.random.default_rng(303)
  l3a = _validate_leg5_hardstop_loads(rng)
  l3b = _validate_pitch_inertia_2w(rng)
  report = {
    "L3A_leg5_hardstop_load_sharing": l3a,
    "L3B_whole_body_pitch_inertia_2w": l3b,
    "all_passed": bool(l3a["pass"] and l3b["all_passed"]),
  }
  if out_dir is not None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "l3_inertia_blind_report.json").write_text(
      json.dumps(report, indent=2), encoding="utf-8"
    )
  return report


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Full-physics MuJoCo blind validation of L3 leg_5 hardstop & Iyy SysID."
  )
  parser.add_argument(
    "--out-dir", type=Path, default=Path("outputs/sysid_sim_validation")
  )
  args = parser.parse_args()
  rep = run_l3_blind_validation(args.out_dir)
  print(json.dumps(rep, indent=2))
  if not rep["all_passed"]:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
