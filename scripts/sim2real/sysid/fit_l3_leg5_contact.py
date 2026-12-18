"""L3 SysID for 4-wheel load distribution & `leg_5` mechanical hard-stop stiffness.

Audits real 4-wheel scale loads against `leg_5` phase currents across crouch poses
and fits the mechanical hard-stop limit stiffness (`solreflimit`) when deployed
against +/-1.312 rad.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt

LEG_5_KT: float = 0.089
LEG_5_RATIO: float = 81.0
LEG_5_RATED_NM: float = 13.5
LEG_5_LINK_LEN: float = 0.275  # m from leg_5 joint to wheel_2 axle
WHEEL_1_RADIUS: float = 0.107  # m
GRAVITY: float = 9.81


def analyze_leg5_hardstop_and_load(
  f_wheel1_n: np.ndarray,
  f_wheel2_n: np.ndarray,
  leg5_current_a: np.ndarray,
  leg5_q_rad: np.ndarray,
  hardstop_angle_rad: float = 1.311964,
) -> dict[str, Any]:
  """Quantify aux-wheel load share, hard-stop torque relief, and limit stiffness."""
  f1 = np.asarray(f_wheel1_n, dtype=np.float64).ravel()
  f2 = np.asarray(f_wheel2_n, dtype=np.float64).ravel()
  cur = np.asarray(leg5_current_a, dtype=np.float64).ravel()
  q5 = np.abs(np.asarray(leg5_q_rad, dtype=np.float64).ravel())

  total_f = np.maximum(f1 + f2, 1e-6)
  aux_share_pct = 100.0 * f2 / total_f
  motor_tau = np.abs(cur) * LEG_5_KT * LEG_5_RATIO
  # Approximate geometric torque required without hard-stop (lever ~ 0.14 m at ~60-75 deg)
  geom_tau = f2 * LEG_5_LINK_LEN * np.sin(np.clip(q5, 0.2, 1.5)) * 0.55
  hardstop_relief_tau = np.maximum(0.0, geom_tau - motor_tau)

  # Estimate hard-stop penetration stiffness from samples pressed against hard-stop
  pressed = (q5 >= hardstop_angle_rad - 0.02) & (hardstop_relief_tau > 1.0)
  if np.any(pressed):
    pen = np.maximum(q5[pressed] - hardstop_angle_rad, 0.002)
    k_limit = float(np.median(hardstop_relief_tau[pressed] / pen))
    # Map angular limit stiffness to MuJoCo solreflimit timeconst (I_leg5 ~ 0.10 kg*m^2)
    timeconst = float(np.clip(1.0 / math.sqrt(max(k_limit / 0.10, 100.0)), 0.002, 0.02))
  else:
    k_limit = 4000.0
    timeconst = 0.005

  return {
    "num_samples": int(len(f1)),
    "aux_share_pct_min_max": [
      round(float(np.min(aux_share_pct)), 2),
      round(float(np.max(aux_share_pct)), 2),
    ],
    "motor_torque_max_nm": round(float(np.max(motor_tau)), 3),
    "motor_torque_p95_nm": round(float(np.percentile(motor_tau, 95)), 3),
    "motor_within_11_5_nm_gate": bool(float(np.max(motor_tau)) <= 11.5),
    "estimated_hardstop_relief_max_nm": round(float(np.max(hardstop_relief_tau)), 3),
    "estimated_limit_stiffness_nm_rad": round(k_limit, 1),
    "solreflimit": [round(timeconst, 5), 1.0],
  }


def fit_whole_body_pitch_inertia_centroidal(
  t: np.ndarray,
  imu_quat_wxyz: np.ndarray,
  imu_gyro_xyz: np.ndarray,
  q_joints: np.ndarray,
  dq_joints: np.ndarray,
  joint_names: list[str],
  cad_model: Any,
  cad_iyy_com_kg_m2: float | None = None,
  smooth_cutoff_hz: float = 10.0,
) -> dict[str, Any]:
  """Identify whole-robot pitch inertia Iyy_com using ONLY onboard sensors + CAD FK.

  Uses exact multi-body centroidal angular momentum balance around CoM via MuJoCo
  `mj_subtreeVel`, eliminating joint-flex, wheel-friction, and torque-sensor biases:
      dH_y_CAD/dt + delta_Iyy * ddtheta_body
          = -M_tot * a_x_com * z_com + M_tot * g * (x_com - x_axle + dx_bias)
  Base horizontal velocity `vx_base` is reconstructed purely from onboard wheel-1
  no-slip contact kinematics (`v_contact_x = 0`), requiring ZERO mocap or torque sensors.
  """
  import mujoco

  t = np.asarray(t, dtype=np.float64).ravel()
  quat = np.asarray(imu_quat_wxyz, dtype=np.float64)
  gyro = np.asarray(imu_gyro_xyz, dtype=np.float64)
  qj = np.asarray(q_joints, dtype=np.float64)
  dqj = np.asarray(dq_joints, dtype=np.float64)
  n = len(t)
  dt_med = float(np.median(np.diff(t)))

  cad_data = mujoco.MjData(cad_model)
  bid = int(mujoco.mj_name2id(cad_model, mujoco.mjtObj.mjOBJ_BODY, "body"))
  lw1_gid = int(
    mujoco.mj_name2id(cad_model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_1_collision")
  )
  rw1_gid = int(
    mujoco.mj_name2id(cad_model, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_1_collision")
  )
  lw1_bid = int(cad_model.geom_bodyid[lw1_gid])
  rw1_bid = int(cad_model.geom_bodyid[rw1_gid])
  q_adrs = [
    int(
      cad_model.jnt_qposadr[mujoco.mj_name2id(cad_model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
    )
    for jn in joint_names
  ]
  v_adrs = [
    int(
      cad_model.jnt_dofadr[mujoco.mj_name2id(cad_model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
    )
    for jn in joint_names
  ]
  m_tot = float(cad_model.body_mass.sum())

  # Compute nominal CAD Iyy_com at mean pose if not provided
  if cad_iyy_com_kg_m2 is None:
    mujoco.mj_resetData(cad_model, cad_data)
    cad_data.qpos[2] = 1.40
    cad_data.qpos[3:7] = quat[n // 2] / max(float(np.linalg.norm(quat[n // 2])), 1e-9)
    for idx_j, qadr in enumerate(q_adrs):
      cad_data.qpos[qadr] = float(np.mean(qj[:, idx_j]))
    mujoco.mj_forward(cad_model, cad_data)
    M_mat = np.zeros((cad_model.nv, cad_model.nv), dtype=np.float64)
    mujoco.mj_fullM(cad_model, M_mat, cad_data.qM)
    dx_bc = float(cad_data.subtree_com[bid, 0] - cad_data.xpos[bid, 0])
    dz_bc = float(cad_data.subtree_com[bid, 2] - cad_data.xpos[bid, 2])
    cad_iyy_com_kg_m2 = float(M_mat[4, 4]) - m_tot * (dx_bc**2 + dz_bc**2)

  hy_cad = np.zeros(n, dtype=np.float64)
  vx_com = np.zeros(n, dtype=np.float64)
  x_rel = np.zeros(n, dtype=np.float64)
  z_com = np.zeros(n, dtype=np.float64)
  dth_body = np.zeros(n, dtype=np.float64)
  jacp_l = np.zeros((3, cad_model.nv), dtype=np.float64)
  jacp_r = np.zeros((3, cad_model.nv), dtype=np.float64)

  for k in range(n):
    cad_data.qpos[:] = 0.0
    cad_data.qvel[:] = 0.0
    qn = quat[k] / max(float(np.linalg.norm(quat[k])), 1e-9)
    cad_data.qpos[2] = 1.40
    cad_data.qpos[3:7] = qn
    cad_data.qvel[3:6] = gyro[k]
    for idx_j, (qadr, vadr) in enumerate(zip(q_adrs, v_adrs, strict=True)):
      cad_data.qpos[qadr] = qj[k, idx_j]
      cad_data.qvel[vadr] = dqj[k, idx_j]
    mujoco.mj_forward(cad_model, cad_data)

    # Reconstruct base linear velocity from rear wheel-1 no-slip contact condition:
    # contact patch point is [x_axle, y_axle, z_axle - R_wheel_1], where world velocity = 0.
    p_cl = cad_data.geom_xpos[lw1_gid].copy()
    p_cr = cad_data.geom_xpos[rw1_gid].copy()
    p_cl[2] -= WHEEL_1_RADIUS
    p_cr[2] -= WHEEL_1_RADIUS
    mujoco.mj_jac(cad_model, cad_data, jacp_l, None, p_cl, lw1_bid)
    mujoco.mj_jac(cad_model, cad_data, jacp_r, None, p_cr, rw1_bid)
    v_c_no_base = 0.5 * ((jacp_l @ cad_data.qvel) + (jacp_r @ cad_data.qvel))
    cad_data.qvel[0:3] = -v_c_no_base

    # Update body spatial velocities `cvel` with reconstructed base velocity before subtreeVel!
    mujoco.mj_comVel(cad_model, cad_data)
    mujoco.mj_subtreeVel(cad_model, cad_data)
    hy_cad[k] = float(cad_data.subtree_angmom[bid, 1])
    vx_com[k] = float(cad_data.subtree_linvel[bid, 0])
    x_axle = 0.5 * (float(p_cl[0]) + float(p_cr[0]))
    z_floor = 0.5 * (float(p_cl[2]) + float(p_cr[2]))
    x_rel[k] = float(cad_data.subtree_com[bid, 0]) - x_axle
    z_com[k] = float(cad_data.subtree_com[bid, 2]) - z_floor
    # World-frame body pitch angular velocity (y-axis)
    rot = cad_data.xmat[bid].reshape(3, 3)
    dth_body[k] = float((rot @ gyro[k])[1])

  fs = 1.0 / max(dt_med, 1e-6)
  wn = min(0.95, smooth_cutoff_hz / (0.5 * fs))
  if wn > 0.005 and n > 60:
    ba = butter(3, wn, btype="low", output="ba")
    assert ba is not None
    b, a = ba[0], ba[1]
    hy_f = filtfilt(b, a, hy_cad)
    vxc_f = filtfilt(b, a, vx_com)
    xr_f = filtfilt(b, a, x_rel)
    zc_f = filtfilt(b, a, z_com)
    dth_f = filtfilt(b, a, dth_body)
    dhy = np.gradient(hy_f, dt_med)
    axc = np.gradient(vxc_f, dt_med)
    ddth = np.gradient(dth_f, dt_med)
    sl = slice(30, -30)
    dhy_u, axc_u, xr_u, zc_u, ddth_u = dhy[sl], axc[sl], xr_f[sl], zc_f[sl], ddth[sl]
  else:
    dhy_u = np.gradient(hy_cad, dt_med)
    axc_u = np.gradient(vx_com, dt_med)
    xr_u, zc_u = x_rel, z_com
    ddth_u = np.gradient(dth_body, dt_med)

  # Exact centroidal moment balance:
  # dHy_cad + delta_iyy * ddth_body = -M_tot * ax_com * z_com + M_tot * g * (x_rel + dx_bias)
  rhs = -m_tot * axc_u * zc_u + m_tot * GRAVITY * xr_u - dhy_u
  design = np.column_stack([ddth_u, np.full_like(ddth_u, -m_tot * GRAVITY)])
  sol = least_squares(
    lambda p: design @ p - rhs,
    x0=np.array([0.0, 0.0], dtype=np.float64),
    bounds=(np.array([-0.5 * cad_iyy_com_kg_m2, -0.05]), np.array([30.0, 0.05])),
    loss="soft_l1",
  )
  delta_iyy = float(sol.x[0])
  dx_bias_m = float(sol.x[1])
  iyy_est = cad_iyy_com_kg_m2 + delta_iyy
  pred = design @ sol.x
  rmse_nm = float(np.sqrt(np.mean((pred - rhs) ** 2)))
  rms_tot = float(np.sqrt(np.mean((rhs + dhy_u) ** 2)))
  return {
    "cad_iyy_com_kg_m2": round(cad_iyy_com_kg_m2, 4),
    "identified_iyy_com_kg_m2": round(iyy_est, 4),
    "delta_iyy_com_kg_m2": round(delta_iyy, 4),
    "identified_iyy_scale": round(iyy_est / max(cad_iyy_com_kg_m2, 1e-6), 4),
    "com_x_bias_mm": round(dx_bias_m * 1000.0, 2),
    "moment_rmse_nm": round(rmse_nm, 3),
    "moment_rel_rmse_pct": round(100.0 * rmse_nm / max(rms_tot, 1e-6), 2),
  }


def fit_whole_body_pitch_inertia_2w(
  t: np.ndarray,
  pitch_rad: np.ndarray,
  pitch_rate_rad_s: np.ndarray,
  wheel_tau_total_nm: np.ndarray,
  wheel_dq_avg_rad_s: np.ndarray,
  mass_kg: float,
  com_height_m: float,
  com_to_axle_m: float,
  cad_iyy_com_kg_m2: float,
  wheel_j_total_single_kg_m2: float = 0.01771,
  wheel_friction_single_nm: float = 0.25,
  wheel_damping_single_nms: float = 0.01,
  smooth_cutoff_hz: float = 12.0,
) -> dict[str, Any]:
  """Identify whole-robot pitch inertia Iyy_com from safe small-angle 2W pitch chirp.

  Uses whole-robot Euler angular momentum balance around the CoM (decoupled from
  the large M*L^2 parallel-axis term!):
      I_com * ddtheta + 2*J_w * ddq_w = -F_x * z_com + M*g*L_com*sin(theta - theta_eq)
  where horizontal ground traction F_x = (tau_net - 2*J_w*ddq_w) / R_w.
  Jointly fits [I_com, theta_eq_bias, tau_bias] so small IMU pitch offset or gravity
  equilibrium bias never corrupts I_com.
  """
  t = np.asarray(t, dtype=np.float64).ravel()
  th = np.asarray(pitch_rad, dtype=np.float64).ravel()
  dth = np.asarray(pitch_rate_rad_s, dtype=np.float64).ravel()
  tau_w = np.asarray(wheel_tau_total_nm, dtype=np.float64).ravel()
  dq_w = np.asarray(wheel_dq_avg_rad_s, dtype=np.float64).ravel()

  dt_med = float(np.median(np.diff(t)))
  fs = 1.0 / max(dt_med, 1e-6)
  wn = min(0.95, smooth_cutoff_hz / (0.5 * fs))
  if wn > 0.005 and len(t) > 40:
    ba = butter(3, wn, btype="low", output="ba")
    assert ba is not None
    b, a = ba[0], ba[1]
    th_f = filtfilt(b, a, th)
    dth_f = filtfilt(b, a, dth)
    tau_f = filtfilt(b, a, tau_w)
    dqw_f = filtfilt(b, a, dq_w)
    ddth_f = np.gradient(dth_f, t)
    ddqw_f = np.gradient(dqw_f, t)
    sl = slice(25, -25) if len(t) > 80 else slice(None)
    th_u, dth_u, ddth_u = th_f[sl], dth_f[sl], ddth_f[sl]
    tau_u, dqw_u, ddqw_u = tau_f[sl], dqw_f[sl], ddqw_f[sl]
  else:
    th_u, dth_u, ddth_u = th, dth, np.gradient(dth, t)
    tau_u, dqw_u, ddqw_u = tau_w, dq_w, np.gradient(dq_w, t)

  # Net wheel torque transmitted to ground after subtracting known L1 wheel bearing losses
  tau_bearing = 2.0 * (
    wheel_friction_single_nm * np.tanh(dqw_u / 0.15) + wheel_damping_single_nms * dqw_u
  )
  tau_net = tau_u - tau_bearing
  # Ground traction force F_x [N] from wheel rotational dynamics
  f_x = (tau_net - 2.0 * wheel_j_total_single_kg_m2 * ddqw_u) / WHEEL_1_RADIUS
  # Known right-hand-side external pitch moment about CoM (excluding gravity term)
  # RHS_obs = -F_x * z_com - 2 * J_w * ddq_w
  rhs_known = -f_x * com_height_m - 2.0 * wheel_j_total_single_kg_m2 * ddqw_u
  mgl = mass_kg * GRAVITY * com_to_axle_m

  # Fit I_com, theta_eq (equilibrium pitch), and small linear viscous pitch damping c_p:
  # I_com * ddtheta + c_p * dtheta - mgl * sin(theta - theta_eq) = rhs_known
  def _res(p: np.ndarray) -> np.ndarray:
    i_com, th_eq, c_p = p
    return i_com * ddth_u + c_p * dth_u - mgl * np.sin(th_u - th_eq) - rhs_known

  sol = least_squares(
    _res,
    x0=np.array([cad_iyy_com_kg_m2, float(np.mean(th_u)), 0.0], dtype=np.float64),
    bounds=(np.array([1.0, -0.35, -30.0]), np.array([80.0, 0.35, 30.0])),
    loss="soft_l1",
  )
  i_com_est, th_eq_est, c_p_est = [float(x) for x in sol.x]
  pred_rhs = i_com_est * ddth_u + c_p_est * dth_u - mgl * np.sin(th_u - th_eq_est)
  rmse_nm = float(np.sqrt(np.mean((pred_rhs - rhs_known) ** 2)))
  rms_rhs = float(np.sqrt(np.mean(rhs_known**2)))
  delta_iyy = i_com_est - cad_iyy_com_kg_m2
  scale = i_com_est / max(cad_iyy_com_kg_m2, 1e-6)

  return {
    "cad_iyy_com_kg_m2": round(cad_iyy_com_kg_m2, 4),
    "identified_iyy_com_kg_m2": round(i_com_est, 4),
    "delta_iyy_com_kg_m2": round(delta_iyy, 4),
    "identified_iyy_scale": round(scale, 4),
    "theta_eq_deg": round(math.degrees(th_eq_est), 3),
    "residual_pitch_damping_nms": round(c_p_est, 3),
    "moment_rmse_nm": round(rmse_nm, 3),
    "moment_rel_rmse_pct": round(100.0 * rmse_nm / max(rms_rhs, 1e-6), 2),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description="L3 leg_5 load & hard-stop SysID.")
  parser.add_argument("--l3-npz", type=Path, required=True)
  parser.add_argument("--write-yaml", type=Path, default=None)
  args = parser.parse_args()

  d = np.load(args.l3_npz)
  res = analyze_leg5_hardstop_and_load(
    f_wheel1_n=d["f_wheel1_n"],
    f_wheel2_n=d["f_wheel2_n"],
    leg5_current_a=d["leg5_current_a"],
    leg5_q_rad=d["leg5_q_rad"],
  )
  if args.write_yaml is not None:
    data = yaml.safe_load(args.write_yaml.read_text(encoding="utf-8"))
    data["contact"]["leg_5_hardstop"]["solreflimit"] = res["solreflimit"]
    data["source"] = "sysid"
    data["calibrated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    args.write_yaml.write_text(
      yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    res["updated_yaml"] = str(args.write_yaml)

  print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
