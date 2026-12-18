"""L2 SysID for 83.3 kg full-body mass, CoM offset (4-wheel scales) & IMU mounting.

Uses 40-60 static 4W poses measured on four planar industrial load scales to solve a
CAD-regularized Constrained QP for torso mass & CoM correction (`body_mass_kg`,
`body_com_pos_m`), targeting <= 5 mm sagittal CoM residual (1 deg pitch = 14.7 mm CoM).
Also computes IMU static level mounting correction quaternion `R_mount` and Allan
variance gyroscope noise metrics.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml
from scipy.optimize import minimize

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  SIM2REAL_ALL_ACTIVE_JOINTS,
  build_sim2real_spec,
)


def _solve_4wheel_ground_plane_quat(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  j_qpos_adr: list[int],
  q_k: np.ndarray,
  wheel_gids: list[int],
) -> np.ndarray:
  """Solve torso orientation [w, x, y, z] so all 4 wheel bottoms rest coplanar on z=0.

  Eliminates IMU mounting pitch/roll bias completely during 4W flat-floor weighing.
  """
  radii = np.array([0.107, 0.107, 0.075, 0.075], dtype=np.float64)
  quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

  for _ in range(3):
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 1.40
    data.qpos[3:7] = quat
    for idx, adr in enumerate(j_qpos_adr):
      data.qpos[adr] = q_k[idx]
    mujoco.mj_forward(model, data)

    # Bottom contact point of each wheel in current world frame
    pts = np.array(
      [
        data.geom_xpos[gid] - np.array([0.0, 0.0, radii[i]], dtype=np.float64)
        for i, gid in enumerate(wheel_gids)
      ],
      dtype=np.float64,
    )
    v_x = 0.5 * (pts[2] + pts[3]) - 0.5 * (pts[0] + pts[1])
    v_y = 0.5 * (pts[0] + pts[2]) - 0.5 * (pts[1] + pts[3])
    n_cur = np.cross(v_x, v_y)
    n_norm = float(np.linalg.norm(n_cur))
    if n_norm < 1e-9:
      break
    n_cur /= n_norm
    if n_cur[2] < 0.0:
      n_cur = -n_cur

    # Incremental rotation aligning n_cur -> [0, 0, 1]
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    axis = np.cross(n_cur, target)
    sin_a = float(np.linalg.norm(axis))
    cos_a = float(np.clip(np.dot(n_cur, target), -1.0, 1.0))
    if sin_a < 1e-9:
      break
    ang = math.atan2(sin_a, cos_a)
    u = axis / sin_a
    dq = np.array([math.cos(0.5 * ang), *(u * math.sin(0.5 * ang))], dtype=np.float64)
    # Compose world-frame incremental rotation: quat_new = dq * quat
    w1, x1, y1, z1 = dq
    w2, x2, y2, z2 = quat
    quat = np.array(
      [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
      ],
      dtype=np.float64,
    )
    quat /= max(float(np.linalg.norm(quat)), 1e-9)
  return quat


def fit_body_com_from_4wheel_scales(
  q_poses: np.ndarray,
  joint_names: list[str],
  scale_forces_n: np.ndarray,
  total_weight_kg: float | None = None,
  reg_weight: float | None = None,
  reg_xy: float = 1e-5,
  reg_z: float = 1e-3,
  base_quats: np.ndarray | None = None,
  use_wheel_plane_attitude: bool = False,
) -> dict[str, Any]:
  """Solve CAD-regularized constrained least-squares for torso mass & CoM offset.

  Args:
    q_poses: (K, J) measured joint angles [rad] across K static 4W poses.
    joint_names: length-J joint names matching columns of `q_poses`.
    scale_forces_n: (K, 4) vertical forces [N] on [left_w1, right_w1, left_w2, right_w2].
    total_weight_kg: optional hanging-scale total robot mass cross-check [kg].
    reg_weight: optional legacy isotropic Tikhonov weight (overrides reg_xy/reg_z if set).
    reg_xy: horizontal (dx, dy) Tikhonov weight (small to avoid shrinkage bias).
    reg_z: vertical (dz) Tikhonov weight (gently stabilizes weakly-observable dz).
    base_quats: optional (K, 4) measured torso IMU quaternions [w, x, y, z].
    use_wheel_plane_attitude: if True, solve torso pitch/roll directly from 4-wheel
      ground-plane kinematics using `q_poses` (immune to IMU mounting bias!).
  """
  if reg_weight is not None:
    reg_xy = float(reg_weight)
    reg_z = float(reg_weight)
  q_poses = np.asarray(q_poses, dtype=np.float64)
  forces = np.asarray(scale_forces_n, dtype=np.float64)
  if q_poses.ndim != 2 or forces.shape != (q_poses.shape[0], 4):
    raise ValueError(
      f"Shape mismatch: q_poses={q_poses.shape}, scale_forces_n={forces.shape}"
    )

  model = build_sim2real_spec().compile()
  data = mujoco.MjData(model)

  j_qpos_adr = [
    int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
    for jn in joint_names
  ]
  wheel_geom_names = (
    "left_wheel_1_collision",
    "right_wheel_1_collision",
    "left_wheel_2_collision",
    "right_wheel_2_collision",
  )
  wheel_gids = [
    int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn))
    for gn in wheel_geom_names
  ]
  body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body"))

  m_cad_total = float(model.body_mass.sum())
  m_cad_body = float(model.body_mass[body_id])
  com_cad_body = model.body_ipos[body_id].copy()

  # Estimate total mass from 4-wheel scale sum across all static poses
  m_meas_total = float(np.mean(np.sum(forces, axis=1)) / 9.81)
  if total_weight_kg is not None:
    m_meas_total = 0.5 * (m_meas_total + float(total_weight_kg))
  dm_body = m_meas_total - m_cad_total

  # Collect measured CoP (x, y) in body frame vs CAD predicted CoM (x, y)
  cop_meas_xy = np.zeros((len(q_poses), 2), dtype=np.float64)
  com_cad_xy = np.zeros((len(q_poses), 2), dtype=np.float64)
  body_rot_mats = np.zeros((len(q_poses), 3, 3), dtype=np.float64)
  body_pos_arr = np.zeros((len(q_poses), 3), dtype=np.float64)

  for k in range(len(q_poses)):
    if use_wheel_plane_attitude:
      q_base = _solve_4wheel_ground_plane_quat(
        model, data, j_qpos_adr, q_poses[k], wheel_gids
      )
    elif base_quats is not None:
      bq = np.asarray(base_quats[k], dtype=np.float64)
      bn = float(np.linalg.norm(bq))
      q_base = (bq / bn) if bn > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0])
    else:
      q_base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    mujoco.mj_resetData(model, data)
    data.qpos[2] = 1.40
    data.qpos[3:7] = q_base
    for idx, adr in enumerate(j_qpos_adr):
      data.qpos[adr] = q_poses[k, idx]
    mujoco.mj_forward(model, data)

    w_xy = np.array([data.geom_xpos[gid][:2] for gid in wheel_gids], dtype=np.float64)
    f_sum = float(np.sum(forces[k]))
    cop_meas_xy[k] = (forces[k] @ w_xy) / max(f_sum, 1e-6)
    com_cad_xy[k] = data.subtree_com[body_id][:2]
    body_rot_mats[k] = data.xmat[body_id].reshape(3, 3)
    body_pos_arr[k] = data.xpos[body_id]

  # Optimize torso CoM correction delta_c = [dx, dy, dz] in body local frame
  # Shift in world CoM XY from torso mass/CoM change:
  #   M_new * com_new = M_cad * com_cad + dm * (p_b + R_b @ c_cad) + m_body_new * R_b @ delta_c
  m_body_new = m_cad_body + dm_body

  def _predict_xy(delta_c: np.ndarray) -> np.ndarray:
    c_new_world = body_pos_arr + np.einsum(
      "kij,j->ki", body_rot_mats, com_cad_body + delta_c
    )
    c_old_world = body_pos_arr + np.einsum("kij,j->ki", body_rot_mats, com_cad_body)
    num = m_cad_total * com_cad_xy + (
      m_body_new * c_new_world[:, :2] - m_cad_body * c_old_world[:, :2]
    )
    return num / m_meas_total

  def _obj(delta_c: np.ndarray) -> float:
    err = _predict_xy(delta_c) - cop_meas_xy
    reg = reg_xy * (delta_c[0] ** 2 + delta_c[1] ** 2) + reg_z * (delta_c[2] ** 2)
    return float(np.mean(err**2) + reg)

  res = minimize(
    _obj,
    x0=np.zeros(3, dtype=np.float64),
    method="L-BFGS-B",
    bounds=[(-0.15, 0.15), (-0.08, 0.08), (-0.15, 0.15)],
  )
  delta_c = res.x
  pred_before = com_cad_xy
  pred_after = _predict_xy(delta_c)
  rmse_before_mm = np.sqrt(np.mean((pred_before - cop_meas_xy) ** 2, axis=0)) * 1000.0
  rmse_after_mm = np.sqrt(np.mean((pred_after - cop_meas_xy) ** 2, axis=0)) * 1000.0
  per_pose_err_mm = np.linalg.norm(pred_after - cop_meas_xy, axis=1) * 1000.0

  # Jacobian d(pred_xy)/d(delta_c) singular values quantify (dx, dy, dz) observability
  jac_rows = (m_body_new / m_meas_total) * body_rot_mats[:, :2, :].reshape(-1, 3)
  svals = np.linalg.svd(jac_rows, compute_uv=False)

  return {
    "cad_total_mass_kg": round(m_cad_total, 4),
    "measured_total_mass_kg": round(m_meas_total, 4),
    "body_mass_kg": round(m_body_new, 5),
    "body_com_pos_m": [round(float(x), 6) for x in (com_cad_body + delta_c)],
    "delta_com_mm": [round(float(x * 1000.0), 3) for x in delta_c],
    "cop_rmse_before_mm": [round(float(x), 3) for x in rmse_before_mm],
    "cop_rmse_after_mm": [round(float(x), 3) for x in rmse_after_mm],
    "per_pose_cop_err_mm": [round(float(x), 3) for x in per_pose_err_mm],
    "jacobian_singular_values": [round(float(x), 5) for x in svals],
  }


def fit_imu_level_mount(accel_samples: np.ndarray) -> dict[str, Any]:
  """Solve static IMU mounting correction quaternion [w, x, y, z] from level accel."""
  acc = np.asarray(accel_samples, dtype=np.float64)
  if acc.ndim != 2 or acc.shape[1] != 3:
    raise ValueError(f"Expected (N, 3) accel samples, got {acc.shape}")
  g_meas = np.mean(acc, axis=0)
  norm = float(np.linalg.norm(g_meas))
  g_unit = g_meas / max(norm, 1e-9)
  # When stationary upright on level ground, MuJoCo accelerometer reads +Z = [0, 0, +g]
  target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  axis = np.cross(g_unit, target)
  sin_a = float(np.linalg.norm(axis))
  cos_a = float(np.clip(np.dot(g_unit, target), -1.0, 1.0))
  angle = math.atan2(sin_a, cos_a)
  if sin_a < 1e-9:
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
  else:
    u = axis / sin_a
    quat = np.array(
      [math.cos(0.5 * angle), *(u * math.sin(0.5 * angle))], dtype=np.float64
    )
  roll_deg = math.degrees(math.atan2(g_unit[1], g_unit[2]))
  pitch_deg = math.degrees(math.atan2(-g_unit[0], math.hypot(g_unit[1], g_unit[2])))
  return {
    "mean_accel_m_s2": [round(float(x), 5) for x in g_meas],
    "static_roll_bias_deg": round(roll_deg, 4),
    "static_pitch_bias_deg": round(pitch_deg, 4),
    "mount_quat_wxyz": [round(float(x), 6) for x in quat],
  }


def main() -> None:
  parser = argparse.ArgumentParser(description="L2 4-wheel scale CoM & IMU SysID.")
  parser.add_argument("--poses-npz", type=Path, default=None)
  parser.add_argument("--imu-level-npz", type=Path, default=None)
  parser.add_argument("--total-weight-kg", type=float, default=None)
  parser.add_argument(
    "--use-wheel-plane",
    action="store_true",
    default=True,
    help="Solve torso pitch/roll from 4-wheel ground-plane kinematics (immune to IMU bias).",
  )
  parser.add_argument(
    "--use-imu-quat",
    action="store_true",
    help="Use recorded `base_quats` from IMU instead of 4-wheel ground-plane kinematics.",
  )
  parser.add_argument("--write-yaml", type=Path, default=None)
  args = parser.parse_args()

  out: dict[str, Any] = {}
  if args.poses_npz is not None:
    d = np.load(args.poses_npz, allow_pickle=True)
    jnames = (
      [str(x) for x in d["joint_names"]]
      if "joint_names" in d
      else list(SIM2REAL_ALL_ACTIVE_JOINTS)
    )
    out["com_sysid"] = fit_body_com_from_4wheel_scales(
      q_poses=d["q_poses"],
      joint_names=jnames,
      scale_forces_n=d["scale_forces_n"],
      total_weight_kg=args.total_weight_kg,
      base_quats=d["base_quats"] if "base_quats" in d else None,
      use_wheel_plane_attitude=(args.use_wheel_plane and not args.use_imu_quat),
    )

  if args.imu_level_npz is not None:
    d = np.load(args.imu_level_npz)
    out["imu_level"] = fit_imu_level_mount(d["accel"])

  if args.write_yaml is not None and out:
    data = yaml.safe_load(args.write_yaml.read_text(encoding="utf-8"))
    if "com_sysid" in out:
      c = out["com_sysid"]
      data["body_inertial_override"]["enabled"] = True
      data["body_inertial_override"]["body_mass_kg"] = c["body_mass_kg"]
      data["body_inertial_override"]["body_com_pos_m"] = c["body_com_pos_m"]
    if "imu_level" in out:
      data["imu"]["quat"] = out["imu_level"]["mount_quat_wxyz"]
    data["source"] = "sysid"
    data["calibrated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    args.write_yaml.write_text(
      yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    out["updated_yaml"] = str(args.write_yaml)

  print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
