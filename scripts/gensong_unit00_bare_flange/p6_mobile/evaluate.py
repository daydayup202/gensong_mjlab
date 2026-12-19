"""Unified 4-way evaluator for Unit00 P6 mobile-base whole-body coordination."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

_P6_DIR = Path(__file__).resolve().parent
if str(_P6_DIR) not in sys.path:
  sys.path.insert(0, str(_P6_DIR))

from protocol import (  # noqa: E402
  DRIVE_AXLE_TO_BASE_X,
  DT,
  SUB_WINDOWS,
  WINDOWS,
  local_to_world_flange,
  plant,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (  # noqa: E402
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (  # noqa: E402
  world_to_body_planar_vel_np,
)

# 4-wheel support polygon bounds in base_link frame (m):
# Rear drive axle at x = -0.225, front caster axle at x = +0.266,
# drive wheel contact centers at y = +-0.2408 (front casters at +-0.2565).
SUPPORT_X_MIN: float = -0.225
SUPPORT_X_MAX: float = 0.266
SUPPORT_Y_HALF: float = 0.2408


def _quat_geodesic_deg(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
  dots = np.abs(np.sum(q1_wxyz * q2_wxyz, axis=-1))
  dots = np.clip(dots, 0.0, 1.0)
  return np.degrees(2.0 * np.arccos(dots))


def _mat_to_quat_wxyz(mats: np.ndarray) -> np.ndarray:
  xyzw = Rotation.from_matrix(mats).as_quat()
  return np.column_stack((xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]))


def _stats(arr: np.ndarray) -> dict[str, float]:
  return {
    "rmse": float(np.sqrt(np.mean(arr**2))),
    "p95": float(np.percentile(arr, 95)),
    "peak": float(np.max(arr)),
  }


def extract_flange_poses(
  model: mj.MjModel, states: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Compute exact local (base_link) and world dual-flange poses from MuJoCo states."""
  n = len(states)
  d = mj.MjData(model)
  b_id = model.body("base_link").id
  l_id = model.body(FLANGES[0]).id
  r_id = model.body(FLANGES[1]).id

  l_pos_loc = np.empty((n, 3), dtype=np.float64)
  r_pos_loc = np.empty((n, 3), dtype=np.float64)
  l_mat_loc = np.empty((n, 3, 3), dtype=np.float64)
  r_mat_loc = np.empty((n, 3, 3), dtype=np.float64)
  l_pos_w = np.empty((n, 3), dtype=np.float64)
  r_pos_w = np.empty((n, 3), dtype=np.float64)
  l_mat_w = np.empty((n, 3, 3), dtype=np.float64)
  r_mat_w = np.empty((n, 3, 3), dtype=np.float64)

  for k in range(n):
    d.qpos[:] = states[k]
    mj.mj_kinematics(model, d)
    pb = d.xpos[b_id]
    rb = d.xmat[b_id].reshape(3, 3)
    l_pos_w[k] = d.xpos[l_id]
    r_pos_w[k] = d.xpos[r_id]
    l_mat_w[k] = d.xmat[l_id].reshape(3, 3)
    r_mat_w[k] = d.xmat[r_id].reshape(3, 3)
    l_pos_loc[k] = rb.T @ (l_pos_w[k] - pb)
    r_pos_loc[k] = rb.T @ (r_pos_w[k] - pb)
    l_mat_loc[k] = rb.T @ l_mat_w[k]
    r_mat_loc[k] = rb.T @ r_mat_w[k]

  return (
    np.stack((l_pos_loc, r_pos_loc), axis=1),
    np.stack((_mat_to_quat_wxyz(l_mat_loc), _mat_to_quat_wxyz(r_mat_loc)), axis=1),
    np.stack((l_pos_w, r_pos_w), axis=1),
    np.stack((_mat_to_quat_wxyz(l_mat_w), _mat_to_quat_wxyz(r_mat_w)), axis=1),
  )


def evaluate_controller(
  name: str,
  data: dict[str, np.ndarray],
  ref: dict[str, np.ndarray],
  ik_ref: dict[str, np.ndarray],
  model: mj.MjModel,
) -> dict[str, Any]:
  """Compute full local/world flange, 19-axis joint, chassis & stability metrics."""
  t = ref["t"]
  states = data["state"]
  vels = data["vel"]
  taus = data["tau"]
  wheel_torques = data["wheel_torque"]
  com_local = data["com_local"]
  assert str(data["command_id"]) == str(ref["command_id"]), f"{name} command_id mismatch"

  # 1. Dual bare-flange poses in local (base_link) & world frames.
  fpos_loc, fquat_loc, fpos_w, fquat_w = extract_flange_poses(model, states)
  ref_pos_loc = np.stack((ref["left_pos"], ref["right_pos"]), axis=1)
  ref_quat_loc = np.stack((ref["left_quat"], ref["right_quat"]), axis=1)

  l_pos_w_ref, l_quat_w_ref = local_to_world_flange(
    ref["base_pose_ref"], ref["left_pos"], ref["left_quat"]
  )
  r_pos_w_ref, r_quat_w_ref = local_to_world_flange(
    ref["base_pose_ref"], ref["right_pos"], ref["right_quat"]
  )
  ref_pos_w = np.stack((l_pos_w_ref, r_pos_w_ref), axis=1)
  ref_quat_w = np.stack((l_quat_w_ref, r_quat_w_ref), axis=1)

  pos_err_loc_mm = np.linalg.norm(fpos_loc - ref_pos_loc, axis=-1) * 1000.0  # (N, 2)
  rot_err_loc_deg = np.stack(
    (
      _quat_geodesic_deg(fquat_loc[:, 0], ref_quat_loc[:, 0]),
      _quat_geodesic_deg(fquat_loc[:, 1], ref_quat_loc[:, 1]),
    ),
    axis=1,
  )
  pos_err_w_mm = np.linalg.norm(fpos_w - ref_pos_w, axis=-1) * 1000.0
  rot_err_w_deg = np.stack(
    (
      _quat_geodesic_deg(fquat_w[:, 0], ref_quat_w[:, 0]),
      _quat_geodesic_deg(fquat_w[:, 1], ref_quat_w[:, 1]),
    ),
    axis=1,
  )

  # 2. 19-axis joint errors vs IK reference.
  q_err_rad = np.abs(states[:, -19:] - ik_ref["q_ref"])
  dq_err_rad_s = np.abs(vels[:, -19:] - ik_ref["dq_ref"])

  # 3. Chassis tracking, slip, and dynamic ZMP anti-tipping margin.
  v_body = world_to_body_planar_vel_np(
    states[:, 2], vels[:, 0], vels[:, 1], vels[:, 2]
  )
  vx_err = np.abs(v_body[:, 0] - ref["vx_cmd"])
  wz_err = np.abs(v_body[:, 2] - ref["wz_cmd"])
  lat_slip = np.abs(v_body[:, 1] - DRIVE_AXLE_TO_BASE_X * v_body[:, 2])
  xy_err = np.linalg.norm(states[:, :2] - ref["base_pose_ref"][:, :2], axis=-1)
  yaw_err_deg = np.degrees(np.abs(states[:, 2] - ref["base_pose_ref"][:, 2]))

  # Dynamic ZMP in body frame (g = 9.81 m/s^2):
  # a_body = dv_body/dt + omega x v_body = [dvx/dt - wz*vy, dvy/dt + wz*vx].
  dv_body = np.gradient(v_body, DT, axis=0)
  ax_dyn = dv_body[:, 0] - v_body[:, 2] * v_body[:, 1]
  ay_dyn = dv_body[:, 1] + v_body[:, 2] * v_body[:, 0]
  zmp_x = com_local[:, 0] - (com_local[:, 2] / 9.81) * ax_dyn
  zmp_y = com_local[:, 1] - (com_local[:, 2] / 9.81) * ay_dyn
  margin_x = np.minimum(zmp_x - SUPPORT_X_MIN, SUPPORT_X_MAX - zmp_x)
  margin_y = SUPPORT_Y_HALF - np.abs(zmp_y)
  zmp_margin = np.minimum(margin_x, margin_y)

  # Saturation audit.
  eff_lim = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)[None, :]
  tau_ratio = np.abs(taus) / eff_lim
  body_sat_frames = int(np.sum(np.any(tau_ratio >= 0.999, axis=1)))
  body_peak_pct = float(np.max(tau_ratio) * 100.0)
  wheel_sat_pct = float(np.mean(np.any(np.abs(wheel_torques) >= 9.95, axis=1)) * 100.0)

  all_windows: dict[str, tuple[float, float]] = {
    "all": (0.0, float(t[-1])),
    **WINDOWS,
    **SUB_WINDOWS,
  }
  win_metrics: dict[str, Any] = {}
  for wname, (t0, t1) in all_windows.items():
    mask = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
    q_sub = q_err_rad[mask]
    dq_sub = dq_err_rad_s[mask]
    worst_j_idx = int(np.argmax(np.max(q_sub, axis=0)))
    win_metrics[wname] = {
      "local_pos_left_mm": _stats(pos_err_loc_mm[mask, 0]),
      "local_pos_right_mm": _stats(pos_err_loc_mm[mask, 1]),
      "local_rot_left_deg": _stats(rot_err_loc_deg[mask, 0]),
      "local_rot_right_deg": _stats(rot_err_loc_deg[mask, 1]),
      "world_pos_left_mm": _stats(pos_err_w_mm[mask, 0]),
      "world_pos_right_mm": _stats(pos_err_w_mm[mask, 1]),
      "world_rot_left_deg": _stats(rot_err_w_deg[mask, 0]),
      "world_rot_right_deg": _stats(rot_err_w_deg[mask, 1]),
      "joint_q_deg": {
        "rmse": float(math.degrees(math.sqrt(float(np.mean(q_sub**2))))),
        "p95": float(np.degrees(np.percentile(q_sub, 95))),
        "peak": float(np.degrees(np.max(q_sub))),
        "worst_joint": BODY_JOINTS[worst_j_idx],
      },
      "joint_dq_rad_s": {
        "rmse": float(math.sqrt(float(np.mean(dq_sub**2)))),
        "peak": float(np.max(dq_sub)),
      },
      "base_vx_err_m_s": _stats(vx_err[mask]),
      "base_wz_err_rad_s": _stats(wz_err[mask]),
      "base_xy_err_m": _stats(xy_err[mask]),
      "base_yaw_err_deg": _stats(yaw_err_deg[mask]),
      "lat_slip_m_s": _stats(lat_slip[mask]),
      "zmp_min_margin_m": float(np.min(zmp_margin[mask])),
    }

  extra: dict[str, Any] = {
    "replay_max": float(data["replay_max"]),
    "body_sat_frames": body_sat_frames,
    "body_peak_torque_pct": body_peak_pct,
    "wheel_sat_pct": wheel_sat_pct,
    "zmp_min_margin_m": float(np.min(zmp_margin)),
    "zmp_x_range_m": [float(np.min(zmp_x)), float(np.max(zmp_x))],
    "zmp_y_range_m": [float(np.min(zmp_y)), float(np.max(zmp_y))],
    "final_base_pose": [float(x) for x in states[-1, :3]],
    "torso_range_deg": [
      float(np.degrees(np.ptp(states[:, -19 + i]))) for i in range(5)
    ],
  }
  if "policy_updates" in data:
    extra["policy_updates"] = int(data["policy_updates"])
    extra["policy_age_mean_ms"] = float(data["policy_age_mean_ms"])
    extra["policy_age_p95_ms"] = float(data["policy_age_p95_ms"])
    extra["policy_age_max_ms"] = float(data["policy_age_max_ms"])
  if "constraint_usage" in data and len(data["constraint_usage"]) > 0:
    uniq = np.unique(data["constraint_usage"], axis=0)
    extra["constraint_usage_unique"] = uniq.tolist()

  return {"audit": extra, "windows": win_metrics}


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("out_dir", type=Path)
  args = ap.parse_args()
  out = args.out_dir

  ref = dict(np.load(out / "reference.npz", allow_pickle=False))
  ik_ref = dict(np.load(out / "ik_reference.npz", allow_pickle=False))
  model = plant(SCENE_XML, fixed=False, noslip=1)

  candidates = [
    ("mobile_pd", out / "mobile_pd.npz"),
    ("mobile_p4_zeroshot", out / "mobile_p4_zeroshot.npz"),
    ("mobile_p6_rl", out / "mobile_p6_rl.npz"),
    ("mobile_p6_rl_causal", out / "mobile_p6_rl_causal.npz"),
    ("wbc_mobile", out / "wbc_mobile.npz"),
  ]

  summary: dict[str, Any] = {
    "command_id": str(ref["command_id"]),
    "controllers": {},
  }
  rows: list[dict[str, Any]] = []

  for name, path in candidates:
    if not path.is_file():
      print(f"Skipping missing {name} ({path})")
      continue
    print(f"Evaluating {name}...", flush=True)
    data = dict(np.load(path, allow_pickle=False))
    res = evaluate_controller(name, data, ref, ik_ref, model)
    summary["controllers"][name] = res
    for wname, wm in res["windows"].items():
      rows.append(
        {
          "controller": name,
          "window": wname,
          "local_pos_L_rmse_mm": round(wm["local_pos_left_mm"]["rmse"], 4),
          "local_pos_R_rmse_mm": round(wm["local_pos_right_mm"]["rmse"], 4),
          "local_pos_L_peak_mm": round(wm["local_pos_left_mm"]["peak"], 4),
          "local_pos_R_peak_mm": round(wm["local_pos_right_mm"]["peak"], 4),
          "local_rot_L_rmse_deg": round(wm["local_rot_left_deg"]["rmse"], 4),
          "local_rot_R_rmse_deg": round(wm["local_rot_right_deg"]["rmse"], 4),
          "world_pos_L_rmse_mm": round(wm["world_pos_left_mm"]["rmse"], 4),
          "world_pos_R_rmse_mm": round(wm["world_pos_right_mm"]["rmse"], 4),
          "world_rot_L_rmse_deg": round(wm["world_rot_left_deg"]["rmse"], 4),
          "world_rot_R_rmse_deg": round(wm["world_rot_right_deg"]["rmse"], 4),
          "joint_q_rmse_deg": round(wm["joint_q_deg"]["rmse"], 4),
          "joint_q_peak_deg": round(wm["joint_q_deg"]["peak"], 4),
          "worst_joint": wm["joint_q_deg"]["worst_joint"],
          "base_vx_rmse_m_s": round(wm["base_vx_err_m_s"]["rmse"], 4),
          "base_wz_rmse_rad_s": round(wm["base_wz_err_rad_s"]["rmse"], 4),
          "base_xy_rmse_m": round(wm["base_xy_err_m"]["rmse"], 4),
          "base_yaw_rmse_deg": round(wm["base_yaw_err_deg"]["rmse"], 4),
          "zmp_min_margin_m": round(wm["zmp_min_margin_m"], 4),
        }
      )

  (out / "summary.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
  )
  if rows:
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
      writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
      writer.writeheader()
      writer.writerows(rows)

  # Print compact summary table for quick inspection.
  print("\n=== P6 Mobile Benchmark Summary (Window: all, 0-20s) ===")
  for name, res in summary["controllers"].items():
    w = res["windows"]["all"]
    a = res["audit"]
    print(
      f"{name:20s} | local_pos L/R={w['local_pos_left_mm']['rmse']:.3f}/{w['local_pos_right_mm']['rmse']:.3f} mm "
      f"| local_rot L/R={w['local_rot_left_deg']['rmse']:.3f}/{w['local_rot_right_deg']['rmse']:.3f} deg "
      f"| world_pos L/R={w['world_pos_left_mm']['rmse']:.2f}/{w['world_pos_right_mm']['rmse']:.2f} mm "
      f"| q19={w['joint_q_deg']['rmse']:.4f} deg (pk {w['joint_q_deg']['peak']:.3f} {w['joint_q_deg']['worst_joint']}) "
      f"| base vx/wz={w['base_vx_err_m_s']['rmse']:.3f}/{w['base_wz_err_rad_s']['rmse']:.3f} "
      f"| replay={a['replay_max']:.1e} zmp_min={a['zmp_min_margin_m']:.3f}m"
    )


if __name__ == "__main__":
  main()
