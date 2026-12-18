"""Full-physics MuJoCo 4-wheel floor-scale digital twin for L2 weighing & CoM SysID.

Validates the entire real-world L2 laboratory workflow under full MuJoCo contact physics
(83.3 kg gravity sag, compliant honeycomb rubber tires, front omni-wheels, mechanical
leg_5 hard-stop, pure passive Standby PD with zero RL, 4 physical scale pads):
  - E1: quick8 ideal sensors (q_meas + imu_quat)
  - E2: quick8 control using commanded q_cmd + level quat (quantifies sag bias)
  - E3: quick8 realistic lab noise (±50g scales, ±1.5mm uneven height, ±0.2° enc, ±0.3° IMU)
  - E4: full48 realistic lab noise (8 vs 48 poses comparison)
  - E5: 2-scale + equal-height shims sequential weighing
  - E6: multi-link distributed mass error stress test
  - E7: 12-trial randomized part mass & CoM Monte Carlo (torso, symmetric multi-part,
        asymmetric heavy part) evaluated on 10 held-out unseen poses.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  SIM2REAL_ALL_ACTIVE_JOINTS,
  build_sim2real_spec,
  get_active_joint_gains,
)
from mjlab.utils.spec import create_position_actuator, create_velocity_actuator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_l2_com_inertia import fit_body_com_from_4wheel_scales

_COLLECT_PATH = Path(
  "/home/robot-zhao/轮足机器人/轮足机器人/ros2_ws /src/robotframework_ros2/tools/sysid_collect/collect_l2_static_poses.py"
)


def _load_pose_generator():
  if _COLLECT_PATH.exists():
    spec = importlib.util.spec_from_file_location("collect_l2", _COLLECT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
  raise FileNotFoundError(f"Missing {_COLLECT_PATH}")


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
  w1, x1, y1, z1 = q1
  w2, x2, y2, z2 = q2
  return np.array(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    dtype=np.float64,
  )


def _rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
  cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
  cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
  cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
  return np.array(
    [
      cr * cp * cy + sr * sp * sy,
      sr * cp * cy - cr * sp * sy,
      cr * sp * cy + sr * cp * sy,
      cr * cp * sy - sr * sp * cy,
    ],
    dtype=np.float64,
  )


def build_4scale_mujoco_model(
  scale_height_err_mm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
  wheel_chock_kd: float = 15.0,
) -> tuple[mujoco.MjModel, dict[str, Any]]:
  """Build a full-physics MuJoCo model with 4 physical floor-scale pads under the wheels."""
  spec = build_sim2real_spec()
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
  spec.option.iterations = 50
  spec.option.impratio = 10.0
  kp, kd, eff = get_active_joint_gains("velocity")
  for jn in SIM2REAL_ALL_ACTIVE_JOINTS:
    if "wheel" in jn:
      # High pure-damping brake models zero-vertical-load wheel chocks on the scales
      create_velocity_actuator(spec, jn, damping=wheel_chock_kd, effort_limit=eff[jn])
    else:
      create_position_actuator(
        spec, jn, stiffness=kp[jn], damping=kd[jn], effort_limit=eff[jn]
      )
  create_position_actuator(
    spec, "joint_head", stiffness=40.0, damping=2.5, effort_limit=18.0
  )

  # Add floor plane + 4 distinct colored industrial floor-scale pads (20 mm nominal thickness)
  spec.worldbody.add_geom(
    name="lab_floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[6.0, 6.0, 0.1],
    rgba=[0.18, 0.21, 0.26, 1.0],
    friction=[1.0, 0.01, 0.001],
  )
  # Nominal 4W wheel XY positions at q3=8 deg, q4=45 deg, q5=-1.3119:
  #   wheel_1 at (-0.115, +/-0.167), wheel_2 at (+0.225, +/-0.075)
  pad_thickness = 0.020
  pad_specs = [
    ("scale_lw1", (-0.115, 0.167), (0.18, 0.11), [0.18, 0.52, 0.85, 1.0]),
    ("scale_rw1", (-0.115, -0.167), (0.18, 0.11), [0.18, 0.65, 0.85, 1.0]),
    ("scale_lw2", (0.225, 0.075), (0.15, 0.065), [0.90, 0.58, 0.18, 1.0]),
    ("scale_rw2", (0.225, -0.075), (0.15, 0.065), [0.90, 0.42, 0.18, 1.0]),
  ]
  for (sname, (px, py), (sx, sy), rgba), dz_mm in zip(
    pad_specs, scale_height_err_mm, strict=True
  ):
    h_tot = pad_thickness + float(dz_mm) * 1e-3
    spec.worldbody.add_geom(
      name=sname,
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[px, py, 0.5 * h_tot],
      size=[sx, sy, 0.5 * h_tot],
      rgba=rgba,
      friction=[1.2, 0.01, 0.001],
      condim=3,
    )

  model = spec.compile()
  meta = {
    "pad_top_z": pad_thickness,
    "wheel_gids": {
      int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_1_collision")
      ): 0,
      int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_1_collision")
      ): 1,
      int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_2_collision")
      ): 2,
      int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_wheel_2_collision")
      ): 3,
    },
    "scale_gids": {
      int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)): i
      for i, (name, _, _, _) in enumerate(pad_specs)
    },
    "floor_gid": int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "lab_floor")),
    "j_qadrs": [
      int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
      for jn in SIM2REAL_ALL_ACTIVE_JOINTS
    ],
    "act_ids": [
      int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn))
      for jn in SIM2REAL_ALL_ACTIVE_JOINTS
    ],
    "head_act": int(
      mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_head")
    ),
    "l5_aids": [
      int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_left_leg_5")),
      int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_right_leg_5")),
    ],
    "quat_adr": int(
      model.sensor_adr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "quat_sensor")
      ]
    ),
  }
  return model, meta


def apply_part_perturbations(
  model: mujoco.MjModel,
  perturbations: dict[str, dict[str, Any]],
) -> dict[str, Any]:
  """Inject ground-truth mass & CoM perturbations onto arbitrary robot body parts."""
  data_tmp = mujoco.MjData(model)
  cad_total_mass = float(model.body_mass.sum())
  body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body"))
  cad_body_mass = float(model.body_mass[body_id])
  cad_body_com = model.body_ipos[body_id].copy()

  applied: dict[str, Any] = {}
  for bname, p in perturbations.items():
    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname))
    if bid < 0:
      raise KeyError(f"Unknown body name: {bname}")
    dm = float(p.get("dm_kg", 0.0))
    dcom = np.asarray(p.get("dcom_m", [0.0, 0.0, 0.0]), dtype=np.float64)
    old_m = float(model.body_mass[bid])
    new_m = max(0.05, old_m + dm)
    # Scale inertia proportionally with mass so dynamics stay physically consistent
    model.body_inertia[bid] *= new_m / max(old_m, 1e-6)
    model.body_mass[bid] = new_m
    model.body_ipos[bid] += dcom
    applied[bname] = {
      "dm_kg": round(new_m - old_m, 4),
      "dcom_mm": [round(float(x * 1000.0), 2) for x in dcom],
    }

  mujoco.mj_setConst(model, data_tmp)
  return {
    "cad_total_mass_kg": round(cad_total_mass, 4),
    "true_total_mass_kg": round(float(model.body_mass.sum()), 4),
    "cad_body_mass_kg": round(cad_body_mass, 5),
    "true_body_mass_kg": round(float(model.body_mass[body_id]), 5),
    "cad_body_com_m": [round(float(x), 6) for x in cad_body_com],
    "true_body_com_m": [round(float(x), 6) for x in model.body_ipos[body_id]],
    "parts": applied,
  }


def _read_vertical_scale_forces(
  model: mujoco.MjModel, data: mujoco.MjData, meta: dict[str, Any]
) -> tuple[np.ndarray, int]:
  """Read world-+Z vertical contact forces [N] on each of the 4 wheels + illegal count."""
  wheel_fz = np.zeros(4, dtype=np.float64)
  illegal = 0
  f6 = np.zeros(6, dtype=np.float64)
  wheel_gids: dict[int, int] = meta["wheel_gids"]
  valid_support = set(meta["scale_gids"].keys()) | {meta["floor_gid"]}

  for ci in range(int(data.ncon)):
    con = data.contact[ci]
    g1, g2 = int(con.geom1), int(con.geom2)
    w_slot = wheel_gids.get(g1, wheel_gids.get(g2, -1))
    other = g2 if g1 in wheel_gids else g1
    if w_slot >= 0 and other in valid_support:
      mujoco.mj_contactForce(model, data, ci, f6)
      # con.frame rows = [normal, t1, t2]; world force = frame.T @ f6[:3]
      frame = con.frame.reshape(3, 3)
      f_world = frame.T @ f6[:3]
      wheel_fz[w_slot] += abs(float(f_world[2]))
    else:
      illegal += 1
  return wheel_fz, illegal


def _draw_video_hud(frame: np.ndarray, lines: list[str]) -> np.ndarray:
  out = frame.copy()
  pad_x, pad_y, line_h = 12, 12, 22
  box_w, box_h = 560, pad_y * 2 + line_h * len(lines)
  overlay = out.copy()
  cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (12, 16, 24), -1)
  cv2.addWeighted(overlay, 0.72, out, 0.28, 0.0, out)
  cv2.rectangle(out, (10, 10), (10 + box_w, 10 + box_h), (80, 160, 240), 1)
  for idx, text in enumerate(lines):
    color = (120, 235, 160) if idx == 0 else (235, 240, 248)
    if "SETTLED" in text:
      color = (255, 210, 90)
    cv2.putText(
      out,
      text,
      (10 + pad_x, 10 + pad_y + 15 + idx * line_h),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.52,
      color,
      1,
      cv2.LINE_AA,
    )
  return out


def simulate_4scale_weighing(
  model: mujoco.MjModel,
  meta: dict[str, Any],
  pose_names: list[str],
  q_targets: np.ndarray,
  *,
  scale_noise_g: float = 0.0,
  encoder_bias_deg: float = 0.0,
  imu_bias_deg: tuple[float, float] = (0.0, 0.0),
  pose_repeat_jitter_deg: float = 0.0,
  transition_s: float = 1.0,
  settle_s: float = 1.2,
  sample_s: float = 0.4,
  seed: int = 0,
  video_path: Path | None = None,
) -> dict[str, Any]:
  """Simulate continuous pure-PD Standby transitions over all static poses on 4 scales."""
  rng = np.random.default_rng(seed)
  data = mujoco.MjData(model)
  dt = float(model.opt.timestep)
  trans_steps = max(1, int(round(transition_s / dt)))
  settle_steps = max(1, int(round(settle_s / dt)))
  sample_steps = max(1, int(round(sample_s / dt)))

  j_qadrs: list[int] = meta["j_qadrs"]
  act_ids: list[int] = meta["act_ids"]
  head_act: int = meta["head_act"]
  l5_aids: list[int] = meta["l5_aids"]
  quat_adr: int = meta["quat_adr"]

  # Spawn at pose 0 cleanly seated on top of the 4 scale pads
  mujoco.mj_resetData(model, data)
  data.qpos[2] = 1.32
  data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  q_curr = q_targets[0].copy()
  for adr, val in zip(j_qadrs, q_curr, strict=True):
    data.qpos[adr] = float(val)
  for jn, aid, val in zip(SIM2REAL_ALL_ACTIVE_JOINTS, act_ids, q_curr, strict=True):
    data.ctrl[aid] = 0.0 if "wheel" in jn else float(val)
  data.ctrl[head_act] = 0.0
  mujoco.mj_forward(model, data)
  w_bottom_z = [
    data.geom_xpos[gid, 2] - (0.107 if slot < 2 else 0.075)
    for gid, slot in meta["wheel_gids"].items()
  ]
  data.qpos[2] -= min(w_bottom_z) - float(meta["pad_top_z"])
  mujoco.mj_forward(model, data)

  # Fixed per-run realistic sensor biases
  enc_bias = rng.uniform(
    -math.radians(encoder_bias_deg),
    math.radians(encoder_bias_deg),
    size=len(SIM2REAL_ALL_ACTIVE_JOINTS),
  )
  imu_bias_q = _rpy_to_quat_wxyz(
    math.radians(imu_bias_deg[0]), math.radians(imu_bias_deg[1]), 0.0
  )

  n_poses = len(q_targets)
  forces_out = np.zeros((n_poses, 4), dtype=np.float64)
  q_meas_out = np.zeros((n_poses, len(SIM2REAL_ALL_ACTIVE_JOINTS)), dtype=np.float64)
  imu_quat_out = np.zeros((n_poses, 4), dtype=np.float64)
  max_tilt_deg = 0.0
  min_wheel_kg = 1e9
  max_leg5_tau = 0.0
  total_illegal = 0

  trace_t: list[float] = []
  trace_kg: list[list[float]] = []

  renderer = None
  writer = None
  cam = None
  if video_path is not None:
    w_vid, h_vid = 864, 480
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), w_vid)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), h_vid)
    renderer = mujoco.Renderer(model, height=h_vid, width=w_vid)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.45
    cam.azimuth = 132.0
    cam.elevation = -18.0
    cam.lookat[:] = [0.14, 0.0, 0.72]
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(video_path), fps=25, codec="libx264", quality=8)

  sim_step = 0
  try:
    for k in range(n_poses):
      q_start = q_curr.copy()
      jitter = (
        rng.normal(0.0, math.radians(pose_repeat_jitter_deg), size=q_curr.shape)
        if pose_repeat_jitter_deg > 0.0
        else np.zeros_like(q_curr)
      )
      q_goal = q_targets[k] + jitter
      # Never jitter wheel velocity commands or leg_5 away from hard-stop
      q_goal[16] = q_targets[k, 16]
      q_goal[21] = q_targets[k, 21]
      q_goal[22] = 0.0
      q_goal[23] = 0.0

      steps_this = (
        (settle_steps if k == 0 else trans_steps) + settle_steps + sample_steps
      )
      f_acc = np.zeros(4, dtype=np.float64)
      q_acc = np.zeros(len(j_qadrs), dtype=np.float64)
      quat_acc = np.zeros(4, dtype=np.float64)

      for s in range(steps_this):
        if k > 0 and s < trans_steps:
          # Smooth cosine interpolation (matches Standby gentle transition)
          u = 0.5 * (1.0 - math.cos(math.pi * (s + 1) / trans_steps))
          q_cmd = (1.0 - u) * q_start + u * q_goal
          phase_str = "MOVING (PD cosine)"
        elif s < steps_this - sample_steps:
          q_cmd = q_goal
          phase_str = "SETTLING"
        else:
          q_cmd = q_goal
          phase_str = "SETTLED - SAMPLING SCALES"

        for jn, aid, val in zip(
          SIM2REAL_ALL_ACTIVE_JOINTS, act_ids, q_cmd, strict=True
        ):
          data.ctrl[aid] = 0.0 if "wheel" in jn else float(val)
        data.ctrl[head_act] = 0.0

        mujoco.mj_step(model, data)
        sim_step += 1

        max_leg5_tau = max(
          max_leg5_tau, float(np.max(np.abs(data.actuator_force[l5_aids])))
        )
        fz, ill = _read_vertical_scale_forces(model, data, meta)
        total_illegal += ill

        qw, qx, qy, qz = [float(v) for v in data.sensordata[quat_adr : quat_adr + 4]]
        gz = 1.0 - 2.0 * (qx * qx + qy * qy)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, gz))))
        max_tilt_deg = max(max_tilt_deg, tilt)

        if sim_step % 10 == 0:  # 50 Hz trace
          trace_t.append(sim_step * dt)
          trace_kg.append([float(v / 9.81) for v in fz])

        if s >= steps_this - sample_steps:
          f_acc += fz
          q_acc += np.array([data.qpos[a] for a in j_qadrs], dtype=np.float64)
          quat_acc += np.array([qw, qx, qy, qz], dtype=np.float64)
          min_wheel_kg = min(min_wheel_kg, float(np.min(fz) / 9.81))

        if (
          renderer is not None
          and writer is not None
          and cam is not None
          and sim_step % 20 == 0
        ):
          cam.azimuth = 128.0 + 14.0 * math.sin(sim_step * dt * 0.25)
          renderer.update_scene(data, camera=cam)
          rgb = renderer.render()
          kg_now = fz / 9.81
          hud = [
            f"L2 Full-Physics 4-Scale Weighing Sim | t={sim_step * dt:4.1f}s",
            f"Pose [{k + 1}/{n_poses}]: {pose_names[k]} ({phase_str})",
            f"Rear Scales:  LW1={kg_now[0]:5.2f} kg | RW1={kg_now[1]:5.2f} kg",
            f"Front Scales: LW2={kg_now[2]:5.2f} kg | RW2={kg_now[3]:5.2f} kg",
            f"Total={float(np.sum(kg_now)):5.2f} kg | tilt={tilt:4.2f}deg | leg5={max_leg5_tau:4.2f}Nm",
          ]
          writer.append_data(_draw_video_hud(rgb, hud))

      q_curr = q_goal.copy()
      f_mean = f_acc / sample_steps
      if scale_noise_g > 0.0:
        f_mean += rng.normal(0.0, scale_noise_g * 1e-3 * 9.81, size=4)
      forces_out[k] = np.maximum(0.0, f_mean)
      q_meas_out[k] = (q_acc / sample_steps) + enc_bias
      q_avg = quat_acc / max(float(np.linalg.norm(quat_acc)), 1e-9)
      q_noisy = _quat_mul_wxyz(imu_bias_q, q_avg)
      imu_quat_out[k] = q_noisy / max(float(np.linalg.norm(q_noisy)), 1e-9)
  finally:
    if writer is not None:
      writer.close()
    if renderer is not None:
      renderer.close()

  return {
    "scale_forces_n": forces_out,
    "q_meas": q_meas_out,
    "imu_quat": imu_quat_out,
    "max_tilt_deg": round(max_tilt_deg, 2),
    "min_wheel_kg": round(float(np.min(forces_out) / 9.81), 2),
    "max_leg5_tau_nm": round(max_leg5_tau, 2),
    "illegal_contacts": total_illegal,
    "trace_t": trace_t,
    "trace_kg": trace_kg,
  }


def evaluate_heldout_com_error(
  true_model: mujoco.MjModel,
  calibrated_body_mass: float,
  calibrated_body_com: list[float],
  heldout_poses: np.ndarray,
) -> dict[str, Any]:
  """Compare whole-body CoM XY prediction against ground-truth model on unseen poses."""
  cad_model = build_sim2real_spec().compile()
  cal_model = build_sim2real_spec().compile()
  bid = int(mujoco.mj_name2id(cal_model, mujoco.mjtObj.mjOBJ_BODY, "body"))
  cal_model.body_mass[bid] = float(calibrated_body_mass)
  cal_model.body_ipos[bid] = np.asarray(calibrated_body_com, dtype=np.float64)

  d_true = mujoco.MjData(true_model)
  d_cad = mujoco.MjData(cad_model)
  d_cal = mujoco.MjData(cal_model)
  mujoco.mj_setConst(cal_model, d_cal)

  q_adrs = [
    int(
      cad_model.jnt_qposadr[mujoco.mj_name2id(cad_model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
    )
    for jn in SIM2REAL_ALL_ACTIVE_JOINTS
  ]

  err_before: list[np.ndarray] = []
  err_after: list[np.ndarray] = []
  for q in heldout_poses:
    for m, d in ((true_model, d_true), (cad_model, d_cad), (cal_model, d_cal)):
      mujoco.mj_resetData(m, d)
      d.qpos[2] = 1.30
      for adr, val in zip(q_adrs, q, strict=True):
        d.qpos[adr] = float(val)
      mujoco.mj_forward(m, d)
    c_true = d_true.subtree_com[bid][:2]
    c_cad = d_cad.subtree_com[bid][:2]
    c_cal = d_cal.subtree_com[bid][:2]
    err_before.append(c_cad - c_true)
    err_after.append(c_cal - c_true)

  eb = np.asarray(err_before) * 1000.0
  ea = np.asarray(err_after) * 1000.0
  return {
    "heldout_com_rmse_before_mm": [
      round(float(np.sqrt(np.mean(eb[:, 0] ** 2))), 2),
      round(float(np.sqrt(np.mean(eb[:, 1] ** 2))), 2),
    ],
    "heldout_com_rmse_after_mm": [
      round(float(np.sqrt(np.mean(ea[:, 0] ** 2))), 2),
      round(float(np.sqrt(np.mean(ea[:, 1] ** 2))), 2),
    ],
    "heldout_com_norm_before_mm": round(
      float(np.sqrt(np.mean(np.sum(eb**2, axis=1)))), 2
    ),
    "heldout_com_norm_after_mm": round(
      float(np.sqrt(np.mean(np.sum(ea**2, axis=1)))), 2
    ),
  }


def _generate_heldout_poses(seed: int = 999, count: int = 10) -> np.ndarray:
  mod = _load_pose_generator()
  _, q_all = mod.generate_full_poses(num_poses=count + 8, seed=seed)
  return q_all[8 : 8 + count]


def run_all_validation_experiments(
  out_dir: Path,
  render_video: bool = True,
  mc_trials: int = 12,
) -> dict[str, Any]:
  out_dir.mkdir(parents=True, exist_ok=True)
  pose_mod = _load_pose_generator()
  names8, q8 = pose_mod.generate_quick8_poses()
  names48, q48 = pose_mod.generate_full_poses(num_poses=48, seed=42)
  q_heldout = _generate_heldout_poses(seed=999, count=10)
  jnames = list(SIM2REAL_ALL_ACTIVE_JOINTS)

  torso_gt = {"body": {"dm_kg": 4.5, "dcom_m": [0.025, -0.012, 0.030]}}
  experiments: dict[str, Any] = {}
  e1_trace: dict[str, Any] = {}

  def _eval_case(
    label: str,
    pert: dict[str, dict[str, Any]],
    p_names: list[str],
    p_q: np.ndarray,
    *,
    scale_height_err_mm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    scale_noise_g: float = 0.0,
    encoder_bias_deg: float = 0.0,
    imu_bias_deg: tuple[float, float] = (0.0, 0.0),
    use_q_cmd_and_level: bool = False,
    two_scale_sequential: bool = False,
    seed: int = 0,
    video_path: Path | None = None,
  ) -> dict[str, Any]:
    m, meta = build_4scale_mujoco_model(scale_height_err_mm=scale_height_err_mm)
    gt = apply_part_perturbations(m, pert)

    if two_scale_sequential:
      # Pass A: measure rear wheels [0, 1] on scales; Pass B: re-run poses & measure front [2, 3]
      sim_a = simulate_4scale_weighing(
        m,
        meta,
        p_names,
        p_q,
        scale_noise_g=scale_noise_g,
        encoder_bias_deg=encoder_bias_deg,
        imu_bias_deg=imu_bias_deg,
        pose_repeat_jitter_deg=0.3,
        seed=seed,
      )
      sim_b = simulate_4scale_weighing(
        m,
        meta,
        p_names,
        p_q,
        scale_noise_g=scale_noise_g,
        encoder_bias_deg=encoder_bias_deg,
        imu_bias_deg=imu_bias_deg,
        pose_repeat_jitter_deg=0.3,
        seed=seed + 100,
      )
      forces = np.concatenate(
        [sim_a["scale_forces_n"][:, 0:2], sim_b["scale_forces_n"][:, 2:4]], axis=1
      )
      q_used = 0.5 * (sim_a["q_meas"] + sim_b["q_meas"])
      quat_used = sim_a["imu_quat"]
      sim_stats = sim_a
    else:
      sim_stats = simulate_4scale_weighing(
        m,
        meta,
        p_names,
        p_q,
        scale_noise_g=scale_noise_g,
        encoder_bias_deg=encoder_bias_deg,
        imu_bias_deg=imu_bias_deg,
        seed=seed,
        video_path=video_path,
      )
      forces = sim_stats["scale_forces_n"]
      q_used = p_q if use_q_cmd_and_level else sim_stats["q_meas"]
      quat_used = None if use_q_cmd_and_level else sim_stats["imu_quat"]

    fit = fit_body_com_from_4wheel_scales(
      q_poses=q_used,
      joint_names=jnames,
      scale_forces_n=forces,
      base_quats=quat_used,
      use_wheel_plane_attitude=(not use_q_cmd_and_level),
    )
    heldout = evaluate_heldout_com_error(
      m, fit["body_mass_kg"], fit["body_com_pos_m"], q_heldout
    )

    true_dcom_mm = (
      np.asarray(gt["true_body_com_m"]) - np.asarray(gt["cad_body_com_m"])
    ) * 1000.0
    mass_err_kg = abs(fit["measured_total_mass_kg"] - gt["true_total_mass_kg"])
    dx_err_mm = abs(fit["delta_com_mm"][0] - float(true_dcom_mm[0]))
    dy_err_mm = abs(fit["delta_com_mm"][1] - float(true_dcom_mm[1]))
    res = {
      "label": label,
      "num_poses": len(p_q),
      "ground_truth": gt,
      "fit": fit,
      "heldout": heldout,
      "mass_err_kg": round(mass_err_kg, 4),
      "body_dx_err_mm": round(dx_err_mm, 2),
      "body_dy_err_mm": round(dy_err_mm, 2),
      "sim_safety": {
        "max_tilt_deg": sim_stats["max_tilt_deg"],
        "min_wheel_kg": sim_stats["min_wheel_kg"],
        "max_leg5_tau_nm": sim_stats["max_leg5_tau_nm"],
        "illegal_contacts": sim_stats["illegal_contacts"],
      },
    }
    if label == "E1_quick8_ideal":
      e1_trace["t"] = sim_stats["trace_t"]
      e1_trace["kg"] = sim_stats["trace_kg"]
    return res

  # E1 - E6 core ablations
  experiments["E1_quick8_ideal"] = _eval_case(
    "E1_quick8_ideal",
    torso_gt,
    names8,
    q8,
    seed=1,
    video_path=(out_dir / "l2_scale_sim_demo.mp4") if render_video else None,
  )
  experiments["E2_quick8_wrong_qcmd_level"] = _eval_case(
    "E2_quick8_wrong_qcmd_level",
    torso_gt,
    names8,
    q8,
    use_q_cmd_and_level=True,
    seed=2,
  )
  experiments["E3_quick8_lab_noise"] = _eval_case(
    "E3_quick8_lab_noise",
    torso_gt,
    names8,
    q8,
    scale_height_err_mm=(0.0, 1.2, -1.5, 0.8),
    scale_noise_g=50.0,
    encoder_bias_deg=0.2,
    imu_bias_deg=(0.25, -0.30),
    seed=3,
  )
  experiments["E4_full48_lab_noise"] = _eval_case(
    "E4_full48_lab_noise",
    torso_gt,
    names48,
    q48,
    scale_height_err_mm=(0.0, 1.2, -1.5, 0.8),
    scale_noise_g=50.0,
    encoder_bias_deg=0.2,
    imu_bias_deg=(0.25, -0.30),
    seed=4,
  )
  experiments["E5_2scale_sequential"] = _eval_case(
    "E5_2scale_sequential",
    torso_gt,
    names8,
    q8,
    scale_height_err_mm=(0.0, 1.0, -1.0, 0.5),
    scale_noise_g=50.0,
    encoder_bias_deg=0.2,
    imu_bias_deg=(0.20, -0.25),
    two_scale_sequential=True,
    seed=5,
  )
  multi_link_gt = {
    "body": {"dm_kg": 3.0, "dcom_m": [0.020, -0.010, 0.020]},
    "left_arm_3": {"dm_kg": 0.4, "dcom_m": [0.010, 0.0, -0.010]},
    "right_arm_3": {"dm_kg": 0.4, "dcom_m": [0.010, 0.0, -0.010]},
    "left_leg_3": {"dm_kg": 0.5, "dcom_m": [0.012, 0.0, 0.0]},
    "right_leg_3": {"dm_kg": 0.5, "dcom_m": [0.012, 0.0, 0.0]},
  }
  experiments["E6_multilink_distributed"] = _eval_case(
    "E6_multilink_distributed",
    multi_link_gt,
    names8,
    q8,
    scale_height_err_mm=(0.0, 1.0, -1.2, 0.6),
    scale_noise_g=50.0,
    encoder_bias_deg=0.2,
    imu_bias_deg=(0.20, -0.20),
    seed=6,
  )

  # E7: 12-trial randomized part mass & CoM Monte Carlo
  rng_mc = np.random.default_rng(2026)
  mc_results: list[dict[str, Any]] = []
  n_per_cat = max(1, mc_trials // 3)
  cat_list = (
    ["torso_only"] * n_per_cat
    + ["multi_part_sym"] * n_per_cat
    + ["asym_heavy_part"] * (mc_trials - 2 * n_per_cat)
  )

  for idx_t, cat in enumerate(cat_list):
    pert: dict[str, dict[str, Any]] = {}
    if cat == "torso_only":
      pert["body"] = {
        "dm_kg": float(rng_mc.uniform(-3.0, 7.5)),
        "dcom_m": [
          float(rng_mc.uniform(-0.035, 0.035)),
          float(rng_mc.uniform(-0.018, 0.018)),
          float(rng_mc.uniform(-0.035, 0.035)),
        ],
      }
    elif cat == "multi_part_sym":
      pert["body"] = {
        "dm_kg": float(rng_mc.uniform(-2.0, 5.0)),
        "dcom_m": [
          float(rng_mc.uniform(-0.025, 0.025)),
          float(rng_mc.uniform(-0.012, 0.012)),
          float(rng_mc.uniform(-0.025, 0.025)),
        ],
      }
      pert["waist2"] = {
        "dm_kg": float(rng_mc.uniform(-0.8, 1.2)),
        "dcom_m": [float(rng_mc.uniform(-0.015, 0.015)), 0.0, 0.0],
      }
      dm_leg = float(rng_mc.uniform(-0.6, 0.8))
      dx_leg = float(rng_mc.uniform(-0.015, 0.015))
      pert["left_leg_3"] = {"dm_kg": dm_leg, "dcom_m": [dx_leg, 0.0, 0.0]}
      pert["right_leg_3"] = {"dm_kg": dm_leg, "dcom_m": [dx_leg, 0.0, 0.0]}
      dm_arm = float(rng_mc.uniform(-0.3, 0.6))
      pert["left_arm_4"] = {"dm_kg": dm_arm, "dcom_m": [0.0, 0.0, -0.012]}
      pert["right_arm_4"] = {"dm_kg": dm_arm, "dcom_m": [0.0, 0.0, -0.012]}
    else:  # asym_heavy_part (unmodeled single-side arm/leg + torso shift)
      pert["body"] = {
        "dm_kg": float(rng_mc.uniform(0.5, 4.5)),
        "dcom_m": [
          float(rng_mc.uniform(-0.025, 0.025)),
          float(rng_mc.uniform(-0.015, 0.015)),
          0.0,
        ],
      }
      side = "left" if idx_t % 2 == 0 else "right"
      pert[f"{side}_arm_4"] = {
        "dm_kg": float(rng_mc.uniform(0.5, 1.2)),
        "dcom_m": [float(rng_mc.uniform(-0.015, 0.015)), 0.0, -0.015],
      }
      pert[f"{side}_leg_3"] = {
        "dm_kg": float(rng_mc.uniform(0.4, 1.0)),
        "dcom_m": [float(rng_mc.uniform(-0.015, 0.015)), 0.0, 0.0],
      }

    r = _eval_case(
      f"MC_{idx_t + 1:02d}_{cat}",
      pert,
      names8,
      q8,
      scale_height_err_mm=(0.0, 1.0, -1.2, 0.6),
      scale_noise_g=50.0,
      encoder_bias_deg=0.2,
      imu_bias_deg=(0.20, -0.20),
      seed=100 + idx_t,
    )
    r["category"] = cat
    mc_results.append(r)

  # --- Plot 1: E1-E6 Core Validation Figure ---
  fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8), dpi=140)
  fig.patch.set_facecolor("#0f141c")
  for ax in axes.flat:
    ax.set_facecolor("#151c28")
    ax.tick_params(colors="#d0d8e8", labelsize=9)
    ax.xaxis.label.set_color("#d0d8e8")
    ax.yaxis.label.set_color("#d0d8e8")
    ax.title.set_color("#f0f4fc")
    ax.grid(True, color="#2a3548", linestyle="--", linewidth=0.6)
    for sp in ax.spines.values():
      sp.set_color("#36455e")

  e_keys = [
    "E1_quick8_ideal",
    "E2_quick8_wrong_qcmd_level",
    "E3_quick8_lab_noise",
    "E4_full48_lab_noise",
    "E5_2scale_sequential",
    "E6_multilink_distributed",
  ]
  short_lbls = [
    "E1: quick8\nIdeal",
    "E2: q_cmd\n(No IMU!)",
    "E3: quick8\nLab Noise",
    "E4: full48\nLab Noise",
    "E5: 2-Scale\nSequential",
    "E6: Multi-Link\nMass Error",
  ]
  x = np.arange(len(e_keys))
  before_mm = [experiments[k]["heldout"]["heldout_com_norm_before_mm"] for k in e_keys]
  after_mm = [experiments[k]["heldout"]["heldout_com_norm_after_mm"] for k in e_keys]

  ax = axes[0, 0]
  ax.bar(
    x - 0.18, before_mm, 0.34, color="#ef5350", alpha=0.85, label="Before SysID (CAD)"
  )
  ax.bar(x + 0.18, after_mm, 0.34, color="#66bb6a", alpha=0.92, label="After L2 SysID")
  ax.axhline(5.0, color="#ffd54f", ls="--", lw=1.2, label="Target Gate (5.0 mm)")
  ax.set_xticks(x)
  ax.set_xticklabels(short_lbls, fontsize=8)
  ax.set_ylabel("Held-Out Whole-Body CoM XY RMSE (mm)")
  ax.set_title("1. Held-Out Unseen-Pose CoM Error: Before vs After L2 SysID")
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  # Panel 2: Torso dx/dy exact recovery on E1, E3, E4, E5
  ax = axes[0, 1]
  t_keys = [
    "E1_quick8_ideal",
    "E3_quick8_lab_noise",
    "E4_full48_lab_noise",
    "E5_2scale_sequential",
  ]
  t_lbls = ["E1 Ideal", "E3 quick8+Noise", "E4 full48+Noise", "E5 2-Scale"]
  xt = np.arange(len(t_keys))
  dx_errs = [experiments[k]["body_dx_err_mm"] for k in t_keys]
  dy_errs = [experiments[k]["body_dy_err_mm"] for k in t_keys]
  ax.bar(xt - 0.16, dx_errs, 0.30, color="#42a5f5", label="|dx_err| (mm)")
  ax.bar(xt + 0.16, dy_errs, 0.30, color="#ab47bc", label="|dy_err| (mm)")
  ax.axhline(5.0, color="#ffd54f", ls="--", lw=1.2, label="5 mm Gate")
  ax.set_xticks(xt)
  ax.set_xticklabels(t_lbls, fontsize=8.5)
  ax.set_ylabel("Torso CoM Recovery Error (mm)")
  ax.set_title("2. Torso CoM (dx=+25mm, dy=-12mm) Exact Recovery Error")
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  # Panel 3: E1 4-scale force traces over time
  ax = axes[1, 0]
  t_tr = np.asarray(e1_trace["t"])
  kg_tr = np.asarray(e1_trace["kg"])
  colors = ["#42a5f5", "#26c6da", "#ffa726", "#ff7043"]
  s_names = ["LW1 (Rear-L)", "RW1 (Rear-R)", "LW2 (Front-L)", "RW2 (Front-R)"]
  for i in range(4):
    ax.plot(t_tr, kg_tr[:, i], color=colors[i], lw=1.6, label=s_names[i])
  ax.plot(
    t_tr, np.sum(kg_tr, axis=1), "--", color="#e0e0e0", lw=1.4, label="Sum (Total Mass)"
  )
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Vertical Scale Reading (kg)")
  ax.set_title("3. Live 4-Scale Readings Across 8 Pure-PD Static Poses (E1)")
  ax.legend(
    facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=7.8, ncol=2
  )

  # Panel 4: E7 12-Trial Randomized Part Mass & CoM Monte Carlo
  ax = axes[1, 1]
  xmc = np.arange(len(mc_results))
  mc_b = [r["heldout"]["heldout_com_norm_before_mm"] for r in mc_results]
  mc_a = [r["heldout"]["heldout_com_norm_after_mm"] for r in mc_results]
  cat_colors = {
    "torso_only": "#66bb6a",
    "multi_part_sym": "#42a5f5",
    "asym_heavy_part": "#ffa726",
  }
  bar_cols = [cat_colors[r["category"]] for r in mc_results]
  ax.bar(
    xmc - 0.18, mc_b, 0.34, color="#ef5350", alpha=0.55, label="Before SysID (CAD)"
  )
  ax.bar(
    xmc + 0.18,
    mc_a,
    0.34,
    color=bar_cols,
    alpha=0.95,
    label="After SysID (Green=Torso, Blue=Sym, Org=Asym)",
  )
  ax.axhline(5.0, color="#ffd54f", ls="--", lw=1.2, label="5 mm Gate")
  ax.set_xticks(xmc)
  ax.set_xticklabels([f"T{i + 1}" for i in range(len(mc_results))], fontsize=8)
  ax.set_xlabel(
    "Randomized Trial (T1-4 Torso | T5-8 Sym Parts | T9-12 Asym Heavy Part)"
  )
  ax.set_ylabel("Held-Out Whole-Body CoM XY RMSE (mm)")
  ax.set_title("4. E7 12-Trial Part Mass/CoM Randomization (Held-Out Poses)")
  ax.legend(
    facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=7.5
  )

  fig.suptitle(
    "Gensong 83.3 kg L2 4-Scale Weighing & CoM SysID — Full-Physics MuJoCo Validation",
    color="#ffffff",
    fontsize=13,
    fontweight="bold",
  )
  fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
  plot_path = out_dir / "l2_scale_validation_report.png"
  fig.savefig(str(plot_path), facecolor=fig.get_facecolor())
  plt.close(fig)

  report = {
    "experiments": experiments,
    "monte_carlo_12": mc_results,
    "monte_carlo_summary": {
      cat: {
        "trials": len([r for r in mc_results if r["category"] == cat]),
        "max_mass_err_kg": round(
          max(r["mass_err_kg"] for r in mc_results if r["category"] == cat), 4
        ),
        "mean_heldout_before_mm": round(
          float(
            np.mean(
              [
                r["heldout"]["heldout_com_norm_before_mm"]
                for r in mc_results
                if r["category"] == cat
              ]
            )
          ),
          2,
        ),
        "mean_heldout_after_mm": round(
          float(
            np.mean(
              [
                r["heldout"]["heldout_com_norm_after_mm"]
                for r in mc_results
                if r["category"] == cat
              ]
            )
          ),
          2,
        ),
        "max_heldout_after_mm": round(
          max(
            r["heldout"]["heldout_com_norm_after_mm"]
            for r in mc_results
            if r["category"] == cat
          ),
          2,
        ),
      }
      for cat in ("torso_only", "multi_part_sym", "asym_heavy_part")
    },
    "artifacts": {
      "report_plot": str(plot_path),
      "video": str(out_dir / "l2_scale_sim_demo.mp4") if render_video else None,
    },
  }
  json_path = out_dir / "l2_scale_validation_report.json"
  json_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
  )
  return report


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Full-physics MuJoCo 4-wheel scale L2 SysID validation."
  )
  parser.add_argument(
    "--out-dir", type=Path, default=Path("outputs/l2_scale_sim_validation")
  )
  parser.add_argument("--render-video", action="store_true")
  parser.add_argument("--mc-trials", type=int, default=12)
  args = parser.parse_args()
  rep = run_all_validation_experiments(
    out_dir=args.out_dir,
    render_video=args.render_video,
    mc_trials=args.mc_trials,
  )
  # Print concise summary table
  for k, v in rep["experiments"].items():
    print(
      f"{k:28s} | mass_err={v['mass_err_kg']:.3f}kg | "
      f"body_err=({v['body_dx_err_mm']:4.1f}, {v['body_dy_err_mm']:4.1f})mm | "
      f"heldout_CoM: {v['heldout']['heldout_com_norm_before_mm']:5.2f} -> "
      f"{v['heldout']['heldout_com_norm_after_mm']:5.2f}mm | "
      f"min_w={v['sim_safety']['min_wheel_kg']:4.1f}kg tilt={v['sim_safety']['max_tilt_deg']:4.1f}deg"
    )
  print("\nMonte Carlo 12-Trial Summary:")
  print(json.dumps(rep["monte_carlo_summary"], indent=2))


if __name__ == "__main__":
  main()
