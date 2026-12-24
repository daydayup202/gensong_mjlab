"""Offline leg_5 coordinate and wheel-centre checks for the Gensong 4W model."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import DEFAULT_Q_SIM2REAL_4W
from mjlab.asset_zoo.robots.gensong_gs.leg5_coordinates import (
  ACTION_CLIP,
  AXES,
  LEG5_SCALE,
  MODEL_TRAVEL,
  Leg5Frame,
  device_counts,
  read_leg5_frames,
  validate_leg5_policy,
)


def _urdf_fk(root: ET.Element, side: str, q5: float) -> dict[str, np.ndarray]:
  """Independent transforms from waist2, stopping at wheel centres before wheel spin."""
  frames = {"waist2": np.eye(4)}
  for part in ("leg_1", "leg_2", "leg_3", "leg_4", "leg_5", "wheel_1", "wheel_2"):
    link = f"{side}_{part}"
    name = f"joint_{link}"
    joints = root.findall(f"joint[@name='{name}']")
    if len(joints) != 1 or joints[0].find("child").attrib["link"] != link:
      raise ValueError(f"Missing/duplicate or misnamed URDF joint {name}")
    joint = joints[0]
    origin = joint.find("origin").attrib
    t = np.eye(4)
    t[:3, 3] = list(map(float, origin["xyz"].split()))
    rot = Rotation.from_euler("xyz", list(map(float, origin["rpy"].split())))
    if part.startswith("leg_"):
      axis = np.array(list(map(float, joint.find("axis").attrib["xyz"].split())))
      if joint.get("type") != "revolute" or abs(np.linalg.norm(axis) - 1) > 1e-10:
        raise ValueError(f"Invalid URDF revolute axis {name}")
      if part == "leg_5":
        limit = joint.find("limit").attrib
        if not float(limit["lower"]) <= q5 <= float(limit["upper"]):
          raise ValueError(f"{name} sample outside URDF range")
      q = q5 if part == "leg_5" else DEFAULT_Q_SIM2REAL_4W[name]
      rot = rot * Rotation.from_rotvec(axis * q)
    t[:3, :3] = rot.as_matrix()
    frames[link] = frames[joint.find("parent").attrib["link"]] @ t
  return frames


def _compare_fk(
  root: ET.Element, data: mujoco.MjData, side: str, q5: float
) -> np.ndarray:
  frames = _urdf_fk(root, side, q5)
  waist = data.body("waist2")
  # A known URDF right leg_3 lateral offset affects absolute, not local, FK.
  # Keep the absolute residual visible and check the whole leg_4 subtree separately.
  deltas = []
  for part in ("leg_4", "leg_5", "wheel_1", "wheel_2"):
    link = f"{side}_{part}"
    body = data.body(link)
    r = waist.xmat.reshape(3, 3).T
    delta = frames[link][:3, 3] - r @ (body.xpos - waist.xpos)
    if not np.allclose(
      frames[link][:3, :3], r @ body.xmat.reshape(3, 3), atol=1e-9, rtol=0
    ):
      raise ValueError(f"{link} URDF/MJ orientation mismatch at {q5}")
    deltas.append(delta)
  if not np.allclose(deltas, deltas[0], atol=1e-9, rtol=0):
    raise ValueError(f"{side} URDF/MJ local wheel centre mismatch at {q5}")
  if not np.allclose(deltas[-1], 0, atol=1e-9, rtol=0) and not (
    side == "right" and np.allclose(deltas[-1], [0, -0.001, 0], atol=1e-9, rtol=0)
  ):
    raise ValueError(f"{side} unexpected URDF/MJ waist-relative delta {deltas[-1]}")
  return deltas[-1]


def _frame_report(ros: Leg5Frame, hal: Leg5Frame | None, q0: float) -> dict[str, Any]:
  d0 = ros.to_device(q0)
  report: dict[str, Any] = {
    "standby_device_rad": d0,
    "ros_limits_rad": [ros.low, ros.high],
    "standby_ros_margin_rad": ros.margin(q0),
    "counts_by_hypothetical_mode": {},
  }
  if hal:
    report.update(
      hal_limits_as_ros_rad=sorted(hal.convert(q, ros) for q in (hal.low, hal.high)),
      standby_hal_rad=ros.convert(q0, hal),
      standby_hal_margin_rad=hal.margin(ros.convert(q0, hal)),
      ros_minus_hal_rad=hal.convert(0, ros),
    )
  for mode in (0, 1, 2):
    lo, hi = ros.count_limits(mode)
    c = device_counts(d0, mode)
    entry = {
      "ros_limits": [lo, hi],
      "standby": c,
      "standby_margin": min(c - lo, hi - c),
    }
    if hal:
      entry["hal_limits"] = hal.count_limits(mode)
    report["counts_by_hypothetical_mode"][mode] = entry
  return report


def audit_leg5(
  model: mujoco.MjModel,
  ros_config: dict[str, Any] | None,
  hal_path: Path | None,
  policies: tuple[Path, ...],
  urdfs: tuple[Path, ...],
) -> dict[str, Any]:
  """Audit model and any supplied reference files. Does not certify hardware."""
  ros = read_leg5_frames(ros_config, "ros") if ros_config is not None else {}
  hal = {}
  if hal_path is not None:
    if not ros:
      raise ValueError("HAL comparison requires a ROS ecConfig")
    hal = read_leg5_frames(json.loads(hal_path.read_text()), "hal")
  for policy in policies:
    validate_leg5_policy(yaml.safe_load(policy.read_text()))
  roots = {str(path): ET.parse(path).getroot() for path in urdfs}
  data = mujoco.MjData(model)
  for joint, q in DEFAULT_Q_SIM2REAL_4W.items():
    data.joint(joint).qpos[0] = q

  results = {}
  for name, (_, slave, sign) in AXES.items():
    side = name.split("_")[1]
    jid = model.joint(name).id
    bounds = sorted([0.0, sign * MODEL_TRAVEL])
    if (
      model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE
      or not model.jnt_limited[jid]
      or not np.allclose(model.jnt_axis[jid], [0, -sign, 0], atol=1e-12, rtol=0)
      or not np.allclose(model.jnt_range[jid], bounds, atol=1e-12, rtol=0)
      or model.qpos0[model.jnt_qposadr[jid]] != 0.0
    ):
      raise ValueError(f"{name} hinge/axis/range/ref mismatch")
    q0 = DEFAULT_Q_SIM2REAL_4W[name]
    margin = min(q0 - bounds[0], bounds[1] - q0)
    if margin <= 0 or sign * q0 != 1.3119 or LEG5_SCALE != 0.1:
      raise ValueError(f"{name} unexpected 4W default or action scale")
    raw = [q0 + a * LEG5_SCALE for a in (-ACTION_CLIP, ACTION_CLIP)]
    rows = {}
    result = {
      "slave": slave,
      "model_range_rad": bounds,
      "default_q": q0,
      "model_margin_rad": margin,
      "policy_unclamped_rad": raw,
      "controller_clamped_rad": np.clip(raw, *bounds).tolist(),
      "action_at_outer_limit": sign * margin / LEG5_SCALE,
      "fk": rows,
    }
    if ros:
      result.update(_frame_report(ros[name], hal.get(name), q0))
    samples = [
      ("zero", 0.0),
      ("ten_deg", sign * math.radians(10)),
      ("mid", sign * MODEL_TRAVEL / 2),
      ("standby", q0),
      ("limit", sign * MODEL_TRAVEL),
      ("action_inward", q0 - sign * ACTION_CLIP * LEG5_SCALE),
    ]
    if ros:
      samples.append(("device_ten_deg", ros[name].from_device(sign * math.radians(10))))
    for label, q in samples:
      data.joint(name).qpos[0] = q
      mujoco.mj_forward(model, data)
      g1, g2 = [model.geom(f"{side}_wheel_{i}_collision").id for i in (1, 2)]
      dx, _, dz = data.geom_xpos[g2] - data.geom_xpos[g1]
      height = dz + model.geom_size[g1, 0] - model.geom_size[g2, 0]
      rows[label] = {
        "q_rad": q,
        "wheelbase_mm": float(dx * 1000),
        "wheel_bottom_delta_mm": float(height * 1000),
        "urdf_minus_mj_wheel2_mm": {
          path: (_compare_fk(root, data, side, q) * 1000).tolist()
          for path, root in roots.items()
        },
      }
      if ros:
        rows[label]["device_rad"] = ros[name].to_device(q)
        if hal:
          rows[label]["hal_rad"] = ros[name].convert(q, hal[name])
    data.joint(name).qpos[0] = q0
    results[name] = result
  return {
    "ros_config_checked": bool(ros),
    "hal_config": str(hal_path) if hal_path else None,
    "policies": list(map(str, policies)),
    "urdfs": list(roots),
    "axes": results,
  }
