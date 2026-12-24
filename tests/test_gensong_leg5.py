"""Leg_5 regression vectors. No hardware, ROS installation or external files."""

import math
import xml.etree.ElementTree as ET
from dataclasses import replace

import mujoco
import pytest

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  DEFAULT_Q_SIM2REAL_4W,
  GENSONG_SIM2REAL_XML,
  SIM2REAL_ALL_ACTIVE_JOINTS,
)
from mjlab.asset_zoo.robots.gensong_gs.leg5_audit import audit_leg5
from mjlab.asset_zoo.robots.gensong_gs.leg5_coordinates import (
  AXES,
  MODEL_TRAVEL,
  counts_per_turn,
  device_angle,
  device_counts,
  read_leg5_frames,
  validate_leg5_policy,
)


def _config(hal=False):
  groups = {}
  for key, side, start, sign in (("X5", "left", 15, -1), ("X6", "right", 20, 1)):
    end = sign * (-1.396263 if hal else 1.311964)
    groups[key] = {
      "name": f"joint_{side}_leg",
      "motorNum": 5,
      "isUse": True,
      "slaveNo": list(range(start, start + 5)),
      "property": {
        "ratio": [101, 101, 121, 101, 81],
        "orien": [-1, -1, -1, 1, -1],
        "offset": [0] * 4 + [0 if hal else end],
        "negLimit": [0] * 4 + [min(end, 0)],
        "posLimit": [0] * 4 + [max(end, 0)],
      },
    }
  return groups


@pytest.mark.parametrize(
  "name,sign", [("joint_left_leg_5", -1), ("joint_right_leg_5", 1)]
)
@pytest.mark.parametrize(
  "mode,cpr,standby,ros_max,hal_max",
  [
    (0, 262144, 3, 54737, 58254),
    (1, 5308416, 54, 1108427, 1179648),
    (2, 5308416, 54, 1108427, 1179648),
  ],
)
def test_bidirectional(name, sign, mode, cpr, standby, ros_max, hal_max):
  h = read_leg5_frames(_config(True), "hal")[name]
  r = read_leg5_frames(_config(), "ros")[name]
  assert counts_per_turn(mode) == cpr
  assert r.count_limits(mode) == sorted([0, sign * ros_max])
  assert h.count_limits(mode) == sorted([0, sign * hal_max])
  q0 = DEFAULT_Q_SIM2REAL_4W[name]
  assert device_counts(r.to_device(q0), mode) == sign * standby
  assert r.margin(q0) == pytest.approx(0.000064)
  assert h.margin(q0) < 0  # applying model q directly to the HAL is inconsistent
  assert r.convert(q0, h) == pytest.approx(-sign * 0.000064)
  assert r.from_device(0) == sign * 1.311964
  assert r.from_device(sign * math.radians(10)) == pytest.approx(sign * 1.1374310748)
  assert h.margin(h.from_device(-sign * math.radians(10))) < 0
  assert r.margin(h.convert(-sign * 1.396263, r)) == pytest.approx(-0.084299)
  for q in (
    r.low,
    r.high,
    q0,
    0,
    sign * MODEL_TRAVEL,
    sign * 0.3119,
    sign * (MODEL_TRAVEL - 1e-5),
    sign * (MODEL_TRAVEL + 1e-5),
    math.radians(-10),
    math.radians(10),
  ):
    device = r.to_device(q)
    assert h.convert(r.convert(q, h), r) == pytest.approx(q)
    assert h.to_device(r.convert(q, h)) == pytest.approx(device)
    assert r.from_device(device + 0.01) == pytest.approx(q - 0.01)
    measured = r.from_device(device_angle(device_counts(device, mode), mode))
    assert abs(measured - q) <= math.pi / cpr + 1e-15


def test_invalid_inputs_and_rounding():
  for sign in (-1, 1):
    assert device_counts(sign * math.pi / 262144, 0) == sign
  for mode in (None, True, 0.0, -1, 3):
    with pytest.raises(ValueError):
      device_counts(0, mode)
  for count in (True, 2**31, -(2**31) - 1, 1.5):
    with pytest.raises(ValueError):
      device_angle(count, 0)
  left, right = read_leg5_frames(_config(), "ros").values()
  with pytest.raises(ValueError):
    left.convert(0, right)
  for value in (True, math.nan, math.inf, "1"):
    with pytest.raises(ValueError):
      right.to_device(value)
  replace(left, offset=left.offset + 1e-13)
  with pytest.raises(ValueError):
    replace(left, offset=left.offset + 1e-9)


@pytest.mark.parametrize(
  "field,value",
  [
    ("orien", 1),
    ("orien", -1.1),
    ("ratio", 80),
    ("negLimit", -1.396263),
    ("offset", 0),
    ("offset", math.nan),
    ("posLimit", -1.4),
  ],
)
def test_mixed_config_rejected(field, value):
  ec = _config()
  ec["X5"]["property"][field][4] = value
  with pytest.raises(ValueError):
    read_leg5_frames(ec, "ros")
  with pytest.raises(ValueError):
    read_leg5_frames(_config(True), "ros")


def test_side_and_duplicate_slaves():
  ec = _config()
  ec["X6"]["slaveNo"][-1] = 19
  with pytest.raises(ValueError):
    read_leg5_frames(ec, "ros")
  with pytest.raises(ValueError):
    read_leg5_frames({**_config(), "X2": {"slaveNo": [24]}}, "ros")


def test_policy_layout_and_limits():
  names = list(SIM2REAL_ALL_ACTIVE_JOINTS)
  ros = {
    "joint_names": names,
    "default_q": [DEFAULT_Q_SIM2REAL_4W[n] for n in names],
    "joints_low": [0.0] * 24,
    "joints_high": [0.0] * 24,
  }
  ros["joints_low"][16], ros["joints_high"][21] = -MODEL_TRAVEL, MODEL_TRAVEL
  policy = {
    "command_labels": [
      n + ("/target_dq" if "wheel" in n else "/target_q") for n in names
    ],
    "action_scale": [0.1] * 24,
    "action_clip": 10,
    "upper_pad_dim": 12,
    "num_actions": 12,
    "num_obs": 81,
    "cmd_dim": 5,
    "history_length": 8,
    "history_order": "oldest_to_newest",
    "obs_exclude_wheel_pos": True,
    "wheel_joint_names": names[-2:],
    "dof_pos_scale": 1,
    "dof_vel_scale": 0.05,
  }
  doc = {
    "/**": {"ros__parameters": ros},
    "gsrobot_deploy_node": {"ros__parameters": {"policy": policy}},
  }
  validate_leg5_policy(doc)
  for arr in (
    policy["command_labels"],
    policy["action_scale"],
    ros["default_q"],
    ros["joint_names"],
    ros["joints_high"],
  ):
    old = arr[21]
    arr[21] = arr[16] if arr[16] != old else -old
    with pytest.raises(ValueError):
      validate_leg5_policy(doc)
    arr[21] = old


def test_real_model_fk_and_action_limits():
  model = mujoco.MjModel.from_xml_path(str(GENSONG_SIM2REAL_XML))
  axes = audit_leg5(model, _config(), None, (), ())["axes"]
  for name, (_, _, sign) in AXES.items():
    row = axes[name]
    assert row["model_margin_rad"] == pytest.approx(0.000063998724138)
    assert row["policy_unclamped_rad"] == pytest.approx(
      sorted([sign * 2.3119, sign * 0.3119])
    )
    assert row["controller_clamped_rad"] == pytest.approx(
      sorted([sign * MODEL_TRAVEL, sign * 0.3119])
    )
    assert row["fk"]["standby"]["wheelbase_mm"] == pytest.approx(339.282, abs=0.001)
    assert row["fk"]["mid"]["wheel_bottom_delta_mm"] < -55
    assert row["fk"]["zero"]["wheelbase_mm"] < 4
    assert row["fk"]["device_ten_deg"]["device_rad"] == pytest.approx(
      sign * math.radians(10)
    )
  j = model.joint("joint_right_leg_5")
  for array in (
    model.jnt_axis[j.id],
    model.jnt_range[j.id],
    model.qpos0[model.jnt_qposadr[j.id] :],
  ):
    old = array[0]
    array[0] = 0.001
    with pytest.raises(ValueError, match="axis/range/ref"):
      audit_leg5(model, None, None, (), ())
    array[0] = old


def test_fk_rejects_shifted_wheel_and_reversed_urdf_axis(tmp_path):
  model = mujoco.MjModel.from_xml_path(str(GENSONG_SIM2REAL_XML))
  root = ET.Element("robot")
  for side in ("left", "right"):
    for part in ("leg_1", "leg_2", "leg_3", "leg_4", "leg_5", "wheel_1", "wheel_2"):
      link = f"{side}_{part}"
      body = model.body(link)
      name = f"joint_{link}"
      joint = ET.SubElement(root, "joint", name=name, type="revolute")
      ET.SubElement(joint, "child", link=link)
      ET.SubElement(joint, "parent", link=model.body(model.body_parentid[body.id]).name)
      ET.SubElement(joint, "origin", xyz=" ".join(map(str, body.pos)), rpy="0 0 0")
      ET.SubElement(joint, "axis", xyz=" ".join(map(str, model.joint(name).axis)))
      ET.SubElement(joint, "limit", lower="-3.14", upper="3.14")
  file = tmp_path / "test.urdf"
  ET.ElementTree(root).write(file)
  audit_leg5(model, None, None, (), (file,))
  for part, tag, xyz in (
    ("leg_5", "axis", "0 1 0"),
    ("wheel_2", "origin", "0 0.043 -0.276"),
  ):
    elem = root.find(f"joint[@name='joint_right_{part}']/{tag}")
    old = elem.attrib["xyz"]
    elem.set("xyz", xyz)
    ET.ElementTree(root).write(file)
    with pytest.raises(ValueError, match="URDF/MJ"):
      audit_leg5(model, None, None, (), (file,))
    elem.set("xyz", old)
