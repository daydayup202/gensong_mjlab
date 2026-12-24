"""Offline 4W leg_5 position conventions. No calibration or command authority."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  DEFAULT_Q_SIM2REAL_4W,
  SIM2REAL_4W_LEG_ACTION_SCALE,
  SIM2REAL_ALL_ACTIVE_JOINTS,
  SIM2REAL_WHEEL_JOINTS,
)

# Reference values identify the two snapshots, not measured mechanical stops.
AXES = {"joint_left_leg_5": ("X5", 19, -1), "joint_right_leg_5": ("X6", 24, 1)}
MODEL_TRAVEL = 1.311963998724138
ROS_SHIFT = 1.311964
HAL_TRAVEL = 1.396263
LEG5_SCALE = SIM2REAL_4W_LEG_ACTION_SCALE["joint_.*_leg_5"]
ACTION_CLIP = 10.0


def _number(value: Any) -> float:
  if type(value) not in (float, int) or not math.isfinite(value):
    raise ValueError(f"Expected a finite number, got {value!r}")
  return float(value)


def _expect(value: Any, expected: float, field: str, atol: float = 1e-12) -> None:
  if abs(_number(value) - expected) > atol:
    raise ValueError(f"{field}: expected {expected}, got {value}")


def counts_per_turn(mode: int) -> int:
  """Ti5 position hypotheses only. No fallback for missing 0x2016."""
  if type(mode) is not int or mode not in (0, 1, 2):
    raise ValueError(f"Unknown encoder mode {mode!r}")
  return 262144 if mode == 0 else 65536 * 81


def device_counts(device_rad: float, mode: int) -> int:
  """Nearest position count with C++ llround tie handling."""
  scaled = _number(device_rad) * counts_per_turn(mode) / math.tau
  if not -(2**31) - 0.5 < scaled < 2**31 - 0.5:
    raise ValueError("Position outside signed 32-bit counts")
  whole = math.trunc(scaled)
  return whole + (1 if scaled >= 0 else -1) * int(abs(scaled - whole) >= 0.5)


def device_angle(counts: int, mode: int) -> float:
  if type(counts) is not int or not -(2**31) <= counts < 2**31:
    raise ValueError("Expected signed 32-bit counts")
  return counts * math.tau / counts_per_turn(mode)


@dataclass(frozen=True)
class Leg5Frame:
  """Unclamped affine transform. Negative margin means outside this frame."""

  name: str
  convention: Literal["hal", "ros"]
  orien: int
  offset: float
  low: float
  high: float

  def __post_init__(self) -> None:
    if self.name not in AXES or self.convention not in ("hal", "ros"):
      raise ValueError("Unknown leg_5 frame")
    if type(self.orien) is not int or self.orien != -1:
      raise ValueError(f"{self.name}: invalid orien")
    sign = AXES[self.name][2]
    offset = sign * ROS_SHIFT if self.convention == "ros" else 0.0
    end = offset if self.convention == "ros" else -sign * HAL_TRAVEL
    for field, expected in (
      ("offset", offset),
      ("low", min(0, end)),
      ("high", max(0, end)),
    ):
      _expect(getattr(self, field), expected, f"{self.name} {self.convention} {field}")

  def to_device(self, joint_rad: float) -> float:
    return self.orien * _number(joint_rad) + self.offset

  def from_device(self, device_rad: float) -> float:
    return self.orien * (_number(device_rad) - self.offset)

  def convert(self, joint_rad: float, target: Leg5Frame) -> float:
    if self.name != target.name:
      raise ValueError("Cannot convert between different axes")
    return target.from_device(self.to_device(joint_rad))

  def margin(self, joint_rad: float) -> float:
    q = _number(joint_rad)
    return min(q - self.low, self.high - q)

  def count_limits(self, mode: int) -> list[int]:
    return sorted(device_counts(self.to_device(q), mode) for q in (self.low, self.high))


def read_leg5_frames(
  config: dict[str, Any], convention: Literal["hal", "ros"]
) -> dict[str, Leg5Frame]:
  """Validate identity, sign, ratio and paired offset/limits before conversion."""
  frames = {}
  for name, (key, slave, _) in AXES.items():
    group = config[key]
    slaves = group["slaveNo"]
    if (
      group["name"] != name[:-2]
      or group["isUse"] is not True
      or group["motorNum"] != 5
      or slaves != list(range(slave - 4, slave + 1))
      or any(type(n) is not int for n in slaves)
      or sum(g["slaveNo"].count(slave) for g in config.values()) != 1
    ):
      raise ValueError(f"{key}: expected {name} at slave {slave}")
    prop = group["property"]
    for key_name in ("ratio", "orien", "offset", "negLimit", "posLimit"):
      if not isinstance(prop[key_name], list) or len(prop[key_name]) != 5:
        raise ValueError(f"{name}: invalid {key_name} array")
    _expect(prop["ratio"][4], 81, f"{name} ratio")
    frames[name] = Leg5Frame(
      name,
      convention,
      prop["orien"][4],
      prop["offset"][4],
      prop["negLimit"][4],
      prop["posLimit"][4],
    )
  return frames


def validate_leg5_policy(doc: dict[str, Any]) -> None:
  """Check the 4W ROS 24-slot layout, standby pose and leg_5 action bounds."""
  shared = doc["/**"]["ros__parameters"]
  policy = doc["gsrobot_deploy_node"]["ros__parameters"]["policy"]
  names = list(SIM2REAL_ALL_ACTIVE_JOINTS)
  labels = [
    f"{n}/target_dq" if n in SIM2REAL_WHEEL_JOINTS else f"{n}/target_q" for n in names
  ]
  if shared["joint_names"] != names or policy["command_labels"] != labels:
    raise ValueError("4W joint_names or command_labels order mismatch")
  if (
    policy["wheel_joint_names"] != list(SIM2REAL_WHEEL_JOINTS)
    or policy["obs_exclude_wheel_pos"] is not True
    or policy["history_order"] != "oldest_to_newest"
  ):
    raise ValueError("4W wheel or history layout mismatch")
  for field, value in (
    ("num_obs", 81),
    ("cmd_dim", 5),
    ("history_length", 8),
    ("num_actions", 12),
    ("upper_pad_dim", 12),
    ("action_clip", ACTION_CLIP),
    ("dof_pos_scale", 1.0),
    ("dof_vel_scale", 0.05),
  ):
    _expect(policy[field], value, field)
  for values in (
    shared["default_q"],
    shared["joints_low"],
    shared["joints_high"],
    policy["action_scale"],
  ):
    if not isinstance(values, list) or len(values) != len(names):
      raise ValueError("Expected 24 policy entries")
    for val in values:
      _number(val)
  for idx, name in enumerate(names):
    _expect(shared["default_q"][idx], DEFAULT_Q_SIM2REAL_4W[name], f"{name} default_q")
    if name in AXES:
      end = AXES[name][2] * MODEL_TRAVEL
      _expect(policy["action_scale"][idx], LEG5_SCALE, f"{name} action_scale")
      _expect(shared["joints_low"][idx], min(0, end), f"{name} joints_low")
      _expect(shared["joints_high"][idx], max(0, end), f"{name} joints_high")
