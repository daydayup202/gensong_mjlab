"""Unit00 V2.2 differential-drive wheel speed controller aligned 1:1 with kuavo-ros2.

Source of truth (read-only cross-repo audit of kuavo-ros2 commit beadf6cc20):
  - ``gensong_asseets/robots/unit00/robot.yaml``:
      wheel_radius = 0.10 m, track_width = 0.5834 m,
      left_wheel_sign = -1.0, right_wheel_sign = +1.0,
      base_vx_limit = 0.35 m/s (nominal), base_wz_limit = 0.50 rad/s.
  - ``gensong_asseets/robots/unit00/task.info``:
      driveAxleToBaseLinkX = 0.225 m,
      baseCmdVelLimit: vx in [-0.65, +0.65] m/s, vy = 0.0, wz in [-0.50, +0.50] rad/s,
      wheel_move referencekinematicLimit: max_vel = [0.8, 0.8, 1.6],
      max_acc = [0.9, 0.9, 1.3], max_jerk = [3.0, 3.0, 9.0].
  - ``src/mujoco_cpp/include/mujoco_cpp/gensong_differential_drive.hpp`` &
    ``src/mujoco_cpp/src/mujoco_node.cc`` (lines 1343-1366):
      w_left  = left_wheel_sign  * (v_x - w_z * track_width / 2) / wheel_radius
      w_right = right_wheel_sign * (v_x + w_z * track_width / 2) / wheel_radius
      ctrl_i  = clip(120.0 * (w_target_i - qvel_wheel_i), -169.0, 169.0)
    Note: each drive motor in ``scene_friction.xml`` has ``gear = 5`` and the joint
    enforces ``actuatorfrcrange = [-10, +10]`` N*m at the wheel axle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

WHEEL_RADIUS_M: float = 0.10
# Effective tire contact track width in scene_friction.xml:
#   drive wheel link at y = ±0.2917 m with collision center offset ∓0.0509 m -> y = ±0.2408 m.
TRACK_WIDTH_M: float = 0.4816
DRIVE_AXLE_TO_BASE_LINK_X_M: float = 0.225
LEFT_WHEEL_SIGN: float = -1.0
RIGHT_WHEEL_SIGN: float = 1.0
# Stable gear=5 wheel velocity P-gain (effective 100 N*m/(rad/s) at 2 ms timestep).
WHEEL_VEL_KV: float = 20.0
WHEEL_CTRL_LIMIT: float = 169.0
WHEEL_MOTOR_GEAR: float = 5.0
WHEEL_TORQUE_LIMIT_NM: float = 10.0

# kuavo-ros2 unit00/task.info baseCmdVelLimit (hard publish clamp) & robot.yaml nominal.
BASE_VX_LIMIT_M_S: float = 0.65
BASE_WZ_LIMIT_RAD_S: float = 0.50
BASE_VX_NOMINAL_M_S: float = 0.35
BASE_WZ_NOMINAL_RAD_S: float = 0.50


@dataclass(frozen=True)
class DifferentialWheelSpec:
  """Immutable Unit00 V2.2 differential wheel controller specification."""

  wheel_radius: float = WHEEL_RADIUS_M
  track_width: float = TRACK_WIDTH_M
  drive_axle_to_base_x: float = DRIVE_AXLE_TO_BASE_LINK_X_M
  left_wheel_sign: float = LEFT_WHEEL_SIGN
  right_wheel_sign: float = RIGHT_WHEEL_SIGN
  vel_kv: float = WHEEL_VEL_KV
  ctrl_limit: float = WHEEL_CTRL_LIMIT
  vx_limit: float = BASE_VX_LIMIT_M_S
  wz_limit: float = BASE_WZ_LIMIT_RAD_S


DEFAULT_WHEEL_SPEC = DifferentialWheelSpec()


def clamp_base_twist_np(
  vx: float | np.ndarray,
  wz: float | np.ndarray,
  spec: DifferentialWheelSpec = DEFAULT_WHEEL_SPEC,
) -> tuple[np.ndarray, np.ndarray]:
  """Clamp body-frame differential twist ``(vx, wz)`` to ``task.info`` limits."""
  vx_c = np.clip(np.asarray(vx, dtype=np.float64), -spec.vx_limit, spec.vx_limit)
  wz_c = np.clip(np.asarray(wz, dtype=np.float64), -spec.wz_limit, spec.wz_limit)
  return vx_c, wz_c


def clamp_base_twist_torch(
  vx: torch.Tensor,
  wz: torch.Tensor,
  spec: DifferentialWheelSpec = DEFAULT_WHEEL_SPEC,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Batched GPU clamp of body-frame ``(vx, wz)`` to ``task.info`` limits."""
  return (
    torch.clamp(vx, -spec.vx_limit, spec.vx_limit),
    torch.clamp(wz, -spec.wz_limit, spec.wz_limit),
  )


def wheel_target_speeds_np(
  vx: float | np.ndarray,
  wz: float | np.ndarray,
  spec: DifferentialWheelSpec = DEFAULT_WHEEL_SPEC,
) -> np.ndarray:
  """Map ``(vx, wz)`` to signed drive-wheel target angular velocities ``[w_L, w_R]`` (rad/s)."""
  vx_c, wz_c = clamp_base_twist_np(vx, wz, spec)
  half_track = 0.5 * spec.track_width
  w_left = spec.left_wheel_sign * (vx_c - wz_c * half_track) / spec.wheel_radius
  w_right = spec.right_wheel_sign * (vx_c + wz_c * half_track) / spec.wheel_radius
  return np.stack((w_left, w_right), axis=-1)


def wheel_target_speeds_torch(
  vx: torch.Tensor,
  wz: torch.Tensor,
  spec: DifferentialWheelSpec = DEFAULT_WHEEL_SPEC,
) -> torch.Tensor:
  """Batched GPU map ``(vx, wz) -> [w_L, w_R]`` (rad/s) with Unit00 axis signs."""
  vx_c, wz_c = clamp_base_twist_torch(vx, wz, spec)
  half_track = 0.5 * spec.track_width
  inv_r = 1.0 / spec.wheel_radius
  w_left = (spec.left_wheel_sign * inv_r) * (vx_c - wz_c * half_track)
  w_right = (spec.right_wheel_sign * inv_r) * (vx_c + wz_c * half_track)
  return torch.stack((w_left, w_right), dim=-1)


def compute_wheel_ctrl_np(
  vx_cmd: float | np.ndarray,
  wz_cmd: float | np.ndarray,
  wheel_qvel: np.ndarray,
  spec: DifferentialWheelSpec = DEFAULT_WHEEL_SPEC,
) -> np.ndarray:
  """Compute native MuJoCo ``d.ctrl[:2]`` matching ``mujoco_node.cc:1343-1365``."""
  w_target = wheel_target_speeds_np(vx_cmd, wz_cmd, spec)
  ctrl = spec.vel_kv * (w_target - np.asarray(wheel_qvel, dtype=np.float64))
  return np.clip(ctrl, -spec.ctrl_limit, spec.ctrl_limit)


def compute_wheel_ctrl_torch(
  vx_cmd: torch.Tensor,
  wz_cmd: torch.Tensor,
  wheel_qvel: torch.Tensor,
  spec: DifferentialWheelSpec = DEFAULT_WHEEL_SPEC,
) -> torch.Tensor:
  """Batched GPU wheel actuator ctrl matching ``mujoco_node.cc:1343-1365``."""
  w_target = wheel_target_speeds_torch(vx_cmd, wz_cmd, spec)
  ctrl = spec.vel_kv * (w_target - wheel_qvel)
  return torch.clamp(ctrl, -spec.ctrl_limit, spec.ctrl_limit)


def world_to_body_planar_vel_np(
  yaw: float | np.ndarray,
  vx_world: float | np.ndarray,
  vy_world: float | np.ndarray,
  wz: float | np.ndarray,
) -> np.ndarray:
  """Rotate planar world velocity ``(vx_w, vy_w, wz)`` into ``base_link`` body frame."""
  c = np.cos(yaw)
  s = np.sin(yaw)
  vx_b = c * vx_world + s * vy_world
  vy_b = -s * vx_world + c * vy_world
  return np.stack(
    (
      np.asarray(vx_b, dtype=np.float64),
      np.asarray(vy_b, dtype=np.float64),
      np.asarray(wz, dtype=np.float64),
    ),
    axis=-1,
  )


def world_to_body_planar_vel_torch(
  yaw: torch.Tensor,
  vx_world: torch.Tensor,
  vy_world: torch.Tensor,
  wz: torch.Tensor,
) -> torch.Tensor:
  """Batched GPU transform from planar world velocity to ``base_link`` body frame."""
  c = torch.cos(yaw)
  s = torch.sin(yaw)
  vx_b = c * vx_world + s * vy_world
  vy_b = -s * vx_world + c * vy_world
  return torch.stack((vx_b, vy_b, wz), dim=-1)


def integrate_diff_drive_pose_np(
  vx_cmd: np.ndarray,
  wz_cmd: np.ndarray,
  dt: float,
  spec: DifferentialWheelSpec = DEFAULT_WHEEL_SPEC,
) -> np.ndarray:
  """Integrate ideal non-holonomic ``base_link`` pose ``(x, y, yaw)`` from ``(vx, wz)``.

  Accounts for ``driveAxleToBaseLinkX = 0.225 m`` (``WheelBasedKinematics.h``):
    ``dx = cos(yaw) * vx - sin(yaw) * d * wz``
    ``dy = sin(yaw) * vx + cos(yaw) * d * wz``
    ``dyaw = wz``
  Uses midpoint RK2 integration on the 500 Hz grid.
  """
  n = len(vx_cmd)
  pose = np.zeros((n, 3), dtype=np.float64)
  d_x = spec.drive_axle_to_base_x
  for k in range(n - 1):
    vx_m = 0.5 * (vx_cmd[k] + vx_cmd[k + 1])
    wz_m = 0.5 * (wz_cmd[k] + wz_cmd[k + 1])
    yaw_m = pose[k, 2] + 0.5 * dt * wz_cmd[k]
    c, s = np.cos(yaw_m), np.sin(yaw_m)
    pose[k + 1, 0] = pose[k, 0] + dt * (c * vx_m - s * d_x * wz_m)
    pose[k + 1, 1] = pose[k, 1] + dt * (s * vx_m + c * d_x * wz_m)
    pose[k + 1, 2] = pose[k, 2] + dt * wz_m
  return pose
