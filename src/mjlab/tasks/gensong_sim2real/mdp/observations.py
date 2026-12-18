"""Pure proprioceptive IMU-sensor observations & privileged Critic observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def imu_ang_vel(
  env: ManagerBasedRlEnv,
  sensor_name: str = "robot/imu_gyro",
) -> torch.Tensor:
  """IMU angular velocity from MuJoCo `<gyro site='imu'/>` (tracks dr.site_quat)."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, BuiltinSensor)
  return sensor.data


def imu_projected_gravity(
  env: ManagerBasedRlEnv,
  sensor_name: str = "robot/imu_quat",
) -> torch.Tensor:
  """Projected gravity in IMU site frame computed from `<framequat objname='imu'/>`.

  Strictly tracks `dr.site_quat` randomization and matches `gs_policy.cpp::getGravityOrientation`.
  """
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, BuiltinSensor)
  quat_wxyz = sensor.data  # (N, 4) [w, x, y, z]
  g_world = torch.zeros(
    (quat_wxyz.shape[0], 3), dtype=quat_wxyz.dtype, device=quat_wxyz.device
  )
  g_world[:, 2] = -1.0
  return quat_apply_inverse(quat_wxyz, g_world)


def last_action_24d_padded(
  env: ManagerBasedRlEnv,
  upper_pad_dim: int = 12,
) -> torch.Tensor:
  """Return unified 24D last_action aligned with `SIM2REAL_ALL_ACTIVE_JOINTS`.

  In Stage 1 / Stage 2a (12D lower-body actions), prepends `upper_pad_dim=12` zeros
  so the ONNX observation contract (81D per frame) stays invariant when unlocking
  upper-body actions in Stage 2b / Stage 3.
  """
  act = env.action_manager.action
  if act.shape[1] == 24 or upper_pad_dim == 0:
    return act
  zeros = torch.zeros((act.shape[0], upper_pad_dim), dtype=act.dtype, device=act.device)
  return torch.cat([zeros, act], dim=-1)


def privileged_wheel_contact_forces(
  env: ManagerBasedRlEnv,
  sensor_name: str = "wheel_contacts",
) -> torch.Tensor:
  """Privileged 3D net ground reaction forces on all 4 wheels (12D) for Critic."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  assert sensor.data.force is not None
  # (N, 4, 3) -> (N, 12), normalized by nominal robot weight (~817 N)
  return sensor.data.force.reshape(env.num_envs, -1) / 817.5


def privileged_wheel_slip(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
  wheel_radius: float = 0.107,
) -> torch.Tensor:
  """Privileged longitudinal wheel slip [v_wheel_L - v_x, v_wheel_R - v_x] for Critic."""
  robot: Entity = env.scene[asset_cfg.name]
  w_ids, _ = robot.find_joints(("joint_left_wheel_1", "joint_right_wheel_1"))
  # Left wheel axis +Y (+dq moves forward), right wheel axis -Y (-dq moves forward)
  dq_l = robot.data.joint_vel[:, w_ids[0]]
  dq_r = -robot.data.joint_vel[:, w_ids[1]]
  vx_b = robot.data.root_link_lin_vel_b[:, 0]
  return torch.stack([dq_l * wheel_radius - vx_b, dq_r * wheel_radius - vx_b], dim=-1)
