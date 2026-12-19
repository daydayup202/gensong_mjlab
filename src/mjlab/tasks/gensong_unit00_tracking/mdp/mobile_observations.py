"""Deployable mobile-base actor observations and privileged critic observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_actions import (
  Unit00MobileResidualPDAction,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_commands import (
  Unit00MobileTrackingCommand,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (
  world_to_body_planar_vel_torch,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

BASE_ACC_OBS_SCALE: float = 0.25
WHEEL_VEL_OBS_SCALE: float = 0.1


def _get_mobile_cmd(
  env: ManagerBasedRlEnv, command_name: str
) -> Unit00MobileTrackingCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, Unit00MobileTrackingCommand)
  return term


def _get_mobile_action(
  env: ManagerBasedRlEnv, action_name: str
) -> Unit00MobileResidualPDAction:
  term = env.action_manager.get_term(action_name)
  assert isinstance(term, Unit00MobileResidualPDAction)
  return term


# --- Deployable actor observations (wheel odometry / IMU / chassis planner) ---


def base_vel_body(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(3,) Body-frame planar velocity [vx_b, vy_b, wz_b] (m/s, m/s, rad/s)."""
  return _get_mobile_cmd(env, command_name).base_vel_body


def base_acc_body(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(3,) Deployable finite-diff body-frame acceleration scaled by BASE_ACC_OBS_SCALE."""
  return _get_mobile_cmd(env, command_name).base_acc_body * BASE_ACC_OBS_SCALE


def base_cmd_curr(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(2,) Current body-frame chassis command [vx_cmd(t), wz_cmd(t)]."""
  return _get_mobile_cmd(env, command_name).base_cmd_curr


def future_base_cmd(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(4*2=8,) Future chassis velocity preview [vx_cmd, wz_cmd] at (20, 40, 80, 160 ms)."""
  cmd = _get_mobile_cmd(env, command_name)
  return cmd.future_base_cmd.reshape(env.num_envs, -1)


# --- Privileged critic-only mobile observations (simulation only) ---


def base_qacc_body(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(3,) Privileged instantaneous MuJoCo planar base acceleration in body frame."""
  cmd = _get_mobile_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  yaw = robot.data.joint_pos[:, cmd.base_joint_ids[2]]
  qacc = robot.data.joint_acc[:, cmd.base_joint_ids]
  acc_b = world_to_body_planar_vel_torch(
    yaw=yaw, vx_world=qacc[:, 0], vy_world=qacc[:, 1], wz=qacc[:, 2]
  )
  return torch.clamp(acc_b, -10.0, 10.0) * BASE_ACC_OBS_SCALE


def drive_wheel_vel(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(2,) Privileged drive-wheel angular velocities scaled by WHEEL_VEL_OBS_SCALE."""
  cmd = _get_mobile_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  return robot.data.joint_vel[:, cmd.drive_wheel_ids] * WHEEL_VEL_OBS_SCALE


def wheel_torque_norm(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> torch.Tensor:
  """(2,) Privileged normalized drive-wheel torques in [-1, 1]."""
  return _get_mobile_action(env, action_name).last_wheel_torque_norm


def base_vel_track_err_norm(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(1,) Privileged L2 norm of base velocity tracking error [vx_err, wz_err]."""
  cmd = _get_mobile_cmd(env, command_name)
  err_vx = cmd.base_cmd_curr[:, 0] - cmd.base_vel_body[:, 0]
  err_wz = cmd.base_cmd_curr[:, 1] - cmd.base_vel_body[:, 2]
  return torch.sqrt(err_vx * err_vx + err_wz * err_wz + 1e-8).unsqueeze(-1)
