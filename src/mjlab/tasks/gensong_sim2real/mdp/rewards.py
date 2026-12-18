"""Sim2Real reward terms with leg_5 redline, harmonic speed limits & 2nd-order smoothness."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  SIM2REAL_JOINT_VEL_LIMITS,
)
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def track_lin_vel_x_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "sim2real_cmd",
  std: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  robot: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  err = cmd[:, 0] - robot.data.root_link_lin_vel_b[:, 0]
  return torch.exp(-(err**2) / (std**2))


def track_ang_vel_z_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "sim2real_cmd",
  std: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  robot: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  err = cmd[:, 1] - robot.data.root_link_ang_vel_b[:, 2]
  return torch.exp(-(err**2) / (std**2))


def upright_orientation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  robot: Entity = env.scene[asset_cfg.name]
  g = robot.data.projected_gravity_b
  return torch.sum(g[:, :2] ** 2, dim=-1)


def base_ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  robot: Entity = env.scene[asset_cfg.name]
  return torch.sum(robot.data.root_link_ang_vel_b[:, :2] ** 2, dim=-1)


def base_height_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "sim2real_cmd",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  robot: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  return (robot.data.root_link_pos_w[:, 2] - cmd[:, 2]) ** 2


def four_wheel_grounded_reward(
  env: ManagerBasedRlEnv,
  sensor_name: str = "wheel_contacts",
) -> torch.Tensor:
  """Fraction of the 4 wheels (wheel_1 L/R + wheel_2 L/R) in ground contact."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  assert sensor.data.found is not None
  return (sensor.data.found > 0).float().mean(dim=-1)


def leg5_torque_redline_l2(
  env: ManagerBasedRlEnv,
  soft_threshold_nm: float = 10.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Quadratic penalty when |tau(leg_5)| exceeds `soft_threshold_nm` (13.5 Nm rating)."""
  robot: Entity = env.scene[asset_cfg.name]
  act_ids, _ = robot.find_actuators(("joint_left_leg_5", "joint_right_leg_5"))
  tau = torch.abs(robot.data.actuator_force[:, act_ids])
  excess = torch.clamp(tau - soft_threshold_nm, min=0.0)
  return torch.sum(excess**2, dim=-1)


def harmonic_vel_limit_l2(
  env: ManagerBasedRlEnv,
  margin: float = 0.85,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Penalize joint velocities exceeding `margin` * Ti5 harmonic rated speed limits."""
  robot: Entity = env.scene[asset_cfg.name]
  jnames = tuple(SIM2REAL_JOINT_VEL_LIMITS.keys())
  j_ids, matched = robot.find_joints(jnames)
  limits = torch.tensor(
    [SIM2REAL_JOINT_VEL_LIMITS[n] * margin for n in matched],
    dtype=torch.float32,
    device=env.device,
  )
  excess = torch.clamp(torch.abs(robot.data.joint_vel[:, j_ids]) - limits, min=0.0)
  return torch.sum(excess**2, dim=-1)


def joint_pos_deviation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  robot: Entity = env.scene[asset_cfg.name]
  q_err = (
    robot.data.joint_pos[:, asset_cfg.joint_ids]
    - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
  )
  return torch.sum(q_err**2, dim=-1)


def action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  return torch.sum(
    (env.action_manager.action - env.action_manager.prev_action) ** 2, dim=-1
  )


class ActionAccelL2:
  """Second-order action smoothness penalty: ||a_t - 2*a_{t-1} + a_{t-2}||^2.

  Suppresses high-frequency sawtooth gear hammering without post-hoc LPF phase lag.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    self._prev2 = torch.zeros_like(env.action_manager.action)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._prev2[env_ids] = 0.0

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    a0 = env.action_manager.action
    a1 = env.action_manager.prev_action
    accel = a0 - 2.0 * a1 + self._prev2
    self._prev2[:] = a1
    return torch.sum(accel**2, dim=-1)


def standstill_wheel_vel_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "sim2real_cmd",
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Penalize wheel motion when both vx* and wz* commands are zero."""
  robot: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  is_stand = (torch.abs(cmd[:, 0]) < 1e-3) & (torch.abs(cmd[:, 1]) < 1e-3)
  w_ids, _ = robot.find_joints(("joint_left_wheel_1", "joint_right_wheel_1"))
  w_vel_sq = torch.sum(robot.data.joint_vel[:, w_ids] ** 2, dim=-1)
  return w_vel_sq * is_stand.float()
