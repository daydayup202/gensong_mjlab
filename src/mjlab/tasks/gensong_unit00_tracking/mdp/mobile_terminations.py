"""Safety and anomaly termination terms for mobile-base Unit00 P6."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_commands import (
  Unit00MobileTrackingCommand,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def mobile_tracking_divergence(
  env: ManagerBasedRlEnv,
  max_pos_err_rad: float = 1.2,
  max_base_vx_m_s: float = 2.0,
  max_base_vy_m_s: float = 1.0,
  max_base_wz_rad_s: float = 2.5,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Terminate if 19-axis tracking diverges or base/wheel state becomes abnormal."""
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00MobileTrackingCommand)
  robot: Entity = env.scene["robot"]

  q_body = robot.data.joint_pos[:, cmd.body_joint_ids]
  dq_body = robot.data.joint_vel[:, cmd.body_joint_ids]
  q_base = robot.data.joint_pos[:, cmd.base_joint_ids]
  dq_base = robot.data.joint_vel[:, cmd.base_joint_ids]
  dq_wheel = robot.data.joint_vel[:, cmd.drive_wheel_ids]

  non_finite = (
    (~torch.isfinite(q_body).all(dim=-1))
    | (~torch.isfinite(dq_body).all(dim=-1))
    | (~torch.isfinite(q_base).all(dim=-1))
    | (~torch.isfinite(dq_base).all(dim=-1))
    | (~torch.isfinite(dq_wheel).all(dim=-1))
  )
  body_div = torch.max(torch.abs(cmd.q_ref_post - q_body), dim=-1).values > max_pos_err_rad
  v_b = cmd.base_vel_body
  base_runaway = (
    (v_b[:, 0].abs() > max_base_vx_m_s)
    | (v_b[:, 1].abs() > max_base_vy_m_s)
    | (v_b[:, 2].abs() > max_base_wz_rad_s)
  )
  return non_finite | body_div | base_runaway
