"""Safety and divergence termination terms for Unit00 whole-body tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import Unit00TrackingCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def tracking_divergence(
  env: ManagerBasedRlEnv,
  max_pos_err_rad: float = 1.2,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Terminate if 19-axis joint tracking diverges or state becomes non-finite."""
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00TrackingCommand)
  robot: Entity = env.scene["robot"]
  q_curr = robot.data.joint_pos[:, cmd.body_joint_ids]
  dq_curr = robot.data.joint_vel[:, cmd.body_joint_ids]
  non_finite = (~torch.isfinite(q_curr).all(dim=-1)) | (
    ~torch.isfinite(dq_curr).all(dim=-1)
  )
  max_err = torch.max(torch.abs(cmd.q_ref_post - q_curr), dim=-1).values
  return non_finite | (max_err > max_pos_err_rad)
