"""Rewards for Gensong GS 2W skating/motion imitation."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.sensor import ContactSensor
from mjlab.tasks.tracking.mdp.rewards import (
  motion_global_anchor_orientation_error_exp as motion_global_anchor_orientation_error_exp,
)
from mjlab.tasks.tracking.mdp.rewards import (
  motion_global_anchor_position_error_exp as motion_global_anchor_position_error_exp,
)
from mjlab.tasks.tracking.mdp.rewards import (
  motion_global_body_angular_velocity_error_exp as motion_global_body_angular_velocity_error_exp,
)
from mjlab.tasks.tracking.mdp.rewards import (
  motion_global_body_linear_velocity_error_exp as motion_global_body_linear_velocity_error_exp,
)
from mjlab.tasks.tracking.mdp.rewards import (
  motion_relative_body_orientation_error_exp as motion_relative_body_orientation_error_exp,
)
from mjlab.tasks.tracking.mdp.rewards import (
  motion_relative_body_position_error_exp as motion_relative_body_position_error_exp,
)
from mjlab.tasks.tracking.mdp.rewards import (
  self_collision_cost as self_collision_cost,
)

from .commands import WheeledMotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def motion_articulated_joint_pos_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  """Exponential reward tracking the 21 non-wheel articulated joints."""
  command = cast(WheeledMotionCommand, env.command_manager.get_term(command_name))
  ids = command.tracked_pos_joint_ids
  error = torch.sum(
    torch.square(command.joint_pos[:, ids] - command.robot_joint_pos[:, ids]),
    dim=-1,
  ) / max(len(ids), 1)
  return torch.exp(-error / (std**2))


def undesired_terrain_contacts(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 5.0,
) -> torch.Tensor:
  """Count undesired robot bodies currently in contact with the terrain."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  forces = torch.norm(sensor.data.force, dim=-1)
  return (forces > force_threshold).float().sum(dim=-1)
