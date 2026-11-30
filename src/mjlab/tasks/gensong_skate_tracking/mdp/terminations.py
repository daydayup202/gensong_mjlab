"""Termination conditions for Gensong GS 2W skating/motion imitation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor
from mjlab.tasks.tracking.mdp.terminations import (
  bad_anchor_ori as bad_anchor_ori,
)
from mjlab.tasks.tracking.mdp.terminations import (
  bad_anchor_pos as bad_anchor_pos,
)
from mjlab.tasks.tracking.mdp.terminations import (
  bad_anchor_pos_z_only as bad_anchor_pos_z_only,
)
from mjlab.tasks.tracking.mdp.terminations import (
  bad_motion_body_pos as bad_motion_body_pos,
)
from mjlab.tasks.tracking.mdp.terminations import (
  bad_motion_body_pos_z_only as bad_motion_body_pos_z_only,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def illegal_terrain_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Terminate when torso/head/upper-leg bodies collide with the ground."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  forces = torch.norm(sensor.data.force, dim=-1)
  return torch.any(forces > force_threshold, dim=-1)
