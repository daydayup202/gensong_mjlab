"""Safety-oriented termination conditions for Gensong Sim2Real."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def bad_orientation_angle(
  env: ManagerBasedRlEnv,
  limit_deg: float = 25.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
  """Terminate when trunk tilt exceeds `limit_deg`."""
  robot: Entity = env.scene[asset_cfg.name]
  cos_lim = math.cos(math.radians(limit_deg))
  return (-robot.data.projected_gravity_b[:, 2]) < cos_lim


def illegal_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str = "illegal_contacts",
) -> torch.Tensor:
  """Terminate on any non-wheel body touching the ground."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  assert sensor.data.found is not None
  return torch.any(sensor.data.found > 0, dim=-1)
