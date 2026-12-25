"""Pure-PyTorch batched GPU forward kinematics for Unit-01 V3 dual tool flanges."""

from __future__ import annotations

import mujoco
import torch

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  SCENE_XML,
  fix_base_spec,
)
from mjlab.tasks.gensong_unit00_tracking.kinematics import (
  Unit00FlangeKinematics,
  quat_conjugate,
  quat_geodesic_angle,
  quat_mul,
  quat_rotate,
  quat_rotvec_error,
)

__all__ = [
  "Unit01FlangeKinematics",
  "quat_conjugate",
  "quat_geodesic_angle",
  "quat_mul",
  "quat_rotate",
  "quat_rotvec_error",
]


class Unit01FlangeKinematics(Unit00FlangeKinematics):
  """Batched pure-PyTorch FK for Unit-01 calibrated left & right tool flanges.

  Inherits the model-driven kinematic chain extraction from ``Unit00FlangeKinematics``
  (identical canonical 19 ``BODY_JOINTS`` and ``FLANGES`` names) and binds the
  convenience constructor to Unit-01's ``SCENE_XML``.
  """

  @classmethod
  def from_unit01_xml(
    cls,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
  ) -> Unit01FlangeKinematics:
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    fix_base_spec(spec)
    model = spec.compile()
    return cls(model=model, device=device, dtype=dtype)
