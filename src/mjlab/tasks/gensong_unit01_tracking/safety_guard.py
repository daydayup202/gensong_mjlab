"""Unit-01 V3 (twofinger_id) deployment safety guard configuration & class."""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import BODY_EFFORT_LIMITS
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.safety_guard import (
  GuardMode,
  SafetyDiagnostics,
  SafetyStepResult,
  Unit00SafetyGuard,
  Unit00SafetyGuardCfg,
)
from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  REAL_UNIT01_DQ_MAX,
  REAL_UNIT01_HOLD_KD,
  REAL_UNIT01_HOLD_KP,
  UNIT01_JOINT_Q_MAX,
  UNIT01_JOINT_Q_MIN,
  UNIT01_PD_KD,
  UNIT01_PD_KP,
)

__all__ = [
  "GuardMode",
  "SafetyDiagnostics",
  "SafetyStepResult",
  "Unit01SafetyGuard",
  "Unit01SafetyGuardCfg",
]


@dataclass(frozen=True)
class Unit01SafetyGuardCfg(Unit00SafetyGuardCfg):
  """Configuration for ``Unit01SafetyGuard`` aligned with Unit-01 ``hardware.yaml``."""

  action_clip: float = DEFAULT_ACTION_CLIP
  residual_scale: tuple[float, ...] = DEFAULT_RESIDUAL_SCALE
  residual_slew_rate_rad_s: tuple[float, ...] = DEFAULT_RESIDUAL_SLEW_RATE_RAD_S
  q_min: tuple[float, ...] = UNIT01_JOINT_Q_MIN
  q_max: tuple[float, ...] = UNIT01_JOINT_Q_MAX
  dq_ref_max: tuple[float, ...] = REAL_UNIT01_DQ_MAX
  effort_limit: tuple[float, ...] = BODY_EFFORT_LIMITS
  kp: tuple[float, ...] = UNIT01_PD_KP
  kd: tuple[float, ...] = UNIT01_PD_KD
  hold_kp: tuple[float, ...] = REAL_UNIT01_HOLD_KP
  hold_kd: tuple[float, ...] = REAL_UNIT01_HOLD_KD


class Unit01SafetyGuard(Unit00SafetyGuard):
  """Unit-01 Sim2Real safety guard with Unit-01 limits, slew clamp, and PD fallback."""

  def __init__(self, cfg: Unit01SafetyGuardCfg | None = None) -> None:
    super().__init__(cfg=cfg or Unit01SafetyGuardCfg())
