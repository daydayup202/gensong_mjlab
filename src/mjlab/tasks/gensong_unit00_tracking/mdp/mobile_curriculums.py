"""Synchronized 19-axis + mobile-base curriculum for Unit00 P6."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_actions import (
  Unit00MobileResidualPDAction,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_commands import (
  Unit00MobileTrackingCommand,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(frozen=True)
class MobileTrackingCurriculumStage:
  """One discrete stage progressing both 19-axis dynamics and chassis motion."""

  step_threshold: int
  stage_probs: tuple[float, float, float]
  amplitude_scale: float
  freq_scale: float
  base_regime_probs: tuple[float, float, float, float]
  base_vel_scale: float
  base_acc_scale: float
  action_scale_mult: float = 1.0


# 100 Hz mobile curriculum (num_steps_per_env=24 -> 150 / 450 / 850 iters):
# Progressively ramps both 19-axis dynamic difficulty and mobile base speed/braking
# while retaining a 20% stationary-base share at full difficulty so fixed-base
# precision never regresses.
CURRICULUM_STAGES_MOBILE_100HZ: tuple[MobileTrackingCurriculumStage, ...] = (
  # Stage 0 (iter 0..149): gentle upper-body + mild base motion & high still share.
  MobileTrackingCurriculumStage(
    step_threshold=0,
    stage_probs=(0.40, 0.35, 0.25),
    amplitude_scale=0.50,
    freq_scale=0.65,
    base_regime_probs=(0.35, 0.25, 0.20, 0.20),
    base_vel_scale=0.45,
    base_acc_scale=0.55,
    action_scale_mult=1.0,
  ),
  # Stage 1 (iter 150..449): medium whole-body + moderate braking & curves.
  MobileTrackingCurriculumStage(
    step_threshold=3_600,
    stage_probs=(0.25, 0.35, 0.40),
    amplitude_scale=0.78,
    freq_scale=0.85,
    base_regime_probs=(0.25, 0.30, 0.20, 0.25),
    base_vel_scale=0.75,
    base_acc_scale=0.80,
    action_scale_mult=1.0,
  ),
  # Stage 2 (iter 450+): full 19-axis (3.0 rad/s wrists) + full braking / yaw / S-curve.
  MobileTrackingCurriculumStage(
    step_threshold=10_800,
    stage_probs=(0.20, 0.25, 0.55),
    amplitude_scale=1.00,
    freq_scale=1.00,
    base_regime_probs=(0.20, 0.30, 0.20, 0.30),
    base_vel_scale=1.00,
    base_acc_scale=1.00,
    action_scale_mult=1.0,
  ),
)


def mobile_tracking_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  command_name: str = "tracking",
  action_name: str = "body_residual",
  stages: tuple[MobileTrackingCurriculumStage, ...] = CURRICULUM_STAGES_MOBILE_100HZ,
  enabled: bool = True,
) -> dict[str, float]:
  """Progress both 19-axis and mobile-base difficulty stages cleanly."""
  del env_ids
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00MobileTrackingCommand)
  act = env.action_manager.get_term(action_name)
  assert isinstance(act, Unit00MobileResidualPDAction)

  if enabled and len(stages) > 0:
    active = stages[0]
    step = env.common_step_counter
    for st in stages:
      if step >= st.step_threshold:
        active = st
    cmd.stage_probs = active.stage_probs
    cmd.amplitude_scale = active.amplitude_scale
    cmd.freq_scale = active.freq_scale
    cmd.base_regime_probs = active.base_regime_probs
    cmd.base_vel_scale = active.base_vel_scale
    cmd.base_acc_scale = active.base_acc_scale
    act.action_scale_mult = active.action_scale_mult

  return {
    "amplitude_scale": float(cmd.amplitude_scale),
    "freq_scale": float(cmd.freq_scale),
    "base_vel_scale": float(cmd.base_vel_scale),
    "base_acc_scale": float(cmd.base_acc_scale),
    "p_base_still": float(cmd.base_regime_probs[0]),
    "p_base_brake": float(cmd.base_regime_probs[1]),
    "p_base_yaw": float(cmd.base_regime_probs[2]),
    "p_base_curve": float(cmd.base_regime_probs[3]),
  }
