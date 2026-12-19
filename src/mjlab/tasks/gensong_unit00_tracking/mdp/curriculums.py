"""Curriculum interface for Unit00 whole-body tracking difficulty progression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.gensong_unit00_tracking.mdp.actions import Unit00ResidualPDAction
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import Unit00TrackingCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(frozen=True)
class TrackingCurriculumStage:
  """One discrete stage of the Unit00 tracking curriculum."""

  step_threshold: int
  stage_probs: tuple[float, float, float]
  amplitude_scale: float
  freq_scale: float
  action_scale_mult: float = 1.0


DEFAULT_CURRICULUM_STAGES: tuple[TrackingCurriculumStage, ...] = (
  # Stage 1 + gentle Stage 2a warm-up
  TrackingCurriculumStage(
    step_threshold=0,
    stage_probs=(0.50, 0.35, 0.15),
    amplitude_scale=0.45,
    freq_scale=0.60,
    action_scale_mult=1.0,
  ),
  # Stage 2a + growing Stage 2b
  TrackingCurriculumStage(
    step_threshold=4_000,
    stage_probs=(0.25, 0.35, 0.40),
    amplitude_scale=0.75,
    freq_scale=0.80,
    action_scale_mult=1.0,
  ),
  # Full Stage 1 + 2a + 2b mixture at full difficulty
  TrackingCurriculumStage(
    step_threshold=10_000,
    stage_probs=(0.15, 0.25, 0.60),
    amplitude_scale=1.00,
    freq_scale=1.00,
    action_scale_mult=1.0,
  ),
)

# Round 2 (100 Hz, 5000-6000 iter): complete Stage 0->1->2 within first ~9% of
# training (iter 0 / 150 / 450 at num_steps_per_env=24) and elevate static/single
# sampling share in Stage 2 to eliminate idle-axis micro-jitter.
CURRICULUM_STAGES_100HZ: tuple[TrackingCurriculumStage, ...] = (
  TrackingCurriculumStage(
    step_threshold=0,
    stage_probs=(0.45, 0.35, 0.20),
    amplitude_scale=0.45,
    freq_scale=0.60,
    action_scale_mult=1.0,
  ),
  TrackingCurriculumStage(
    step_threshold=3_600,
    stage_probs=(0.25, 0.35, 0.40),
    amplitude_scale=0.75,
    freq_scale=0.80,
    action_scale_mult=1.0,
  ),
  TrackingCurriculumStage(
    step_threshold=10_800,
    stage_probs=(0.20, 0.30, 0.50),
    amplitude_scale=1.00,
    freq_scale=1.00,
    action_scale_mult=1.0,
  ),
)


CURRICULUM_PRESETS: dict[str, tuple[TrackingCurriculumStage, ...]] = {
  "default": DEFAULT_CURRICULUM_STAGES,
  "100hz": CURRICULUM_STAGES_100HZ,
}


def tracking_difficulty_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  command_name: str = "tracking",
  action_name: str = "body_residual",
  stages: tuple[TrackingCurriculumStage, ...] | None = None,
  stage_preset: str = "default",
  enabled: bool = False,
) -> dict[str, float]:
  """Update trajectory stage mix, amplitude, frequency, and residual scale by step.

  Disabled by default (``enabled=False``) so single-stage or CLI-configured runs keep
  exact static config parameters unless curriculum scheduling is explicitly enabled.
  """
  del env_ids
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00TrackingCommand)
  act = env.action_manager.get_term(action_name)
  assert isinstance(act, Unit00ResidualPDAction)

  active_stages = (
    stages if stages is not None else CURRICULUM_PRESETS[stage_preset]
  )
  if enabled and len(active_stages) > 0:
    active = active_stages[0]
    step = env.common_step_counter
    for st in active_stages:
      if step >= st.step_threshold:
        active = st
    cmd.stage_probs = active.stage_probs
    cmd.amplitude_scale = active.amplitude_scale
    cmd.freq_scale = active.freq_scale
    act.action_scale_mult = active.action_scale_mult

  return {
    "amplitude_scale": float(cmd.amplitude_scale),
    "freq_scale": float(cmd.freq_scale),
    "p_static": float(cmd.stage_probs[0]),
    "p_single": float(cmd.stage_probs[1]),
    "p_multi": float(cmd.stage_probs[2]),
    "action_scale_mult": float(act.action_scale_mult),
  }
