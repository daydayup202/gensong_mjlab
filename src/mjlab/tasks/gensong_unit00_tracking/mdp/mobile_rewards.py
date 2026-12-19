"""Mobile-base-aware reward helpers for Unit00 P6."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_commands import (
  Unit00MobileTrackingCommand,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.rewards import compute_idle_joint_mask

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def mobile_idle_action_rate_l2_penalty(
  env: ManagerBasedRlEnv,
  vel_thresh: float = 1.0e-3,
  pos_thresh: float = 1.0e-3,
  base_cmd_thresh: float = 1.0e-3,
  base_vel_thresh: float = 1.5e-2,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Idle-axis action-rate penalty active ONLY when both joint and base are stationary.

  When the mobile base accelerates or turns, even a stationary upper-body joint
  requires a fast feedforward residual ``Δq_RL(t)`` to cancel inertial coupling
  torques. Gating action-rate chatter suppression on base stationarity preserves
  P4-level micro-jitter silence on ``base_still`` without impeding inertial
  feedforward during braking or yaw turns.
  """
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00MobileTrackingCommand)
  idle_joint = compute_idle_joint_mask(cmd, vel_thresh=vel_thresh, pos_thresh=pos_thresh)

  cmd_still = (
    (cmd.base_cmd_curr.abs().amax(dim=-1) < base_cmd_thresh)
    & (cmd.base_cmd_post.abs().amax(dim=-1) < base_cmd_thresh)
    & (cmd.future_base_cmd.abs().amax(dim=(1, 2)) < base_cmd_thresh)
  )
  vel_still = cmd.base_vel_body.abs().amax(dim=-1) < base_vel_thresh
  base_still = (cmd_still & vel_still).float().unsqueeze(-1)

  diff = env.action_manager.action - env.action_manager.prev_action
  valid = (env.episode_length_buf >= 2).float()
  return torch.sum((idle_joint * base_still) * (diff * diff), dim=-1) * valid
