"""Dual-regime CPG+RL residual leg position action for Gensong 2W stair climbing.

On normal ground (flat, rough, slopes; m_stair == 0):
  Target joint positions stay anchored at DEFAULT_Q_2W (strictly parallel legs)
  plus RL residual, keeping propulsion purely wheel-dominant.

On stairs (m_stair -> 1) when commanded to move:
  Smoothly injects a kinematically verified alternating sagittal scissor-step
  prior (hip_pitch + knee_pitch) synchronized with the gait clock, while the RL
  policy outputs full-authority residuals to adapt step height, lateral balance,
  and wheel-leg traction to arbitrary step heights and transitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.gensong_2w_stair.mdp.observations import (
  compute_gait_phase,
  compute_stair_regime,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class DualRegimeLegPositionActionCfg(JointPositionActionCfg):
  """Joint position action with regime-gated stair scissor-stepping prior."""

  command_name: str = "base_velocity"
  sensor_name: str = "terrain_scan"
  grid_shape: tuple[int, int] = (7, 13)
  period_s: float = 0.72
  hip_amp: float = 0.36
  knee_lift_amp: float = 0.56
  knee_extend_amp: float = 0.16
  cmd_deadband: float = 0.05
  cmd_full: float = 0.20

  def build(self, env: ManagerBasedRlEnv) -> DualRegimeLegPositionAction:
    return DualRegimeLegPositionAction(self, env)


class DualRegimeLegPositionAction(JointPositionAction):
  cfg: DualRegimeLegPositionActionCfg

  def __init__(self, cfg: DualRegimeLegPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    name_to_idx = {name: i for i, name in enumerate(self._target_names)}
    self._l3_idx = name_to_idx["joint_left_leg_3"]
    self._l4_idx = name_to_idx["joint_left_leg_4"]
    self._r3_idx = name_to_idx["joint_right_leg_3"]
    self._r4_idx = name_to_idx["joint_right_leg_4"]

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)

    m_stair = compute_stair_regime(
      self._env,
      sensor_name=self.cfg.sensor_name,
      grid_shape=self.cfg.grid_shape,
    )
    cmd_vx = self._env.command_manager.get_command(self.cfg.command_name)[:, 0]
    speed_mag = torch.abs(cmd_vx)
    cmd_gate = torch.clamp(
      (speed_mag - self.cfg.cmd_deadband)
      / max(self.cfg.cmd_full - self.cfg.cmd_deadband, 1.0e-4),
      0.0,
      1.0,
    )
    gate = m_stair * cmd_gate
    if not torch.any(gate > 1.0e-4):
      return

    phi = compute_gait_phase(self._env, period_s=self.cfg.period_s)
    cmd_sign = torch.where(cmd_vx >= 0.0, 1.0, -1.0)
    s = torch.sin(phi) * cmd_sign
    s_pos = torch.clamp(s, min=0.0)
    s_neg = torch.clamp(-s, min=0.0)

    # Verified joint sign conventions (gs.xml):
    #   Left  leg_3 (+fwd), leg_4 (+flex/lift)
    #   Right leg_3 (-fwd), leg_4 (-flex/lift)
    # Therefore alternating scissor prior has:
    #   s > 0 -> left leads & lifts, right trails & extends
    #   s < 0 -> right leads & lifts, left trails & extends
    dq_l3 = gate * (self.cfg.hip_amp * s)
    dq_r3 = gate * (self.cfg.hip_amp * s)
    dq_l4 = gate * (self.cfg.knee_lift_amp * s_pos - self.cfg.knee_extend_amp * s_neg)
    dq_r4 = gate * (self.cfg.knee_extend_amp * s_pos - self.cfg.knee_lift_amp * s_neg)

    self._processed_actions = self._processed_actions.clone()
    self._processed_actions[:, self._l3_idx] += dq_l3
    self._processed_actions[:, self._r3_idx] += dq_r3
    self._processed_actions[:, self._l4_idx] += dq_l4
    self._processed_actions[:, self._r4_idx] += dq_r4
