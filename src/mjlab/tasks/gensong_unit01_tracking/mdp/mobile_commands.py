"""Pure-GPU coupled 19-axis + mobile-base reference generator for Unit-01 V3.

Adapts ``Unit00MobileTrackingCommand`` strictly to Unit-01's calibrated kinematics:
  - Flipped ``knee_joint`` axis ``[0, -1, 0]`` with range ``[-2.4871, 0.0]``:
    the sagittal gravity-balanced squat manifold is ``knee ~= -2 * ankle`` and
    ``hip_pitch ~= -(ankle + knee)`` (keeping the waist upright and ankle/knee
    static gravity torques well within motor limits);
  - Mixes exact zero posture, Unit-01's calibrated startup home pose
    (``UNIT01_HOME_Q19``), and random gravity-feasible postures on reset so the
    policy masters both zero-hold and real startup-home manipulation workspaces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import UNIT01_HOME_Q19
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_commands import (
  Unit00MobileTrackingCommand,
  Unit00MobileTrackingCommandCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class Unit01MobileTrackingCommandCfg(Unit00MobileTrackingCommandCfg):
  """Unit-01 coupled 19-axis + mobile-base tracking command configuration."""

  # Fraction of resets starting near Unit-01's calibrated startup home posture
  # (complementary to zero_posture_prob and random feasible postures).
  home_posture_prob: float = 0.15

  def build(self, env: ManagerBasedRlEnv) -> Unit01MobileTrackingCommand:
    return Unit01MobileTrackingCommand(self, env)


class Unit01MobileTrackingCommand(Unit00MobileTrackingCommand):
  """Pure-GPU 19-axis + mobile-base trajectory generator adapted for Unit-01."""

  cfg: Unit01MobileTrackingCommandCfg

  def __init__(
    self, cfg: Unit01MobileTrackingCommandCfg, env: ManagerBasedRlEnv
  ) -> None:
    self._home_q_t = torch.tensor(
      UNIT01_HOME_Q19, device=env.device, dtype=torch.float32
    ).unsqueeze(0)
    super().__init__(cfg, env)

  def _sample_feasible_postures(self, m: int) -> torch.Tensor:
    """Sample Unit-01 19-DoF postures along the gravity-balanced sagittal squat manifold.

    In Unit-01, ankle=[0,-1,0] (range [0, 1.143]), knee=[0,-1,0] (range [-2.487, 0]),
    hip_pitch=[0,-1,0] (range [-1.571, 1.332]). Setting ``knee ~= -2 * ankle`` and
    ``hip_pitch ~= -(ankle + knee)`` keeps the waist vertical (0 deg pitch) and
    ankle/knee static gravity torques < 75 Nm (< 45% effort).
    """
    dev = self.device
    lo = self.q_safe_lo.unsqueeze(0)
    span = self.q_safe_span.unsqueeze(0)

    q = lo + torch.rand(m, 19, device=dev) * span

    ankle_hi = torch.clamp(self.q_safe_hi[0], max=0.32)
    ankle = self.q_safe_lo[0] + torch.rand(m, device=dev) * (
      ankle_hi - self.q_safe_lo[0]
    )
    knee_lo = torch.clamp(self.q_safe_lo[1], min=-0.75)
    knee = torch.clamp(
      -2.0 * ankle + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.16,
      knee_lo,
      self.q_safe_hi[1],
    )
    hip_pitch = torch.clamp(
      -(ankle + knee) + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.22,
      self.q_safe_lo[2],
      self.q_safe_hi[2],
    )
    q[:, 0] = ankle
    q[:, 1] = knee
    q[:, 2] = hip_pitch

    # Optionally mix Unit-01 startup home posture into sampled base/target postures.
    if float(self.cfg.home_posture_prob) > 0.0:
      use_home = torch.rand(m, 1, device=dev) < float(self.cfg.home_posture_prob)
      home_jitter = self._home_q_t + (torch.rand(m, 19, device=dev) * 2.0 - 1.0) * 0.08
      home_jitter = torch.clamp(home_jitter, lo, self.q_safe_hi.unsqueeze(0))
      q = torch.where(use_home, home_jitter, q)
    return q
