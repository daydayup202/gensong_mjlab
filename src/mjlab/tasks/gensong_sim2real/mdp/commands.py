"""Unified 5D command generator [vx*, wz*, h_base*, mode, flag] for Sim2Real."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

SIM2REAL_MODE_4W: float = 0.0
SIM2REAL_MODE_2W: float = 1.0


@dataclass(kw_only=True)
class Sim2RealCommandCfg(CommandTermCfg):
  """Generates unified 5D commands [vx, wz, h_base, mode, flag]."""

  entity_name: str = "robot"
  mode_value: float = SIM2REAL_MODE_4W
  nominal_height: float = 1.258
  height_range: tuple[float, float] = (1.258, 1.258)
  lin_vel_x_range: tuple[float, float] = (-0.50, 0.80)
  ang_vel_z_range: tuple[float, float] = (-0.60, 0.60)
  rel_standing_envs: float = 0.25
  flag_value: float = 0.0
  resampling_time_range: tuple[float, float] = field(default=(3.5, 7.0))

  def build(self, env: ManagerBasedRlEnv) -> Sim2RealCommand:
    return Sim2RealCommand(self, env)


class Sim2RealCommand(CommandTerm):
  """Unified 5D command buffer [vx, wz, h_base, mode, flag]."""

  cfg: Sim2RealCommandCfg

  def __init__(self, cfg: Sim2RealCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._command = torch.zeros(
      (self.num_envs, 5), dtype=torch.float32, device=self.device
    )
    self._command[:, 2] = cfg.nominal_height
    self._command[:, 3] = cfg.mode_value
    self._command[:, 4] = cfg.flag_value
    self.metrics["cmd_vx_abs"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["cmd_wz_abs"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._command

  def _update_metrics(self) -> None:
    self.metrics["cmd_vx_abs"] = torch.abs(self._command[:, 0])
    self.metrics["cmd_wz_abs"] = torch.abs(self._command[:, 1])

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    r = torch.empty(n, device=self.device)
    vx = r.uniform_(*self.cfg.lin_vel_x_range).clone()
    wz = r.uniform_(*self.cfg.ang_vel_z_range).clone()
    h = r.uniform_(*self.cfg.height_range).clone()

    # Enforce standing subset so policy learns rock-solid standstill without jitter
    stand_mask = torch.rand(n, device=self.device) < self.cfg.rel_standing_envs
    vx[stand_mask] = 0.0
    wz[stand_mask] = 0.0

    self._command[env_ids, 0] = vx
    self._command[env_ids, 1] = wz
    self._command[env_ids, 2] = h
    self._command[env_ids, 3] = self.cfg.mode_value
    self._command[env_ids, 4] = self.cfg.flag_value

  def _update_command(self) -> None:
    pass
