from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class WheelModeCommand(CommandTerm):
  """Command term for switching between four-wheel and two-wheel modes."""

  cfg: WheelModeCommandCfg

  def __init__(self, cfg: WheelModeCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._mode = torch.full(
      (self.num_envs, 1), float(cfg.initial_mode), device=self.device, dtype=torch.float32
    )

    self.mode_elapsed = torch.zeros(self.num_envs, device=self.device)

  def set_mode(self, env_ids: torch.Tensor, mode: torch.Tensor | float) -> None:
    new_mode = torch.as_tensor(mode, device=self.device, dtype=self._mode.dtype).expand(len(env_ids))
    changed = self._mode[env_ids, 0] != new_mode
    self._mode[env_ids, 0] = new_mode
    self.mode_elapsed[env_ids[changed]] = 0.0

  def compute(self, dt: float) -> None:
    self.mode_elapsed += dt
    super().compute(dt)

  @property
  def command(self) -> torch.Tensor:
    return self._mode

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # On reset, the command manager sets command_counter to zero before resampling.
    # This guarantees every episode starts in four-wheel mode.
    is_reset = self.command_counter[env_ids] == 0
    if is_reset.any():
      self.set_mode(env_ids[is_reset], float(self.cfg.initial_mode))
      self.mode_elapsed[env_ids[is_reset]] = 0.0

    if (~is_reset).any():
      sample_ids = env_ids[~is_reset]
      samples = (
        torch.rand(len(sample_ids), device=self.device) < self.cfg.two_wheel_probability
      )
      self.set_mode(sample_ids, samples.float())

  def _update_command(self) -> None:
    pass


@dataclass(kw_only=True)
class WheelModeCommandCfg(CommandTermCfg):
  """Configuration for wheel-mode switching command."""

  two_wheel_probability: float = 0.5
  initial_mode: float = 0.0

  def build(self, env: ManagerBasedRlEnv) -> WheelModeCommand:
    return WheelModeCommand(self, env)

  def __post_init__(self):
    if not 0.0 <= self.two_wheel_probability <= 1.0:
      raise ValueError("two_wheel_probability must be in [0.0, 1.0].")
    if self.initial_mode not in (0.0, 1.0):
      raise ValueError("initial_mode must be either 0.0 (4W) or 1.0 (2W).")


from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg


class ReturnReplayVelocityCommand(UniformVelocityCommand):
  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    if not hasattr(self._env, '_return_transition_mask'):
      return
    selected = env_ids[(self.command_counter[env_ids] == 0) & self._env._return_transition_mask[env_ids]]
    if len(selected):
      self.vel_command_b[selected] = self._env._return_transition_command[selected]
      self.vel_command_w[selected] = self.vel_command_b[selected]
      self.is_standing_env[selected] = False
      self.is_world_env[selected] = False
      self.is_forward_env[selected] = False


@dataclass(kw_only=True)
class ReturnReplayVelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env):
    return ReturnReplayVelocityCommand(self, env)
