"""Unified multi-mode, variable-height, stair-override commands for Gensong Omni."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch

from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_OMNI_1W_HEIGHT_NOMINAL,
  GENSONG_OMNI_2W_HEIGHT_NOMINAL,
  GENSONG_OMNI_2W_HEIGHT_RANGE,
  GENSONG_OMNI_2W_STAIR_HEIGHT_RANGE,
  GENSONG_OMNI_4W_HEIGHT_NOMINAL,
  GENSONG_OMNI_4W_HEIGHT_RANGE,
)
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

MODE_4W = 0
MODE_2W = 1
MODE_1W_L = 2
MODE_1W_R = 3


@dataclass
class _ResetHandshake:
  mode: torch.Tensor
  height: torch.Tensor
  valid: torch.Tensor


_HANDSHAKES: WeakKeyDictionary[ManagerBasedRlEnv, _ResetHandshake] = WeakKeyDictionary()


def set_omni_reset_override(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  mode: torch.Tensor | int,
  height: torch.Tensor | float,
) -> None:
  """Store reset (mode, height) for synchronization between reset event & command."""
  hs = _HANDSHAKES.get(env)
  if hs is None:
    hs = _ResetHandshake(
      mode=torch.full((env.num_envs,), MODE_2W, dtype=torch.long, device=env.device),
      height=torch.full(
        (env.num_envs,), GENSONG_OMNI_2W_HEIGHT_NOMINAL, dtype=torch.float32, device=env.device
      ),
      valid=torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
    )
    _HANDSHAKES[env] = hs
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  hs.mode[env_ids] = torch.as_tensor(mode, dtype=torch.long, device=env.device)
  hs.height[env_ids] = torch.as_tensor(height, dtype=torch.float32, device=env.device)
  hs.valid[env_ids] = True


def peek_omni_reset_override(env: ManagerBasedRlEnv) -> _ResetHandshake | None:
  return _HANDSHAKES.get(env)


def _terrain_is_stair_mask(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
  """Return boolean mask [len(env_ids)] indicating stair terrain patches."""
  terrain = env.scene.terrain
  if (
    terrain is None
    or terrain.cfg.terrain_generator is None
    or not hasattr(terrain, "terrain_types")
  ):
    return torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
  stair_cols = [i for i, name in enumerate(names) if "stair" in name]
  if not stair_cols:
    return torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  types = terrain.terrain_types[env_ids]
  mask = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  for col in stair_cols:
    mask |= types == col
  return mask


def _terrain_is_flat_mask(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
  """Return boolean mask [len(env_ids)] indicating flat terrain patches."""
  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_generator is None:
    return torch.ones(len(env_ids), dtype=torch.bool, device=env.device)
  if not hasattr(terrain, "terrain_types"):
    return torch.ones(len(env_ids), dtype=torch.bool, device=env.device)
  names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
  flat_cols = [i for i, name in enumerate(names) if "flat" in name]
  if not flat_cols:
    return torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  types = terrain.terrain_types[env_ids]
  mask = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  for col in flat_cols:
    mask |= types == col
  return mask


def clamp_height_for_mode(
  mode_idx: torch.Tensor,
  height: torch.Tensor,
  stair_mask: torch.Tensor | None = None,
) -> torch.Tensor:
  """Clamp commanded relative height into each mode's kinematically verified band."""
  lo = torch.full_like(height, GENSONG_OMNI_2W_HEIGHT_RANGE[0])
  hi = torch.full_like(height, GENSONG_OMNI_2W_HEIGHT_RANGE[1])

  is_4w = mode_idx == MODE_4W
  is_1w = (mode_idx == MODE_1W_L) | (mode_idx == MODE_1W_R)
  lo = torch.where(is_4w, torch.full_like(lo, GENSONG_OMNI_4W_HEIGHT_RANGE[0]), lo)
  hi = torch.where(is_4w, torch.full_like(hi, GENSONG_OMNI_4W_HEIGHT_RANGE[1]), hi)
  lo = torch.where(is_1w, torch.full_like(lo, GENSONG_OMNI_1W_HEIGHT_NOMINAL), lo)
  hi = torch.where(is_1w, torch.full_like(hi, GENSONG_OMNI_1W_HEIGHT_NOMINAL), hi)

  if stair_mask is not None:
    on_stair_2w = (mode_idx == MODE_2W) & stair_mask
    lo = torch.where(
      on_stair_2w, torch.full_like(lo, GENSONG_OMNI_2W_STAIR_HEIGHT_RANGE[0]), lo
    )
    hi = torch.where(
      on_stair_2w, torch.full_like(hi, GENSONG_OMNI_2W_STAIR_HEIGHT_RANGE[1]), hi
    )
  return torch.clamp(height, lo, hi)


def nominal_height_for_mode(mode_idx: torch.Tensor) -> torch.Tensor:
  """Return nominal relative base height for each mode index."""
  h = torch.full(
    mode_idx.shape,
    GENSONG_OMNI_2W_HEIGHT_NOMINAL,
    device=mode_idx.device,
    dtype=torch.float32,
  )
  h = torch.where(
    mode_idx == MODE_4W,
    torch.full_like(h, GENSONG_OMNI_4W_HEIGHT_NOMINAL),
    h,
  )
  is_1w = (mode_idx == MODE_1W_L) | (mode_idx == MODE_1W_R)
  h = torch.where(is_1w, torch.full_like(h, GENSONG_OMNI_1W_HEIGHT_NOMINAL), h)
  return h


class OmniModeCommand(CommandTerm):
  """6D command: [m_4w, m_2w, m_1w_l, m_1w_r, h_cmd, stair_override].

  Supports:
    - Gamepad/manual override via ``set_manual_command``.
    - Terrain-aware mode sampling during training (4W/2W across flat, rough,
      slopes; 1W on flat/gentle ground; 2W on stairs with optional 4W->2W
      landing transitions).
    - Smooth target-height slewing so height changes are physically trackable.
  """

  cfg: OmniModeCommandCfg

  def __init__(self, cfg: OmniModeCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._cmd = torch.zeros((self.num_envs, 6), device=self.device, dtype=torch.float32)
    self.mode_idx = torch.full(
      (self.num_envs,), MODE_2W, device=self.device, dtype=torch.long
    )
    self.prev_mode_idx = self.mode_idx.clone()
    self.mode_elapsed = torch.zeros(self.num_envs, device=self.device)
    self.target_height = torch.full(
      (self.num_envs,),
      GENSONG_OMNI_2W_HEIGHT_NOMINAL,
      device=self.device,
      dtype=torch.float32,
    )
    self.smooth_height = self.target_height.clone()
    self.stair_override = torch.zeros(self.num_envs, device=self.device)
    self.height_time_left = torch.zeros(self.num_envs, device=self.device)
    self.manual_control = False
    self._sync_cmd_tensor()

  def _sync_cmd_tensor(self) -> None:
    self._cmd.zero_()
    self._cmd.scatter_(1, self.mode_idx.unsqueeze(1), 1.0)
    self._cmd[:, 4] = self.smooth_height
    self._cmd[:, 5] = self.stair_override

  @property
  def command(self) -> torch.Tensor:
    return self._cmd

  def set_mode_and_height(
    self,
    env_ids: torch.Tensor,
    mode_idx: torch.Tensor,
    target_height: torch.Tensor,
    stair_override: torch.Tensor | None = None,
    reset_elapsed: bool = False,
    snap_height: bool = False,
  ) -> None:
    changed = self.mode_idx[env_ids] != mode_idx
    if changed.any():
      ch_ids = env_ids[changed]
      self.prev_mode_idx[ch_ids] = self.mode_idx[ch_ids]
      self.mode_elapsed[ch_ids] = 0.0
    if reset_elapsed:
      self.prev_mode_idx[env_ids] = mode_idx
      self.mode_elapsed[env_ids] = 10.0  # Started settled in initial stance.
    self.mode_idx[env_ids] = mode_idx
    clamped_h = clamp_height_for_mode(mode_idx, target_height)
    self.target_height[env_ids] = clamped_h
    if snap_height:
      self.smooth_height[env_ids] = clamped_h
    if stair_override is not None:
      self.stair_override[env_ids] = stair_override.clamp(0.0, 1.0)
    else:
      self.stair_override[env_ids] = 0.0
    self._sync_cmd_tensor()

  def set_manual_command(
    self,
    mode: int,
    target_height: float,
    stair_override: float = 0.0,
    env_ids: torch.Tensor | None = None,
  ) -> None:
    """Directly set mode, height, and stair override (used by gamepad/play)."""
    self.manual_control = True
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    m = torch.full((len(env_ids),), int(mode), device=self.device, dtype=torch.long)
    h = torch.full(
      (len(env_ids),), float(target_height), device=self.device, dtype=torch.float32
    )
    ov = torch.full(
      (len(env_ids),),
      float(stair_override) if mode == MODE_2W else 0.0,
      device=self.device,
      dtype=torch.float32,
    )
    self.set_mode_and_height(env_ids, m, h, stair_override=ov, snap_height=False)
    self.time_left[env_ids] = 1.0e8
    self.height_time_left[env_ids] = 1.0e8

  def _sample_mode_probs(self, n: int, probs: tuple[float, float, float, float]) -> torch.Tensor:
    p = torch.tensor(probs, device=self.device, dtype=torch.float32)
    p = p / p.sum().clamp_min(1.0e-6)
    return torch.multinomial(p, n, replacement=True)

  def _sample_height_for_mode(
    self,
    mode_idx: torch.Tensor,
    stair_mask: torch.Tensor,
  ) -> torch.Tensor:
    n = len(mode_idx)
    u = torch.rand(n, device=self.device)
    nominal_mask = torch.rand(n, device=self.device) < self.cfg.nominal_height_prob

    h_4w = self.cfg.height_range_4w[0] + u * (
      self.cfg.height_range_4w[1] - self.cfg.height_range_4w[0]
    )
    h_2w = self.cfg.height_range_2w[0] + u * (
      self.cfg.height_range_2w[1] - self.cfg.height_range_2w[0]
    )
    h_stair = self.cfg.height_range_2w_stair[0] + u * (
      self.cfg.height_range_2w_stair[1] - self.cfg.height_range_2w_stair[0]
    )
    h_1w = torch.full((n,), GENSONG_OMNI_1W_HEIGHT_NOMINAL, device=self.device)

    h = torch.where(mode_idx == MODE_4W, h_4w, h_2w)
    h = torch.where((mode_idx == MODE_2W) & stair_mask, h_stair, h)
    h = torch.where((mode_idx == MODE_1W_L) | (mode_idx == MODE_1W_R), h_1w, h)
    h = torch.where(nominal_mask, nominal_height_for_mode(mode_idx), h)
    return clamp_height_for_mode(mode_idx, h, stair_mask=stair_mask)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self.manual_control or len(env_ids) == 0:
      return
    is_reset = self.command_counter[env_ids] == 0
    stair_mask = _terrain_is_stair_mask(self._env, env_ids)
    flat_mask = _terrain_is_flat_mask(self._env, env_ids)

    n = len(env_ids)
    # Sample general mode on flat, 4W/2W on rough/slopes, and 2W on stairs.
    m_flat = self._sample_mode_probs(n, self.cfg.flat_mode_probs)
    m_nonflat = self._sample_mode_probs(n, self.cfg.nonflat_mode_probs)
    new_mode = torch.where(flat_mask, m_flat, m_nonflat)
    new_mode = torch.where(stair_mask, torch.full_like(new_mode, MODE_2W), new_mode)

    # On mid-episode switch, encourage actual transitions on non-stair patches.
    mid_ids = (~is_reset) & (~stair_mask)
    if mid_ids.any() and self.cfg.force_switch_prob > 0.0:
      cur = self.mode_idx[env_ids]
      same = (new_mode == cur) & mid_ids & (
        torch.rand(n, device=self.device) < self.cfg.force_switch_prob
      )
      if same.any():
        # Flip 4W <-> 2W, or 1W -> 2W.
        alt = torch.where(cur == MODE_4W, torch.full_like(cur, MODE_2W), torch.full_like(cur, MODE_4W))
        alt = torch.where((cur == MODE_1W_L) | (cur == MODE_1W_R), torch.full_like(cur, MODE_2W), alt)
        new_mode = torch.where(same, alt, new_mode)

    new_h = self._sample_height_for_mode(new_mode, stair_mask)

    # Apply reset envs with snapped height & settled timer; mid-episode with smooth slew.
    if is_reset.any():
      r_sel = is_reset
      r_ids = env_ids[r_sel]
      hs = peek_omni_reset_override(self._env)
      if hs is not None:
        valid = hs.valid[r_ids]
        r_mode = torch.where(valid, hs.mode[r_ids], new_mode[r_sel])
        r_h = torch.where(valid, hs.height[r_ids], new_h[r_sel])
        hs.valid[r_ids] = False
      else:
        r_mode = new_mode[r_sel]
        r_h = new_h[r_sel]
      self.set_mode_and_height(
        r_ids,
        r_mode,
        r_h,
        reset_elapsed=True,
        snap_height=True,
      )
    if (~is_reset).any():
      m_sel = ~is_reset
      self.set_mode_and_height(
        env_ids[m_sel],
        new_mode[m_sel],
        new_h[m_sel],
        reset_elapsed=False,
        snap_height=False,
      )

    lo_t, hi_t = self.cfg.height_resampling_time_range
    self.height_time_left[env_ids] = lo_t + torch.rand(n, device=self.device) * (hi_t - lo_t)

  def _update_metrics(self) -> None:
    self.metrics["frac_4w"] = (self.mode_idx == MODE_4W).float()
    self.metrics["frac_2w"] = (self.mode_idx == MODE_2W).float()
    self.metrics["frac_1w"] = (
      (self.mode_idx == MODE_1W_L) | (self.mode_idx == MODE_1W_R)
    ).float()
    self.metrics["cmd_height"] = self.smooth_height

  def _update_command(self) -> None:
    dt = self._env.step_dt
    self.mode_elapsed += dt
    if not self.manual_control:
      self.height_time_left -= dt
      h_resample = self.height_time_left <= 0.0
      if h_resample.any():
        h_ids = h_resample.nonzero(as_tuple=False).squeeze(-1)
        stair_mask = _terrain_is_stair_mask(self._env, h_ids)
        self.target_height[h_ids] = self._sample_height_for_mode(
          self.mode_idx[h_ids], stair_mask
        )
        lo_t, hi_t = self.cfg.height_resampling_time_range
        self.height_time_left[h_ids] = lo_t + torch.rand(
          len(h_ids), device=self.device
        ) * (hi_t - lo_t)

    # Rate-limit smooth_height toward target_height for physically smooth lowering/raising.
    max_delta = self.cfg.height_slew_rate * dt
    diff = self.target_height - self.smooth_height
    self.smooth_height = self.smooth_height + torch.clamp(diff, -max_delta, max_delta)
    self._sync_cmd_tensor()


@dataclass(kw_only=True)
class OmniModeCommandCfg(CommandTermCfg):
  """Configuration for unified 4W / 2W / 1W-L / 1W-R + height + stair override command."""

  flat_mode_probs: tuple[float, float, float, float] = (0.32, 0.38, 0.15, 0.15)
  nonflat_mode_probs: tuple[float, float, float, float] = (0.48, 0.52, 0.0, 0.0)
  height_range_4w: tuple[float, float] = GENSONG_OMNI_4W_HEIGHT_RANGE
  height_range_2w: tuple[float, float] = GENSONG_OMNI_2W_HEIGHT_RANGE
  height_range_2w_stair: tuple[float, float] = GENSONG_OMNI_2W_STAIR_HEIGHT_RANGE
  nominal_height_prob: float = 0.40
  force_switch_prob: float = 0.65
  height_resampling_time_range: tuple[float, float] = (3.5, 7.5)
  height_slew_rate: float = 0.22  # m/s

  def build(self, env: ManagerBasedRlEnv) -> OmniModeCommand:
    return OmniModeCommand(self, env)


class OmniVelocityCommand(UniformVelocityCommand):
  """Velocity command coupled with OmniModeCommand.

  - In 1W-L / 1W-R: forces [vx, vy, wz] == [0, 0, 0] (stationary balance only).
  - In 4W: clamps wz to [-max_wz_4w, max_wz_4w] and vx to [-max_vx_4w, max_vx_4w].
  - On stair patches: caps forward/backward speed into safe climbing band.
  - Supports external manual override from gamepad/keyboard.
  """

  cfg: OmniVelocityCommandCfg

  def __init__(self, cfg: OmniVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.manual_control = False

  def set_manual_velocity(
    self,
    vx: float,
    wz: float,
    env_ids: torch.Tensor | None = None,
  ) -> None:
    self.manual_control = True
    if env_ids is None:
      env_ids = torch.arange(self.num_envs, device=self.device)
    self.vel_command_b[env_ids, 0] = float(vx)
    self.vel_command_b[env_ids, 1] = 0.0
    self.vel_command_b[env_ids, 2] = float(wz)
    self.is_standing_env[env_ids] = False
    self.time_left[env_ids] = 1.0e8
    self._apply_mode_constraints(env_ids)

  def _apply_mode_constraints(self, env_ids: torch.Tensor) -> None:
    if self.cfg.mode_command_name not in self._env.command_manager._terms:
      return
    mode_term = self._env.command_manager.get_term(self.cfg.mode_command_name)
    assert isinstance(mode_term, OmniModeCommand)
    mode_idx = mode_term.mode_idx[env_ids]

    # 1W mode: strictly zero velocity (hold balance in place).
    is_1w = (mode_idx == MODE_1W_L) | (mode_idx == MODE_1W_R)
    if is_1w.any():
      ids_1w = env_ids[is_1w]
      self.vel_command_b[ids_1w] = 0.0

    # 4W mode: clamp vx/wz to safe 4W envelope.
    is_4w = mode_idx == MODE_4W
    if is_4w.any():
      ids_4w = env_ids[is_4w]
      self.vel_command_b[ids_4w, 0] = torch.clamp(
        self.vel_command_b[ids_4w, 0],
        self.cfg.vx_range_4w[0],
        self.cfg.vx_range_4w[1],
      )
      self.vel_command_b[ids_4w, 2] = torch.clamp(
        self.vel_command_b[ids_4w, 2],
        self.cfg.wz_range_4w[0],
        self.cfg.wz_range_4w[1],
      )

    # Stair terrain: keep climbing commands in safe forward-biased range.
    stair_mask = _terrain_is_stair_mask(self._env, env_ids)
    if stair_mask.any():
      ids_st = env_ids[stair_mask]
      self.vel_command_b[ids_st, 0] = torch.clamp(
        self.vel_command_b[ids_st, 0],
        self.cfg.vx_range_stair[0],
        self.cfg.vx_range_stair[1],
      )
      self.vel_command_b[ids_st, 2] = torch.clamp(
        self.vel_command_b[ids_st, 2],
        self.cfg.wz_range_stair[0],
        self.cfg.wz_range_stair[1],
      )

    # Always keep vy = 0 (differential drive).
    self.vel_command_b[env_ids, 1] = 0.0

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self.manual_control or len(env_ids) == 0:
      return
    super()._resample_command(env_ids)
    # On stair patches, dedicate 55% of non-standing envs to crisp straight forward
    # climb (wz=0) and 30% to forward climb with controlled turns so the policy masters
    # straight stair heading, stair steering, and high-level terrain curriculum.
    stair_mask = _terrain_is_stair_mask(self._env, env_ids) & (~self.is_standing_env[env_ids])
    if stair_mask.any():
      st_ids = env_ids[stair_mask]
      u = torch.rand(len(st_ids), device=self.device)
      straight = u < 0.55
      turn_fwd = (u >= 0.55) & (u < 0.85)
      if straight.any():
        s_ids = st_ids[straight]
        self.vel_command_b[s_ids, 0] = 0.35 + torch.rand(len(s_ids), device=self.device) * 0.45
        self.vel_command_b[s_ids, 2] = 0.0
      if turn_fwd.any():
        t_ids = st_ids[turn_fwd]
        self.vel_command_b[t_ids, 0] = 0.35 + torch.rand(len(t_ids), device=self.device) * 0.40
        self.vel_command_b[t_ids, 2] = (
          torch.rand(len(t_ids), device=self.device) * 2.0 - 1.0
        ) * 0.38
    self._apply_mode_constraints(env_ids)

  def _update_command(self) -> None:
    if not self.manual_control:
      super()._update_command()
    all_ids = torch.arange(self.num_envs, device=self.device)
    self._apply_mode_constraints(all_ids)


@dataclass(kw_only=True)
class OmniVelocityCommandCfg(UniformVelocityCommandCfg):
  """Velocity command config coupled with OmniModeCommand."""

  mode_command_name: str = "omni_mode"
  vx_range_4w: tuple[float, float] = (-0.8, 1.0)
  wz_range_4w: tuple[float, float] = (-0.6, 0.6)
  vx_range_stair: tuple[float, float] = (-0.45, 0.85)
  wz_range_stair: tuple[float, float] = (-0.5, 0.5)

  def build(self, env: ManagerBasedRlEnv) -> OmniVelocityCommand:
    return OmniVelocityCommand(self, env)
