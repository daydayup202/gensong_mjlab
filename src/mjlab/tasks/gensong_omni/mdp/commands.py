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


def _terrain_is_slope_mask(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
  """Return boolean mask [len(env_ids)] indicating smooth slope terrain patches."""
  terrain = env.scene.terrain
  if (
    terrain is None
    or terrain.cfg.terrain_generator is None
    or not hasattr(terrain, "terrain_types")
  ):
    return torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
  slope_cols = [i for i, name in enumerate(names) if "slope" in name]
  if not slope_cols:
    return torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  types = terrain.terrain_types[env_ids]
  mask = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  for col in slope_cols:
    mask |= types == col
  return mask


def _terrain_is_rough_mask(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
  """Return boolean mask [len(env_ids)] indicating rough / cobble / wave terrain patches."""
  terrain = env.scene.terrain
  if (
    terrain is None
    or terrain.cfg.terrain_generator is None
    or not hasattr(terrain, "terrain_types")
  ):
    return torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
  rough_cols = [
    i
    for i, name in enumerate(names)
    if any(tok in name for tok in ("rough", "cobble", "wave"))
  ]
  if not rough_cols:
    return torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  types = terrain.terrain_types[env_ids]
  mask = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
  for col in rough_cols:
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
    if len(env_ids) == 0:
      return
    if self.manual_control:
      is_rst = self.command_counter[env_ids] == 0
      if is_rst.any():
        self.mode_elapsed[env_ids[is_rst]] = 10.0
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
  - Tracks ``cmd_zero_elapsed`` (seconds continuously at zero command) for crisp
    dynamic-to-zero braking & standstill position locking.
  - Practises frequent ``move -> stop -> move`` transitions and mixed step/slewed
    acceleration profiles during training.
  - Supports external manual override from gamepad/keyboard.
  """

  cfg: OmniVelocityCommandCfg

  def __init__(self, cfg: OmniVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.manual_control = False
    self.cmd_zero_elapsed = torch.full(
      (self.num_envs,), 5.0, device=self.device, dtype=torch.float32
    )
    self._target_vel_b = torch.zeros(
      (self.num_envs, 3), device=self.device, dtype=torch.float32
    )
    self._use_slew_env = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.bool
    )
    self._env_accel_lin = torch.full(
      (self.num_envs,), cfg.slew_accel_lin, device=self.device, dtype=torch.float32
    )
    self._env_decel_lin = torch.full(
      (self.num_envs,), cfg.slew_decel_lin, device=self.device, dtype=torch.float32
    )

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
    self._target_vel_b[env_ids] = self.vel_command_b[env_ids]
    self._use_slew_env[env_ids] = False
    self.is_standing_env[env_ids] = False
    self.time_left[env_ids] = 1.0e8
    if abs(float(vx)) >= 0.04 or abs(float(wz)) >= 0.04:
      self.cmd_zero_elapsed[env_ids] = 0.0
    self._apply_mode_constraints(env_ids)

  def _apply_mode_constraints_to(self, buf: torch.Tensor, env_ids: torch.Tensor) -> None:
    if self.cfg.mode_command_name not in self._env.command_manager._terms:
      return
    mode_term = self._env.command_manager.get_term(self.cfg.mode_command_name)
    assert isinstance(mode_term, OmniModeCommand)
    mode_idx = mode_term.mode_idx[env_ids]

    # 1W mode: strictly zero velocity (hold balance in place).
    is_1w = (mode_idx == MODE_1W_L) | (mode_idx == MODE_1W_R)
    if is_1w.any():
      buf[env_ids[is_1w]] = 0.0

    # 4W mode: clamp vx/wz to safe 4W envelope.
    is_4w = mode_idx == MODE_4W
    if is_4w.any():
      ids_4w = env_ids[is_4w]
      buf[ids_4w, 0] = torch.clamp(
        buf[ids_4w, 0],
        self.cfg.vx_range_4w[0],
        self.cfg.vx_range_4w[1],
      )
      buf[ids_4w, 2] = torch.clamp(
        buf[ids_4w, 2],
        self.cfg.wz_range_4w[0],
        self.cfg.wz_range_4w[1],
      )

    # Terrain-aware speed envelopes during training (manual play/eval keeps full control).
    if not self.manual_control:
      rough_mask = _terrain_is_rough_mask(self._env, env_ids)
      if rough_mask.any():
        ids_r = env_ids[rough_mask]
        buf[ids_r, 0] = torch.clamp(
          buf[ids_r, 0], self.cfg.vx_range_rough[0], self.cfg.vx_range_rough[1]
        )
      slope_mask = _terrain_is_slope_mask(self._env, env_ids)
      if slope_mask.any():
        ids_sl = env_ids[slope_mask]
        buf[ids_sl, 0] = torch.clamp(
          buf[ids_sl, 0], self.cfg.vx_range_slope[0], self.cfg.vx_range_slope[1]
        )
      # Centripetal rollover guard: keep |vx * wz| <= centripetal_ay_max (~1.35 m/s^2)
      # at high speed so 3 m/s turns stay inside the physical 0.38m track-width stability cone.
      if self.cfg.centripetal_ay_max > 0.0:
        vx_abs = buf[env_ids, 0].abs()
        wz_lim = torch.clamp(
          self.cfg.centripetal_ay_max / vx_abs.clamp_min(0.5),
          min=0.32,
          max=max(abs(self.cfg.ranges.ang_vel_z[0]), abs(self.cfg.ranges.ang_vel_z[1]), 0.8),
        )
        buf[env_ids, 2] = torch.clamp(buf[env_ids, 2], -wz_lim, wz_lim)

    # Stair terrain: keep climbing commands in safe forward-biased range.
    stair_mask = _terrain_is_stair_mask(self._env, env_ids)
    if stair_mask.any():
      ids_st = env_ids[stair_mask]
      buf[ids_st, 0] = torch.clamp(
        buf[ids_st, 0],
        self.cfg.vx_range_stair[0],
        self.cfg.vx_range_stair[1],
      )
      buf[ids_st, 2] = torch.clamp(
        buf[ids_st, 2],
        self.cfg.wz_range_stair[0],
        self.cfg.wz_range_stair[1],
      )

    # Always keep vy = 0 (differential drive).
    buf[env_ids, 1] = 0.0

  def _apply_mode_constraints(self, env_ids: torch.Tensor) -> None:
    self._apply_mode_constraints_to(self.vel_command_b, env_ids)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    if self.manual_control:
      is_rst = self.command_counter[env_ids] == 0
      if is_rst.any():
        self.cmd_zero_elapsed[env_ids[is_rst]] = 5.0
      return
    is_reset = self.command_counter[env_ids] == 0
    old_cmd = self.vel_command_b[env_ids].clone()
    prev_speed = torch.norm(old_cmd[:, :2], dim=1) + torch.abs(old_cmd[:, 2])
    was_moving = (~is_reset) & (prev_speed > 0.08)
    was_stopped = (~is_reset) & (~was_moving)

    super()._resample_command(env_ids)

    # Explicitly exercise frequent move -> stop and stop -> move transitions!
    if was_moving.any() and self.cfg.stop_after_move_prob > 0.0:
      mv_ids = env_ids[was_moving]
      force_stop = (
        torch.rand(len(mv_ids), device=self.device) < self.cfg.stop_after_move_prob
      )
      self.is_standing_env[mv_ids] = torch.where(
        force_stop, torch.ones_like(force_stop), self.is_standing_env[mv_ids]
      )
    if was_stopped.any() and self.cfg.move_after_stop_prob > 0.0:
      st_prev_ids = env_ids[was_stopped]
      force_move = (
        torch.rand(len(st_prev_ids), device=self.device) < self.cfg.move_after_stop_prob
      )
      self.is_standing_env[st_prev_ids] = torch.where(
        force_move, torch.zeros_like(force_move), self.is_standing_env[st_prev_ids]
      )
      # Ensure newly-moving envs don't accidentally sample near-zero velocity.
      woke = st_prev_ids[force_move]
      if len(woke) > 0:
        tiny = (self.vel_command_b[woke, 0].abs() < 0.15) & (
          self.vel_command_b[woke, 2].abs() < 0.15
        )
        if tiny.any():
          t_woke = woke[tiny]
          sgn = torch.where(
            torch.rand(len(t_woke), device=self.device) < 0.7, 1.0, -1.0
          )
          self.vel_command_b[t_woke, 0] = sgn * (
            0.30 + 0.45 * torch.rand(len(t_woke), device=self.device)
          )

    # On stair patches, dedicate 55% of non-standing envs to crisp straight forward
    # climb (wz=0) and 30% to forward climb with controlled turns.
    stair_mask = _terrain_is_stair_mask(self._env, env_ids) & (
      ~self.is_standing_env[env_ids]
    )
    if stair_mask.any():
      st_ids = env_ids[stair_mask]
      u = torch.rand(len(st_ids), device=self.device)
      straight = u < 0.55
      turn_fwd = (u >= 0.55) & (u < 0.85)
      if straight.any():
        s_ids = st_ids[straight]
        self.vel_command_b[s_ids, 0] = (
          0.35 + torch.rand(len(s_ids), device=self.device) * 0.45
        )
        self.vel_command_b[s_ids, 2] = 0.0
      if turn_fwd.any():
        t_ids = st_ids[turn_fwd]
        self.vel_command_b[t_ids, 0] = (
          0.35 + torch.rand(len(t_ids), device=self.device) * 0.40
        )
        self.vel_command_b[t_ids, 2] = (
          torch.rand(len(t_ids), device=self.device) * 2.0 - 1.0
        ) * 0.38

    # Clean terrain-matched speed resampling on rough/slope (avoids upper-clamp pileup)
    # and dedicated high-speed frontier sampling on flat ground for 3 m/s curriculum mastery.
    non_stand = ~self.is_standing_env[env_ids]
    rough_ns = _terrain_is_rough_mask(self._env, env_ids) & non_stand
    if rough_ns.any():
      r_ids = env_ids[rough_ns]
      lo_r = max(self.cfg.vx_range_rough[0], self.cfg.ranges.lin_vel_x[0])
      hi_r = min(self.cfg.vx_range_rough[1], self.cfg.ranges.lin_vel_x[1])
      self.vel_command_b[r_ids, 0] = lo_r + torch.rand(len(r_ids), device=self.device) * max(
        hi_r - lo_r, 0.05
      )
    slope_ns = _terrain_is_slope_mask(self._env, env_ids) & non_stand
    if slope_ns.any():
      sl_ids = env_ids[slope_ns]
      lo_s = max(self.cfg.vx_range_slope[0], self.cfg.ranges.lin_vel_x[0])
      hi_s = min(self.cfg.vx_range_slope[1], self.cfg.ranges.lin_vel_x[1])
      self.vel_command_b[sl_ids, 0] = lo_s + torch.rand(len(sl_ids), device=self.device) * max(
        hi_s - lo_s, 0.05
      )

    flat_ns = _terrain_is_flat_mask(self._env, env_ids) & non_stand
    if flat_ns.any() and self.cfg.frontier_speed_prob > 0.0:
      f_ids = env_ids[flat_ns]
      mode_term = self._env.command_manager.get_term(self.cfg.mode_command_name)
      assert isinstance(mode_term, OmniModeCommand)
      is_4w_f = mode_term.mode_idx[f_ids] == MODE_4W
      max_vx_f = torch.where(
        is_4w_f,
        torch.full((len(f_ids),), float(self.cfg.vx_range_4w[1]), device=self.device),
        torch.full((len(f_ids),), float(self.cfg.ranges.lin_vel_x[1]), device=self.device),
      )
      use_front = (max_vx_f > 1.25) & (
        torch.rand(len(f_ids), device=self.device) < self.cfg.frontier_speed_prob
      )
      if use_front.any():
        fr_ids = f_ids[use_front]
        m_hi = max_vx_f[use_front]
        m_lo = 0.60 * m_hi
        self.vel_command_b[fr_ids, 0] = m_lo + torch.rand(len(fr_ids), device=self.device) * (
          m_hi - m_lo
        )
        # Straight or gentle sweeping turns during high-speed sprint.
        straight_fr = torch.rand(len(fr_ids), device=self.device) < 0.55
        wz_fr = (torch.rand(len(fr_ids), device=self.device) * 2.0 - 1.0) * 0.35
        self.vel_command_b[fr_ids, 2] = torch.where(
          straight_fr, torch.zeros_like(wz_fr), wz_fr
        )

    # Zero out standing envs in target buffer as well.
    stand_sel = self.is_standing_env[env_ids]
    if stand_sel.any():
      self.vel_command_b[env_ids[stand_sel]] = 0.0

    self._apply_mode_constraints(env_ids)
    self._target_vel_b[env_ids] = self.vel_command_b[env_ids]

    # Slew commands smoothly whenever high-speed sprint/braking is requested (|vx|>1.15 or |dv|>0.9),
    # and for slew_prob of normal-speed commands (matching gamepad/keyboard ramp while keeping step response).
    prev_vx = torch.where(is_reset, torch.zeros_like(old_cmd[:, 0]), old_cmd[:, 0])
    tgt_vx_abs = self._target_vel_b[env_ids, 0].abs()
    big_jump = (tgt_vx_abs > 1.15) | ((self._target_vel_b[env_ids, 0] - prev_vx).abs() > 0.90)
    use_slew = big_jump | (
      (~is_reset) & (torch.rand(len(env_ids), device=self.device) < self.cfg.slew_prob)
    )
    self._use_slew_env[env_ids] = use_slew
    # Preserve pre-resample command on slewed mid-episode envs so _update_command() actually
    # ramps smoothly instead of jumping instantaneously on the resample tick!
    mid_slew = (~is_reset) & use_slew
    if mid_slew.any():
      self.vel_command_b[env_ids[mid_slew]] = old_cmd[mid_slew]
    # On reset with high-speed slewed target, start cmd_vx at 0 so robot accelerates cleanly from rest!
    reset_slew = is_reset & big_jump
    if reset_slew.any():
      self.vel_command_b[env_ids[reset_slew], 0] = 0.0
      self.vel_command_b[env_ids[reset_slew], 2] = 0.0
    # Mode-aware physical acceleration slew: 4W accelerates smoothly (1.25-1.75 m/s^2) to keep
    # front casters planted without wheelie; 2W accelerates briskly (1.8-2.8 m/s^2).
    mode_term_sl = self._env.command_manager.get_term(self.cfg.mode_command_name)
    assert isinstance(mode_term_sl, OmniModeCommand)
    is_4w_sl = mode_term_sl.mode_idx[env_ids] == MODE_4W
    base_acc = torch.where(
      is_4w_sl,
      torch.full((len(env_ids),), self.cfg.slew_accel_4w, device=self.device),
      torch.full((len(env_ids),), self.cfg.slew_accel_lin, device=self.device),
    )
    self._env_accel_lin[env_ids] = base_acc * (
      0.80 + 0.40 * torch.rand(len(env_ids), device=self.device)
    )
    self._env_decel_lin[env_ids] = self.cfg.slew_decel_lin * (
      0.80 + 0.45 * torch.rand(len(env_ids), device=self.device)
    )

    # Reset envs starting at zero command begin settled (cmd_zero_elapsed = 5.0s);
    # mid-episode transitions to zero start at 0.0s!
    if is_reset.any():
      r_ids = env_ids[is_reset]
      r_zero = (torch.norm(self.vel_command_b[r_ids, :2], dim=1) < 0.04) & (
        torch.abs(self.vel_command_b[r_ids, 2]) < 0.04
      )
      self.cmd_zero_elapsed[r_ids] = torch.where(
        r_zero,
        torch.full((len(r_ids),), 5.0, device=self.device),
        torch.zeros((len(r_ids),), device=self.device),
      )

  def _update_command(self) -> None:
    dt = self._env.step_dt
    prev_cmd = self.vel_command_b.clone()
    if not self.manual_control:
      super()._update_command()
      all_ids = torch.arange(self.num_envs, device=self.device)
      self._apply_mode_constraints_to(self._target_vel_b, all_ids)
      # For slewed envs, ramp prev_cmd toward _target_vel_b; others jump to vel_command_b.
      if self._use_slew_env.any():
        s_ids = self._use_slew_env.nonzero(as_tuple=False).squeeze(-1)
        tgt = self._target_vel_b[s_ids]
        cur = prev_cmd[s_ids]
        # Use faster rate when decelerating toward zero than when accelerating.
        decel_x = tgt[:, 0].abs() < cur[:, 0].abs()
        rate_x = torch.where(
          decel_x,
          self._env_decel_lin[s_ids],
          self._env_accel_lin[s_ids],
        )
        max_dx = rate_x * dt
        max_dw = self.cfg.slew_ang * dt
        new_vx = cur[:, 0] + torch.clamp(tgt[:, 0] - cur[:, 0], -max_dx, max_dx)
        new_wz = cur[:, 2] + torch.clamp(tgt[:, 2] - cur[:, 2], -max_dw, max_dw)
        self.vel_command_b[s_ids, 0] = new_vx
        self.vel_command_b[s_ids, 1] = 0.0
        self.vel_command_b[s_ids, 2] = new_wz

    all_ids = torch.arange(self.num_envs, device=self.device)
    self._apply_mode_constraints(all_ids)

    is_zero = (torch.norm(self.vel_command_b[:, :2], dim=1) < 0.04) & (
      torch.abs(self.vel_command_b[:, 2]) < 0.04
    )
    self.cmd_zero_elapsed = torch.where(
      is_zero,
      self.cmd_zero_elapsed + dt,
      torch.zeros_like(self.cmd_zero_elapsed),
    )


@dataclass(kw_only=True)
class OmniVelocityCommandCfg(UniformVelocityCommandCfg):
  """Velocity command config coupled with OmniModeCommand."""

  mode_command_name: str = "omni_mode"
  vx_range_4w: tuple[float, float] = (-0.85, 1.25)
  wz_range_4w: tuple[float, float] = (-0.65, 0.65)
  vx_range_slope: tuple[float, float] = (-1.0, 2.0)
  vx_range_rough: tuple[float, float] = (-0.85, 1.35)
  vx_range_stair: tuple[float, float] = (-0.45, 0.85)
  wz_range_stair: tuple[float, float] = (-0.5, 0.5)
  frontier_speed_prob: float = 0.32
  centripetal_ay_max: float = 1.35
  stop_after_move_prob: float = 0.36
  move_after_stop_prob: float = 0.80
  slew_prob: float = 0.45
  slew_accel_lin: float = 2.2
  slew_accel_4w: float = 1.45
  slew_decel_lin: float = 3.2
  slew_ang: float = 3.2

  def build(self, env: ManagerBasedRlEnv) -> OmniVelocityCommand:
    return OmniVelocityCommand(self, env)
