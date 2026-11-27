"""Curriculum terms for Gensong Omni multi-terrain & multi-mode RL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast
from weakref import WeakKeyDictionary

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.gensong_omni.mdp.commands import (
  MODE_1W_L,
  MODE_1W_R,
  MODE_2W,
  MODE_4W,
  OmniModeCommand,
  OmniVelocityCommandCfg,
  _terrain_is_flat_mask,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class OmniVelocityStage(TypedDict, total=False):
  step: int
  lin_vel_x: tuple[float, float]
  vx_range_4w: tuple[float, float]
  ang_vel_z: tuple[float, float]


@dataclass
class _AdaptiveVelState:
  max_vx_4w: float
  max_vx_2w: float
  min_vx_4w: float
  min_vx_2w: float
  ema_track_4w: float = 0.0
  ema_track_2w: float = 0.0
  ema_surv_4w: float = 0.85
  ema_surv_2w: float = 0.85
  last_bump_4w: int = -10_000
  last_bump_2w: int = -10_000


_ADAPT_STATES: WeakKeyDictionary[ManagerBasedRlEnv, _AdaptiveVelState] = WeakKeyDictionary()


def terrain_levels_omni(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> dict[str, torch.Tensor]:
  """Progressively raise/lower terrain difficulty for driving modes (4W/2W).

  Stationary 1W episodes on flat patches do not trigger terrain demotion.
  """
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  mode_term = env.command_manager.get_term(mode_command_name)
  assert isinstance(mode_term, OmniModeCommand)
  mode_idx = mode_term.mode_idx[env_ids]
  is_1w = (mode_idx == MODE_1W_L) | (mode_idx == MODE_1W_R)

  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
    dim=1,
  )
  move_up = (~is_1w) & (distance > terrain_generator.size[0] * 0.32)
  move_down = (
    (~is_1w)
    & (distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.28)
    & (~move_up)
  )

  terrain.update_env_origins(env_ids, move_up, move_down)

  levels = terrain.terrain_levels.float()
  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels),
    "max": torch.max(levels),
  }

  sub_terrain_names = list(terrain_generator.sub_terrains.keys())
  terrain_origins = terrain.terrain_origins
  assert terrain_origins is not None
  num_cols = terrain_origins.shape[1]
  if num_cols == len(sub_terrain_names):
    types = terrain.terrain_types
    for i, name in enumerate(sub_terrain_names):
      mask = types == i
      if mask.any():
        result[name] = torch.mean(levels[mask])
  return result


def omni_velocity_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[OmniVelocityStage] | None = None,
  mode_command_name: str = "omni_mode",
  adaptive: bool = True,
  init_max_vx: float = 1.25,
  target_max_vx: float = 3.20,
  init_min_vx: float = -0.85,
  target_min_vx: float = -1.60,
  step_delta: float = 0.25,
  track_thresh: float = 0.78,
  surv_thresh: float = 0.72,
  cooldown_steps: int = 12 * 24,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> dict[str, torch.Tensor]:
  """Hybrid adaptive + staged speed curriculum for BOTH 4W and 2W up to 3.2 m/s.

  Independently monitors high-speed tracking accuracy and episode survival for
  flat 4W and flat 2W environments, advancing each mode's speed ceiling by
  ``step_delta`` (0.25 m/s) once mastered while respecting any staged warm floor.
  """
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(OmniVelocityCommandCfg, command_term.cfg)

  st = _ADAPT_STATES.get(env)
  if st is None:
    st = _AdaptiveVelState(
      max_vx_4w=max(float(cfg.vx_range_4w[1]), init_max_vx),
      max_vx_2w=max(float(cfg.ranges.lin_vel_x[1]), init_max_vx),
      min_vx_4w=min(float(cfg.vx_range_4w[0]), init_min_vx),
      min_vx_2w=min(float(cfg.ranges.lin_vel_x[0]), init_min_vx),
    )
    _ADAPT_STATES[env] = st

  # Apply any optional staged warm floor / yaw stages.
  if velocity_stages:
    for stage in velocity_stages:
      if env.common_step_counter >= stage["step"]:
        if "lin_vel_x" in stage:
          st.min_vx_2w = min(st.min_vx_2w, float(stage["lin_vel_x"][0]))
          st.max_vx_2w = max(st.max_vx_2w, float(stage["lin_vel_x"][1]))
        if "vx_range_4w" in stage:
          st.min_vx_4w = min(st.min_vx_4w, float(stage["vx_range_4w"][0]))
          st.max_vx_4w = max(st.max_vx_4w, float(stage["vx_range_4w"][1]))
        if "ang_vel_z" in stage:
          cfg.ranges.ang_vel_z = stage["ang_vel_z"]

  if adaptive:
    asset: Entity = env.scene[asset_cfg.name]
    mode_term = env.command_manager.get_term(mode_command_name)
    assert isinstance(mode_term, OmniModeCommand)
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None

    all_ids = torch.arange(env.num_envs, device=env.device)
    flat_all = _terrain_is_flat_mask(env, all_ids)
    settled = env.episode_length_buf > 30
    cmd_vx = cmd[:, 0]
    act_vx = asset.data.root_link_lin_vel_b[:, 0]

    # Measure survival fraction of resetting flat 4W & 2W envs (timeout or long survival).
    if len(env_ids) > 0:
      flat_rst = _terrain_is_flat_mask(env, env_ids)
      rst_mode = mode_term.mode_idx[env_ids]
      # Healthy reset if episode timed out or survived at least 45% of max length.
      rst_ok = (env.episode_length_buf[env_ids] >= int(0.45 * env.max_episode_length)) | (
        env.termination_manager.time_outs[env_ids]
      )
      m4_rst = flat_rst & (rst_mode == MODE_4W)
      if int(m4_rst.sum().item()) >= 4:
        st.ema_surv_4w = 0.85 * st.ema_surv_4w + 0.15 * float(rst_ok[m4_rst].float().mean().item())
      m2_rst = flat_rst & (rst_mode == MODE_2W)
      if int(m2_rst.sum().item()) >= 4:
        st.ema_surv_2w = 0.85 * st.ema_surv_2w + 0.15 * float(rst_ok[m2_rst].float().mean().item())

    # Measure active high-speed forward tracking ratio across settled, post-slew flat envs.
    finite_vx = torch.isfinite(act_vx)
    tgt_vx = getattr(command_term, "_target_vel_b", cmd)[:, 0]
    post_slew = (cmd_vx - tgt_vx).abs() < 0.22
    m4_fast = (
      flat_all
      & settled
      & finite_vx
      & post_slew
      & (mode_term.mode_idx == MODE_4W)
      & (cmd_vx > 0.68 * st.max_vx_4w)
    )
    if int(m4_fast.sum().item()) >= 8:
      ratio4 = float(
        (act_vx[m4_fast].clamp(min=0.0) / cmd_vx[m4_fast].clamp_min(0.2)).clamp(0.0, 1.15).mean().item()
      )
      if ratio4 == ratio4:  # guard NaN
        st.ema_track_4w = 0.80 * st.ema_track_4w + 0.20 * ratio4

    m2_fast = (
      flat_all
      & settled
      & finite_vx
      & post_slew
      & (mode_term.mode_idx == MODE_2W)
      & (cmd_vx > 0.68 * st.max_vx_2w)
    )
    if int(m2_fast.sum().item()) >= 8:
      ratio2 = float(
        (act_vx[m2_fast].clamp(min=0.0) / cmd_vx[m2_fast].clamp_min(0.2)).clamp(0.0, 1.15).mean().item()
      )
      if ratio2 == ratio2:  # guard NaN
        st.ema_track_2w = 0.80 * st.ema_track_2w + 0.20 * ratio2

    now = int(env.common_step_counter)
    if (
      st.max_vx_4w < target_max_vx - 1e-4
      and (now - st.last_bump_4w) >= cooldown_steps
      and st.ema_track_4w >= track_thresh
      and st.ema_surv_4w >= surv_thresh
    ):
      st.max_vx_4w = min(target_max_vx, round(st.max_vx_4w + step_delta, 3))
      st.min_vx_4w = max(
        target_min_vx,
        round(init_min_vx - 0.38 * (st.max_vx_4w - init_max_vx), 3),
      )
      st.last_bump_4w = now
      # Reset tracking EMA below threshold so curriculum cannot cascade without mastering new band.
      st.ema_track_4w = 0.50

    if (
      st.max_vx_2w < target_max_vx - 1e-4
      and (now - st.last_bump_2w) >= cooldown_steps
      and st.ema_track_2w >= track_thresh
      and st.ema_surv_2w >= surv_thresh
    ):
      st.max_vx_2w = min(target_max_vx, round(st.max_vx_2w + step_delta, 3))
      st.min_vx_2w = max(
        target_min_vx,
        round(init_min_vx - 0.38 * (st.max_vx_2w - init_max_vx), 3),
      )
      st.last_bump_2w = now
      st.ema_track_2w = 0.50

  cfg.vx_range_4w = (st.min_vx_4w, st.max_vx_4w)
  cfg.ranges.lin_vel_x = (st.min_vx_2w, st.max_vx_2w)

  return {
    "max_vx_4w": torch.tensor(st.max_vx_4w),
    "max_vx_2w": torch.tensor(st.max_vx_2w),
    "min_vx_4w": torch.tensor(st.min_vx_4w),
    "min_vx_2w": torch.tensor(st.min_vx_2w),
    "track_ratio_4w": torch.tensor(st.ema_track_4w),
    "track_ratio_2w": torch.tensor(st.ema_track_2w),
    "surv_4w": torch.tensor(st.ema_surv_4w),
    "surv_2w": torch.tensor(st.ema_surv_2w),
    "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }
