"""Observations & mode-gated perception for Gensong Omni whole-body RL."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_WHEEL_RADIUS,
  GENSONG_ALL_WHEEL_BODIES,
)
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, TerrainHeightSensor
from mjlab.tasks.gensong_2w_stair.mdp.observations import (
  _contact_body_indices,
  _scan_hit_z_grid,
  compute_gait_phase,
  compute_stair_regime,
)
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _contact_body_indices_ordered(
  sensor: ContactSensor, body_patterns: str | tuple[str, ...]
) -> list[int]:
  """Resolve contact sensor primary slot indices preserving exact pattern tuple order."""
  patterns = (body_patterns,) if isinstance(body_patterns, str) else body_patterns
  primary_names: list[str] = []
  for slot in sensor._slots:
    if slot.primary_name not in primary_names:
      primary_names.append(slot.primary_name)
  ordered: list[int] = []
  for pat in patterns:
    for idx, name in enumerate(primary_names):
      if re.fullmatch(pat, name) and idx not in ordered:
        ordered.append(idx)
  return ordered


def compute_effective_stair_regime(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  step_low: float = 0.018,
  step_high: float = 0.036,
) -> torch.Tensor:
  """Mode-gated stair regime in [0, 1], shape [B].

  Active ONLY in 2W mode: combines automatic elevation-map step detection with
  the manual gamepad stair_override flag. Strictly 0 in 4W and 1W modes.
  """
  mode_cmd = env.command_manager.get_command(mode_command_name)
  assert mode_cmd is not None
  m_2w = mode_cmd[:, 1]
  override = mode_cmd[:, 5]
  m_auto = compute_stair_regime(
    env,
    sensor_name=sensor_name,
    grid_shape=grid_shape,
    step_low=step_low,
    step_high=step_high,
  )
  return m_2w * torch.clamp(torch.maximum(m_auto, override), 0.0, 1.0)


def effective_stair_regime_obs(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """[B, 1] effective stair regime observation."""
  return compute_effective_stair_regime(
    env,
    mode_command_name=mode_command_name,
    sensor_name=sensor_name,
    grid_shape=grid_shape,
  ).unsqueeze(-1)


def omni_gait_phase_obs(
  env: ManagerBasedRlEnv,
  period_s: float = 0.72,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Mode-gated alternating stair gait phase [g_stair*sin(phi), g_stair*cos(phi)]."""
  g_stair = compute_effective_stair_regime(
    env,
    mode_command_name=mode_command_name,
    sensor_name=sensor_name,
    grid_shape=grid_shape,
  )
  phi = compute_gait_phase(env, period_s=period_s)
  return torch.stack((g_stair * torch.sin(phi), g_stair * torch.cos(phi)), dim=-1)


def all_four_wheel_clearance_obs(
  env: ManagerBasedRlEnv,
  sensor_name: str = "wheel_height_scan",
  wheel_1_radius: float = GENSONG_2W_WHEEL_RADIUS,
  wheel_2_radius: float = 0.075,
) -> torch.Tensor:
  """Per-wheel net vertical clearance above local terrain for all 4 wheels, [B, 4]."""
  sensor: TerrainHeightSensor = env.scene[sensor_name]
  radii = torch.tensor(
    [wheel_1_radius, wheel_1_radius, wheel_2_radius, wheel_2_radius],
    device=env.device,
    dtype=sensor.data.heights.dtype,
  )
  return torch.clamp(sensor.data.heights - radii, min=-0.05, max=0.60)


def all_four_wheel_contacts_obs(
  env: ManagerBasedRlEnv,
  sensor_name: str = "contact_forces",
  body_patterns: tuple[str, ...] = GENSONG_ALL_WHEEL_BODIES,
  force_threshold: float = 5.0,
) -> torch.Tensor:
  """Binary contact indicators for all 4 wheels (w1_L, w1_R, w2_L, w2_R), [B, 4]."""
  sensor: ContactSensor = env.scene[sensor_name]
  selected = _contact_body_indices_ordered(sensor, body_patterns)
  if not selected:
    return torch.zeros((env.num_envs, len(body_patterns)), device=env.device)
  force = sensor.data.force
  assert force is not None
  return (torch.norm(force[:, selected], dim=-1) > force_threshold).float()


def all_four_wheel_pos_in_base_obs(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """All 4 wheel positions expressed in base frame, [B, 12]."""
  asset: Entity = env.scene[asset_cfg.name]
  body_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  base_quat = asset.data.root_link_quat_w.unsqueeze(1).expand(
    -1, body_pos_w.shape[1], -1
  )
  base_pos = asset.data.root_link_pos_w.unsqueeze(1).expand(
    -1, body_pos_w.shape[1], -1
  )
  pos_b = quat_apply_inverse(base_quat, body_pos_w - base_pos)
  return pos_b.reshape(env.num_envs, -1)


def com_rel_wheels_obs(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Robot CoM offset relative to midpoint of left/right primary wheels in base frame, [B, 3]."""
  asset: Entity = env.scene[asset_cfg.name]
  com_w = asset.data.data.subtree_com[:, asset.indexing.root_body_id]
  wheels_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  mid_w = 0.5 * (wheels_w[:, 0] + wheels_w[:, 1])
  return quat_apply_inverse(asset.data.root_link_quat_w, com_w - mid_w)


__all__ = [
  "_contact_body_indices",
  "_contact_body_indices_ordered",
  "_scan_hit_z_grid",
  "all_four_wheel_clearance_obs",
  "all_four_wheel_contacts_obs",
  "all_four_wheel_pos_in_base_obs",
  "com_rel_wheels_obs",
  "compute_effective_stair_regime",
  "compute_gait_phase",
  "compute_stair_regime",
  "effective_stair_regime_obs",
  "omni_gait_phase_obs",
]
