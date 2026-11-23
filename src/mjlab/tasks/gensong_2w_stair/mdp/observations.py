"""Observations, terrain-regime perception, and stair gait phase for Gensong 2W."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor, TerrainHeightSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _contact_body_indices(
  sensor: ContactSensor, body_patterns: str | tuple[str, ...]
) -> list[int]:
  patterns = (body_patterns,) if isinstance(body_patterns, str) else body_patterns
  primary_names: list[str] = []
  for slot in sensor._slots:
    if slot.primary_name not in primary_names:
      primary_names.append(slot.primary_name)
  return [
    idx
    for idx, name in enumerate(primary_names)
    if any(re.fullmatch(pattern, name) for pattern in patterns)
  ]


def _scan_hit_z_grid(
  env: ManagerBasedRlEnv,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Return hit Z elevations shaped [B, Ny, Nx] (dim 1 = Y, dim 2 = X)."""
  sensor: RayCastSensor = env.scene[sensor_name]
  data = sensor.data
  B = data.distances.shape[0]
  ny, nx = grid_shape
  hit_z = data.hit_pos_w[..., 2].view(B, ny, nx)
  miss = data.distances.view(B, ny, nx) < 0
  if miss.any():
    fallback = torch.nanmedian(
      torch.where(miss, torch.nan, hit_z), dim=-1, keepdim=True
    ).values
    fallback = torch.nan_to_num(fallback, nan=0.0).expand_as(hit_z)
    hit_z = torch.where(miss, fallback, hit_z)
  return hit_z


def compute_stair_regime(
  env: ManagerBasedRlEnv,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  step_low: float = 0.018,
  step_high: float = 0.036,
) -> torch.Tensor:
  """Purely perceptive stair-vs-ground regime score in [0, 1], shape [B].

  Uses the ego-centric yaw-aligned elevation grid to detect discrete step
  discontinuities while rejecting flat ground, smooth slopes (zero second
  difference), and isotropic micro-roughness (averaged laterally across
  the robot footprint width).
  """
  z_grid = _scan_hit_z_grid(env, sensor_name=sensor_name, grid_shape=grid_shape)
  ny = z_grid.shape[1]
  z_band = z_grid[:, 1 : ny - 1, :] if ny >= 3 else z_grid
  z_profile = z_band.mean(dim=1)  # [B, Nx]

  nx = z_profile.shape[1]
  start_col = max(0, nx // 4 - 1)
  z_win = z_profile[:, start_col:]  # [B, W]

  dz = z_win[:, 1:] - z_win[:, :-1]
  d2z = torch.abs(dz[:, 1:] - dz[:, :-1])
  abs_dz = torch.abs(dz)

  max_step = abs_dz.max(dim=1).values
  max_curv = d2z.max(dim=1).values

  if ny >= 3:
    z_lat = z_grid[:, :, start_col:].mean(dim=2)
    dy = z_lat[:, 1:] - z_lat[:, :-1]
    d2y = torch.abs(dy[:, 1:] - dy[:, :-1])
    lat_indicator = torch.minimum(
      torch.abs(dy).max(dim=1).values, d2y.max(dim=1).values
    )
  else:
    lat_indicator = torch.zeros_like(max_step)

  long_indicator = torch.minimum(max_step, max_curv)
  stair_indicator = torch.maximum(long_indicator, 0.85 * lat_indicator)

  denom = max(step_high - step_low, 1.0e-5)
  return torch.clamp((stair_indicator - step_low) / denom, 0.0, 1.0)


def compute_gait_phase(
  env: ManagerBasedRlEnv,
  period_s: float = 1.15,
) -> torch.Tensor:
  """Deterministic per-env alternating gait phase angle in radians, shape [B].

  Uses a fixed per-env phase offset (deterministic by env index) so parallel
  envs cover all initial phases while remaining repeatable across steps.
  """
  env_idx = torch.arange(env.num_envs, device=env.device, dtype=torch.float32)
  phase_offset = (env_idx * 0.61803398875) % 1.0  # golden-ratio spread in [0, 1)
  t = env.episode_length_buf.float() * env.step_dt
  phase = (t / max(period_s, 1.0e-3) + phase_offset) % 1.0
  return 2.0 * math.pi * phase


def stair_gait_phase_obs(
  env: ManagerBasedRlEnv,
  period_s: float = 1.15,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Regime-gated gait clock [m_stair * sin(phi), m_stair * cos(phi)], shape [B, 2].

  Zero on flat/rough/slope ground so parallel wheel driving has zero periodic
  perturbation; smoothly activates alternating L/R phase on stairs.
  """
  m_stair = compute_stair_regime(env, sensor_name=sensor_name, grid_shape=grid_shape)
  phi = compute_gait_phase(env, period_s=period_s)
  return torch.stack((m_stair * torch.sin(phi), m_stair * torch.cos(phi)), dim=-1)


def terrain_stair_regime(
  env: ManagerBasedRlEnv,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  step_low: float = 0.018,
  step_high: float = 0.036,
) -> torch.Tensor:
  """Observation wrapper returning [B, 1] stair regime score in [0, 1]."""
  return compute_stair_regime(
    env,
    sensor_name=sensor_name,
    grid_shape=grid_shape,
    step_low=step_low,
    step_high=step_high,
  ).unsqueeze(-1)


def wheel_clearance_obs(
  env: ManagerBasedRlEnv,
  sensor_name: str = "wheel_height_scan",
  wheel_radius: float = 0.107,
) -> torch.Tensor:
  """Per-wheel net vertical clearance above local terrain, shape [B, 2]."""
  sensor: TerrainHeightSensor = env.scene[sensor_name]
  return torch.clamp(sensor.data.heights - wheel_radius, min=-0.05, max=0.60)


def wheel_contacts_obs(
  env: ManagerBasedRlEnv,
  sensor_name: str = "contact_forces",
  body_patterns: tuple[str, ...] = ("left_wheel_1", "right_wheel_1"),
  force_threshold: float = 5.0,
) -> torch.Tensor:
  """Binary contact indicators for the two primary wheels, shape [B, 2]."""
  sensor: ContactSensor = env.scene[sensor_name]
  selected = _contact_body_indices(sensor, body_patterns)
  if not selected:
    return torch.zeros((env.num_envs, len(body_patterns)), device=env.device)
  force = sensor.data.force
  assert force is not None
  return (torch.norm(force[:, selected], dim=-1) > force_threshold).float()


def wheel_pos_in_base_obs(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Left & right primary wheel positions expressed in base frame, shape [B, 6]."""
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
