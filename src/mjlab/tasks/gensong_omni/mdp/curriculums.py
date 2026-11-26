"""Curriculum terms for Gensong Omni multi-terrain & multi-mode RL."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.gensong_omni.mdp.commands import (
  MODE_1W_L,
  MODE_1W_R,
  OmniModeCommand,
  OmniVelocityCommandCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class OmniVelocityStage(TypedDict, total=False):
  step: int
  lin_vel_x: tuple[float, float]
  ang_vel_z: tuple[float, float]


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
  velocity_stages: list[OmniVelocityStage],
) -> dict[str, torch.Tensor]:
  del env_ids
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(OmniVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter >= stage["step"]:
      if "lin_vel_x" in stage:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "ang_vel_z" in stage:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {
    "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
    "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
    "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }
