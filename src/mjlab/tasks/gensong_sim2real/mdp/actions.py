"""Lower-body position residual action with locked upper-body safe nominal hold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class LegPositionWithLockedUpperActionCfg(ActionTermCfg):
  """Controls active leg joints with residual offsets while holding upper joints at default_q."""

  active_joint_names: tuple[str, ...]
  locked_joint_names: tuple[str, ...]
  scale: float | dict[str, float] = 0.25
  clip_raw: float = 10.0

  def build(self, env: ManagerBasedRlEnv) -> LegPositionWithLockedUpperAction:
    return LegPositionWithLockedUpperAction(self, env)


class LegPositionWithLockedUpperAction(ActionTerm):
  """Applies q_des = q_default + scale * a on active joints, q_default on locked joints."""

  cfg: LegPositionWithLockedUpperActionCfg

  def __init__(
    self, cfg: LegPositionWithLockedUpperActionCfg, env: ManagerBasedRlEnv
  ) -> None:
    super().__init__(cfg=cfg, env=env)
    self._entity: Entity = env.scene[cfg.entity_name]

    active_ids, active_names = self._entity.find_joints_by_actuator_names(
      cfg.active_joint_names
    )
    # Reorder to strictly match cfg.active_joint_names
    name_to_id = dict(zip(active_names, active_ids, strict=True))
    ordered_active_ids = [name_to_id[n] for n in cfg.active_joint_names]
    self._active_ids = torch.tensor(
      ordered_active_ids, dtype=torch.long, device=self.device
    )
    self._active_names = list(cfg.active_joint_names)

    locked_ids, locked_names = self._entity.find_joints_by_actuator_names(
      cfg.locked_joint_names
    )
    self._locked_ids = torch.tensor(locked_ids, dtype=torch.long, device=self.device)
    self._locked_names = list(locked_names)

    self._raw_actions = torch.zeros(
      (self.num_envs, len(self._active_names)), dtype=torch.float32, device=self.device
    )
    self._processed_actions = torch.zeros_like(self._raw_actions)

    if isinstance(cfg.scale, (float, int)):
      self._scale = torch.full(
        (1, len(self._active_names)),
        float(cfg.scale),
        dtype=torch.float32,
        device=self.device,
      )
    else:
      scale_vec = torch.ones(
        len(self._active_names), dtype=torch.float32, device=self.device
      )
      indices, _, values = resolve_matching_names_values(cfg.scale, self._active_names)
      scale_vec[indices] = torch.tensor(values, dtype=torch.float32, device=self.device)
      self._scale = scale_vec.unsqueeze(0)

    self._default_active_q = self._entity.data.default_joint_pos[
      :, self._active_ids
    ].clone()
    self._default_locked_q = self._entity.data.default_joint_pos[
      :, self._locked_ids
    ].clone()

  @property
  def action_dim(self) -> int:
    return len(self._active_names)

  @property
  def target_names(self) -> list[str]:
    return self._active_names

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = torch.clamp(actions, -self.cfg.clip_raw, self.cfg.clip_raw)
    self._processed_actions[:] = (
      self._default_active_q + self._raw_actions * self._scale
    )

  def apply_actions(self) -> None:
    active_bias = self._entity.data.encoder_bias[:, self._active_ids]
    self._entity.set_joint_position_target(
      self._processed_actions - active_bias, joint_ids=self._active_ids
    )
    if len(self._locked_ids) > 0:
      locked_bias = self._entity.data.encoder_bias[:, self._locked_ids]
      self._entity.set_joint_position_target(
        self._default_locked_q - locked_bias, joint_ids=self._locked_ids
      )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._raw_actions[env_ids] = 0.0
    self._processed_actions[env_ids] = self._default_active_q[env_ids]
