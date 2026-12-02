"""Residual 17-DoF upper-body tracking action with hard wheel & leg locks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  DEFAULT_Q_HANDV2,
  HANDV2_HAND_JOINTS,
  HANDV2_HEAD_JOINTS,
  HANDV2_LOCKED_LEG_JOINTS,
  HANDV2_LOCKED_WHEEL_JOINTS,
  HANDV2_UPPER_RL_JOINTS,
  HANDV2_UPPER_SAFE_HI,
  HANDV2_UPPER_SAFE_LO,
)
from mjlab.entity import Entity
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.tasks.gensong_handv2_mimic.mdp.commands import UpperMimicCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Per-joint residual authority (rad): enough authority to cancel gravity sag,
# suppress 0.25 rad camera glitches, and pull away from collisions/tipping.
_DEFAULT_RESIDUAL_SCALE = (
  0.25,  # waist_low_joint
  0.15,  # waist_up_joint
  0.35,  # chest_joint
  # Left arm (arm1..4, wrist1..3)
  0.50,
  0.50,
  0.50,
  0.50,
  0.50,
  0.40,
  0.40,
  # Right arm (arm1..4, wrist1..3)
  0.50,
  0.50,
  0.50,
  0.50,
  0.50,
  0.40,
  0.40,
)


@dataclass(kw_only=True)
class ResidualUpperMimicActionCfg(ActionTermCfg):
  """Residual joint position targets around live ``q_ref_obs`` for 17 upper-body DoF."""

  entity_name: str = "robot"
  command_name: str = "upper_mimic"
  residual_scale: tuple[float, ...] = _DEFAULT_RESIDUAL_SCALE
  action_clip: float = 1.5

  def build(self, env: ManagerBasedRlEnv) -> ResidualUpperMimicAction:
    return ResidualUpperMimicAction(self, env)


class ResidualUpperMimicAction(ActionTerm):
  """Computes ``q_cmd = clip(q_ref_obs + scale * a, lo, hi)`` and locks legs/wheels."""

  cfg: ResidualUpperMimicActionCfg
  _entity: Entity

  def __init__(self, cfg: ResidualUpperMimicActionCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg=cfg, env=env)
    self._upper_ids, _ = self._entity.find_joints(
      HANDV2_UPPER_RL_JOINTS, preserve_order=True
    )
    self._wheel_ids, _ = self._entity.find_joints(
      HANDV2_LOCKED_WHEEL_JOINTS, preserve_order=True
    )
    self._leg_ids, _ = self._entity.find_joints(
      HANDV2_LOCKED_LEG_JOINTS, preserve_order=True
    )
    self._other_pos_joints = HANDV2_HAND_JOINTS + HANDV2_HEAD_JOINTS
    self._other_pos_ids, _ = self._entity.find_joints(
      self._other_pos_joints, preserve_order=True
    )

    self._upper_ids_t = torch.tensor(self._upper_ids, device=self.device, dtype=torch.long)
    self._wheel_ids_t = torch.tensor(self._wheel_ids, device=self.device, dtype=torch.long)
    self._leg_ids_t = torch.tensor(self._leg_ids, device=self.device, dtype=torch.long)
    self._other_pos_ids_t = torch.tensor(
      self._other_pos_ids, device=self.device, dtype=torch.long
    )

    self._scale = torch.tensor(
      cfg.residual_scale, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    assert self._scale.shape == (1, 17)

    self._raw_actions = torch.zeros(self.num_envs, 17, device=self.device)
    self._processed_actions = torch.zeros(self.num_envs, 17, device=self.device)

    # Static targets for locked wheels/legs and default hands/head
    self._zero_wheels = torch.zeros(self.num_envs, len(self._wheel_ids), device=self.device)
    self._zero_legs = torch.zeros(self.num_envs, len(self._leg_ids), device=self.device)
    self._default_other = (
      torch.tensor(
        [DEFAULT_Q_HANDV2[j] for j in self._other_pos_joints],
        device=self.device,
        dtype=torch.float32,
      )
      .unsqueeze(0)
      .repeat(self.num_envs, 1)
    )

    soft_lim = self._entity.data.soft_joint_pos_limits[0, self._upper_ids_t]
    safe_lo = torch.tensor(HANDV2_UPPER_SAFE_LO, device=self.device, dtype=torch.float32)
    safe_hi = torch.tensor(HANDV2_UPPER_SAFE_HI, device=self.device, dtype=torch.float32)
    self._q_lo = torch.maximum(soft_lim[:, 0], safe_lo).unsqueeze(0)
    self._q_hi = torch.minimum(soft_lim[:, 1], safe_hi).unsqueeze(0)

  @property
  def action_dim(self) -> int:
    return 17

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._raw_actions[env_ids] = 0.0

  def process_actions(self, actions: torch.Tensor) -> None:
    clipped = torch.clamp(actions, -self.cfg.action_clip, self.cfg.action_clip)
    self._raw_actions[:] = clipped
    cmd_term = self._env.command_manager.get_term(self.cfg.command_name)
    assert isinstance(cmd_term, UpperMimicCommand)
    q_cmd = cmd_term.q_ref_obs + clipped * self._scale
    self._processed_actions[:] = torch.clamp(q_cmd, self._q_lo, self._q_hi)

  def apply_actions(self) -> None:
    self._entity.set_joint_position_target(
      self._processed_actions, joint_ids=self._upper_ids_t
    )
    self._entity.set_joint_velocity_target(
      self._zero_wheels, joint_ids=self._wheel_ids_t
    )
    self._entity.set_joint_position_target(
      self._zero_legs, joint_ids=self._leg_ids_t
    )
    self._entity.set_joint_position_target(
      self._default_other, joint_ids=self._other_pos_ids_t
    )
