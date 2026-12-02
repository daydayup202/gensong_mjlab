"""Causal actor observations (91-dim) and privileged critic observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  HANDV2_UPPER_RL_JOINTS,
)
from mjlab.entity import Entity
from mjlab.tasks.gensong_handv2_mimic.mdp.commands import UpperMimicCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _get_cmd(env: ManagerBasedRlEnv, command_name: str) -> UpperMimicCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, UpperMimicCommand)
  return term


def upper_q_obs_error(
  env: ManagerBasedRlEnv, command_name: str = "upper_mimic"
) -> torch.Tensor:
  """(17,) q_ref_obs - q_curr on HANDV2_UPPER_RL_JOINTS."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  q_curr = robot.data.joint_pos[:, cmd.upper_joint_ids]
  return cmd.q_ref_obs - q_curr


def upper_qd_obs_target(
  env: ManagerBasedRlEnv, command_name: str = "upper_mimic"
) -> torch.Tensor:
  """(17,) Causal finite-difference reference velocity scaled by 0.2."""
  cmd = _get_cmd(env, command_name)
  return cmd.qd_ref_obs * 0.2


def upper_q_rel(
  env: ManagerBasedRlEnv, command_name: str = "upper_mimic"
) -> torch.Tensor:
  """(17,) q_curr - q_default on HANDV2_UPPER_RL_JOINTS."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  return robot.data.joint_pos[:, cmd.upper_joint_ids] - cmd.q_default.unsqueeze(0)


def upper_qd_scaled(
  env: ManagerBasedRlEnv, command_name: str = "upper_mimic"
) -> torch.Tensor:
  """(17,) Current upper-body joint velocities scaled by 0.2."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  return robot.data.joint_vel[:, cmd.upper_joint_ids] * 0.2


# --- Privileged critic-only terms ---


def upper_q_clean_error(
  env: ManagerBasedRlEnv, command_name: str = "upper_mimic"
) -> torch.Tensor:
  """(17,) Privileged error against noise-free q_ref_clean."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  return cmd.q_ref_clean - robot.data.joint_pos[:, cmd.upper_joint_ids]


def upper_qd_clean_target(
  env: ManagerBasedRlEnv, command_name: str = "upper_mimic"
) -> torch.Tensor:
  """(17,) Privileged noise-free reference velocity scaled by 0.2."""
  cmd = _get_cmd(env, command_name)
  return cmd.qd_ref_clean * 0.2
