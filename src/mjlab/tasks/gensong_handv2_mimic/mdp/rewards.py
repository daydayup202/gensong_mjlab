"""Tracking, dynamics-smoothness, base-stability, and self-collision rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.tasks.gensong_handv2_mimic.mdp.commands import UpperMimicCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _get_cmd(env: ManagerBasedRlEnv, command_name: str) -> UpperMimicCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, UpperMimicCommand)
  return term


def track_upper_q_exp(
  env: ManagerBasedRlEnv,
  std: float = 0.20,
  command_name: str = "upper_mimic",
) -> torch.Tensor:
  """Exponential reward for tracking the noise-free 17-DoF clean reference."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  q_curr = robot.data.joint_pos[:, cmd.upper_joint_ids]
  err_sq = torch.mean((cmd.q_ref_clean - q_curr) ** 2, dim=-1)
  return torch.exp(-err_sq / (std**2))


def track_upper_qd_exp(
  env: ManagerBasedRlEnv,
  std: float = 1.5,
  command_name: str = "upper_mimic",
) -> torch.Tensor:
  """Exponential reward for matching clean reference joint velocity (zero phase lag)."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  qd_curr = robot.data.joint_vel[:, cmd.upper_joint_ids]
  err_sq = torch.mean((cmd.qd_ref_clean - qd_curr) ** 2, dim=-1)
  return torch.exp(-err_sq / (std**2))


def upper_joint_acc_l2(
  env: ManagerBasedRlEnv, command_name: str = "upper_mimic"
) -> torch.Tensor:
  """Penalize upper-body joint acceleration (clamped against limit impulses)."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  acc = torch.clamp(robot.data.joint_acc[:, cmd.upper_joint_ids], -50.0, 50.0)
  return torch.sum(acc**2, dim=-1)


def upper_joint_torques_l2(
  env: ManagerBasedRlEnv, command_name: str = "upper_mimic"
) -> torch.Tensor:
  """Penalize squared actuator torque on the 17 upper-body joints only."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  # Map HANDV2_UPPER_RL_JOINTS actuator indices lazily on the command term.
  if not hasattr(cmd, "_upper_act_ids"):
    from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
      HANDV2_UPPER_RL_JOINTS,
    )
    aids = []
    for jname in HANDV2_UPPER_RL_JOINTS:
      for i, aname in enumerate(robot.actuator_names):
        if jname in aname:
          aids.append(i)
          break
    cmd._upper_act_ids = torch.tensor(aids, device=env.device, dtype=torch.long)
  tau = robot.data.actuator_force[:, cmd._upper_act_ids]
  return torch.sum(tau**2, dim=-1)


def action_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mild L2 regularization on residual actions so policy stays near q_ref when clean."""
  return torch.sum(env.action_manager.action ** 2, dim=-1)


def base_tilt_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize wheeled base roll/pitch tilt so aggressive upper-body motion never tips."""
  robot: Entity = env.scene["robot"]
  return torch.sum(robot.data.projected_gravity_b[:, :2] ** 2, dim=-1)


class SelfCollisionMarginReward:
  """Fast GPU pairwise body-center margin penalty preventing arm-arm & arm-torso hits."""

  _PAIRS = (
    # Left forearm/wrist vs right forearm/wrist
    ("arm4_left_link", "arm4_right_link", 0.14),
    ("arm4_left_link", "wrist3_right_link", 0.13),
    ("wrist3_left_link", "arm4_right_link", 0.13),
    ("wrist3_left_link", "wrist3_right_link", 0.12),
    # Forearms/wrists vs chest & waist
    ("arm4_left_link", "chest_link", 0.18),
    ("wrist3_left_link", "chest_link", 0.17),
    ("wrist3_left_link", "waist_up_link", 0.17),
    ("arm4_right_link", "chest_link", 0.18),
    ("wrist3_right_link", "chest_link", 0.17),
    ("wrist3_right_link", "waist_up_link", 0.17),
  )

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    robot: Entity = env.scene["robot"]
    ids_a, ids_b, radii = [], [], []
    for ba, bb, r in self._PAIRS:
      ia, _ = robot.find_bodies(ba)
      ib, _ = robot.find_bodies(bb)
      if ia and ib:
        ids_a.append(ia[0])
        ids_b.append(ib[0])
        radii.append(r)
    self._ids_a = torch.tensor(ids_a, device=env.device, dtype=torch.long)
    self._ids_b = torch.tensor(ids_b, device=env.device, dtype=torch.long)
    self._radii = torch.tensor(radii, device=env.device, dtype=torch.float32).unsqueeze(0)

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    robot: Entity = env.scene["robot"]
    pos = robot.data.body_link_pos_w
    diff = pos[:, self._ids_a] - pos[:, self._ids_b]
    dist = torch.linalg.norm(diff, dim=-1)
    penetration = torch.clamp(self._radii - dist, min=0.0)
    return torch.sum(penetration**2, dim=-1)
