"""Deployable actor observations and privileged critic observations for Unit00."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.tasks.gensong_unit00_tracking.kinematics import quat_rotvec_error
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import Unit00ResidualPDAction
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import Unit00TrackingCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

VEL_OBS_SCALE: float = 0.2
ACC_OBS_SCALE: float = 0.05
Q_ERR_HISTORY_LEN: int = 4


def _get_cmd(env: ManagerBasedRlEnv, command_name: str) -> Unit00TrackingCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, Unit00TrackingCommand)
  return term


def _get_action(env: ManagerBasedRlEnv, action_name: str) -> Unit00ResidualPDAction:
  term = env.action_manager.get_term(action_name)
  assert isinstance(term, Unit00ResidualPDAction)
  return term


# --- Deployable actor observations (100% real-robot available) ---


def body_joint_pos(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(19,) Current 19-axis joint positions (rad)."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  return robot.data.joint_pos[:, cmd.body_joint_ids]


def body_joint_vel(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(19,) Current 19-axis joint velocities scaled by VEL_OBS_SCALE."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  return robot.data.joint_vel[:, cmd.body_joint_ids] * VEL_OBS_SCALE


def ref_joint_pos(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(19,) Current 19-axis reference joint positions q_ref(t) (rad)."""
  return _get_cmd(env, command_name).q_ref


def ref_joint_vel(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(19,) Current 19-axis reference joint velocities dq_ref(t) scaled by VEL_OBS_SCALE."""
  return _get_cmd(env, command_name).dq_ref * VEL_OBS_SCALE


def joint_pos_error(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(19,) Instantaneous tracking error q_ref(t) - q(t) (rad)."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  return cmd.q_ref - robot.data.joint_pos[:, cmd.body_joint_ids]


def joint_vel_error(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(19,) Instantaneous velocity error (dq_ref(t) - dq(t)) * VEL_OBS_SCALE."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  return (cmd.dq_ref - robot.data.joint_vel[:, cmd.body_joint_ids]) * VEL_OBS_SCALE


def future_ref_pos_delta(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(4*19=76,) Relative future reference position q_ref(t+dt_k) - q_ref(t)."""
  cmd = _get_cmd(env, command_name)
  delta = cmd.future_q_ref - cmd.q_ref.unsqueeze(1)
  return delta.reshape(env.num_envs, -1)


def future_ref_vel(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(4*19=76,) Future reference velocities dq_ref(t+dt_k) * VEL_OBS_SCALE."""
  cmd = _get_cmd(env, command_name)
  return (cmd.future_dq_ref * VEL_OBS_SCALE).reshape(env.num_envs, -1)


def flange_pos_error(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(6,) Dual bare-flange position error [left_xyz, right_xyz] = pos_ref - pos_curr (m)."""
  cmd = _get_cmd(env, command_name)
  return (cmd.flange_pos_ref - cmd.flange_pos_curr).reshape(env.num_envs, 6)


def flange_rot_error(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(6,) Dual bare-flange geodesic rotation-vector error [left_rv, right_rv] (rad)."""
  cmd = _get_cmd(env, command_name)
  rotvec = quat_rotvec_error(cmd.flange_quat_curr, cmd.flange_quat_ref)
  return rotvec.reshape(env.num_envs, 6)


def last_residual_action(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> torch.Tensor:
  """(19,) Previous clipped residual action a_{t-1}."""
  return _get_action(env, action_name).raw_action


# --- Privileged critic-only observations (simulation only) ---


def body_joint_acc(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(19,) Privileged clamped joint accelerations scaled by ACC_OBS_SCALE."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  acc = torch.clamp(robot.data.joint_acc[:, cmd.body_joint_ids], -50.0, 50.0)
  return acc * ACC_OBS_SCALE


def actuator_torque_norm(
  env: ManagerBasedRlEnv, action_name: str = "body_residual"
) -> torch.Tensor:
  """(19,) Privileged normalized applied PD torques tau / effort_limit in [-1, 1]."""
  act = _get_action(env, action_name)
  return act.last_tau / act.effort_limit


def flange_pos_current(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """(6,) Privileged current dual bare-flange positions in base/world frame (m)."""
  cmd = _get_cmd(env, command_name)
  return cmd.flange_pos_curr.reshape(env.num_envs, 6)
