"""Multi-scale precision tracking and safety/stability rewards for Unit00."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.sensor import ContactSensor
from mjlab.tasks.gensong_unit00_tracking.kinematics import quat_geodesic_angle
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import Unit00ResidualPDAction
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import Unit00TrackingCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Multi-scale kernel standard deviations matching confirmed P3 specification:
# - Joint position: 5 deg / 1 deg / 0.2 deg
# - Dual-flange position: 50 mm / 10 mm / 2 mm
# - Dual-flange orientation: 10 deg / 2 deg / 0.5 deg
JOINT_POS_SCALES_RAD: tuple[float, float, float] = (
  math.radians(5.0),
  math.radians(1.0),
  math.radians(0.2),
)
# Round 2 precision scales targeting low-leverage worst axes & ultra-fine hold.
JOINT_POS_ULTRA_FINE_RAD: float = math.radians(0.08)
JOINT_POS_MAX_SCALE_RAD: float = math.radians(0.15)
JOINT_VEL_MAX_SCALE_RAD_S: float = 0.025
FLANGE_POS_SCALES_M: tuple[float, float, float] = (0.050, 0.010, 0.002)
FLANGE_ROT_SCALES_RAD: tuple[float, float, float] = (
  math.radians(10.0),
  math.radians(2.0),
  math.radians(0.5),
)


def _get_cmd(env: ManagerBasedRlEnv, command_name: str) -> Unit00TrackingCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, Unit00TrackingCommand)
  return term


def _get_action(env: ManagerBasedRlEnv, action_name: str) -> Unit00ResidualPDAction:
  term = env.action_manager.get_term(action_name)
  assert isinstance(term, Unit00ResidualPDAction)
  return term


def track_joint_pos_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Exponential tracking reward on post-decimation 19-axis joint position MSE."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  q_curr = robot.data.joint_pos[:, cmd.body_joint_ids]
  mse = torch.mean((cmd.q_ref_post - q_curr) ** 2, dim=-1)
  return torch.exp(-mse / (std * std))


def track_joint_vel_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Exponential tracking reward on post-decimation 19-axis joint velocity MSE."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  dq_curr = robot.data.joint_vel[:, cmd.body_joint_ids]
  mse = torch.mean((cmd.dq_ref_post - dq_curr) ** 2, dim=-1)
  return torch.exp(-mse / (std * std))


def track_flange_pos_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Mean exponential tracking reward over left & right bare-flange 3D positions."""
  cmd = _get_cmd(env, command_name)
  pos_curr, _ = cmd.current_flange_pose_for_reward()
  dist_sq = torch.sum((cmd.flange_pos_ref_post - pos_curr) ** 2, dim=-1)  # (N, 2)
  return torch.mean(torch.exp(-dist_sq / (std * std)), dim=-1)


def track_flange_rot_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Mean exponential tracking reward over left & right bare-flange geodesic angles."""
  cmd = _get_cmd(env, command_name)
  _, quat_curr = cmd.current_flange_pose_for_reward()
  angle = quat_geodesic_angle(quat_curr, cmd.flange_quat_ref_post)  # (N, 2)
  return torch.mean(torch.exp(-(angle * angle) / (std * std)), dim=-1)


def residual_action_l2(
  env: ManagerBasedRlEnv,
  action_name: str = "body_residual",
) -> torch.Tensor:
  """L2 squared penalty on clipped residual action magnitude."""
  act = _get_action(env, action_name)
  return torch.sum(act.raw_action**2, dim=-1)


def residual_action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """First-order action smoothness penalty masked on the first step after reset."""
  diff = env.action_manager.action - env.action_manager.prev_action
  valid = (env.episode_length_buf >= 2).float()
  return torch.sum(diff * diff, dim=-1) * valid


def residual_action_acc_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Second-order action smoothness penalty masked on first two steps after reset."""
  acc = (
    env.action_manager.action
    - 2.0 * env.action_manager.prev_action
    + env.action_manager.prev_prev_action
  )
  valid = (env.episode_length_buf >= 3).float()
  return torch.sum(acc * acc, dim=-1) * valid


def normalized_torque_l2(
  env: ManagerBasedRlEnv,
  action_name: str = "body_residual",
) -> torch.Tensor:
  """Squared L2 penalty on effort-limit-normalized 19-axis PD torques."""
  act = _get_action(env, action_name)
  tau_norm = act.last_tau / act.effort_limit
  return torch.sum(tau_norm * tau_norm, dim=-1)


def torque_saturation_penalty(
  env: ManagerBasedRlEnv,
  threshold: float = 0.95,
  action_name: str = "body_residual",
) -> torch.Tensor:
  """Quadratic penalty when any joint torque exceeds ``threshold * effort_limit``."""
  act = _get_action(env, action_name)
  ratio = torch.abs(act.last_tau) / act.effort_limit
  excess = torch.clamp(ratio - threshold, min=0.0)
  return torch.sum(excess * excess, dim=-1)


def unit00_joint_pos_limits(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Penalize excess beyond true mechanical joint limits (keeping q=0 feasible)."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  q_curr = robot.data.joint_pos[:, cmd.body_joint_ids]
  lo = torch.minimum(cmd.q_hard_lo, torch.zeros_like(cmd.q_hard_lo)).unsqueeze(0)
  hi = torch.maximum(cmd.q_hard_hi, torch.zeros_like(cmd.q_hard_hi)).unsqueeze(0)
  under = torch.clamp(lo - q_curr, min=0.0)
  over = torch.clamp(q_curr - hi, min=0.0)
  return torch.sum(under + over, dim=-1)


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize upper-body self-collision contacts above a force threshold."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()
  assert data.found is not None
  return data.found.squeeze(-1)


def unit00_joint_acc_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Mean squared joint acceleration penalty (clamped against contact/limit impulses)."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  acc = torch.clamp(robot.data.joint_acc[:, cmd.body_joint_ids], -50.0, 50.0)
  return torch.mean(acc * acc, dim=-1)


# --- Round 2 precision & idle-axis anti-jitter terms ---


def track_joint_pos_per_axis_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Mean of per-axis exponential position kernels so no joint hides in 19-axis MSE."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  q_curr = robot.data.joint_pos[:, cmd.body_joint_ids]
  err = cmd.q_ref_post - q_curr
  return torch.mean(torch.exp(-(err * err) / (std * std)), dim=-1)


def track_joint_pos_max_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Exponential tracking reward on worst-axis (L_inf) post-decimation joint position error."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  q_curr = robot.data.joint_pos[:, cmd.body_joint_ids]
  err_sq = (cmd.q_ref_post - q_curr) ** 2
  max_err_sq = torch.amax(err_sq, dim=-1)
  return torch.exp(-max_err_sq / (std * std))


def track_joint_vel_max_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Exponential tracking reward on worst-axis (L_inf) post-decimation joint velocity error."""
  cmd = _get_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  dq_curr = robot.data.joint_vel[:, cmd.body_joint_ids]
  err_sq = (cmd.dq_ref_post - dq_curr) ** 2
  max_err_sq = torch.amax(err_sq, dim=-1)
  return torch.exp(-max_err_sq / (std * std))


def compute_idle_joint_mask(
  cmd: Unit00TrackingCommand,
  vel_thresh: float = 1.0e-3,
  pos_thresh: float = 1.0e-3,
) -> torch.Tensor:
  """Identify joints stationary both now and across the full future preview horizon.

  Checking both instantaneous reference velocity (pre/post step) and preview horizon
  excursion guarantees predictive feedforward before motion onset and zero-velocity
  turning points of moving waves are never misclassified as idle.
  """
  cur_idle = cmd.dq_ref.abs() < vel_thresh
  post_idle = cmd.dq_ref_post.abs() < vel_thresh
  fut_q_delta = (cmd.future_q_ref - cmd.q_ref.unsqueeze(1)).abs().amax(dim=1)
  fut_dq_max = cmd.future_dq_ref.abs().amax(dim=1)
  idle = cur_idle & post_idle & (fut_q_delta < pos_thresh) & (fut_dq_max < vel_thresh)
  return idle.float()


def idle_joint_pos_fine_penalty(
  env: ManagerBasedRlEnv,
  std: float = 5.0e-4,
  vel_thresh: float = 1.0e-3,
  pos_thresh: float = 1.0e-3,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Bounded ultra-fine position-hold penalty on stationary/idle axes only.

  Penalizes residual position offset on idle axes without penalizing |a_i|^2 so
  load-bearing static joints keep exact non-zero gravity-compensation residuals.
  """
  cmd = _get_cmd(env, command_name)
  idle = compute_idle_joint_mask(cmd, vel_thresh=vel_thresh, pos_thresh=pos_thresh)
  robot: Entity = env.scene["robot"]
  q_curr = robot.data.joint_pos[:, cmd.body_joint_ids]
  err = cmd.q_ref_post - q_curr
  return torch.mean(idle * (1.0 - torch.exp(-(err * err) / (std * std))), dim=-1)


def idle_joint_vel_l2_penalty(
  env: ManagerBasedRlEnv,
  vel_thresh: float = 1.0e-3,
  pos_thresh: float = 1.0e-3,
  max_vel: float = 2.0,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Squared velocity penalty restricted to stationary/idle axes."""
  cmd = _get_cmd(env, command_name)
  idle = compute_idle_joint_mask(cmd, vel_thresh=vel_thresh, pos_thresh=pos_thresh)
  robot: Entity = env.scene["robot"]
  dq_curr = torch.clamp(
    robot.data.joint_vel[:, cmd.body_joint_ids], -max_vel, max_vel
  )
  return torch.sum(idle * (dq_curr * dq_curr), dim=-1)


def idle_joint_vel_fine_penalty(
  env: ManagerBasedRlEnv,
  std: float = 2.5e-3,
  vel_thresh: float = 1.0e-3,
  pos_thresh: float = 1.0e-3,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Bounded ultra-fine velocity-jitter penalty on stationary/idle axes."""
  cmd = _get_cmd(env, command_name)
  idle = compute_idle_joint_mask(cmd, vel_thresh=vel_thresh, pos_thresh=pos_thresh)
  robot: Entity = env.scene["robot"]
  dq_curr = robot.data.joint_vel[:, cmd.body_joint_ids]
  return torch.mean(
    idle * (1.0 - torch.exp(-(dq_curr * dq_curr) / (std * std))), dim=-1
  )


def idle_action_rate_l2_penalty(
  env: ManagerBasedRlEnv,
  vel_thresh: float = 1.0e-3,
  pos_thresh: float = 1.0e-3,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Squared residual action-change penalty on stationary/idle axes (post-reset masked)."""
  cmd = _get_cmd(env, command_name)
  idle = compute_idle_joint_mask(cmd, vel_thresh=vel_thresh, pos_thresh=pos_thresh)
  diff = env.action_manager.action - env.action_manager.prev_action
  valid = (env.episode_length_buf >= 2).float()
  return torch.sum(idle * (diff * diff), dim=-1) * valid


def idle_action_rate_fine_penalty(
  env: ManagerBasedRlEnv,
  std: float = 5.0e-3,
  vel_thresh: float = 1.0e-3,
  pos_thresh: float = 1.0e-3,
  command_name: str = "tracking",
) -> torch.Tensor:
  """Bounded ultra-fine action-chatter penalty on stationary/idle axes."""
  cmd = _get_cmd(env, command_name)
  idle = compute_idle_joint_mask(cmd, vel_thresh=vel_thresh, pos_thresh=pos_thresh)
  diff = env.action_manager.action - env.action_manager.prev_action
  valid = (env.episode_length_buf >= 2).float()
  return (
    torch.mean(idle * (1.0 - torch.exp(-(diff * diff) / (std * std))), dim=-1) * valid
  )
