"""Regime-conditioned & phase-coupled rewards for Gensong 2W stair locomotion.

Ground regime (m_ground = 1 - m_stair):
  - Parallel legs (|x_L - x_R| -> 0, symmetric hip/knee angles)
  - Wheel-dominant propulsion (penalize leg joint motion, reward wheel velocity
    alignment and bilateral wheel grounding)

Stair regime (m_stair -> 1):
  - Releases parallel, hip-roll, and leg-velocity locks
  - Phase-coupled staggered fore/aft leg articulation:
      x_L - x_R tracks A * sin(2*pi*phi) so left & right legs alternate cleanly
  - Phase-coupled single-wheel lift & stance support:
      swing wheel lifts to target clearance while stance wheel rolls forward
  - Direct forward-progress incentive on stairs to prevent stalling at risers
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_WHEEL_RADIUS,
)
from mjlab.entity import Entity
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, TerrainHeightSensor
from mjlab.tasks.gensong_2w_stair.mdp.observations import (
  _scan_hit_z_grid,
  compute_gait_phase,
  compute_stair_regime,
)
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg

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


def _wheel_pos_in_base(asset: Entity, body_ids) -> torch.Tensor:
  body_pos_w = asset.data.body_link_pos_w[:, body_ids]
  base_quat = asset.data.root_link_quat_w.unsqueeze(1).expand(
    -1, body_pos_w.shape[1], -1
  )
  base_pos = asset.data.root_link_pos_w.unsqueeze(1).expand(
    -1, body_pos_w.shape[1], -1
  )
  return quat_apply_inverse(base_quat, body_pos_w - base_pos)


def _moving_mask(
  env: ManagerBasedRlEnv, command_name: str = "base_velocity", threshold: float = 0.08
) -> torch.Tensor:
  cmd = env.command_manager.get_command(command_name)
  return (torch.norm(cmd[:, :2], dim=1) > threshold).float()


# ---------------------------------------------------------------------------
# Universal tracking, posture, and safety rewards
# ---------------------------------------------------------------------------


def track_lin_vel_xy_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  std: float = 0.28,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  error = torch.sum(
    torch.square(command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]), dim=1
  )
  return torch.exp(-error / max(std, 1.0e-6) ** 2)


def track_ang_vel_z_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  std: float = 0.30,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
  return torch.exp(-error / max(std, 1.0e-6) ** 2)


def mode_conditioned_flat_orientation_l2(
  env: ManagerBasedRlEnv,
  stair_pitch_free: float = 0.16,
  stair_roll_free: float = 0.08,
  roll_weight: float = 2.5,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize tilt; allow modest fore/aft pitch & slight lateral shift on stairs."""
  asset: Entity = env.scene[asset_cfg.name]
  g_b = asset.data.projected_gravity_b
  m_stair = compute_stair_regime(env, sensor_name=sensor_name, grid_shape=grid_shape)
  gx_abs = torch.abs(g_b[:, 0])
  gy_abs = torch.abs(g_b[:, 1])
  gx_eff = (1.0 - m_stair) * gx_abs + m_stair * torch.clamp(
    gx_abs - stair_pitch_free, min=0.0
  )
  gy_eff = (1.0 - m_stair) * gy_abs + m_stair * torch.clamp(
    gy_abs - stair_roll_free, min=0.0
  )
  return torch.square(gx_eff) + roll_weight * torch.square(gy_eff)


def relative_base_height_l2(
  env: ManagerBasedRlEnv,
  target_height: float = 1.29,
  stair_height_offset: float = -0.05,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep body height relative to local terrain directly underneath the robot."""
  asset: Entity = env.scene[asset_cfg.name]
  z_grid = _scan_hit_z_grid(env, sensor_name=sensor_name, grid_shape=grid_shape)
  ny, nx = grid_shape
  cy, cx = ny // 2, nx // 2
  y0, y1 = max(0, cy - 1), min(ny, cy + 2)
  x0, x1 = max(0, cx - 1), min(nx, cx + 2)
  z_local = z_grid[:, y0:y1, x0:x1].mean(dim=(1, 2))
  m_stair = compute_stair_regime(env, sensor_name=sensor_name, grid_shape=grid_shape)
  target = target_height + stair_height_offset * m_stair
  rel_h = asset.data.root_link_pos_w[:, 2] - z_local
  return torch.square(rel_h - target)


def wheel_lateral_span_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  min_span: float = 0.28,
  max_span: float = 0.44,
) -> torch.Tensor:
  """Constrain lateral (base-Y) wheel spacing without penalizing X stagger."""
  asset: Entity = env.scene[asset_cfg.name]
  pos_b = _wheel_pos_in_base(asset, asset_cfg.body_ids)
  span = pos_b[:, 0, 1] - pos_b[:, 1, 1]
  lower = torch.clamp(min_span - span, min=0.0)
  upper = torch.clamp(span - max_span, min=0.0)
  return lower + upper


def hip_roll_yaw_reg_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  stair_relax: float = 0.70,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Keep hip roll/yaw tight on ground, relaxed on stairs for single-leg balance."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  m_stair = compute_stair_regime(env, sensor_name=sensor_name, grid_shape=grid_shape)
  scale = 1.0 - stair_relax * m_stair
  return scale * torch.sum(torch.square(q), dim=1)


def stand_still_penalty(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  lin_threshold: float = 0.05,
  ang_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  lin_vel = asset.data.root_link_lin_vel_b[:, :2]
  ang_vel = asset.data.root_link_ang_vel_b[:, 2]
  lin_mask = (torch.norm(cmd[:, :2], dim=1, keepdim=True) < lin_threshold).float()
  ang_mask = (torch.abs(cmd[:, 2]) < ang_threshold).float()
  return (
    torch.sum(torch.abs(lin_vel) * lin_mask, dim=1) + torch.abs(ang_vel) * ang_mask
  )


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def ang_vel_z_err_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Quadratic yaw-rate tracking error penalty to suppress stair yaw oscillation."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd_wz = env.command_manager.get_command(command_name)[:, 2]
  return torch.square(asset.data.root_link_ang_vel_b[:, 2] - cmd_wz)


def undesired_contacts(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  body_patterns: str | tuple[str, ...],
  threshold: float = 10.0,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  selected = _contact_body_indices(sensor, body_patterns)
  if not selected:
    return torch.zeros(env.num_envs, device=env.device)
  force = sensor.data.force
  assert force is not None
  contacts = torch.norm(force[:, selected], dim=-1) > threshold
  return contacts.float().sum(dim=1)


class ActionSmoothnessPenalty(ManagerTermBase):
  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    super().__init__(env)

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    penalty = envs_mdp.action_acc_l2(env).clone()
    penalty[env.episode_length_buf < 3] = 0.0
    return penalty


# ---------------------------------------------------------------------------
# Normal-ground regime rewards (parallel legs + wheel-dominant drive)
# ---------------------------------------------------------------------------


def ground_parallel_wheels_x_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Strongly align left/right wheel X positions on non-stair ground."""
  asset: Entity = env.scene[asset_cfg.name]
  pos_b = _wheel_pos_in_base(asset, asset_cfg.body_ids)
  dx = torch.abs(pos_b[:, 0, 0] - pos_b[:, 1, 0])
  m_ground = 1.0 - compute_stair_regime(
    env, sensor_name=sensor_name, grid_shape=grid_shape
  )
  return m_ground * dx


def ground_leg_symmetry_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Penalize L/R hip-pitch and knee-pitch asymmetry on normal ground."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  sym_err = torch.square(q[:, 0] + q[:, 2]) + torch.square(q[:, 1] + q[:, 3])
  m_ground = 1.0 - compute_stair_regime(
    env, sensor_name=sensor_name, grid_shape=grid_shape
  )
  return m_ground * sym_err


def ground_leg_vel_l2_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Suppress unnecessary leg-stepping velocity on ground so wheels drive."""
  asset: Entity = env.scene[asset_cfg.name]
  qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
  m_ground = 1.0 - compute_stair_regime(
    env, sensor_name=sensor_name, grid_shape=grid_shape
  )
  return m_ground * torch.sum(torch.square(qd), dim=1)


def ground_leg_pose_deviation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Keep legs close to balanced 2W crouch pose on ground/slopes."""
  asset: Entity = env.scene[asset_cfg.name]
  default_q = asset.data.default_joint_pos
  assert default_q is not None
  diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - default_q[:, asset_cfg.joint_ids]
  m_ground = 1.0 - compute_stair_regime(
    env, sensor_name=sensor_name, grid_shape=grid_shape
  )
  return m_ground * torch.sum(torch.square(diff), dim=1)


def ground_both_wheels_grounded(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str = "contact_forces",
  body_patterns: tuple[str, ...] = ("left_wheel_1", "right_wheel_1"),
  force_threshold: float = 5.0,
  scan_sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Reward continuous bilateral wheel contact on normal ground/slopes."""
  sensor: ContactSensor = env.scene[contact_sensor_name]
  selected = _contact_body_indices(sensor, body_patterns)
  if len(selected) < 2:
    return torch.zeros(env.num_envs, device=env.device)
  force = sensor.data.force
  assert force is not None
  in_contact = (torch.norm(force[:, selected], dim=-1) > force_threshold).float()
  both_grounded = in_contact[:, 0] * in_contact[:, 1]
  m_ground = 1.0 - compute_stair_regime(
    env, sensor_name=scan_sensor_name, grid_shape=grid_shape
  )
  return m_ground * both_grounded


def ground_wheel_drive_alignment(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str = "base_velocity",
  std: float = 0.35,
  wheel_radius: float = GENSONG_2W_WHEEL_RADIUS,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Reward wheel rolling velocity matching commanded forward velocity on ground."""
  asset: Entity = env.scene[asset_cfg.name]
  w = asset.data.joint_vel[:, asset_cfg.joint_ids]
  v_wheel = 0.5 * (w[:, 0] - w[:, 1]) * wheel_radius
  cmd_vx = env.command_manager.get_command(command_name)[:, 0]
  err = torch.square(v_wheel - cmd_vx)
  m_ground = 1.0 - compute_stair_regime(
    env, sensor_name=sensor_name, grid_shape=grid_shape
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.05)
  return m_ground * moving * torch.exp(-err / max(std, 1.0e-5) ** 2)


def ground_lin_vel_z_l2(
  env: ManagerBasedRlEnv,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize vertical bouncing on flat/rough/slope ground without hindering stairs."""
  asset: Entity = env.scene[asset_cfg.name]
  m_ground = 1.0 - compute_stair_regime(
    env, sensor_name=sensor_name, grid_shape=grid_shape
  )
  return m_ground * torch.square(asset.data.root_link_lin_vel_b[:, 2])


# ---------------------------------------------------------------------------
# Stair regime rewards (phase-coupled staggered legs + alternating stepping)
# ---------------------------------------------------------------------------


def stair_staggered_stance_reward(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str = "base_velocity",
  stagger_amp: float = 0.25,
  std: float = 0.16,
  period_s: float = 1.15,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Phase-coupled alternating fore/aft stagger tracking on stairs.

  Target signed wheel offset (x_L - x_R) oscillates smoothly as
  stagger_amp * sin(2*pi*phi), giving dense non-zero gradient right from dx=0
  and driving rhythmic left/right alternating step-overs instead of static lock.
  """
  asset: Entity = env.scene[asset_cfg.name]
  pos_b = _wheel_pos_in_base(asset, asset_cfg.body_ids)
  signed_dx = pos_b[:, 0, 0] - pos_b[:, 1, 0]
  phi = compute_gait_phase(env, period_s=period_s)
  cmd_sign = torch.sign(env.command_manager.get_command(command_name)[:, 0])
  cmd_sign = torch.where(cmd_sign == 0.0, torch.ones_like(cmd_sign), cmd_sign)
  target_dx = stagger_amp * torch.sin(phi) * cmd_sign
  track_score = torch.exp(-torch.square((signed_dx - target_dx) / max(std, 1.0e-5)))
  # Plus a gentle linear stagger bonus up to stagger_amp so breaking symmetry pays immediately.
  mag_bonus = torch.clamp(torch.abs(signed_dx) / max(stagger_amp, 1.0e-4), 0.0, 1.0)
  m_stair = compute_stair_regime(env, sensor_name=sensor_name, grid_shape=grid_shape)
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  return m_stair * moving * (0.65 * track_score + 0.35 * mag_bonus)


def stair_alternating_wheel_lift(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str = "contact_forces",
  height_sensor_name: str = "wheel_height_scan",
  body_patterns: tuple[str, ...] = ("left_wheel_1", "right_wheel_1"),
  force_threshold: float = 5.0,
  wheel_radius: float = GENSONG_2W_WHEEL_RADIUS,
  target_clearance: float = 0.14,
  period_s: float = 1.15,
  command_name: str = "base_velocity",
  scan_sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Phase-coupled alternating single-wheel lift while stance wheel supports.

  When sin(phi) > 0: reward left-wheel clearance & right-wheel contact.
  When sin(phi) < 0: reward right-wheel clearance & left-wheel contact.
  Penalize simultaneous double flight.
  """
  contact_sensor: ContactSensor = env.scene[contact_sensor_name]
  selected = _contact_body_indices(contact_sensor, body_patterns)
  if len(selected) < 2:
    return torch.zeros(env.num_envs, device=env.device)
  force = contact_sensor.data.force
  assert force is not None
  in_contact = torch.norm(force[:, selected], dim=-1) > force_threshold  # [B, 2]
  double_flight = ((~in_contact[:, 0]) & (~in_contact[:, 1])).float()

  height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
  clearance = torch.clamp(height_sensor.data.heights - wheel_radius, min=0.0)  # [B, 2]

  phi = compute_gait_phase(env, period_s=period_s)
  s = torch.sin(phi)
  left_swing = (s > 0.10).float()
  right_swing = (s < -0.10).float()

  # Reward raising the scheduled swing wheel while keeping the stance wheel grounded.
  left_lift = torch.clamp(clearance[:, 0] / max(target_clearance, 1.0e-4), 0.0, 1.0)
  right_lift = torch.clamp(clearance[:, 1] / max(target_clearance, 1.0e-4), 0.0, 1.0)

  left_score = left_swing * (
    0.55 * left_lift * in_contact[:, 1].float()
    + 0.45 * ((~in_contact[:, 0]) & in_contact[:, 1]).float()
  )
  right_score = right_swing * (
    0.55 * right_lift * in_contact[:, 0].float()
    + 0.45 * ((~in_contact[:, 1]) & in_contact[:, 0]).float()
  )

  m_stair = compute_stair_regime(
    env, sensor_name=scan_sensor_name, grid_shape=grid_shape
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  return m_stair * moving * (left_score + right_score - 1.5 * double_flight)


def stair_feet_air_time(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str = "contact_forces",
  body_patterns: tuple[str, ...] = ("left_wheel_1", "right_wheel_1"),
  threshold_min: float = 0.08,
  threshold_max: float = 0.55,
  command_name: str = "base_velocity",
  scan_sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Reward rhythmic alternating wheel touchdowns after stepping over risers."""
  sensor: ContactSensor = env.scene[contact_sensor_name]
  selected = _contact_body_indices(sensor, body_patterns)
  if len(selected) < 2:
    return torch.zeros(env.num_envs, device=env.device)
  first_contact = sensor.compute_first_contact(dt=env.step_dt)[:, selected]
  last_air_time = sensor.data.last_air_time
  assert last_air_time is not None
  air = last_air_time[:, selected]
  valid_air = torch.clamp(
    air - threshold_min, min=0.0, max=threshold_max - threshold_min
  )
  step_reward = torch.sum(valid_air * first_contact.float(), dim=1)
  m_stair = compute_stair_regime(
    env, sensor_name=scan_sensor_name, grid_shape=grid_shape
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  return m_stair * moving * step_reward


def stair_wheel_traction_assist(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  contact_sensor_name: str = "contact_forces",
  body_patterns: tuple[str, ...] = ("left_wheel_1", "right_wheel_1"),
  force_threshold: float = 5.0,
  wheel_radius: float = GENSONG_2W_WHEEL_RADIUS,
  command_name: str = "base_velocity",
  scan_sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Reward grounded wheel rolling along command direction; curb swing-wheel spin."""
  asset: Entity = env.scene[asset_cfg.name]
  w = asset.data.joint_vel[:, asset_cfg.joint_ids]
  v_rim = torch.stack((w[:, 0] * wheel_radius, -w[:, 1] * wheel_radius), dim=1)

  sensor: ContactSensor = env.scene[contact_sensor_name]
  selected = _contact_body_indices(sensor, body_patterns)
  if len(selected) < 2:
    return torch.zeros(env.num_envs, device=env.device)
  force = sensor.data.force
  assert force is not None
  in_contact = (torch.norm(force[:, selected], dim=-1) > force_threshold).float()
  in_air = 1.0 - in_contact

  cmd_vx = env.command_manager.get_command(command_name)[:, 0:1]
  stance_align = torch.exp(-torch.square((v_rim - cmd_vx) / 0.45)) * in_contact
  stance_score = stance_align.sum(dim=1) / torch.clamp(in_contact.sum(dim=1), min=1.0)
  air_spin_pen = 0.05 * torch.sum(torch.square(w) * in_air, dim=1) / 100.0

  m_stair = compute_stair_regime(
    env, sensor_name=scan_sensor_name, grid_shape=grid_shape
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  return m_stair * moving * (stance_score - air_spin_pen)


def stair_forward_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Dense positive progress reward along commanded X direction on stairs.

  Breaks the 'stop safely at the first riser' local optimum by paying directly
  for net motion over stair steps.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd_vx = env.command_manager.get_command(command_name)[:, 0]
  actual_vx = asset.data.root_link_lin_vel_b[:, 0]
  cmd_mag = torch.abs(cmd_vx)
  moving = (cmd_mag > 0.08).float()
  progress = torch.clamp(actual_vx * torch.sign(cmd_vx), min=-0.2, max=0.8) / torch.clamp(
    cmd_mag, min=0.25
  )
  progress = torch.clamp(progress, min=-0.5, max=1.0)
  m_stair = compute_stair_regime(env, sensor_name=sensor_name, grid_shape=grid_shape)
  return m_stair * moving * progress


def stair_upward_climb_vel(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward positive vertical climbing velocity when ascending stairs ahead."""
  asset: Entity = env.scene[asset_cfg.name]
  z_grid = _scan_hit_z_grid(env, sensor_name=sensor_name, grid_shape=grid_shape)
  ny, nx = grid_shape
  z_prof = z_grid[:, 1 : ny - 1, :].mean(dim=1)
  # Ascending stair detected when forward terrain is higher than under/behind terrain.
  z_front = z_prof[:, nx // 2 + 1 :].mean(dim=1)
  z_back = z_prof[:, : nx // 2].mean(dim=1)
  ascending = (z_front - z_back > 0.025).float()
  m_stair = compute_stair_regime(env, sensor_name=sensor_name, grid_shape=grid_shape)
  cmd_vx = env.command_manager.get_command(command_name)[:, 0]
  moving_fwd = (cmd_vx > 0.08).float()
  vz = torch.clamp(asset.data.root_link_lin_vel_w[:, 2], min=-0.1, max=0.5)
  return m_stair * ascending * moving_fwd * vz


def stair_cpg_residual_reg(
  env: ManagerBasedRlEnv,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Gentle L2 regularization on leg-position RL residuals during stair mode.

  Prevents the policy from cancelling out the kinematic scissor-step prior
  while leaving full authority to adapt step height and balance.
  """
  m_stair = compute_stair_regime(env, sensor_name=sensor_name, grid_shape=grid_shape)
  leg_act = env.action_manager.get_term("joint_pos").raw_action
  return m_stair * torch.sum(torch.square(leg_act), dim=1)


def mode_conditioned_action_rate_l2(
  env: ManagerBasedRlEnv,
  stair_scale: float = 0.25,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Penalize rapid action changes strongly on ground, lightly on stairs."""
  m_stair = compute_stair_regime(env, sensor_name=sensor_name, grid_shape=grid_shape)
  weight_scale = (1.0 - m_stair) + stair_scale * m_stair
  return weight_scale * envs_mdp.action_rate_l2(env)
