"""Mode-conditioned rewards for Gensong Omni (4W / 2W-ground / 2W-stair / 1W-L / 1W-R)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_WHEEL_RADIUS,
  GENSONG_ALL_WHEEL_BODIES,
  GENSONG_OMNI_ARM_2_1W,
  GENSONG_OMNI_ARM_2_NOMINAL,
  GENSONG_OMNI_ARM_4_1W,
  GENSONG_OMNI_ARM_4_NOMINAL,
  GENSONG_WHEEL_1_BODIES,
  GENSONG_WHEEL_2_BODIES,
)
from mjlab.entity import Entity
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, TerrainHeightSensor
from mjlab.tasks.gensong_omni.mdp.commands import OmniModeCommand
from mjlab.tasks.gensong_omni.mdp.observations import (
  _contact_body_indices,
  _scan_hit_z_grid,
  compute_effective_stair_regime,
  compute_gait_phase,
)
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _body_pos_in_base(asset: Entity, body_ids) -> torch.Tensor:
  body_pos_w = asset.data.body_link_pos_w[:, body_ids]
  base_quat = asset.data.root_link_quat_w.unsqueeze(1).expand(
    -1, body_pos_w.shape[1], -1
  )
  base_pos = asset.data.root_link_pos_w.unsqueeze(1).expand(
    -1, body_pos_w.shape[1], -1
  )
  return quat_apply_inverse(base_quat, body_pos_w - base_pos)


def _get_cmd(env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
  cmd = env.command_manager.get_command(name)
  assert cmd is not None
  return cmd


def _mode_masks(
  env: ManagerBasedRlEnv, mode_command_name: str = "omni_mode"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  cmd = _get_cmd(env, mode_command_name)
  m_4w = cmd[:, 0]
  m_2w = cmd[:, 1]
  m_1w_l = cmd[:, 2]
  m_1w_r = cmd[:, 3]
  m_1w = m_1w_l + m_1w_r
  return m_4w, m_2w, m_1w_l, m_1w_r, m_1w


def _mode_elapsed(
  env: ManagerBasedRlEnv, mode_command_name: str = "omni_mode"
) -> torch.Tensor:
  term = env.command_manager.get_term(mode_command_name)
  assert isinstance(term, OmniModeCommand)
  return term.mode_elapsed


def _lateral_calm_gate(
  env: ManagerBasedRlEnv,
  vy_free: float = 0.14,
  vy_crisis: float = 0.45,
  roll_free: float = 0.07,
  roll_crisis: float = 0.25,
  wx_free: float = 0.35,
  wx_crisis: float = 1.05,
) -> torch.Tensor:
  """Calm gate (1 in calm, 0 in lateral push crisis) from modeswitch v23."""
  robot: Entity = env.scene["robot"]
  vy_mag = robot.data.root_link_lin_vel_b[:, 1].abs()
  roll_mag = robot.data.projected_gravity_b[:, 1].abs()
  wx_mag = robot.data.root_link_ang_vel_b[:, 0].abs()
  c_vy = ((vy_mag - vy_free) / max(1.0e-4, vy_crisis - vy_free)).clamp(0.0, 1.0)
  c_roll = ((roll_mag - roll_free) / max(1.0e-4, roll_crisis - roll_free)).clamp(0.0, 1.0)
  c_wx = ((wx_mag - wx_free) / max(1.0e-4, wx_crisis - wx_free)).clamp(0.0, 1.0)
  return 1.0 - torch.maximum(c_vy, torch.maximum(c_roll, c_wx))


def _moving_mask(
  env: ManagerBasedRlEnv, command_name: str = "base_velocity", threshold: float = 0.08
) -> torch.Tensor:
  cmd = _get_cmd(env, command_name)
  return (torch.norm(cmd[:, :2], dim=1) > threshold).float()


# ---------------------------------------------------------------------------
# Universal tracking, height, posture, and safety rewards
# ---------------------------------------------------------------------------


def omni_track_lin_vel_xy_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  std: float = 0.24,
  standstill_std: float = 0.06,
  vy_weight: float = 2.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track commanded planar velocity in 4W and 2W with sharp standstill lock & lateral weight."""
  asset: Entity = env.scene[asset_cfg.name]
  command = _get_cmd(env, command_name)
  m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  drive_mode = m_4w + m_2w
  v_b = asset.data.root_link_lin_vel_b[:, :2]
  err_x = torch.square(command[:, 0] - v_b[:, 0])
  err_y = torch.square(command[:, 1] - v_b[:, 1])
  error = err_x + vy_weight * err_y

  is_standstill = (torch.norm(command[:, :2], dim=1) < 0.04) & (
    torch.abs(command[:, 2]) < 0.04
  )
  std_eff = torch.where(
    is_standstill,
    torch.full_like(error, max(standstill_std, 1.0e-4)),
    torch.full_like(error, max(std, 1.0e-4)),
  )
  elapsed = _mode_elapsed(env, mode_command_name)
  switch_scale = 0.45 + 0.55 * torch.clamp(elapsed / 1.0, 0.0, 1.0)
  return drive_mode * switch_scale * torch.exp(-error / torch.square(std_eff))


def omni_track_ang_vel_z_exp(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  std: float = 0.20,
  stair_std: float = 0.28,
  standstill_std: float = 0.06,
  stair_boost: float = 0.55,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track commanded yaw rate in 4W and 2W.

  Uses sharp standstill_std ONLY during true standstill (|vx|<0.04 & |wz|<0.04),
  and smooth stair_std during stair climbing so alternating step yaw impulses do
  not saturate the gradient to zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = _get_cmd(env, command_name)
  m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  drive_mode = m_4w + m_2w
  error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])

  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  is_full_standstill = (torch.norm(command[:, :2], dim=1) < 0.04) & (
    torch.abs(command[:, 2]) < 0.04
  )
  moving_std = (1.0 - g_stair) * std + g_stair * stair_std
  std_eff = torch.where(
    is_full_standstill,
    torch.full_like(error, max(standstill_std, 1.0e-4)),
    moving_std.clamp_min(1.0e-4),
  )
  boost = 1.0 + stair_boost * g_stair
  return drive_mode * boost * torch.exp(-error / torch.square(std_eff))


def standstill_vel_lock_exp(
  env: ManagerBasedRlEnv,
  wheel_cfg: SceneEntityCfg,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  std_lin: float = 0.08,
  std_yaw: float = 0.10,
  std_wheel: float = 1.2,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Precision positive brake bonus ONLY when cmd == (0, 0) in 4W & 2W."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = _get_cmd(env, command_name)
  m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  is_standstill = (
    (torch.norm(cmd[:, :2], dim=1) < 0.04) & (torch.abs(cmd[:, 2]) < 0.04)
  ).float()
  elapsed = _mode_elapsed(env, mode_command_name)
  grace = torch.clamp((elapsed - 0.35) / 0.40, 0.0, 1.0)

  v_xy_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2]), dim=1)
  wz_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2])
  w_qd_sq = torch.mean(torch.square(asset.data.joint_vel[:, wheel_cfg.joint_ids]), dim=1)
  score = torch.exp(
    -v_xy_sq / max(std_lin, 1.0e-4) ** 2
    - wz_sq / max(std_yaw, 1.0e-4) ** 2
    - w_qd_sq / max(std_wheel, 1.0e-4) ** 2
  )
  return (m_4w + m_2w) * is_standstill * grace * score


class SustainedYawDriftPenalty(ManagerTermBase):
  """Penalize low-pass-filtered (0.5 s EMA) yaw-rate error to eliminate heading drift.

  Symmetric high-frequency stair step yaw recoils cancel out in the EMA (zero
  penalty on agile stair stepping), while any sustained heading veer or turn
  tracking lag is penalized strongly.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    super().__init__(env)
    self._ema_wz_err = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      self._ema_wz_err.zero_()
    else:
      self._ema_wz_err[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str = "base_velocity",
    mode_command_name: str = "omni_mode",
    tau_s: float = 0.50,
    stair_mult: float = 1.8,
    sensor_name: str = "terrain_scan",
    grid_shape: tuple[int, int] = (7, 13),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    cmd_wz = _get_cmd(env, command_name)[:, 2]
    wz_err = asset.data.root_link_ang_vel_b[:, 2] - cmd_wz
    alpha = min(1.0, env.step_dt / max(tau_s, 1.0e-3))
    self._ema_wz_err = (1.0 - alpha) * self._ema_wz_err + alpha * wz_err
    self._ema_wz_err[env.episode_length_buf < 3] = 0.0

    m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
    g_stair = compute_effective_stair_regime(
      env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
    )
    mult = 1.0 + (stair_mult - 1.0) * g_stair
    return (m_4w + m_2w) * mult * torch.square(self._ema_wz_err)


def lateral_vel_y_l2(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  stair_mult: float = 1.6,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize lateral crabbing velocity vy in 4W and 2W (amplified on stairs)."""
  asset: Entity = env.scene[asset_cfg.name]
  m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  mult = 1.0 + (stair_mult - 1.0) * g_stair
  return (m_4w + m_2w) * mult * torch.square(asset.data.root_link_lin_vel_b[:, 1])


def omni_track_commanded_height(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  stair_height_offset: float = -0.04,
  std: float = 0.08,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track commanded base height h_cmd relative to local terrain underneath robot."""
  asset: Entity = env.scene[asset_cfg.name]
  z_grid = _scan_hit_z_grid(env, sensor_name=sensor_name, grid_shape=grid_shape)
  ny, nx = grid_shape
  cy, cx = ny // 2, nx // 2
  z_local = z_grid[
    :, max(0, cy - 1) : min(ny, cy + 2), max(0, cx - 1) : min(nx, cx + 2)
  ].mean(dim=(1, 2))
  mode_cmd = _get_cmd(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  target_h = mode_cmd[:, 4] + stair_height_offset * g_stair
  rel_h = asset.data.root_link_pos_w[:, 2] - z_local
  err = rel_h - target_h
  return torch.exp(-torch.square(err / max(std, 1.0e-4)))


def omni_commanded_height_l2(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  stair_height_offset: float = -0.04,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Quadratic height tracking penalty relative to local terrain."""
  asset: Entity = env.scene[asset_cfg.name]
  z_grid = _scan_hit_z_grid(env, sensor_name=sensor_name, grid_shape=grid_shape)
  ny, nx = grid_shape
  cy, cx = ny // 2, nx // 2
  z_local = z_grid[
    :, max(0, cy - 1) : min(ny, cy + 2), max(0, cx - 1) : min(nx, cx + 2)
  ].mean(dim=(1, 2))
  mode_cmd = _get_cmd(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  target_h = mode_cmd[:, 4] + stair_height_offset * g_stair
  rel_h = asset.data.root_link_pos_w[:, 2] - z_local
  return torch.square(rel_h - target_h)


def omni_upright_orientation_l2(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  stair_pitch_free: float = 0.10,
  stair_roll_free: float = 0.03,
  one_wheel_roll_free: float = 0.05,
  roll_weight: float = 2.5,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep torso upright across all modes with small physics-appropriate deadbands."""
  asset: Entity = env.scene[asset_cfg.name]
  g_b = asset.data.projected_gravity_b
  _, _, _, _, m_1w = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  gx_abs = torch.abs(g_b[:, 0])
  gy_abs = torch.abs(g_b[:, 1])

  pitch_free = g_stair * stair_pitch_free
  roll_free = g_stair * stair_roll_free + m_1w * one_wheel_roll_free
  gx_eff = torch.clamp(gx_abs - pitch_free, min=0.0)
  gy_eff = torch.clamp(gy_abs - roll_free, min=0.0)
  return torch.square(gx_eff) + roll_weight * torch.square(gy_eff)


def omni_upper_body_vel_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Light velocity smoothing on arms/waist/head; relaxes in 1W, stairs & crises.

  Does NOT hard-lock arms to 0 so arms actively counterbalance in 1W, deep squats,
  stair climbing, and push recovery.
  """
  asset: Entity = env.scene[asset_cfg.name]
  qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
  _, _, _, _, m_1w = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  calm = _lateral_calm_gate(env)
  relax = torch.clamp(0.35 * m_1w + 0.30 * g_stair + 0.40 * (1.0 - calm), 0.0, 0.45)
  return (1.0 - relax) * torch.sum(torch.square(qd), dim=1)


def arm_abduction_limit_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  max_abd_ground: float = 0.24,
  max_abd_active: float = 0.42,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Prevent unnatural wide wing-splaying and inward torso collision on arm_2.

  In gs.xml, outward abduction is +q_left_arm_2 and -q_right_arm_2.
  """
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]  # [B, 2]: left_arm_2, right_arm_2
  abd_l = q[:, 0]
  abd_r = -q[:, 1]
  _, _, _, _, m_1w = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  active = torch.clamp(m_1w + g_stair, 0.0, 1.0)
  max_abd = (1.0 - active) * max_abd_ground + active * max_abd_active

  over_l = torch.clamp(abd_l - max_abd, min=0.0)
  over_r = torch.clamp(abd_r - max_abd, min=0.0)
  inward_l = torch.clamp(-abd_l, min=0.0)
  inward_r = torch.clamp(-abd_r, min=0.0)
  return (
    torch.square(over_l)
    + torch.square(over_r)
    + 2.0 * (torch.square(inward_l) + torch.square(inward_r))
  )


def arm_symmetry_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Enforce human-like left-right arm symmetry across all modes.

  - arm_2 (abduction), arm_3 (yaw), arm_5 (wrist): mirror-symmetric (q_L + q_R = 0)
  - arm_4 (elbow pitch, same-sign mirror): symmetric bend (q_L4 - q_R4 = 0)
  - arm_1 (shoulder pitch): symmetric (q_L1 + q_R1 = 0) on ground/4W/1W, smoothly
    switching to anti-phase (q_L1 - q_R1 = 0) during 2W stair climbing while moving.
  """
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]  # [B, 10]: L1..L5, R1..R5
  ql = q[:, 0:5]
  qr = q[:, 5:10]

  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  anti_gate = g_stair * moving

  sym_a1 = torch.square(ql[:, 0] + qr[:, 0])
  anti_a1 = torch.square(ql[:, 0] - qr[:, 0])
  err_a1 = (1.0 - anti_gate) * sym_a1 + anti_gate * anti_a1

  err_a2 = torch.square(ql[:, 1] + qr[:, 1])
  err_a3 = torch.square(ql[:, 2] + qr[:, 2])
  err_a4 = torch.square(ql[:, 3] - qr[:, 3])
  err_a5 = torch.square(ql[:, 4] + qr[:, 4])

  calm_scale = 0.60 + 0.40 * _lateral_calm_gate(env)
  return calm_scale * (
    1.2 * err_a1 + 2.0 * err_a2 + 1.2 * err_a3 + 1.2 * err_a4 + 1.0 * err_a5
  )


def arm_human_posture_reg_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Regularize arms toward a relaxed, natural human carriage (no flailing/twisting).

  Keeps upper arms compact beside the torso, elbows naturally bent (~22-24 deg, never
  hyperextended), and shoulder/wrist yaw neutral while allowing natural sagittal pitch.
  """
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]  # [B, 10]: L1..L5, R1..R5
  ql = q[:, 0:5]
  qr = q[:, 5:10]

  m_4w, _, _, _, m_1w = _mode_masks(env, mode_command_name)
  mode_cmd = _get_cmd(env, mode_command_name)
  h_cmd = mode_cmd[:, 4]
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)

  # Gentle forward counterbalance in deep 4W squat (capped at 0.50 rad ~ 28.6 deg).
  squat_frac = torch.clamp((1.28 - h_cmd) / 0.10, 0.0, 1.0)
  a1_ref = m_4w * (0.45 * squat_frac)
  a2_ref = (1.0 - m_1w) * GENSONG_OMNI_ARM_2_NOMINAL + m_1w * GENSONG_OMNI_ARM_2_1W
  a4_ref = (1.0 - m_1w) * GENSONG_OMNI_ARM_4_NOMINAL + m_1w * GENSONG_OMNI_ARM_4_1W

  # Relax shoulder-pitch posture penalty during active stair climbing so arms swing naturally.
  a1_weight = 0.70 * (1.0 - 0.65 * g_stair * moving)
  err_a1 = torch.square(ql[:, 0] - a1_ref) + torch.square(qr[:, 0] + a1_ref)
  err_a2 = torch.square(ql[:, 1] - a2_ref) + torch.square(qr[:, 1] + a2_ref)
  err_a3 = torch.square(ql[:, 2]) + torch.square(qr[:, 2])
  err_a4 = torch.square(ql[:, 3] - a4_ref) + torch.square(qr[:, 3] - a4_ref)
  err_a5 = torch.square(ql[:, 4]) + torch.square(qr[:, 4])

  # Strongly discourage unnatural straight/backward elbow hyperextension (< 5 deg).
  hyper_l = torch.clamp(0.08 - ql[:, 3], min=0.0)
  hyper_r = torch.clamp(0.08 - qr[:, 3], min=0.0)
  elbow_guard = 3.0 * (torch.square(hyper_l) + torch.square(hyper_r))

  return (
    a1_weight * err_a1
    + 2.5 * err_a2
    + 2.5 * err_a3
    + 1.0 * err_a4
    + 1.5 * err_a5
    + elbow_guard
  )


def arm_human_swing_track(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  period_s: float = 0.72,
  arm_swing_amp: float = 0.22,
  arm_elbow_swing_amp: float = 0.12,
  std: float = 0.25,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Positive reward for natural human arm motion: anti-phase swing on stairs, relaxed carriage otherwise."""
  asset: Entity = env.scene[asset_cfg.name]
  # [B, 4]: left_arm_1, right_arm_1, left_arm_4, right_arm_4
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  la1, ra1, la4, ra4 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

  m_4w, _, _, _, m_1w = _mode_masks(env, mode_command_name)
  mode_cmd = _get_cmd(env, mode_command_name)
  h_cmd = mode_cmd[:, 4]
  cmd_vx = _get_cmd(env, command_name)[:, 0]
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  stair_gate = g_stair * moving

  phi = compute_gait_phase(env, period_s=period_s)
  cmd_sign = torch.where(cmd_vx >= 0.0, 1.0, -1.0)
  s = torch.sin(phi) * cmd_sign
  s_pos = torch.clamp(s, min=0.0)
  s_neg = torch.clamp(-s, min=0.0)

  squat_frac = torch.clamp((1.28 - h_cmd) / 0.10, 0.0, 1.0)
  base_a1 = m_4w * (0.45 * squat_frac)
  base_a4 = (1.0 - m_1w) * GENSONG_OMNI_ARM_4_NOMINAL + m_1w * GENSONG_OMNI_ARM_4_1W

  la1_tgt = base_a1 - stair_gate * (arm_swing_amp * s)
  ra1_tgt = -base_a1 - stair_gate * (arm_swing_amp * s)
  la4_tgt = base_a4 + stair_gate * (arm_elbow_swing_amp * s_neg)
  ra4_tgt = base_a4 + stair_gate * (arm_elbow_swing_amp * s_pos)

  err_sq = 0.25 * (
    torch.square(la1 - la1_tgt)
    + torch.square(ra1 - ra1_tgt)
    + torch.square(la4 - la4_tgt)
    + torch.square(ra4 - ra4_tgt)
  )
  return torch.exp(-err_sq / max(std, 1.0e-4) ** 2)


def omni_head_waist_reg_l2(
  env: ManagerBasedRlEnv,
  head_cfg: SceneEntityCfg,
  waist_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
) -> torch.Tensor:
  """Keep head centered; allow waist roll/yaw freedom in 1W and turns."""
  asset: Entity = env.scene[head_cfg.name]
  q_head = asset.data.joint_pos[:, head_cfg.joint_ids]
  q_waist = asset.data.joint_pos[:, waist_cfg.joint_ids]
  _, _, _, _, m_1w = _mode_masks(env, mode_command_name)
  waist_scale = 1.0 - 0.85 * m_1w
  return torch.sum(torch.square(q_head), dim=1) + waist_scale * torch.sum(
    torch.square(q_waist), dim=1
  )


def wheel_lateral_span_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  min_span: float = 0.35,
  max_span: float = 0.47,
  min_w2_span: float = 0.145,
  stair_extra_span: float = 0.035,
  stair_weight_mult: float = 1.5,
  hard_w1_span: float = 0.32,
  hard_w2_span: float = 0.115,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Two-tier anti-collision lateral wheel spacing barrier in 4W & 2W (released in 1W).

  Soft tier guides comfortable wide stance (>= 35 cm / 38.5 cm on stairs for w1;
  >= 14.5 cm / 18.0 cm on stairs for w2). Hard inner safety wall fires steeply
  below (32 cm w1 / 11.5 cm w2) so wheels never pinch together on stairs, rough
  terrain, or mode transitions without hurting agile stair-climbing clearance.
  Expects asset_cfg.body_ids ordered as (left_w1, right_w1[, left_w2, right_w2]).
  """
  asset: Entity = env.scene[asset_cfg.name]
  m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  min_w1 = min_span + g_stair * stair_extra_span
  max_w1 = max_span + g_stair * (stair_extra_span + 0.02)
  min_w2 = min_w2_span + g_stair * stair_extra_span

  pos_b = _body_pos_in_base(asset, asset_cfg.body_ids)
  span_w1 = pos_b[:, 0, 1] - pos_b[:, 1, 1]
  lower_w1 = torch.clamp(min_w1 - span_w1, min=0.0)
  upper_w1 = torch.clamp(span_w1 - max_w1, min=0.0)
  hard_w1 = torch.clamp(hard_w1_span - span_w1, min=0.0)
  pen = (
    lower_w1
    + 15.0 * torch.square(lower_w1)
    + 6.0 * hard_w1
    + 60.0 * torch.square(hard_w1)
    + 0.5 * upper_w1
  )
  if pos_b.shape[1] >= 4:
    span_w2 = pos_b[:, 2, 1] - pos_b[:, 3, 1]
    lower_w2 = torch.clamp(min_w2 - span_w2, min=0.0)
    hard_w2 = torch.clamp(hard_w2_span - span_w2, min=0.0)
    pen = (
      pen
      + 1.5 * lower_w2
      + 20.0 * torch.square(lower_w2)
      + 8.0 * hard_w2
      + 80.0 * torch.square(hard_w2)
    )
  mult = 1.0 + (stair_weight_mult - 1.0) * g_stair
  return (m_4w + m_2w) * mult * pen


def hip_roll_yaw_reg_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  stair_relax: float = 0.25,
  inward_weight: float = 6.0,
  stair_hip_abduction: float = 0.055,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Keep hip roll/yaw tight in 4W & 2W with strong anti-adduction wall (off in 1W).

  Tracks the wider symmetric stair stance (-/+ stair_hip_abduction) during stair
  climbing so legs stay well-separated without fighting the stair clearance prior.
  Expects asset_cfg.joint_ids ordered as (L_leg_1, L_leg_2, R_leg_1, R_leg_2).
  """
  asset: Entity = env.scene[asset_cfg.name]
  m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  # Target hip roll shifts symmetrically outward on stairs: L_leg_1 = -abd, R_leg_1 = +abd.
  q_err = q.clone()
  q_err[:, 0] = q[:, 0] + g_stair * stair_hip_abduction
  q_err[:, 2] = q[:, 2] - g_stair * stair_hip_abduction

  calm_scale = 0.55 + 0.45 * _lateral_calm_gate(env)
  base_scale = (m_4w + m_2w) * calm_scale * (1.0 - stair_relax * g_stair)
  base_pen = base_scale * torch.sum(torch.square(q_err), dim=1)

  # Unconditional inward hip-adduction guard relative to target stance in 4W & 2W.
  inward_l = torch.clamp(q_err[:, 0], min=0.0)
  inward_r = torch.clamp(-q_err[:, 2], min=0.0)
  inward_pen = (m_4w + m_2w) * inward_weight * (
    torch.square(inward_l) + torch.square(inward_r)
  )
  return base_pen + inward_pen


def stand_still_penalty(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  wheel_cfg: SceneEntityCfg | None = None,
  lin_threshold: float = 0.04,
  ang_threshold: float = 0.04,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Firm zero-velocity standstill brake ONLY during true standstill in 4W & 2W.

  Strictly gated by (m_4w + m_2w) * full_stop so it NEVER penalizes moving
  straight on stairs (where cmd_wz == 0) or 1W single-wheel balancing.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = _get_cmd(env, command_name)
  m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  lin_vel = asset.data.root_link_lin_vel_b[:, :2]
  ang_vel = asset.data.root_link_ang_vel_b[:, 2]
  full_stop = (
    (torch.norm(cmd[:, :2], dim=1) < lin_threshold)
    & (torch.abs(cmd[:, 2]) < ang_threshold)
  ).float()

  elapsed = _mode_elapsed(env, mode_command_name)
  grace = torch.clamp((elapsed - 0.45) / 0.40, 0.0, 1.0)

  lin_pen = torch.sum(3.0 * torch.abs(lin_vel) + 4.0 * torch.square(lin_vel), dim=1)
  ang_pen = 1.5 * torch.abs(ang_vel) + 2.0 * torch.square(ang_vel)
  wheel_pen = torch.zeros_like(ang_pen)
  if wheel_cfg is not None:
    w_qd = asset.data.joint_vel[:, wheel_cfg.joint_ids]
    wheel_pen = 0.25 * torch.sum(torch.abs(w_qd), dim=1)
  return (m_4w + m_2w) * full_stop * grace * (lin_pen + ang_pen + wheel_pen)


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def ang_vel_z_err_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  stair_mult: float = 2.2,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  cmd_wz = _get_cmd(env, command_name)[:, 2]
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  mult = 1.0 + (stair_mult - 1.0) * g_stair
  return mult * torch.square(asset.data.root_link_ang_vel_b[:, 2] - cmd_wz)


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


def mode_conditioned_action_rate_l2(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  stair_scale: float = 0.45,
  one_wheel_scale: float = 0.55,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Penalize rapid action changes strongly on smooth ground, lightly in stairs/1W."""
  _, _, _, _, m_1w = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  scale = 1.0 - (1.0 - stair_scale) * g_stair - (1.0 - one_wheel_scale) * m_1w
  return torch.clamp(scale, min=0.30) * envs_mdp.action_rate_l2(env)


# ---------------------------------------------------------------------------
# Auxiliary wheel link (leg_5) mode alignment: deployed (-/+75 deg) vs parallel (0 rad)
# ---------------------------------------------------------------------------


def aux_link_mode_tracking(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  std: float = 0.18,
) -> torch.Tensor:
  """Reward leg_5 deployed (-/+75 deg) in 4W and strictly parallel (0.0 rad) in 2W & 1W."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]  # [B, 2]: left_leg_5, right_leg_5
  m_4w, _, _, _, _ = _mode_masks(env, mode_command_name)
  deployed = torch.tensor(
    [-math.radians(75.0), math.radians(75.0)], device=env.device, dtype=q.dtype
  ).unsqueeze(0)
  parallel = torch.zeros((1, 2), device=env.device, dtype=q.dtype)
  target = m_4w.unsqueeze(1) * deployed + (1.0 - m_4w.unsqueeze(1)) * parallel
  err = torch.mean(torch.square(q - target), dim=1)
  return torch.exp(-err / max(std, 1.0e-4) ** 2)


def aux_link_parallel_penalty_2w_1w(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  grace_s: float = 0.65,
) -> torch.Tensor:
  """Direct L2 penalty driving leg_5 -> 0.0 rad (parallel to main wheel) in 2W & 1W."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  m_4w, _, _, _, _ = _mode_masks(env, mode_command_name)
  not_4w = 1.0 - m_4w
  elapsed = _mode_elapsed(env, mode_command_name)
  ramp = torch.clamp(elapsed / max(grace_s, 1.0e-3), 0.0, 1.0)
  return not_4w * ramp * torch.sum(torch.square(q), dim=1)


# ---------------------------------------------------------------------------
# 4W mode rewards (multi-terrain 4-wheel preload + symmetry + wheel drive)
# ---------------------------------------------------------------------------


def four_wheel_all_grounded_preload(
  env: ManagerBasedRlEnv,
  sensor_name: str = "contact_forces",
  mode_command_name: str = "omni_mode",
  min_front_force_n: float = 12.0,
  min_rear_force_n: float = 20.0,
  grace_s: float = 0.70,
) -> torch.Tensor:
  """Reward all 4 wheels firmly loaded in 4W (across flat, rough, and slopes)."""
  sensor: ContactSensor = env.scene[sensor_name]
  sel_rear = _contact_body_indices(sensor, GENSONG_WHEEL_1_BODIES)
  sel_front = _contact_body_indices(sensor, GENSONG_WHEEL_2_BODIES)
  if len(sel_rear) < 2 or len(sel_front) < 2:
    return torch.zeros(env.num_envs, device=env.device)
  force = sensor.data.force
  assert force is not None
  f_rear = torch.norm(force[:, sel_rear], dim=-1)
  f_front = torch.norm(force[:, sel_front], dim=-1)
  rear_ok = (f_rear / max(min_rear_force_n, 1.0)).clamp(0.0, 1.0).mean(dim=1)
  front_ok = (f_front / max(min_front_force_n, 1.0)).clamp(0.0, 1.0).mean(dim=1)
  m_4w, _, _, _, _ = _mode_masks(env, mode_command_name)
  elapsed = _mode_elapsed(env, mode_command_name)
  settled = torch.clamp((elapsed - grace_s) / 0.35, 0.0, 1.0)
  return m_4w * settled * _lateral_calm_gate(env) * (0.45 * rear_ok + 0.55 * front_ok)


def four_wheel_parallel_x_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
) -> torch.Tensor:
  """Keep left/right primary wheels X-aligned in 4W mode."""
  asset: Entity = env.scene[asset_cfg.name]
  m_4w, _, _, _, _ = _mode_masks(env, mode_command_name)
  pos_b = _body_pos_in_base(asset, asset_cfg.body_ids)
  dx = torch.abs(pos_b[:, 0, 0] - pos_b[:, 1, 0])
  return m_4w * _lateral_calm_gate(env) * dx


def four_wheel_leg_symmetry_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
) -> torch.Tensor:
  """Enforce L/R sagittal symmetry (leg_3, leg_4, leg_5) in 4W."""
  asset: Entity = env.scene[asset_cfg.name]
  m_4w, _, _, _, _ = _mode_masks(env, mode_command_name)
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]  # l3, l4, l5, r3, r4, r5
  sym_err = torch.sum(torch.square(q[:, :3] + q[:, 3:]), dim=1)
  return m_4w * _lateral_calm_gate(env) * sym_err


# ---------------------------------------------------------------------------
# 2W normal-ground regime rewards (parallel legs + wheel-dominant drive)
# ---------------------------------------------------------------------------


def two_wheel_ground_parallel_x_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  _, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  pos_b = _body_pos_in_base(asset, asset_cfg.body_ids)
  dx = torch.abs(pos_b[:, 0, 0] - pos_b[:, 1, 0])
  return m_2w * (1.0 - g_stair) * _lateral_calm_gate(env) * dx


def two_wheel_ground_leg_symmetry_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  _, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]  # l3, l4, r3, r4
  sym_err = torch.square(q[:, 0] + q[:, 2]) + torch.square(q[:, 1] + q[:, 3])
  return m_2w * (1.0 - g_stair) * _lateral_calm_gate(env) * sym_err


def two_wheel_ground_leg_vel_l2_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Suppress unnecessary leg-stepping velocity on non-stair 2W/4W ground."""
  asset: Entity = env.scene[asset_cfg.name]
  m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  elapsed = _mode_elapsed(env, mode_command_name)
  settled = torch.clamp((elapsed - 0.8) / 0.5, 0.0, 1.0)
  qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
  return (m_4w + m_2w * (1.0 - g_stair)) * settled * torch.sum(torch.square(qd), dim=1)


def two_wheel_ground_both_wheels_grounded(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str = "contact_forces",
  body_patterns: tuple[str, ...] = GENSONG_WHEEL_1_BODIES,
  force_threshold: float = 5.0,
  mode_command_name: str = "omni_mode",
  scan_sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[contact_sensor_name]
  selected = _contact_body_indices(sensor, body_patterns)
  if len(selected) < 2:
    return torch.zeros(env.num_envs, device=env.device)
  force = sensor.data.force
  assert force is not None
  in_contact = (torch.norm(force[:, selected], dim=-1) > force_threshold).float()
  both_grounded = in_contact[:, 0] * in_contact[:, 1]
  _, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env,
    mode_command_name=mode_command_name,
    sensor_name=scan_sensor_name,
    grid_shape=grid_shape,
  )
  return m_2w * (1.0 - g_stair) * both_grounded


def ground_wheel_drive_alignment(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  std: float = 0.35,
  wheel_radius: float = GENSONG_2W_WHEEL_RADIUS,
  half_track: float = 0.19,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  """Reward differential-drive wheel rim velocities matching (cmd_vx, cmd_wz) on ground."""
  asset: Entity = env.scene[asset_cfg.name]
  m_4w, m_2w, _, _, _ = _mode_masks(env, mode_command_name)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  w = asset.data.joint_vel[:, asset_cfg.joint_ids]
  v_l = w[:, 0] * wheel_radius
  v_r = -w[:, 1] * wheel_radius
  cmd = _get_cmd(env, command_name)
  v_l_tgt = cmd[:, 0] - half_track * cmd[:, 2]
  v_r_tgt = cmd[:, 0] + half_track * cmd[:, 2]
  err = 0.5 * (torch.square(v_l - v_l_tgt) + torch.square(v_r - v_r_tgt))
  moving = ((torch.norm(cmd[:, :2], dim=1) > 0.05) | (torch.abs(cmd[:, 2]) > 0.05)).float()
  return (m_4w + m_2w * (1.0 - g_stair)) * moving * torch.exp(-err / max(std, 1.0e-5) ** 2)


def ground_lin_vel_z_l2(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize vertical bouncing on ground when height command is steady."""
  asset: Entity = env.scene[asset_cfg.name]
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  mode_term = env.command_manager.get_term(mode_command_name)
  assert isinstance(mode_term, OmniModeCommand)
  h_changing = (
    torch.abs(mode_term.target_height - mode_term.smooth_height) > 0.015
  ).float()
  return (1.0 - g_stair) * (1.0 - 0.85 * h_changing) * torch.square(
    asset.data.root_link_lin_vel_b[:, 2]
  )


# ---------------------------------------------------------------------------
# 2W stair regime rewards (phase-coupled staggered legs + wheel traction)
# ---------------------------------------------------------------------------


def stair_staggered_stance_reward(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  stagger_amp: float = 0.26,
  std: float = 0.16,
  period_s: float = 0.72,
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  pos_b = _body_pos_in_base(asset, asset_cfg.body_ids)
  signed_dx = pos_b[:, 0, 0] - pos_b[:, 1, 0]
  phi = compute_gait_phase(env, period_s=period_s)
  cmd_sign = torch.sign(_get_cmd(env, command_name)[:, 0])
  cmd_sign = torch.where(cmd_sign == 0.0, torch.ones_like(cmd_sign), cmd_sign)
  target_dx = stagger_amp * torch.sin(phi) * cmd_sign
  track_score = torch.exp(-torch.square((signed_dx - target_dx) / max(std, 1.0e-5)))
  mag_bonus = torch.clamp(torch.abs(signed_dx) / max(stagger_amp, 1.0e-4), 0.0, 1.0)
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  return g_stair * moving * (0.65 * track_score + 0.35 * mag_bonus)


def stair_alternating_wheel_lift(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str = "contact_forces",
  height_sensor_name: str = "wheel_height_scan",
  body_patterns: tuple[str, ...] = GENSONG_WHEEL_1_BODIES,
  force_threshold: float = 5.0,
  wheel_radius: float = GENSONG_2W_WHEEL_RADIUS,
  target_clearance: float = 0.14,
  period_s: float = 0.72,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  scan_sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
  contact_sensor: ContactSensor = env.scene[contact_sensor_name]
  selected = _contact_body_indices(contact_sensor, body_patterns)
  if len(selected) < 2:
    return torch.zeros(env.num_envs, device=env.device)
  force = contact_sensor.data.force
  assert force is not None
  in_contact = torch.norm(force[:, selected], dim=-1) > force_threshold
  double_flight = ((~in_contact[:, 0]) & (~in_contact[:, 1])).float()

  height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
  # wheel_height_scan has 4 frames: (left_wheel_1, right_wheel_1, left_wheel_2, right_wheel_2)
  clearance = torch.clamp(height_sensor.data.heights[:, :2] - wheel_radius, min=0.0)

  phi = compute_gait_phase(env, period_s=period_s)
  s = torch.sin(phi)
  left_swing = (s > 0.10).float()
  right_swing = (s < -0.10).float()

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
  g_stair = compute_effective_stair_regime(
    env,
    mode_command_name=mode_command_name,
    sensor_name=scan_sensor_name,
    grid_shape=grid_shape,
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  return g_stair * moving * (left_score + right_score - 1.5 * double_flight)


def stair_feet_air_time(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str = "contact_forces",
  body_patterns: tuple[str, ...] = GENSONG_WHEEL_1_BODIES,
  threshold_min: float = 0.08,
  threshold_max: float = 0.55,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  scan_sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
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
  g_stair = compute_effective_stair_regime(
    env,
    mode_command_name=mode_command_name,
    sensor_name=scan_sensor_name,
    grid_shape=grid_shape,
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  return g_stair * moving * step_reward


def stair_wheel_traction_assist(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  contact_sensor_name: str = "contact_forces",
  body_patterns: tuple[str, ...] = GENSONG_WHEEL_1_BODIES,
  force_threshold: float = 5.0,
  wheel_radius: float = GENSONG_2W_WHEEL_RADIUS,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  scan_sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
) -> torch.Tensor:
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

  cmd = _get_cmd(env, command_name)
  v_tgt = torch.stack((cmd[:, 0] - 0.19 * cmd[:, 2], cmd[:, 0] + 0.19 * cmd[:, 2]), dim=1)
  stance_align = torch.exp(-torch.square((v_rim - v_tgt) / 0.45)) * in_contact
  stance_score = stance_align.sum(dim=1) / torch.clamp(in_contact.sum(dim=1), min=1.0)
  air_spin_pen = 0.05 * torch.sum(torch.square(w) * in_air, dim=1) / 100.0

  g_stair = compute_effective_stair_regime(
    env,
    mode_command_name=mode_command_name,
    sensor_name=scan_sensor_name,
    grid_shape=grid_shape,
  )
  moving = _moving_mask(env, command_name=command_name, threshold=0.08)
  return g_stair * moving * (stance_score - air_spin_pen)


def stair_forward_progress(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward stair progress with gentle non-vanishing heading & lateral alignment bonus."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = _get_cmd(env, command_name)
  cmd_vx = cmd[:, 0]
  cmd_wz = cmd[:, 2]
  actual_vx = asset.data.root_link_lin_vel_b[:, 0]
  actual_vy = asset.data.root_link_lin_vel_b[:, 1]
  actual_wz = asset.data.root_link_ang_vel_b[:, 2]
  cmd_mag = torch.abs(cmd_vx)
  moving = (cmd_mag > 0.08).float()
  progress = torch.clamp(actual_vx * torch.sign(cmd_vx), min=-0.2, max=0.8) / torch.clamp(
    cmd_mag, min=0.25
  )
  progress = torch.clamp(progress, min=-0.5, max=1.0)
  dir_align = 0.45 + 0.55 * torch.exp(
    -torch.square((actual_wz - cmd_wz) / 0.55) - torch.square(actual_vy / 0.32)
  )
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  return g_stair * moving * dir_align * progress


def stair_upward_climb_vel(
  env: ManagerBasedRlEnv,
  command_name: str = "base_velocity",
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward upward stair climb velocity with gentle heading & lateral alignment preference."""
  asset: Entity = env.scene[asset_cfg.name]
  z_grid = _scan_hit_z_grid(env, sensor_name=sensor_name, grid_shape=grid_shape)
  ny, nx = grid_shape
  z_prof = z_grid[:, 1 : ny - 1, :].mean(dim=1)
  z_front = z_prof[:, nx // 2 + 1 :].mean(dim=1)
  z_back = z_prof[:, : nx // 2].mean(dim=1)
  ascending = (z_front - z_back > 0.025).float()
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  cmd = _get_cmd(env, command_name)
  cmd_vx = cmd[:, 0]
  cmd_wz = cmd[:, 2]
  moving_fwd = (cmd_vx > 0.08).float()
  actual_vy = asset.data.root_link_lin_vel_b[:, 1]
  actual_wz = asset.data.root_link_ang_vel_b[:, 2]
  dir_align = 0.45 + 0.55 * torch.exp(
    -torch.square((actual_wz - cmd_wz) / 0.55) - torch.square(actual_vy / 0.32)
  )
  vz = torch.clamp(asset.data.root_link_lin_vel_w[:, 2], min=-0.1, max=0.5)
  return g_stair * ascending * moving_fwd * dir_align * vz


def stair_cpg_residual_reg(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  sensor_name: str = "terrain_scan",
  grid_shape: tuple[int, int] = (7, 13),
  leg_start_idx: int = 13,
) -> torch.Tensor:
  """Gentle L2 reg on leg-joint residuals during stair climbing so CPG prior stays intact."""
  g_stair = compute_effective_stair_regime(
    env, mode_command_name=mode_command_name, sensor_name=sensor_name, grid_shape=grid_shape
  )
  pos_act = env.action_manager.get_term("joint_pos").raw_action
  leg_act = pos_act[:, leg_start_idx:]
  return g_stair * torch.sum(torch.square(leg_act), dim=1)


# ---------------------------------------------------------------------------
# 1W single-wheel stationary balance rewards (1W-L and 1W-R, exact mirror symmetric)
# ---------------------------------------------------------------------------


def one_wheel_stance_and_swing_lift(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str = "contact_forces",
  height_sensor_name: str = "wheel_height_scan",
  mode_command_name: str = "omni_mode",
  wheel_radius: float = GENSONG_2W_WHEEL_RADIUS,
  target_lift_m: float = 0.14,
  stance_force_n: float = 60.0,
  grace_s: float = 1.0,
) -> torch.Tensor:
  """In 1W-L/1W-R: reward stance wheel firmly loaded AND swing wheel lifted cleanly."""
  _, _, m_1w_l, m_1w_r, m_1w = _mode_masks(env, mode_command_name)
  contact_sensor: ContactSensor = env.scene[contact_sensor_name]
  sel_w1 = _contact_body_indices(contact_sensor, GENSONG_WHEEL_1_BODIES)
  sel_w2 = _contact_body_indices(contact_sensor, GENSONG_WHEEL_2_BODIES)
  if len(sel_w1) < 2:
    return torch.zeros(env.num_envs, device=env.device)

  force = contact_sensor.data.force
  assert force is not None
  f_w1 = torch.norm(force[:, sel_w1], dim=-1)  # [B, 2]: L, R
  f_w2 = (
    torch.norm(force[:, sel_w2], dim=-1)
    if len(sel_w2) >= 2
    else torch.zeros_like(f_w1)
  )

  height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
  clear_w1 = torch.clamp(height_sensor.data.heights[:, :2] - wheel_radius, min=0.0)

  # Select stance vs swing per side.
  stance_f = m_1w_l * f_w1[:, 0] + m_1w_r * f_w1[:, 1]
  swing_f = m_1w_l * (f_w1[:, 1] + f_w2[:, 1]) + m_1w_r * (f_w1[:, 0] + f_w2[:, 0])
  swing_clear = m_1w_l * clear_w1[:, 1] + m_1w_r * clear_w1[:, 0]

  stance_ok = (stance_f / max(stance_force_n, 1.0)).clamp(0.0, 1.0)
  swing_air = (swing_f < 2.0).float()
  lift_score = (swing_clear / max(target_lift_m, 1.0e-3)).clamp(0.0, 1.0)

  elapsed = _mode_elapsed(env, mode_command_name)
  ramp = 0.35 + 0.65 * torch.clamp(elapsed / max(grace_s, 1.0e-3), 0.0, 1.0)
  return m_1w * ramp * stance_ok * (0.45 * swing_air + 0.55 * lift_score)


def one_wheel_com_align(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  mode_command_name: str = "omni_mode",
  std: float = 0.08,
) -> torch.Tensor:
  """Dense reward aligning robot XY CoM directly over the stance primary wheel."""
  _, _, m_1w_l, m_1w_r, m_1w = _mode_masks(env, mode_command_name)
  asset: Entity = env.scene[asset_cfg.name]
  com_w = asset.data.data.subtree_com[:, asset.indexing.root_body_id]
  wheels_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]  # [B, 2, 3]: L, R
  stance_w = m_1w_l.unsqueeze(1) * wheels_w[:, 0] + m_1w_r.unsqueeze(1) * wheels_w[:, 1]
  xy_err_sq = torch.sum(torch.square(com_w[:, :2] - stance_w[:, :2]), dim=1)
  return m_1w * torch.exp(-xy_err_sq / max(std, 1.0e-4) ** 2)


def one_wheel_hold_still(
  env: ManagerBasedRlEnv,
  mode_command_name: str = "omni_mode",
  std_lin: float = 0.20,
  std_yaw: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward staying balanced in place (zero planar & yaw drift) during 1W mode."""
  _, _, _, _, m_1w = _mode_masks(env, mode_command_name)
  asset: Entity = env.scene[asset_cfg.name]
  v_xy_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2]), dim=1)
  wz_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2])
  return m_1w * torch.exp(
    -v_xy_sq / max(std_lin, 1.0e-4) ** 2 - wz_sq / max(std_yaw, 1.0e-4) ** 2
  )


def one_wheel_swing_wheel_contact_penalty(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str = "contact_forces",
  mode_command_name: str = "omni_mode",
  force_threshold: float = 5.0,
  grace_s: float = 1.0,
) -> torch.Tensor:
  """Penalize swing-side wheels touching ground after 1W transition window."""
  _, _, m_1w_l, m_1w_r, m_1w = _mode_masks(env, mode_command_name)
  sensor: ContactSensor = env.scene[contact_sensor_name]
  sel = _contact_body_indices(sensor, GENSONG_ALL_WHEEL_BODIES)
  if len(sel) < 4:
    return torch.zeros(env.num_envs, device=env.device)
  force = sensor.data.force
  assert force is not None
  f_norm = torch.norm(force[:, sel], dim=-1)  # [B, 4]: w1_L, w1_R, w2_L, w2_R
  swing_touch_l = ((f_norm[:, 1] > force_threshold) | (f_norm[:, 3] > force_threshold)).float()
  swing_touch_r = ((f_norm[:, 0] > force_threshold) | (f_norm[:, 2] > force_threshold)).float()
  swing_touch = m_1w_l * swing_touch_l + m_1w_r * swing_touch_r
  elapsed = _mode_elapsed(env, mode_command_name)
  settled = torch.clamp((elapsed - grace_s) / 0.4, 0.0, 1.0)
  return m_1w * settled * swing_touch
