"""Whole-body mode- & height-conditioned reference + stair CPG + RL residual action."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  DEFAULT_Q_1W_L,
  DEFAULT_Q_1W_R,
  GENSONG_OMNI_2W_HEIGHT_ANCHORS,
  GENSONG_OMNI_4W_HEIGHT_ANCHORS,
  GENSONG_OMNI_ARM_2_NOMINAL,
  GENSONG_OMNI_ARM_4_NOMINAL,
)
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.gensong_omni.mdp.observations import (
  compute_effective_stair_regime,
  compute_gait_phase,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _piecewise_linear_interp(
  x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor
) -> torch.Tensor:
  """Vectorized 1D piecewise-linear interpolation with boundary clamping.

  Args:
    x: Query points, shape [B].
    xp: Strictly increasing knot coordinates, shape [K].
    fp: Knot values, shape [K, D].

  Returns:
    Interpolated values of shape [B, D].
  """
  x_clamped = torch.clamp(x, xp[0], xp[-1])
  idx_hi = torch.searchsorted(xp, x_clamped).clamp(1, xp.shape[0] - 1)
  idx_lo = idx_hi - 1
  x_lo = xp[idx_lo]
  x_hi = xp[idx_hi]
  alpha = ((x_clamped - x_lo) / (x_hi - x_lo).clamp_min(1.0e-6)).unsqueeze(-1)
  return (1.0 - alpha) * fp[idx_lo] + alpha * fp[idx_hi]


def compute_omni_reference_joint_pos(
  target_names: tuple[str, ...],
  mode_cmd: torch.Tensor,
  device: torch.device | str,
) -> torch.Tensor:
  """Compute exact kinematically verified 23-DoF reference pose for (mode, h_cmd).

  Args:
    target_names: Ordered tuple of the 23 actuated position joint names.
    mode_cmd: [B, 6] tensor [m_4w, m_2w, m_1w_l, m_1w_r, h_cmd, stair_override].
    device: Torch device.

  Returns:
    Reference joint positions [B, 23].
  """
  B = mode_cmd.shape[0]
  D = len(target_names)
  name_to_idx = {name: i for i, name in enumerate(target_names)}

  m_4w = mode_cmd[:, 0:1]
  m_2w = mode_cmd[:, 1:2]
  m_1w_l = mode_cmd[:, 2:3]
  m_1w_r = mode_cmd[:, 3:4]
  h_cmd = mode_cmd[:, 4]

  # 4W manifold interpolation.
  q_4w = torch.zeros((B, D), device=device, dtype=torch.float32)
  xp_4w = torch.tensor(
    [r[0] for r in GENSONG_OMNI_4W_HEIGHT_ANCHORS], device=device, dtype=torch.float32
  )
  fp_4w = torch.tensor(
    [r[1:] for r in GENSONG_OMNI_4W_HEIGHT_ANCHORS], device=device, dtype=torch.float32
  )
  vals_4w = _piecewise_linear_interp(h_cmd, xp_4w, fp_4w)  # [B, 4]: l3, l4, l5, arm1
  q_4w[:, name_to_idx["joint_left_leg_3"]] = vals_4w[:, 0]
  q_4w[:, name_to_idx["joint_right_leg_3"]] = -vals_4w[:, 0]
  q_4w[:, name_to_idx["joint_left_leg_4"]] = vals_4w[:, 1]
  q_4w[:, name_to_idx["joint_right_leg_4"]] = -vals_4w[:, 1]
  q_4w[:, name_to_idx["joint_left_leg_5"]] = vals_4w[:, 2]
  q_4w[:, name_to_idx["joint_right_leg_5"]] = -vals_4w[:, 2]
  if "joint_left_arm_1" in name_to_idx:
    arm1_squat = torch.clamp(vals_4w[:, 3] * 0.55, max=0.50)
    q_4w[:, name_to_idx["joint_left_arm_1"]] = arm1_squat
    q_4w[:, name_to_idx["joint_right_arm_1"]] = -arm1_squat
  if "joint_left_arm_2" in name_to_idx:
    q_4w[:, name_to_idx["joint_left_arm_2"]] = GENSONG_OMNI_ARM_2_NOMINAL
    q_4w[:, name_to_idx["joint_right_arm_2"]] = -GENSONG_OMNI_ARM_2_NOMINAL
  if "joint_left_arm_4" in name_to_idx:
    q_4w[:, name_to_idx["joint_left_arm_4"]] = GENSONG_OMNI_ARM_4_NOMINAL
    q_4w[:, name_to_idx["joint_right_arm_4"]] = GENSONG_OMNI_ARM_4_NOMINAL

  # 2W manifold interpolation (leg_5 strictly 0.0 rad parallel to main wheel).
  q_2w = torch.zeros((B, D), device=device, dtype=torch.float32)
  xp_2w = torch.tensor(
    [r[0] for r in GENSONG_OMNI_2W_HEIGHT_ANCHORS], device=device, dtype=torch.float32
  )
  fp_2w = torch.tensor(
    [r[1:] for r in GENSONG_OMNI_2W_HEIGHT_ANCHORS], device=device, dtype=torch.float32
  )
  vals_2w = _piecewise_linear_interp(h_cmd, xp_2w, fp_2w)  # [B, 2]: l3, l4
  q_2w[:, name_to_idx["joint_left_leg_3"]] = vals_2w[:, 0]
  q_2w[:, name_to_idx["joint_right_leg_3"]] = -vals_2w[:, 0]
  q_2w[:, name_to_idx["joint_left_leg_4"]] = vals_2w[:, 1]
  q_2w[:, name_to_idx["joint_right_leg_4"]] = -vals_2w[:, 1]
  if "joint_left_arm_2" in name_to_idx:
    q_2w[:, name_to_idx["joint_left_arm_2"]] = GENSONG_OMNI_ARM_2_NOMINAL
    q_2w[:, name_to_idx["joint_right_arm_2"]] = -GENSONG_OMNI_ARM_2_NOMINAL
  if "joint_left_arm_4" in name_to_idx:
    q_2w[:, name_to_idx["joint_left_arm_4"]] = GENSONG_OMNI_ARM_4_NOMINAL
    q_2w[:, name_to_idx["joint_right_arm_4"]] = GENSONG_OMNI_ARM_4_NOMINAL

  # 1W-L & 1W-R balance anchors.
  q_1w_l_vec = torch.tensor(
    [DEFAULT_Q_1W_L.get(name, 0.0) for name in target_names],
    device=device,
    dtype=torch.float32,
  ).unsqueeze(0)
  q_1w_r_vec = torch.tensor(
    [DEFAULT_Q_1W_R.get(name, 0.0) for name in target_names],
    device=device,
    dtype=torch.float32,
  ).unsqueeze(0)

  return m_4w * q_4w + m_2w * q_2w + m_1w_l * q_1w_l_vec + m_1w_r * q_1w_r_vec


@dataclass(kw_only=True)
class OmniWholeBodyPositionActionCfg(JointPositionActionCfg):
  """23-DoF whole-body action: smooth mode/height manifold + stair CPG + RL residual."""

  command_name: str = "base_velocity"
  mode_command_name: str = "omni_mode"
  sensor_name: str = "terrain_scan"
  grid_shape: tuple[int, int] = (7, 13)
  ref_filter_tau_s: float = 0.35
  period_s: float = 0.72
  hip_amp: float = 0.36
  knee_lift_amp: float = 0.56
  knee_extend_amp: float = 0.16
  stair_hip_abduction: float = 0.075
  arm_swing_amp: float = 0.22
  arm_elbow_swing_amp: float = 0.12
  cmd_deadband: float = 0.05
  cmd_full: float = 0.20

  def build(self, env: ManagerBasedRlEnv) -> OmniWholeBodyPositionAction:
    return OmniWholeBodyPositionAction(self, env)


class OmniWholeBodyPositionAction(JointPositionAction):
  cfg: OmniWholeBodyPositionActionCfg

  def _find_targets(self, cfg) -> tuple[list[int], list[str]]:
    """Resolve controlled position joints strictly preserving cfg.preserve_order."""
    actuated_set: set[str] = set()
    for act in self._entity._actuators:
      actuated_set.update(act.target_names)
    actuated_in_natural_order = [
      name for name in self._entity.joint_names if name in actuated_set
    ]
    _, matched_names = self._entity.find_joints(
      cfg.actuator_names,
      joint_subset=actuated_in_natural_order,
      preserve_order=cfg.preserve_order,
    )
    name_to_entity_idx = {name: i for i, name in enumerate(self._entity.joint_names)}
    joint_ids = [name_to_entity_idx[name] for name in matched_names]
    return joint_ids, matched_names

  def __init__(self, cfg: OmniWholeBodyPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._target_names_tuple = tuple(self._target_names)
    name_to_idx = {name: i for i, name in enumerate(self._target_names_tuple)}
    self._l1_idx = name_to_idx["joint_left_leg_1"]
    self._r1_idx = name_to_idx["joint_right_leg_1"]
    self._l3_idx = name_to_idx["joint_left_leg_3"]
    self._l4_idx = name_to_idx["joint_left_leg_4"]
    self._r3_idx = name_to_idx["joint_right_leg_3"]
    self._r4_idx = name_to_idx["joint_right_leg_4"]
    self._la1_idx = name_to_idx.get("joint_left_arm_1")
    self._ra1_idx = name_to_idx.get("joint_right_arm_1")
    self._la4_idx = name_to_idx.get("joint_left_arm_4")
    self._ra4_idx = name_to_idx.get("joint_right_arm_4")
    self._q_ref_smooth = torch.zeros(
      (self.num_envs, self.action_dim), device=self.device, dtype=torch.float32
    )
    self._ref_initialized = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.bool
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None or isinstance(env_ids, slice):
      self._ref_initialized[:] = False
    else:
      self._ref_initialized[env_ids] = False

  def snap_reference_to_current_command(
    self, env_ids: torch.Tensor | None = None
  ) -> None:
    """Snap smoothed reference immediately to the commanded pose (called on reset)."""
    mode_cmd = self._env.command_manager.get_command(self.cfg.mode_command_name)
    assert mode_cmd is not None
    if env_ids is None:
      self._q_ref_smooth = compute_omni_reference_joint_pos(
        self._target_names_tuple, mode_cmd, self.device
      )
      self._ref_initialized[:] = True
    else:
      self._q_ref_smooth[env_ids] = compute_omni_reference_joint_pos(
        self._target_names_tuple, mode_cmd[env_ids], self.device
      )
      self._ref_initialized[env_ids] = True

  @property
  def current_reference_pos(self) -> torch.Tensor:
    return self._q_ref_smooth

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    mode_cmd = self._env.command_manager.get_command(self.cfg.mode_command_name)
    assert mode_cmd is not None
    q_ref_target = compute_omni_reference_joint_pos(
      self._target_names_tuple, mode_cmd, self.device
    )

    # Snap uninitialized envs (first step after reset); smoothly low-pass filter others.
    uninit = ~self._ref_initialized
    if uninit.any():
      self._q_ref_smooth[uninit] = q_ref_target[uninit]
      self._ref_initialized[uninit] = True

    alpha = min(1.0, self._env.step_dt / max(self.cfg.ref_filter_tau_s, 1.0e-3))
    self._q_ref_smooth = (1.0 - alpha) * self._q_ref_smooth + alpha * q_ref_target

    # Base target = smoothed kinematic manifold + scaled/clipped RL residual.
    processed = self._processed_actions + self._q_ref_smooth

    # Inject stair alternating scissor prior ONLY in 2W stair regime while moving.
    g_stair = compute_effective_stair_regime(
      self._env,
      mode_command_name=self.cfg.mode_command_name,
      sensor_name=self.cfg.sensor_name,
      grid_shape=self.cfg.grid_shape,
    )
    # Widen leg stance symmetrically during 2W stair regime so inner wheel_2 & shins
    # maintain generous lateral clearance even during dynamic single-leg lifting.
    if self.cfg.stair_hip_abduction > 0.0 and torch.any(g_stair > 1.0e-4):
      processed = processed.clone()
      processed[:, self._l1_idx] -= g_stair * self.cfg.stair_hip_abduction
      processed[:, self._r1_idx] += g_stair * self.cfg.stair_hip_abduction

    vel_cmd = self._env.command_manager.get_command(self.cfg.command_name)
    assert vel_cmd is not None
    cmd_vx = vel_cmd[:, 0]
    speed_mag = torch.abs(cmd_vx)
    cmd_gate = torch.clamp(
      (speed_mag - self.cfg.cmd_deadband)
      / max(self.cfg.cmd_full - self.cfg.cmd_deadband, 1.0e-4),
      0.0,
      1.0,
    )
    gate = g_stair * cmd_gate
    if torch.any(gate > 1.0e-4):
      phi = compute_gait_phase(self._env, period_s=self.cfg.period_s)
      cmd_sign = torch.where(cmd_vx >= 0.0, 1.0, -1.0)
      s = torch.sin(phi) * cmd_sign
      s_pos = torch.clamp(s, min=0.0)
      s_neg = torch.clamp(-s, min=0.0)

      processed = processed.clone()
      processed[:, self._l3_idx] += gate * (self.cfg.hip_amp * s)
      processed[:, self._r3_idx] += gate * (self.cfg.hip_amp * s)
      processed[:, self._l4_idx] += gate * (
        self.cfg.knee_lift_amp * s_pos - self.cfg.knee_extend_amp * s_neg
      )
      processed[:, self._r4_idx] += gate * (
        self.cfg.knee_extend_amp * s_pos - self.cfg.knee_lift_amp * s_neg
      )
      # Natural human anti-phase arm swing during stair climbing:
      # When left leg swings forward (s > 0), right arm swings forward (ra1 < 0)
      # and left arm swings gently back (la1 < 0), with forward-swinging elbow flexing.
      if self._la1_idx is not None and self._ra1_idx is not None:
        processed[:, self._la1_idx] -= gate * (self.cfg.arm_swing_amp * s)
        processed[:, self._ra1_idx] -= gate * (self.cfg.arm_swing_amp * s)
      if self._la4_idx is not None and self._ra4_idx is not None:
        processed[:, self._la4_idx] += gate * (self.cfg.arm_elbow_swing_amp * s_neg)
        processed[:, self._ra4_idx] += gate * (self.cfg.arm_elbow_swing_amp * s_pos)

    self._processed_actions = processed
