"""Unit-01 V3 (twofinger_id) Sim2Real constants, DR, latency, and deploy-guard action."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
  UNIT00_PD_KD,
  UNIT00_PD_KP,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  UNIT00_NOMINAL_DAMPING,
  UNIT00_NOMINAL_FRICTION_NM,
  UNIT00_P71_DAMPING_SCALE_RANGES,
  UNIT00_P71_FRICTION_SCALE_RANGES,
  UNIT00_REAL_SYSID_DAMPING,
  UNIT00_REAL_SYSID_DAMPING_RATIOS,
  UNIT00_REAL_SYSID_FRICTION_NM,
  UNIT00_REAL_SYSID_FRICTION_RATIOS,
  UNIT00_TORQUE_SOFT_RATIO,
  Unit00Sim2RealResidualPDAction,
  Unit00Sim2RealResidualPDActionCfg,
  unit00_floor_friction_dr,
  unit00_real2sim_joint_dynamics_dr,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Unit-01 All-19 PT nominal gains verified from live board hardware.yaml (pt_kp_max=2200,
# pt_kd_max=120, pt_hold_kp=2200/2000/1600/1200/900) and run_unit01_ssot_sim_acceptance.sh.
UNIT01_PD_KP: tuple[float, ...] = UNIT00_PD_KP
UNIT01_PD_KD: tuple[float, ...] = UNIT00_PD_KD

# Live Unit-01 hardware.yaml All-19 PT limits & hold gains.
REAL_UNIT01_KP_MAX: tuple[float, ...] = (2200.0,) * 5 + (800.0,) * 14
REAL_UNIT01_KD_MAX: tuple[float, ...] = (120.0,) * 5 + (30.0,) * 14
REAL_UNIT01_HOLD_KP: tuple[float, ...] = (2200.0, 2000.0, 1600.0, 1200.0, 900.0) + (
  15.0,
) * 14
REAL_UNIT01_HOLD_KD: tuple[float, ...] = (120.0, 110.0, 90.0, 70.0, 50.0) + (0.5,) * 14
REAL_UNIT01_DQ_MAX: tuple[float, ...] = (3.0,) * 19
REAL_UNIT01_PT_TAU_MAX: tuple[float, ...] = (
  300.0,
  360.0,
  240.0,
  70.0,
  70.0,
) + (84.0, 84.0, 30.0, 50.0, 9.6, 9.6, 9.6) * 2

# Conservative intersection of unit01_calibrated_body.urdf & unit01_1ms_generated.yaml.
# Note sign flips vs Unit-00 on knee [-2.487, 0], l_shoulder_roll [-1.553, 0],
# l_elbow [-0.768, 1.553], r_shoulder_roll [0, 1.553]. Both q=0 and home_q19 lie inside.
UNIT01_JOINT_Q_MIN: tuple[float, ...] = (
  -0.001,  # ankle_joint (URDF 0.0; -1 mrad sensor tolerance)
  -2.487,  # knee_joint (URDF -2.4871..0.0)
  -1.570,  # hip_pitch_joint (URDF -1.5708..1.3324)
  -0.169,  # hip_roll_joint (URDF -0.1689..0.1745)
  -2.077,  # waist_joint (URDF -2.0769..3.1241)
  # left arm
  -3.124,  # left_shoulder_pitch_joint
  -1.553,  # left_shoulder_roll_joint (URDF -1.5708..0.0)
  -3.124,  # left_shoulder_yaw_joint
  -0.768,  # left_elbow_joint (URDF -0.7854..1.5708)
  -1.553,  # left_wrist_roll_joint
  -1.553,  # left_wrist_yaw_joint
  -1.553,  # left_wrist_pitch_joint
  # right arm
  -3.124,  # right_shoulder_pitch_joint
  -0.001,  # right_shoulder_roll_joint (URDF 0.0..1.5708)
  -3.124,  # right_shoulder_yaw_joint
  -0.768,  # right_elbow_joint (URDF -0.7854..1.5708)
  -1.553,  # right_wrist_roll_joint
  -1.553,  # right_wrist_yaw_joint
  -1.553,  # right_wrist_pitch_joint
)
UNIT01_JOINT_Q_MAX: tuple[float, ...] = (
  1.143,  # ankle_joint
  0.001,  # knee_joint
  1.332,  # hip_pitch_joint
  0.174,  # hip_roll_joint
  3.124,  # waist_joint
  # left arm
  3.124,  # left_shoulder_pitch_joint
  0.001,  # left_shoulder_roll_joint
  3.124,  # left_shoulder_yaw_joint
  1.553,  # left_elbow_joint
  1.553,  # left_wrist_roll_joint
  1.553,  # left_wrist_yaw_joint
  1.553,  # left_wrist_pitch_joint
  # right arm
  3.124,  # right_shoulder_pitch_joint
  1.553,  # right_shoulder_roll_joint
  3.124,  # right_shoulder_yaw_joint
  1.553,  # right_elbow_joint
  1.553,  # right_wrist_roll_joint
  1.553,  # right_wrist_yaw_joint
  1.553,  # right_wrist_pitch_joint
)

UNIT01_TORQUE_SOFT_RATIO: float = UNIT00_TORQUE_SOFT_RATIO
UNIT01_NOMINAL_FRICTION_NM = UNIT00_NOMINAL_FRICTION_NM
UNIT01_NOMINAL_DAMPING = UNIT00_NOMINAL_DAMPING
UNIT01_REAL_SYSID_FRICTION_NM = UNIT00_REAL_SYSID_FRICTION_NM
UNIT01_REAL_SYSID_DAMPING = UNIT00_REAL_SYSID_DAMPING
UNIT01_P71_FRICTION_SCALE_RANGES = UNIT00_P71_FRICTION_SCALE_RANGES
UNIT01_P71_DAMPING_SCALE_RANGES = UNIT00_P71_DAMPING_SCALE_RANGES
UNIT01_REAL_SYSID_FRICTION_RATIOS = UNIT00_REAL_SYSID_FRICTION_RATIOS
UNIT01_REAL_SYSID_DAMPING_RATIOS = UNIT00_REAL_SYSID_DAMPING_RATIOS

# Carried payload offset in {left,right}_gripper_body_link frame (twofinger_id TCP +157 mm).
TCP_OFFSET_IN_GRIPPER_M: tuple[float, float, float] = (0.157, 0.0, 0.0)


@dataclass(kw_only=True)
class Unit01Sim2RealResidualPDActionCfg(Unit00Sim2RealResidualPDActionCfg):
  """Unit-01 P7.2 Sim2Real residual-PD action using Unit-01 legal soft limits."""

  kp: tuple[float, ...] = UNIT01_PD_KP
  kd: tuple[float, ...] = UNIT01_PD_KD
  residual_scale: tuple[float, ...] = DEFAULT_RESIDUAL_SCALE
  action_clip: float = DEFAULT_ACTION_CLIP

  def build(self, env: ManagerBasedRlEnv) -> Unit01Sim2RealResidualPDAction:
    return Unit01Sim2RealResidualPDAction(self, env)


class Unit01Sim2RealResidualPDAction(Unit00Sim2RealResidualPDAction):
  """500 Hz Unit-01 Sim2Real residual-PD + differential wheel controller."""

  cfg: Unit01Sim2RealResidualPDActionCfg

  def __init__(
    self, cfg: Unit01Sim2RealResidualPDActionCfg, env: ManagerBasedRlEnv
  ) -> None:
    super().__init__(cfg=cfg, env=env)
    # Override deploy-guard joint limits & dq ceiling with Unit-01 values.
    self._q_min = torch.tensor(
      UNIT01_JOINT_Q_MIN, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    self._q_max = torch.tensor(
      UNIT01_JOINT_Q_MAX, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    self._dq_max = torch.tensor(
      REAL_UNIT01_DQ_MAX, device=self.device, dtype=torch.float32
    ).unsqueeze(0)


_DEFAULT_GRIPPER_BODY_CFG = SceneEntityCfg(
  "robot", body_names=("left_gripper_body_link", "right_gripper_body_link")
)


@requires_model_fields(
  "body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const
)
def unit01_gripper_payload_dr(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  mass_range: tuple[float, float] = (0.0, 1.0),
  com_jitter_m: float = 0.025,
  asset_cfg: SceneEntityCfg = _DEFAULT_GRIPPER_BODY_CFG,
) -> None:
  """Attach randomized extra carried payload (0..1.0 kg/hand) at the twofinger_id TCP.

  Uses the exact parallel-axis theorem on ``{left,right}_gripper_body_link`` (which
  already carries the identified 1.650071 kg/hand twofinger_id gripper mass).
  """
  if env_ids is None:
    env_ids_t = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids_t = env_ids.to(device=env.device, dtype=torch.int)
  n_envs = len(env_ids_t)
  if n_envs == 0:
    return

  asset = env.scene[asset_cfg.name]
  body_ids_local, _ = asset.find_bodies(asset_cfg.body_names, preserve_order=True)
  body_indices = asset.indexing.body_ids[body_ids_local].to(
    device=env.device, dtype=torch.int
  )
  n_bodies = len(body_indices)

  def_mass = env.sim.get_default_field("body_mass")[body_indices].unsqueeze(0)
  def_ipos = env.sim.get_default_field("body_ipos")[body_indices].unsqueeze(0)
  def_inertia = env.sim.get_default_field("body_inertia")[body_indices].unsqueeze(0)

  m_lo, m_hi = mass_range
  m_pay = m_lo + (m_hi - m_lo) * torch.rand((n_envs, n_bodies), device=env.device)

  tcp_p = torch.tensor(
    TCP_OFFSET_IN_GRIPPER_M, device=env.device, dtype=def_ipos.dtype
  ).view(1, 1, 3)
  if com_jitter_m > 0.0:
    jitter = (2.0 * torch.rand((n_envs, n_bodies, 3), device=env.device) - 1.0) * float(
      com_jitter_m
    )
    p_pay = tcp_p + jitter
  else:
    p_pay = tcp_p.expand(n_envs, n_bodies, 3)

  m_new = def_mass + m_pay
  c_new = (
    def_mass.unsqueeze(-1) * def_ipos + m_pay.unsqueeze(-1) * p_pay
  ) / m_new.unsqueeze(-1)

  d0 = def_ipos - c_new
  dp = p_pay - c_new
  d0_sq_norm = (d0 * d0).sum(dim=-1, keepdim=True)
  dp_sq_norm = (dp * dp).sum(dim=-1, keepdim=True)
  i_new = (
    def_inertia
    + def_mass.unsqueeze(-1) * (d0_sq_norm - d0 * d0)
    + m_pay.unsqueeze(-1) * (dp_sq_norm - dp * dp)
  )

  env_grid, body_grid = torch.meshgrid(env_ids_t, body_indices, indexing="ij")
  env.sim.model.body_mass[env_grid, body_grid] = m_new
  env.sim.model.body_ipos[env_grid, body_grid] = c_new
  env.sim.model.body_inertia[env_grid, body_grid] = i_new


unit01_floor_friction_dr = unit00_floor_friction_dr
unit01_real2sim_joint_dynamics_dr = unit00_real2sim_joint_dynamics_dr

__all__ = [
  "DEFAULT_RESIDUAL_SLEW_RATE_RAD_S",
  "REAL_UNIT01_DQ_MAX",
  "REAL_UNIT01_HOLD_KD",
  "REAL_UNIT01_HOLD_KP",
  "REAL_UNIT01_KD_MAX",
  "REAL_UNIT01_KP_MAX",
  "REAL_UNIT01_PT_TAU_MAX",
  "TCP_OFFSET_IN_GRIPPER_M",
  "UNIT01_JOINT_Q_MAX",
  "UNIT01_JOINT_Q_MIN",
  "UNIT01_NOMINAL_DAMPING",
  "UNIT01_NOMINAL_FRICTION_NM",
  "UNIT01_P71_DAMPING_SCALE_RANGES",
  "UNIT01_P71_FRICTION_SCALE_RANGES",
  "UNIT01_PD_KD",
  "UNIT01_PD_KP",
  "UNIT01_REAL_SYSID_DAMPING",
  "UNIT01_REAL_SYSID_DAMPING_RATIOS",
  "UNIT01_REAL_SYSID_FRICTION_NM",
  "UNIT01_REAL_SYSID_FRICTION_RATIOS",
  "UNIT01_TORQUE_SOFT_RATIO",
  "Unit01Sim2RealResidualPDAction",
  "Unit01Sim2RealResidualPDActionCfg",
  "unit01_floor_friction_dr",
  "unit01_gripper_payload_dr",
  "unit01_real2sim_joint_dynamics_dr",
]
