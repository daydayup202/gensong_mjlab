"""19-axis residual PD action term aligned 1:1 with Unit00 P2 low-level PD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  DRIVE_JOINTS,
)
from mjlab.entity import Entity
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import Unit00TrackingCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Exact Unit00 P2 low-level PD gains (see scripts/.../benchmark/protocol.py).
UNIT00_PD_KP: tuple[float, ...] = (
  2200.0,
  2000.0,
  1600.0,
  1200.0,
  900.0,
  *(750.0, 650.0, 500.0, 360.0, 150.0, 120.0, 120.0) * 2,
)
UNIT00_PD_KD: tuple[float, ...] = (
  120.0,
  110.0,
  90.0,
  70.0,
  50.0,
  *(25.0, 20.0, 15.0, 10.0, 8.0, 6.0, 6.0) * 2,
)

# Per-joint residual authority (rad) sized ~0.6 * effort_limit / kp so |a|=1 uses
# ~60% torque authority and |a|=2 (clip) reaches full effort_limit without hair-trigger
# saturation at initialization.
DEFAULT_RESIDUAL_SCALE: tuple[float, ...] = (
  0.05,  # ankle_joint
  0.08,  # knee_joint
  0.06,  # hip_pitch_joint
  0.04,  # hip_roll_joint
  0.05,  # waist_joint
  # left arm
  0.08,
  0.08,
  0.05,
  0.10,
  0.06,
  0.08,
  0.08,
  # right arm
  0.08,
  0.08,
  0.05,
  0.10,
  0.06,
  0.08,
  0.08,
)
DEFAULT_ACTION_CLIP: float = 2.0


@dataclass(kw_only=True)
class Unit00ResidualPDActionCfg(ActionTermCfg):
  """Residual joint position target around 500 Hz reference + low-level PD torque.

  At each 500 Hz physics substep ``k = 0..decimation-1``:
    ``q_cmd(t_k) = q_ref(t_k) + action_scale_mult * residual_scale * clip(a)``
    ``tau(t_k)   = clip(kp * (q_cmd(t_k) - q) + kd * (dq_ref(t_k) - dq), -lim, lim)``

  When ``a = 0`` and ``substep_ref_update=True``, this matches P2's pure PD baseline
  identically at 500 Hz with zero decimation-induced reference lag.
  """

  entity_name: str = "robot"
  command_name: str = "tracking"
  kp: tuple[float, ...] = UNIT00_PD_KP
  kd: tuple[float, ...] = UNIT00_PD_KD
  effort_limit: tuple[float, ...] = BODY_EFFORT_LIMITS
  residual_scale: tuple[float, ...] = DEFAULT_RESIDUAL_SCALE
  action_scale_mult: float = 1.0
  action_clip: float = DEFAULT_ACTION_CLIP
  use_vel_feedforward: bool = True
  substep_ref_update: bool = True

  def build(self, env: ManagerBasedRlEnv) -> Unit00ResidualPDAction:
    return Unit00ResidualPDAction(self, env)


class Unit00ResidualPDAction(ActionTerm):
  """Applies 500 Hz substep-aligned residual PD torques to the 19 Unit00 body joints."""

  cfg: Unit00ResidualPDActionCfg
  _entity: Entity

  def __init__(self, cfg: Unit00ResidualPDActionCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg=cfg, env=env)
    body_ids, body_names = self._entity.find_joints(BODY_JOINTS, preserve_order=True)
    if tuple(body_names) != BODY_JOINTS:
      raise RuntimeError(f"Body joint order mismatch: {body_names}")
    wheel_ids, _ = self._entity.find_joints(DRIVE_JOINTS, preserve_order=True)

    self._body_ids_t = torch.tensor(body_ids, device=self.device, dtype=torch.long)
    self._wheel_ids_t = torch.tensor(wheel_ids, device=self.device, dtype=torch.long)

    self._kp = torch.tensor(cfg.kp, device=self.device, dtype=torch.float32).unsqueeze(
      0
    )
    self._kd = torch.tensor(cfg.kd, device=self.device, dtype=torch.float32).unsqueeze(
      0
    )
    self._scale = torch.tensor(
      cfg.residual_scale, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    self._effort_limit = torch.tensor(
      cfg.effort_limit, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    if (
      self._kp.shape != (1, 19)
      or self._kd.shape != (1, 19)
      or self._scale.shape != (1, 19)
      or self._effort_limit.shape != (1, 19)
    ):
      raise ValueError(
        "kp, kd, effort_limit, and residual_scale must each have length 19"
      )

    # Mutable curriculum multiplier on residual authority.
    self.action_scale_mult: float = float(cfg.action_scale_mult)

    self._raw_actions = torch.zeros(self.num_envs, 19, device=self.device)
    self._delta_q = torch.zeros(self.num_envs, 19, device=self.device)
    self._last_tau = torch.zeros(self.num_envs, 19, device=self.device)
    self._zero_wheels = torch.zeros(
      self.num_envs, len(wheel_ids), device=self.device, dtype=torch.float32
    )
    self._substep_idx: int = 0

  @property
  def action_dim(self) -> int:
    return 19

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_actions

  @property
  def delta_q(self) -> torch.Tensor:
    return self._delta_q

  @property
  def last_tau(self) -> torch.Tensor:
    return self._last_tau

  @property
  def effort_limit(self) -> torch.Tensor:
    return self._effort_limit

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._raw_actions[env_ids] = 0.0
    self._delta_q[env_ids] = 0.0
    self._last_tau[env_ids] = 0.0

  def process_actions(self, actions: torch.Tensor) -> None:
    clipped = torch.clamp(actions, -self.cfg.action_clip, self.cfg.action_clip)
    self._raw_actions[:] = clipped
    self._delta_q[:] = clipped * (self._scale * self.action_scale_mult)
    self._substep_idx = 0

  def apply_actions(self) -> None:
    cmd = self._env.command_manager.get_term(self.cfg.command_name)
    assert isinstance(cmd, Unit00TrackingCommand)

    if self.cfg.substep_ref_update:
      t_sub = cmd.traj_time + (self._substep_idx * float(self._env.physics_dt))
      q_ref_sub, dq_ref_sub = cmd.sample_reference_at(t_sub)
    else:
      q_ref_sub, dq_ref_sub = cmd.q_ref, cmd.dq_ref

    q_cmd = q_ref_sub + self._delta_q
    q_curr = self._entity.data.joint_pos[:, self._body_ids_t]
    dq_curr = self._entity.data.joint_vel[:, self._body_ids_t]

    if self.cfg.use_vel_feedforward:
      tau_raw = self._kp * (q_cmd - q_curr) + self._kd * (dq_ref_sub - dq_curr)
    else:
      tau_raw = self._kp * (q_cmd - q_curr) - self._kd * dq_curr

    tau = torch.clamp(tau_raw, -self._effort_limit, self._effort_limit)
    self._last_tau[:] = tau

    self._entity.set_joint_effort_target(tau, joint_ids=self._body_ids_t)
    self._entity.set_joint_effort_target(self._zero_wheels, joint_ids=self._wheel_ids_t)
    self._substep_idx += 1
