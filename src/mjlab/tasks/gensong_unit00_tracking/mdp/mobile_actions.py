"""Route 11A action term: 19-axis RL residual PD + kuavo-ros2 differential wheel speed loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (
  Unit00ResidualPDAction,
  Unit00ResidualPDActionCfg,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_commands import (
  Unit00MobileTrackingCommand,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (
  DEFAULT_WHEEL_SPEC,
  WHEEL_MOTOR_GEAR,
  WHEEL_TORQUE_LIMIT_NM,
  DifferentialWheelSpec,
  compute_wheel_ctrl_torch,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class Unit00MobileResidualPDActionCfg(Unit00ResidualPDActionCfg):
  """Route 11A mobile-base action: RL outputs 19-axis body residual, wheels follow speed loop.

  At each 500 Hz physics substep ``k = 0..decimation-1``:
    - 19 body joints: exact P2/P4 residual PD torque around ``q_ref(t_k) + Δq_RL``.
    - 2 drive wheels: exact ``kuavo-ros2`` differential wheel speed loop tracking
      ``(vx_cmd(t_k), wz_cmd(t_k))`` with ``kv = 120.0``, ``r = 0.10 m``, ``W = 0.5834 m``.
  """

  wheel_spec: DifferentialWheelSpec = DEFAULT_WHEEL_SPEC

  def build(self, env: ManagerBasedRlEnv) -> Unit00MobileResidualPDAction:
    return Unit00MobileResidualPDAction(self, env)


class Unit00MobileResidualPDAction(Unit00ResidualPDAction):
  """500 Hz substep-aligned 19-axis residual PD + differential drive wheel velocity control."""

  cfg: Unit00MobileResidualPDActionCfg

  def __init__(
    self, cfg: Unit00MobileResidualPDActionCfg, env: ManagerBasedRlEnv
  ) -> None:
    super().__init__(cfg=cfg, env=env)
    self._last_wheel_ctrl = torch.zeros(
      self.num_envs, 2, device=self.device, dtype=torch.float32
    )
    self._last_wheel_torque_nm = torch.zeros(
      self.num_envs, 2, device=self.device, dtype=torch.float32
    )

  @property
  def last_wheel_ctrl(self) -> torch.Tensor:
    return self._last_wheel_ctrl

  @property
  def last_wheel_torque_norm(self) -> torch.Tensor:
    return self._last_wheel_torque_nm / WHEEL_TORQUE_LIMIT_NM

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._last_wheel_ctrl[env_ids] = 0.0
    self._last_wheel_torque_nm[env_ids] = 0.0

  def apply_actions(self) -> None:
    cmd = self._env.command_manager.get_term(self.cfg.command_name)
    assert isinstance(cmd, Unit00MobileTrackingCommand)

    if self.cfg.substep_ref_update:
      t_sub = cmd.traj_time + (self._substep_idx * float(self._env.physics_dt))
      q_ref_sub, dq_ref_sub = cmd.sample_reference_at(t_sub)
      vx_sub, wz_sub = cmd.sample_base_cmd_at(t_sub)
    else:
      q_ref_sub, dq_ref_sub = cmd.q_ref, cmd.dq_ref
      vx_sub = cmd.base_cmd_curr[:, 0]
      wz_sub = cmd.base_cmd_curr[:, 1]

    # 1. 19-axis body residual PD (identical to P2/P4).
    q_cmd = q_ref_sub + self._delta_q
    q_curr = self._entity.data.joint_pos[:, self._body_ids_t]
    dq_curr = self._entity.data.joint_vel[:, self._body_ids_t]
    if self.cfg.use_vel_feedforward:
      tau_raw = self._kp * (q_cmd - q_curr) + self._kd * (dq_ref_sub - dq_curr)
    else:
      tau_raw = self._kp * (q_cmd - q_curr) - self._kd * dq_curr
    tau_body = torch.clamp(tau_raw, -self._effort_limit, self._effort_limit)
    self._last_tau[:] = tau_body

    # 2. 2-axis differential drive wheel velocity controller (Route 11A, non-RL).
    wheel_qvel = self._entity.data.joint_vel[:, self._wheel_ids_t]
    wheel_ctrl = compute_wheel_ctrl_torch(
      vx_cmd=vx_sub,
      wz_cmd=wz_sub,
      wheel_qvel=wheel_qvel,
      spec=self.cfg.wheel_spec,
    )
    self._last_wheel_ctrl[:] = wheel_ctrl
    self._last_wheel_torque_nm[:] = torch.clamp(
      wheel_ctrl * WHEEL_MOTOR_GEAR, -WHEEL_TORQUE_LIMIT_NM, WHEEL_TORQUE_LIMIT_NM
    )

    self._entity.set_joint_effort_target(tau_body, joint_ids=self._body_ids_t)
    self._entity.set_joint_effort_target(wheel_ctrl, joint_ids=self._wheel_ids_t)
    self._substep_idx += 1
