"""Sim2Real domain randomization, latency, sensor noise, and payload disturbances for Unit00 P7.

Aligned 1:1 with the real Unit00 V2.2 (``bot001``) All-19 PT hardware stack audited
from ``kuavo-ros2`` (read-only):
  - 19 body joints on Ti5 MIT/PT (``0x200F``, 1 kHz SOEM EtherCAT) with native ``dq_ref``
    velocity feedforward and nominal gains ``kp=[2200,2000,1600,1200,900]`` (legs) +
    ``[750,650,500,360,150,120,120]x2`` (arms), ``kd=[120,110,90,70,50]`` +
    ``[25,20,15,10,8,6,6]x2`` (``bot001_wheel_save_full_allpt.yaml``).
  - Asymmetric Actor/Critic: Actor receives physically self-consistent delayed and noisy
    sensor measurements (encoders + FK + odometry/IMU), while Critic keeps 100% clean
    zero-delay ground-truth and privileged simulation observations (same 370 / 422 dims
    as P6 so P6 checkpoints warm-start seamlessly).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.gensong_unit00_tracking.kinematics import quat_rotvec_error
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_actions import (
  Unit00MobileResidualPDAction,
  Unit00MobileResidualPDActionCfg,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_commands import (
  Unit00MobileTrackingCommand,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_observations import (
  BASE_ACC_OBS_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.observations import VEL_OBS_SCALE
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (
  WHEEL_MOTOR_GEAR,
  WHEEL_TORQUE_LIMIT_NM,
  wheel_target_speeds_torch,
  world_to_body_planar_vel_torch,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Bare-flange origin in wrist_pitch_link frame (kuavo-ros2 robots/unit00/robot.yaml:24-25).
FLANGE_OFFSET_IN_WRIST_M: tuple[float, float, float] = (0.046, 0.0, -0.040)

# Real Unit00 V2.2 All-19 PT (bot001_wheel_save_full_allpt.yaml) hardware limits & hold gains.
REAL_UNIT00_KP_MAX: tuple[float, ...] = (2500.0,) * 5 + (800.0,) * 14
REAL_UNIT00_KD_MAX: tuple[float, ...] = (150.0,) * 5 + (30.0,) * 14
REAL_UNIT00_HOLD_KP: tuple[float, ...] = (2200.0, 2000.0, 1600.0, 1200.0, 900.0) + (
  15.0,
) * 14
REAL_UNIT00_HOLD_KD: tuple[float, ...] = (120.0, 110.0, 90.0, 70.0, 50.0) + (0.5,) * 14
REAL_UNIT00_DQ_MAX: tuple[float, ...] = (3.0,) * 19
REAL_UNIT00_PT_TAU_MAX: tuple[float, ...] = (
  300.0,
  360.0,
  240.0,
  70.0,
  70.0,
) + (84.0, 84.0, 30.0, 50.0, 9.6, 9.6, 9.6) * 2

# Deployment safety-guard limits shared with ``safety_guard.py`` and ``export_onnx.py``.
# Conservative intersection of scene_friction.xml & bot001_wheel_save_full_allpt.yaml limits.
UNIT00_JOINT_Q_MIN: tuple[float, ...] = (
  -0.001,  # ankle_joint
  -0.003,  # knee_joint
  -1.571,  # hip_pitch_joint
  -0.169,  # hip_roll_joint
  -2.077,  # waist_joint
  # left arm
  -3.124,
  -0.017,
  -3.124,
  -1.553,
  -1.553,
  -1.553,
  -1.553,
  # right arm
  -3.124,
  -1.553,
  -3.124,
  -0.768,
  -1.553,
  -1.553,
  -1.553,
)
UNIT00_JOINT_Q_MAX: tuple[float, ...] = (
  1.143,  # ankle_joint
  2.487,  # knee_joint
  1.332,  # hip_pitch_joint
  0.175,  # hip_roll_joint
  2.618,  # waist_joint
  # left arm
  3.124,
  1.553,
  3.124,
  0.768,
  1.553,
  1.553,
  1.553,
  # right arm
  3.124,
  0.017,
  3.124,
  1.553,
  1.553,
  1.553,
  1.553,
)

# Per-joint residual slew-rate ceiling (rad/s) at 100 Hz policy updates.
DEFAULT_RESIDUAL_SLEW_RATE_RAD_S: tuple[float, ...] = (
  1.5,  # ankle_joint
  2.0,  # knee_joint
  1.8,  # hip_pitch_joint
  1.2,  # hip_roll_joint
  1.5,  # waist_joint
  # left arm
  2.5,
  2.5,
  2.0,
  3.0,
  2.5,
  3.0,
  3.0,
  # right arm
  2.5,
  2.5,
  2.0,
  3.0,
  2.5,
  3.0,
  3.0,
)
UNIT00_TORQUE_SOFT_RATIO: float = 0.98


@dataclass(kw_only=True)
class Unit00Sim2RealResidualPDActionCfg(Unit00MobileResidualPDActionCfg):
  """P7 Sim2Real Route 11A action term with latency, servo gain DR, and sensor corruption.

  When ``enable_sim2real_dr=False`` (e.g. ``play=True``), this collapses identically to
  nominal P6 ``Unit00MobileResidualPDAction`` with zero delay, nominal gains, and clean
  actor observations.

  When ``enable_deploy_guard=True``, the policy tick and 500 Hz substeps replicate the
  deployed C++ safety guard exactly: 100 Hz residual slew-rate clamp, ``q_cmd`` soft-limit
  clamp, ``dq_ref`` clamp, and nominal-gain 98% torque cap with any clipped setpoint excess
  spilled into ``tau_ff`` feedforward.
  """

  enable_sim2real_dr: bool = True
  enable_deploy_guard: bool = False

  # Per-joint multiplicative servo gain randomization around real Unit00 All-19 PT nominal.
  kp_scale_range: tuple[float, float] = (0.85, 1.15)
  kd_scale_range: tuple[float, float] = (0.85, 1.15)
  # Per-wheel differential speed-loop response gain perturbation.
  wheel_kv_scale_range: tuple[float, float] = (0.80, 1.20)
  # Per-episode static cable / harmonic-drive torque bias fraction of effort_limit.
  tau_bias_frac: float = 0.015

  # Substep-resolution (2 ms per substep @ 500 Hz) communication & execution latency.
  # Action delay [0..5] substeps = 0..10 ms; obs delay [0..3] substeps = 0..6 ms.
  action_delay_substeps_range: tuple[int, int] = (0, 5)
  obs_delay_substeps_range: tuple[int, int] = (0, 3)

  # Real-robot Actor-only sensor noise (1-sigma Gaussian; Critic remains 100% clean).
  q_noise_std: float = 0.0008  # rad (~0.046 deg, Ti5 encoder + transmission compliance)
  dq_noise_std: float = 0.015  # rad/s (encoder finite-diff velocity noise)
  base_vel_noise_std: tuple[float, float, float] = (0.012, 0.012, 0.015)  # m/s, m/s, rad/s
  base_acc_noise_std: tuple[float, float, float] = (0.25, 0.25, 0.30)  # m/s^2, m/s^2, rad/s^2

  def build(self, env: ManagerBasedRlEnv) -> Unit00Sim2RealResidualPDAction:
    return Unit00Sim2RealResidualPDAction(self, env)


class Unit00Sim2RealResidualPDAction(Unit00MobileResidualPDAction):
  """500 Hz Sim2Real residual-PD + differential wheel controller with latency & sensor model."""

  cfg: Unit00Sim2RealResidualPDActionCfg

  def __init__(
    self, cfg: Unit00Sim2RealResidualPDActionCfg, env: ManagerBasedRlEnv
  ) -> None:
    super().__init__(cfg=cfg, env=env)
    self._max_act_delay = max(0, int(cfg.action_delay_substeps_range[1]))
    self._max_obs_delay = max(0, int(cfg.obs_delay_substeps_range[1]))

    # Per-env randomized servo & wheel gains (default 1.0).
    self._kp_scale = torch.ones(self.num_envs, 19, device=self.device, dtype=torch.float32)
    self._kd_scale = torch.ones(self.num_envs, 19, device=self.device, dtype=torch.float32)
    self._wheel_kv_scale = torch.ones(
      self.num_envs, 2, device=self.device, dtype=torch.float32
    )
    self._tau_bias = torch.zeros(self.num_envs, 19, device=self.device, dtype=torch.float32)

    # Per-env integer substep delays (in 2 ms physics substeps).
    self._act_delay_steps = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.long
    )
    self._obs_delay_steps = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.long
    )
    self._env_arange = torch.arange(self.num_envs, device=self.device, dtype=torch.long)

    # 500 Hz shift buffers: index 0 is newest, index d is delayed by d physics substeps.
    self._delta_q_buf = torch.zeros(
      self.num_envs, self._max_act_delay + 1, 19, device=self.device, dtype=torch.float32
    )
    self._q_sub_buf = torch.zeros(
      self.num_envs, self._max_obs_delay + 1, 19, device=self.device, dtype=torch.float32
    )
    self._dq_sub_buf = torch.zeros(
      self.num_envs, self._max_obs_delay + 1, 19, device=self.device, dtype=torch.float32
    )
    self._base_vel_sub_buf = torch.zeros(
      self.num_envs, self._max_obs_delay + 1, 3, device=self.device, dtype=torch.float32
    )

    # Coherent per-control-step noisy+delayed actor sensor snapshot (computed once/step).
    self._base_vel_noise_t = torch.tensor(
      cfg.base_vel_noise_std, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    self._base_acc_noise_t = torch.tensor(
      cfg.base_acc_noise_std, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    self._prev_delayed_base_vel = torch.zeros(
      self.num_envs, 3, device=self.device, dtype=torch.float32
    )
    self._just_reset_mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
    self._obs_cache_step: int = -1
    self._obs_cache_valid: bool = False

    self._actor_q = torch.zeros(self.num_envs, 19, device=self.device, dtype=torch.float32)
    self._actor_dq = torch.zeros(self.num_envs, 19, device=self.device, dtype=torch.float32)
    self._actor_base_vel = torch.zeros(
      self.num_envs, 3, device=self.device, dtype=torch.float32
    )
    self._actor_base_acc = torch.zeros(
      self.num_envs, 3, device=self.device, dtype=torch.float32
    )
    self._actor_flange_pos = torch.zeros(
      self.num_envs, 2, 3, device=self.device, dtype=torch.float32
    )
    self._actor_flange_quat = torch.zeros(
      self.num_envs, 2, 4, device=self.device, dtype=torch.float32
    )
    self._actor_flange_quat[..., 0] = 1.0

    self._q_min = torch.tensor(
      UNIT00_JOINT_Q_MIN, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    self._q_max = torch.tensor(
      UNIT00_JOINT_Q_MAX, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    self._dq_max = torch.tensor(
      REAL_UNIT00_DQ_MAX, device=self.device, dtype=torch.float32
    ).unsqueeze(0)
    self._slew_step = (
      torch.tensor(
        DEFAULT_RESIDUAL_SLEW_RATE_RAD_S, device=self.device, dtype=torch.float32
      ).unsqueeze(0)
      * float(self._env.step_dt)
    )
    self._torque_soft_lim = self._effort_limit * UNIT00_TORQUE_SOFT_RATIO
    self._guard_last_delta_q = torch.zeros(
      self.num_envs, 19, device=self.device, dtype=torch.float32
    )

  @property
  def kp_scale(self) -> torch.Tensor:
    return self._kp_scale

  @property
  def kd_scale(self) -> torch.Tensor:
    return self._kd_scale

  @property
  def wheel_kv_scale(self) -> torch.Tensor:
    return self._wheel_kv_scale

  @property
  def action_delay_substeps(self) -> torch.Tensor:
    return self._act_delay_steps

  @property
  def obs_delay_substeps(self) -> torch.Tensor:
    return self._obs_delay_steps

  def _resolve_env_ids(self, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
      return self._env_arange
    return env_ids.to(device=self.device, dtype=torch.long)

  def _read_current_base_vel_body(self, cmd: Unit00MobileTrackingCommand) -> torch.Tensor:
    yaw = self._entity.data.joint_pos[:, cmd.base_joint_ids[2]]
    dq_base = self._entity.data.joint_vel[:, cmd.base_joint_ids]
    return world_to_body_planar_vel_torch(
      yaw=yaw, vx_world=dq_base[:, 0], vy_world=dq_base[:, 1], wz=dq_base[:, 2]
    )

  def _push_sensor_substep(self, cmd: Unit00MobileTrackingCommand) -> None:
    q_now = self._entity.data.joint_pos[:, self._body_ids_t]
    dq_now = self._entity.data.joint_vel[:, self._body_ids_t]
    vb_now = self._read_current_base_vel_body(cmd)
    if self._max_obs_delay > 0:
      self._q_sub_buf[:, 1:, :] = self._q_sub_buf[:, :-1, :].clone()
      self._dq_sub_buf[:, 1:, :] = self._dq_sub_buf[:, :-1, :].clone()
      self._base_vel_sub_buf[:, 1:, :] = self._base_vel_sub_buf[:, :-1, :].clone()
    self._q_sub_buf[:, 0, :] = q_now
    self._dq_sub_buf[:, 0, :] = dq_now
    self._base_vel_sub_buf[:, 0, :] = vb_now

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    ids = self._resolve_env_ids(env_ids)
    n = len(ids)
    if n == 0:
      return

    self._delta_q_buf[ids] = 0.0
    self._guard_last_delta_q[ids] = 0.0
    self._just_reset_mask[ids] = True
    self._obs_cache_valid = False

    if self.cfg.enable_sim2real_dr:
      kp_lo, kp_hi = self.cfg.kp_scale_range
      kd_lo, kd_hi = self.cfg.kd_scale_range
      kv_lo, kv_hi = self.cfg.wheel_kv_scale_range
      self._kp_scale[ids] = kp_lo + (kp_hi - kp_lo) * torch.rand(
        (n, 19), device=self.device
      )
      self._kd_scale[ids] = kd_lo + (kd_hi - kd_lo) * torch.rand(
        (n, 19), device=self.device
      )
      self._wheel_kv_scale[ids] = kv_lo + (kv_hi - kv_lo) * torch.rand(
        (n, 2), device=self.device
      )
      if self.cfg.tau_bias_frac > 0.0:
        u = 2.0 * torch.rand((n, 19), device=self.device) - 1.0
        self._tau_bias[ids] = u * (self.cfg.tau_bias_frac * self._effort_limit)
      else:
        self._tau_bias[ids] = 0.0

      a_lo, a_hi = self.cfg.action_delay_substeps_range
      o_lo, o_hi = self.cfg.obs_delay_substeps_range
      self._act_delay_steps[ids] = torch.randint(
        a_lo, a_hi + 1, (n,), device=self.device, dtype=torch.long
      )
      self._obs_delay_steps[ids] = torch.randint(
        o_lo, o_hi + 1, (n,), device=self.device, dtype=torch.long
      )
    else:
      self._kp_scale[ids] = 1.0
      self._kd_scale[ids] = 1.0
      self._wheel_kv_scale[ids] = 1.0
      self._tau_bias[ids] = 0.0
      self._act_delay_steps[ids] = 0
      self._obs_delay_steps[ids] = 0

  def process_actions(self, actions: torch.Tensor) -> None:
    if not self.cfg.enable_deploy_guard:
      super().process_actions(actions)
      return
    clipped = torch.clamp(actions, -self.cfg.action_clip, self.cfg.action_clip)
    self._raw_actions[:] = clipped
    target = clipped * (self._scale * self.action_scale_mult)
    diff = target - self._guard_last_delta_q
    delta = self._guard_last_delta_q + torch.clamp(diff, -self._slew_step, self._slew_step)
    self._delta_q[:] = delta
    self._guard_last_delta_q[:] = delta
    self._substep_idx = 0

  def _guarded_body_torque(
    self,
    *,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    delta_q: torch.Tensor,
    q_curr: torch.Tensor,
    dq_curr: torch.Tensor,
  ) -> torch.Tensor:
    """Mirror gensong_rl_controller 500 Hz guard + PT tau_ff spill."""
    q_raw = q_ref + delta_q
    dq_cmd = torch.clamp(dq_ref, -self._dq_max, self._dq_max)
    tau_raw = self._kp * (q_raw - q_curr) + self._kd * (dq_cmd - dq_curr)
    tau_soft = torch.clamp(
      tau_raw, -self._torque_soft_lim, self._torque_soft_lim
    )
    clamped = (tau_soft - tau_raw).abs() >= 1e-10
    denom = torch.where(clamped, tau_raw, torch.ones_like(tau_raw))
    scale = torch.where(clamped, tau_soft / denom, torch.ones_like(tau_raw))
    q_eff = q_curr + scale * (q_raw - q_curr)
    dq_eff = dq_curr + scale * (dq_cmd - dq_curr)
    q_cmd = torch.clamp(q_eff, self._q_min, self._q_max)
    dq_out = torch.clamp(dq_eff, -self._dq_max, self._dq_max)
    tau_ff = self._kp * (q_eff - q_cmd) + self._kd * (dq_eff - dq_out)
    kp_eff = self._kp * self._kp_scale
    kd_eff = self._kd * self._kd_scale
    tau_raw_eff = kp_eff * (q_cmd - q_curr) + kd_eff * (dq_out - dq_curr) + tau_ff
    return torch.clamp(
      tau_raw_eff + self._tau_bias, -self._effort_limit, self._effort_limit
    )

  def apply_actions(self) -> None:
    cmd = self._env.command_manager.get_term(self.cfg.command_name)
    assert isinstance(cmd, Unit00MobileTrackingCommand)

    # Record pre-step sensor state into 500 Hz observation delay buffer.
    if self.cfg.enable_sim2real_dr and self._max_obs_delay > 0:
      self._push_sensor_substep(cmd)

    if self.cfg.substep_ref_update:
      t_sub = cmd.traj_time + (self._substep_idx * float(self._env.physics_dt))
      q_ref_sub, dq_ref_sub = cmd.sample_reference_at(t_sub)
      vx_sub, wz_sub = cmd.sample_base_cmd_at(t_sub)
    else:
      q_ref_sub, dq_ref_sub = cmd.q_ref, cmd.dq_ref
      vx_sub = cmd.base_cmd_curr[:, 0]
      wz_sub = cmd.base_cmd_curr[:, 1]

    # Push latest RL residual delta_q into 500 Hz execution delay ring buffer.
    if self._max_act_delay > 0:
      self._delta_q_buf[:, 1:, :] = self._delta_q_buf[:, :-1, :].clone()
    self._delta_q_buf[:, 0, :] = self._delta_q
    delta_q_eff = self._delta_q_buf[self._env_arange, self._act_delay_steps]

    # 1. 19-axis body residual PD with per-env servo kp/kd DR and cable torque bias.
    q_curr = self._entity.data.joint_pos[:, self._body_ids_t]
    dq_curr = self._entity.data.joint_vel[:, self._body_ids_t]
    if self.cfg.enable_deploy_guard:
      tau_body = self._guarded_body_torque(
        q_ref=q_ref_sub,
        dq_ref=dq_ref_sub,
        delta_q=delta_q_eff,
        q_curr=q_curr,
        dq_curr=dq_curr,
      )
    else:
      q_cmd = q_ref_sub + delta_q_eff
      kp_eff = self._kp * self._kp_scale
      kd_eff = self._kd * self._kd_scale
      if self.cfg.use_vel_feedforward:
        tau_raw = kp_eff * (q_cmd - q_curr) + kd_eff * (dq_ref_sub - dq_curr)
      else:
        tau_raw = kp_eff * (q_cmd - q_curr) - kd_eff * dq_curr
      tau_body = torch.clamp(
        tau_raw + self._tau_bias, -self._effort_limit, self._effort_limit
      )
    self._last_tau[:] = tau_body

    # 2. 2-axis differential wheel velocity loop with per-env wheel kv DR.
    wheel_qvel = self._entity.data.joint_vel[:, self._wheel_ids_t]
    w_target = wheel_target_speeds_torch(vx_sub, wz_sub, spec=self.cfg.wheel_spec)
    kv_eff = self.cfg.wheel_spec.vel_kv * self._wheel_kv_scale
    wheel_ctrl = torch.clamp(
      kv_eff * (w_target - wheel_qvel),
      -self.cfg.wheel_spec.ctrl_limit,
      self.cfg.wheel_spec.ctrl_limit,
    )
    self._last_wheel_ctrl[:] = wheel_ctrl
    self._last_wheel_torque_nm[:] = torch.clamp(
      wheel_ctrl * WHEEL_MOTOR_GEAR, -WHEEL_TORQUE_LIMIT_NM, WHEEL_TORQUE_LIMIT_NM
    )

    self._entity.set_joint_effort_target(tau_body, joint_ids=self._body_ids_t)
    self._entity.set_joint_effort_target(wheel_ctrl, joint_ids=self._wheel_ids_t)
    self._substep_idx += 1
    self._obs_cache_valid = False

  def ensure_actor_sensor_snapshot(self, cmd: Unit00MobileTrackingCommand) -> None:
    """Compute a single coherent noisy+delayed sensor snapshot per control step."""
    step = int(self._env.common_step_counter)
    if self._obs_cache_valid and self._obs_cache_step == step:
      return

    q_now = self._entity.data.joint_pos[:, self._body_ids_t]
    dq_now = self._entity.data.joint_vel[:, self._body_ids_t]
    vb_now = cmd.base_vel_body

    if not self.cfg.enable_sim2real_dr:
      self._actor_q[:] = q_now
      self._actor_dq[:] = dq_now
      self._actor_base_vel[:] = vb_now
      self._actor_base_acc[:] = cmd.base_acc_body
      self._actor_flange_pos[:] = cmd.flange_pos_curr
      self._actor_flange_quat[:] = cmd.flange_quat_curr
      self._just_reset_mask[:] = False
      self._obs_cache_step = step
      self._obs_cache_valid = True
      return

    # Push post-step state as lag 0, then backfill any just-reset envs cleanly.
    if self._max_obs_delay > 0:
      self._q_sub_buf[:, 1:, :] = self._q_sub_buf[:, :-1, :].clone()
      self._dq_sub_buf[:, 1:, :] = self._dq_sub_buf[:, :-1, :].clone()
      self._base_vel_sub_buf[:, 1:, :] = self._base_vel_sub_buf[:, :-1, :].clone()
    self._q_sub_buf[:, 0, :] = q_now
    self._dq_sub_buf[:, 0, :] = dq_now
    self._base_vel_sub_buf[:, 0, :] = vb_now

    if torch.any(self._just_reset_mask):
      r_ids = self._just_reset_mask.nonzero(as_tuple=False).squeeze(-1)
      self._q_sub_buf[r_ids] = q_now[r_ids].unsqueeze(1)
      self._dq_sub_buf[r_ids] = dq_now[r_ids].unsqueeze(1)
      self._base_vel_sub_buf[r_ids] = vb_now[r_ids].unsqueeze(1)

    q_del = self._q_sub_buf[self._env_arange, self._obs_delay_steps]
    dq_del = self._dq_sub_buf[self._env_arange, self._obs_delay_steps]
    vb_del = self._base_vel_sub_buf[self._env_arange, self._obs_delay_steps]

    # Finite-diff base acceleration from delayed base velocity (zeroed on reset step).
    step_dt = max(float(self._env.step_dt), 1e-6)
    acc_del = torch.clamp((vb_del - self._prev_delayed_base_vel) / step_dt, -5.0, 5.0)
    if torch.any(self._just_reset_mask):
      acc_del = torch.where(
        self._just_reset_mask.unsqueeze(-1), torch.zeros_like(acc_del), acc_del
      )
    self._prev_delayed_base_vel[:] = vb_del
    self._just_reset_mask[:] = False

    # Inject realistic real-robot sensor noise on Actor snapshot only.
    q_meas = (
      q_del + torch.randn_like(q_del) * self.cfg.q_noise_std
      if self.cfg.q_noise_std > 0.0
      else q_del
    )
    dq_meas = (
      dq_del + torch.randn_like(dq_del) * self.cfg.dq_noise_std
      if self.cfg.dq_noise_std > 0.0
      else dq_del
    )
    vb_meas = vb_del + torch.randn_like(vb_del) * self._base_vel_noise_t
    acc_meas = torch.clamp(
      acc_del + torch.randn_like(acc_del) * self._base_acc_noise_t, -5.0, 5.0
    )

    fpos_meas, fquat_meas = cmd.kinematics.forward(q_meas)

    self._actor_q[:] = q_meas
    self._actor_dq[:] = dq_meas
    self._actor_base_vel[:] = vb_meas
    self._actor_base_acc[:] = acc_meas
    self._actor_flange_pos[:] = fpos_meas
    self._actor_flange_quat[:] = fquat_meas
    self._obs_cache_step = step
    self._obs_cache_valid = True


# ---------------------------------------------------------------------------
# Actor-only Sim2Real observation functions (read coherent noisy+delayed snapshot)
# ---------------------------------------------------------------------------


def _get_s2r_terms(
  env: ManagerBasedRlEnv, command_name: str, action_name: str
) -> tuple[Unit00MobileTrackingCommand, Unit00Sim2RealResidualPDAction]:
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00MobileTrackingCommand)
  act = env.action_manager.get_term(action_name)
  assert isinstance(act, Unit00Sim2RealResidualPDAction)
  act.ensure_actor_sensor_snapshot(cmd)
  return cmd, act


def sim2real_body_joint_pos(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
  action_name: str = "body_residual",
) -> torch.Tensor:
  _, act = _get_s2r_terms(env, command_name, action_name)
  return act._actor_q


def sim2real_body_joint_vel(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
  action_name: str = "body_residual",
) -> torch.Tensor:
  _, act = _get_s2r_terms(env, command_name, action_name)
  return act._actor_dq * VEL_OBS_SCALE


def sim2real_joint_pos_error(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
  action_name: str = "body_residual",
) -> torch.Tensor:
  cmd, act = _get_s2r_terms(env, command_name, action_name)
  return cmd.q_ref - act._actor_q


def sim2real_joint_vel_error(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
  action_name: str = "body_residual",
) -> torch.Tensor:
  cmd, act = _get_s2r_terms(env, command_name, action_name)
  return (cmd.dq_ref - act._actor_dq) * VEL_OBS_SCALE


def sim2real_flange_pos_error(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
  action_name: str = "body_residual",
) -> torch.Tensor:
  cmd, act = _get_s2r_terms(env, command_name, action_name)
  return (cmd.flange_pos_ref - act._actor_flange_pos).reshape(env.num_envs, 6)


def sim2real_flange_rot_error(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
  action_name: str = "body_residual",
) -> torch.Tensor:
  cmd, act = _get_s2r_terms(env, command_name, action_name)
  rotvec = quat_rotvec_error(act._actor_flange_quat, cmd.flange_quat_ref)
  return rotvec.reshape(env.num_envs, 6)


def sim2real_base_vel_body(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
  action_name: str = "body_residual",
) -> torch.Tensor:
  _, act = _get_s2r_terms(env, command_name, action_name)
  return act._actor_base_vel


def sim2real_base_acc_body(
  env: ManagerBasedRlEnv,
  command_name: str = "tracking",
  action_name: str = "body_residual",
) -> torch.Tensor:
  _, act = _get_s2r_terms(env, command_name, action_name)
  return act._actor_base_acc * BASE_ACC_OBS_SCALE


# ---------------------------------------------------------------------------
# Physics-exact Sim2Real DR events (flange payload + floor friction)
# ---------------------------------------------------------------------------


_DEFAULT_FLANGE_WRIST_CFG = SceneEntityCfg(
  "robot", body_names=("left_wrist_pitch_link", "right_wrist_pitch_link")
)


@requires_model_fields(
  "body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const
)
def unit00_flange_payload_dr(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  mass_range: tuple[float, float] = (0.0, 1.0),
  com_jitter_m: float = 0.025,
  asset_cfg: SceneEntityCfg = _DEFAULT_FLANGE_WRIST_CFG,
) -> None:
  """Attach randomized unknown bare-flange point payloads to both wrist_pitch links.

  Uses the exact parallel-axis theorem so ``body_mass``, ``body_ipos``, and diagonal
  ``body_inertia`` remain strictly physically consistent for payloads in ``mass_range``
  placed at the bare-flange mount ``[0.046, 0.0, -0.040] m`` +/- eccentric cable/tool
  offset ``com_jitter_m``.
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

  def_mass = env.sim.get_default_field("body_mass")[body_indices].unsqueeze(0)  # (1, B)
  def_ipos = env.sim.get_default_field("body_ipos")[body_indices].unsqueeze(
    0
  )  # (1, B, 3)
  def_inertia = env.sim.get_default_field("body_inertia")[body_indices].unsqueeze(
    0
  )  # (1, B, 3)

  m_lo, m_hi = mass_range
  m_pay = m_lo + (m_hi - m_lo) * torch.rand((n_envs, n_bodies), device=env.device)

  flange_p = torch.tensor(
    FLANGE_OFFSET_IN_WRIST_M, device=env.device, dtype=def_ipos.dtype
  ).view(1, 1, 3)
  if com_jitter_m > 0.0:
    jitter = (2.0 * torch.rand((n_envs, n_bodies, 3), device=env.device) - 1.0) * float(
      com_jitter_m
    )
    p_pay = flange_p + jitter
  else:
    p_pay = flange_p.expand(n_envs, n_bodies, 3)

  m_new = def_mass + m_pay  # (N, B)
  c_new = (
    def_mass.unsqueeze(-1) * def_ipos + m_pay.unsqueeze(-1) * p_pay
  ) / m_new.unsqueeze(-1)

  # Parallel-axis theorem for diagonal inertia components: I_ii += m * (||d||^2 - d_i^2).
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


@requires_model_fields("geom_friction")
def unit00_floor_friction_dr(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  friction_scale_range: tuple[float, float] = (0.60, 1.20),
) -> None:
  """Randomize the world ``floor`` geom friction (which has priority=1 in Unit00)."""
  if env_ids is None:
    env_ids_t = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids_t = env_ids.to(device=env.device, dtype=torch.int)
  n_envs = len(env_ids_t)
  if n_envs == 0:
    return

  floor_id = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
  if floor_id < 0:
    return

  def_fric = env.sim.get_default_field("geom_friction")[floor_id]  # (3,)
  lo, hi = friction_scale_range
  scale = lo + (hi - lo) * torch.rand((n_envs, 1), device=env.device)
  # Scale tangential + torsional friction together while preserving rolling ratio.
  new_fric = def_fric.unsqueeze(0) * scale
  env.sim.model.geom_friction[env_ids_t, floor_id] = new_fric
