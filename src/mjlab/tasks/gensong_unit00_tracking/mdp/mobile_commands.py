"""Pure-GPU coupled 19-axis + mobile-base reference generator for Unit00 P6."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BASE_JOINTS,
  DRIVE_JOINTS,
  PASSIVE_WHEELS,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import (
  Unit00TrackingCommand,
  Unit00TrackingCommandCfg,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (
  BASE_VX_LIMIT_M_S,
  BASE_WZ_LIMIT_RAD_S,
  DRIVE_AXLE_TO_BASE_LINK_X_M,
  world_to_body_planar_vel_torch,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# P5-informed per-joint velocity & acceleration limits:
# torso/legs remain at 2.0 rad/s (8.0 rad/s^2), shoulders at 2.2 rad/s (9.0 rad/s^2),
# elbows and 3-axis wrists expand to 3.0 rad/s (11.0 rad/s^2) to cover high-dynamic IK.
MOBILE_MAX_JOINT_VEL_PER_JOINT: tuple[float, ...] = (
  # ankle, knee, hip_pitch, hip_roll, waist
  2.0,
  2.0,
  2.0,
  2.0,
  2.0,
  # left arm: shoulder (3) + elbow + wrist (3)
  2.2,
  2.2,
  2.2,
  3.0,
  3.0,
  3.0,
  3.0,
  # right arm: shoulder (3) + elbow + wrist (3)
  2.2,
  2.2,
  2.2,
  3.0,
  3.0,
  3.0,
  3.0,
)
MOBILE_MAX_JOINT_ACC_PER_JOINT: tuple[float, ...] = (
  # torso/legs
  8.0,
  8.0,
  8.0,
  8.0,
  8.0,
  # left arm
  9.0,
  9.0,
  9.0,
  11.0,
  11.0,
  11.0,
  11.0,
  # right arm
  9.0,
  9.0,
  9.0,
  11.0,
  11.0,
  11.0,
  11.0,
)


@dataclass(kw_only=True)
class Unit00MobileTrackingCommandCfg(Unit00TrackingCommandCfg):
  """Coupled 19-axis body + differential-drive chassis command configuration.

  Base motion regimes sampled per episode according to ``base_regime_probs``:
    - 0 (``base_still``): stationary chassis ``(vx=0, wz=0)``.
    - 1 (``straight_braking``): sharp acceleration / cruise / braking / reversal pulses.
    - 2 (``yaw_turn``): in-place and low-speed yaw rotations + reversals.
    - 3 (``s_curve``): combined variable-speed linear + S-curve turning + braking.
  """

  # P5 experience: expand elbow & wrist velocity ceilings to 3.0 rad/s.
  max_joint_vel_per_joint: tuple[float, ...] | None = MOBILE_MAX_JOINT_VEL_PER_JOINT
  max_joint_acc_per_joint: tuple[float, ...] | None = MOBILE_MAX_JOINT_ACC_PER_JOINT
  freq_range_hz: tuple[float, float] = (0.15, 0.95)

  # Base regime mixture: (p_still, p_braking, p_yaw, p_curve).
  base_regime_probs: tuple[float, float, float] | tuple[float, float, float, float] = (
    0.20,
    0.30,
    0.20,
    0.30,
  )
  # Physical base velocity limits matching kuavo-ros2 task.info baseCmdVelLimit.
  max_base_vx: float = BASE_VX_LIMIT_M_S
  max_base_wz: float = BASE_WZ_LIMIT_RAD_S
  # Curriculum multipliers for base speed & sharpness (mutated by CurriculumManager).
  base_vel_scale: float = 1.0
  base_acc_scale: float = 1.0
  # Smooth base command ramp-in duration (s).
  base_ramp_s: float = 0.35
  # Probability of masking future base preview with causal constant-hold during training
  # so the policy handles both previewed trajectories and reactive /cmd_vel commands.
  causal_preview_prob: float = 0.20

  def build(self, env: ManagerBasedRlEnv) -> Unit00MobileTrackingCommand:
    return Unit00MobileTrackingCommand(self, env)


class Unit00MobileTrackingCommand(Unit00TrackingCommand):
  """Pure-GPU 19-axis + mobile-base trajectory generator and body-frame state tracker."""

  cfg: Unit00MobileTrackingCommandCfg

  def __init__(
    self, cfg: Unit00MobileTrackingCommandCfg, env: ManagerBasedRlEnv
  ) -> None:
    # Resolve base and wheel joint indices BEFORE super().__init__ so overrides of
    # _resample_command / _refresh_buffers_for_all can use them cleanly.
    robot = env.scene[cfg.entity_name]
    base_ids, base_names = robot.find_joints(BASE_JOINTS, preserve_order=True)
    if tuple(base_names) != BASE_JOINTS:
      raise RuntimeError(f"Base joint order mismatch: {base_names}")
    drive_ids, drive_names = robot.find_joints(DRIVE_JOINTS, preserve_order=True)
    if tuple(drive_names) != DRIVE_JOINTS:
      raise RuntimeError(f"Drive wheel order mismatch: {drive_names}")
    passive_ids, passive_names = robot.find_joints(PASSIVE_WHEELS, preserve_order=True)
    if tuple(passive_names) != PASSIVE_WHEELS:
      raise RuntimeError(f"Passive wheel order mismatch: {passive_names}")

    self.base_joint_ids = torch.tensor(base_ids, device=env.device, dtype=torch.long)
    self.drive_wheel_ids = torch.tensor(drive_ids, device=env.device, dtype=torch.long)
    self.passive_wheel_ids = torch.tensor(
      passive_ids, device=env.device, dtype=torch.long
    )
    self._all_chassis_ids = torch.cat(
      (self.base_joint_ids, self.drive_wheel_ids, self.passive_wheel_ids), dim=0
    )

    n = env.num_envs
    dev = env.device
    # Mutable curriculum parameters for base motion.
    probs = tuple(cfg.base_regime_probs)
    if len(probs) != 4:
      raise ValueError(f"base_regime_probs must have length 4, got {probs}")
    self.base_regime_probs: tuple[float, float, float, float] = probs
    self.base_vel_scale: float = float(cfg.base_vel_scale)
    self.base_acc_scale: float = float(cfg.base_acc_scale)

    # Per-env base regime & analytical base profile parameters:
    # vx(t) = w_b(t) * [v0 + dv1*sig((t-t1)/tau1) + dv2*sig((t-t2)/tau2)
    #                  + dv3*sig((t-t3)/tau3) + v_sin*sin(wv*t + pv)]
    # wz(t) = w_b(t) * [w0 + dw1*sig((t-tw1)/tauw1) + dw2*sig((t-tw2)/tauw2)
    #                  + w_sin*sin(ww*t + pw)]
    self.base_regime_id = torch.zeros(n, device=dev, dtype=torch.long)
    self._causal_mask = torch.zeros(n, device=dev, dtype=torch.bool)
    self._vx0 = torch.zeros(n, device=dev, dtype=torch.float32)
    self._dv = torch.zeros(n, 3, device=dev, dtype=torch.float32)
    self._tv = torch.ones(n, 3, device=dev, dtype=torch.float32)
    self._tau_v = torch.full((n, 3), 0.35, device=dev, dtype=torch.float32)
    self._v_sin = torch.zeros(n, device=dev, dtype=torch.float32)
    self._wv_sin = torch.zeros(n, device=dev, dtype=torch.float32)
    self._pv_sin = torch.zeros(n, device=dev, dtype=torch.float32)

    self._wz0 = torch.zeros(n, device=dev, dtype=torch.float32)
    self._dw = torch.zeros(n, 2, device=dev, dtype=torch.float32)
    self._tw = torch.ones(n, 2, device=dev, dtype=torch.float32)
    self._tau_w = torch.full((n, 2), 0.35, device=dev, dtype=torch.float32)
    self._w_sin = torch.zeros(n, device=dev, dtype=torch.float32)
    self._ww_sin = torch.zeros(n, device=dev, dtype=torch.float32)
    self._pw_sin = torch.zeros(n, device=dev, dtype=torch.float32)

    # Optional external base command table (verification/testing only).
    self._ext_vx: torch.Tensor | None = None
    self._ext_wz: torch.Tensor | None = None

    # Base command & deployable body-frame motion buffers.
    num_preview = len(cfg.preview_offsets_s)
    self.base_cmd_curr = torch.zeros(n, 2, device=dev, dtype=torch.float32)
    self.base_cmd_post = torch.zeros(n, 2, device=dev, dtype=torch.float32)
    self.future_base_cmd = torch.zeros(
      n, num_preview, 2, device=dev, dtype=torch.float32
    )
    self.base_vel_body = torch.zeros(n, 3, device=dev, dtype=torch.float32)
    self._prev_base_vel_body = torch.zeros(n, 3, device=dev, dtype=torch.float32)
    self.base_acc_body = torch.zeros(n, 3, device=dev, dtype=torch.float32)
    self._base_vel_initialized = torch.zeros(n, device=dev, dtype=torch.bool)

    super().__init__(cfg, env)

    # Additional mobile metrics logged to TensorBoard.
    self.metrics["base_vx_err_m_s"] = torch.zeros(n, device=dev)
    self.metrics["base_wz_err_rad_s"] = torch.zeros(n, device=dev)
    self.metrics["base_lat_slip_m_s"] = torch.zeros(n, device=dev)

  def set_external_mobile_reference(
    self,
    q_table: torch.Tensor,
    dq_table: torch.Tensor,
    vx_table: torch.Tensor,
    wz_table: torch.Tensor,
    dt: float = 0.002,
  ) -> None:
    """Override both 19-axis and base twist references (deterministic tests only)."""
    self.set_external_reference(q_table, dq_table, dt=dt)
    if vx_table.ndim != 1 or wz_table.ndim != 1 or len(vx_table) != len(q_table):
      raise ValueError("vx_table and wz_table must be 1D with same length as q_table")
    self._ext_vx = vx_table.to(device=self.device, dtype=torch.float32).contiguous()
    self._ext_wz = wz_table.to(device=self.device, dtype=torch.float32).contiguous()
    self._causal_mask[:] = False

  def clear_external_reference(self) -> None:
    super().clear_external_reference()
    self._ext_vx = None
    self._ext_wz = None

  def sample_base_cmd_at(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate body-frame base command ``(vx_cmd(t), wz_cmd(t))`` on GPU.

    Args:
      t: Query timestamps in seconds, shape ``(num_envs,)`` or ``(num_envs, K)``.

    Returns:
      ``(vx_cmd, wz_cmd)`` clamped to ``[-max_base_vx, max_base_vx]`` and
      ``[-max_base_wz, max_base_wz]``, shape matching ``t``.
    """
    squeeze_k = t.ndim == 1
    if squeeze_k:
      t_q = t.unsqueeze(-1)  # (N, 1)
    elif t.ndim == 2:
      t_q = t  # (N, K)
    else:
      raise ValueError(f"Expected t with ndim 1 or 2, got {t.shape}")

    if self._ext_vx is not None and self._ext_wz is not None:
      max_idx = self._ext_vx.shape[0] - 1
      idx = torch.round(t_q / self._ext_dt).long().clamp(0, max_idx)
      vx_out = torch.clamp(
        self._ext_vx[idx], -self.cfg.max_base_vx, self.cfg.max_base_vx
      )
      wz_out = torch.clamp(
        self._ext_wz[idx], -self.cfg.max_base_wz, self.cfg.max_base_wz
      )
      if squeeze_k:
        return vx_out.squeeze(1), wz_out.squeeze(1)
      return vx_out, wz_out

    t_b = t_q.clamp_min(0.0)  # (N, K)
    ramp_s = max(float(self.cfg.base_ramp_s), 1e-4)
    u = torch.clamp(t_b / ramp_s, 0.0, 1.0)
    w_ramp = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))

    # Smooth tanh step pulses for sharp acceleration / emergency braking / reversals.
    # (N, K, 1) - (N, 1, 3) -> (N, K, 3)
    sig_v = 0.5 * (
      1.0
      + torch.tanh(
        (t_b.unsqueeze(-1) - self._tv.unsqueeze(1)) / self._tau_v.unsqueeze(1)
      )
    )
    vx_raw = (
      self._vx0.unsqueeze(1)
      + torch.sum(self._dv.unsqueeze(1) * sig_v, dim=-1)
      + self._v_sin.unsqueeze(1)
      * torch.sin(self._wv_sin.unsqueeze(1) * t_b + self._pv_sin.unsqueeze(1))
    )
    vx_out = torch.clamp(
      w_ramp * vx_raw, -float(self.cfg.max_base_vx), float(self.cfg.max_base_vx)
    )

    sig_w = 0.5 * (
      1.0
      + torch.tanh(
        (t_b.unsqueeze(-1) - self._tw.unsqueeze(1)) / self._tau_w.unsqueeze(1)
      )
    )
    wz_raw = (
      self._wz0.unsqueeze(1)
      + torch.sum(self._dw.unsqueeze(1) * sig_w, dim=-1)
      + self._w_sin.unsqueeze(1)
      * torch.sin(self._ww_sin.unsqueeze(1) * t_b + self._pw_sin.unsqueeze(1))
    )
    wz_out = torch.clamp(
      w_ramp * wz_raw, -float(self.cfg.max_base_wz), float(self.cfg.max_base_wz)
    )

    if squeeze_k:
      return vx_out.squeeze(1), wz_out.squeeze(1)
    return vx_out, wz_out

  def _read_base_vel_body(self) -> torch.Tensor:
    """Read current body-frame planar velocity ``[vx_b, vy_b, wz_b]`` from sim."""
    base_pos = self.robot.data.joint_pos[:, self.base_joint_ids]
    base_vel = self.robot.data.joint_vel[:, self.base_joint_ids]
    return world_to_body_planar_vel_torch(
      yaw=base_pos[:, 2],
      vx_world=base_vel[:, 0],
      vy_world=base_vel[:, 1],
      wz=base_vel[:, 2],
    )

  def _update_metrics(self) -> None:
    super()._update_metrics()
    v_body = self._read_base_vel_body()
    dt = max(float(self._last_dt), float(self._env.step_dt), 1e-4)
    prev = torch.where(
      self._base_vel_initialized.unsqueeze(-1), self._prev_base_vel_body, v_body
    )
    acc = torch.clamp((v_body - prev) / dt, -5.0, 5.0)
    # Zero acceleration cleanly on freshly reset envs.
    acc = torch.where(self._just_reset.unsqueeze(-1), torch.zeros_like(acc), acc)
    self.base_vel_body[:] = v_body
    self.base_acc_body[:] = acc
    self._prev_base_vel_body[:] = v_body
    self._base_vel_initialized[:] = True

    cmd_target = torch.where(
      self._just_reset.unsqueeze(-1), self.base_cmd_curr, self.base_cmd_post
    )
    self.metrics["base_vx_err_m_s"] = torch.abs(cmd_target[:, 0] - v_body[:, 0])
    self.metrics["base_wz_err_rad_s"] = torch.abs(cmd_target[:, 1] - v_body[:, 2])
    # Ideal differential drive lateral velocity at base_link is +drive_axle_x * wz.
    expected_vy = DRIVE_AXLE_TO_BASE_LINK_X_M * v_body[:, 2]
    self.metrics["base_lat_slip_m_s"] = torch.abs(v_body[:, 1] - expected_vy)

  def _sample_base_profiles(self, env_ids: torch.Tensor) -> None:
    """Sample physically feasible GPU mobile-base command profiles for ``env_ids``."""
    m = len(env_ids)
    dev = self.device
    p0, p1, p2, p3 = self.base_regime_probs
    p_tot = max(p0 + p1 + p2 + p3, 1e-8)
    probs = torch.tensor(
      [p0 / p_tot, p1 / p_tot, p2 / p_tot, p3 / p_tot], device=dev, dtype=torch.float32
    )
    regimes = torch.multinomial(probs, num_samples=m, replacement=True)
    self.base_regime_id[env_ids] = regimes

    v_scale = max(float(self.base_vel_scale), 0.0)
    a_scale = max(float(self.base_acc_scale), 0.20)
    vx_lim = float(self.cfg.max_base_vx) * v_scale
    wz_lim = float(self.cfg.max_base_wz) * v_scale
    ep_s = max(float(self.cfg.horizon_s) - 0.5, 4.0)

    # Start clean.
    vx0 = torch.zeros(m, device=dev)
    dv = torch.zeros(m, 3, device=dev)
    tv = torch.full((m, 3), ep_s + 5.0, device=dev)
    tau_v = torch.full((m, 3), 0.35, device=dev)
    v_sin = torch.zeros(m, device=dev)
    wv_sin = torch.zeros(m, device=dev)
    pv_sin = torch.zeros(m, device=dev)

    wz0 = torch.zeros(m, device=dev)
    dw = torch.zeros(m, 2, device=dev)
    tw = torch.full((m, 2), ep_s + 5.0, device=dev)
    tau_w = torch.full((m, 2), 0.35, device=dev)
    w_sin = torch.zeros(m, device=dev)
    ww_sin = torch.zeros(m, device=dev)
    pw_sin = torch.zeros(m, device=dev)

    # Regime 1: straight_braking (sharp acceleration, cruise, emergency stop, reversal).
    is_brake = regimes == 1
    if torch.any(is_brake):
      idx = torch.nonzero(is_brake, as_tuple=False).squeeze(-1)
      k = len(idx)
      s0 = torch.where(torch.rand(k, device=dev) < 0.5, 1.0, -1.0)
      v_hi = vx_lim * (0.35 + 0.65 * torch.rand(k, device=dev))
      # 4 piecewise targets: 0 -> v1 -> v2 (stop or reverse) -> v3 -> 0
      v1 = s0 * v_hi
      do_reverse = torch.rand(k, device=dev) < 0.55
      v2 = torch.where(
        do_reverse,
        -s0 * vx_lim * (0.35 + 0.65 * torch.rand(k, device=dev)),
        torch.zeros_like(v1),
      )
      v3 = torch.where(
        torch.rand(k, device=dev) < 0.50,
        s0 * vx_lim * (0.30 + 0.60 * torch.rand(k, device=dev)),
        torch.zeros_like(v1),
      )
      vx0[idx] = v1
      dv[idx, 0] = v2 - v1
      dv[idx, 1] = v3 - v2
      dv[idx, 2] = -v3
      # Transition timestamps well-spaced inside [1.2, ep_s - 1.2].
      t1 = 1.3 + torch.rand(k, device=dev) * 1.6
      t2 = t1 + 1.6 + torch.rand(k, device=dev) * 1.8
      t3 = torch.clamp(t2 + 1.5 + torch.rand(k, device=dev) * 1.5, max=ep_s - 0.8)
      tv[idx] = torch.stack((t1, t2, t3), dim=-1)
      # Transition time constants sized so peak accel <= ~1.35 * a_scale m/s^2.
      # For tanh step of height dv, max|dv/dt| = |dv| / (2*tau).
      a_max_lin = 1.35 * a_scale
      tau_min = torch.abs(dv[idx]) / (2.0 * max(a_max_lin, 0.25))
      tau_rand = (0.18 + 0.35 * torch.rand(k, 3, device=dev)) / max(a_scale, 0.3)
      tau_v[idx] = torch.maximum(tau_min, tau_rand).clamp(0.16, 0.90)

    # Regime 2: yaw_turn (in-place and low-speed turns + reversals).
    is_yaw = regimes == 2
    if torch.any(is_yaw):
      idx = torch.nonzero(is_yaw, as_tuple=False).squeeze(-1)
      k = len(idx)
      s0 = torch.where(torch.rand(k, device=dev) < 0.5, 1.0, -1.0)
      # Cover both unsaturated (0.10-0.24) and torque-limited (0.25-0.50) yaw rates.
      w_hi = wz_lim * (0.25 + 0.75 * torch.rand(k, device=dev))
      w1 = s0 * w_hi
      w2 = -s0 * wz_lim * (0.25 + 0.75 * torch.rand(k, device=dev))
      wz0[idx] = w1
      dw[idx, 0] = w2 - w1
      dw[idx, 1] = -w2
      tw1 = 1.8 + torch.rand(k, device=dev) * 2.2
      tw2 = torch.clamp(tw1 + 2.0 + torch.rand(k, device=dev) * 2.2, max=ep_s - 0.8)
      tw[idx] = torch.stack((tw1, tw2), dim=-1)
      a_max_yaw = 1.25 * a_scale
      tau_w_min = torch.abs(dw[idx]) / (2.0 * max(a_max_yaw, 0.25))
      tau_w_rand = (0.20 + 0.30 * torch.rand(k, 2, device=dev)) / max(a_scale, 0.3)
      tau_w[idx] = torch.maximum(tau_w_min, tau_w_rand).clamp(0.18, 0.90)
      # Optional mild sinusoidal yaw modulation on 40% of yaw episodes.
      use_sin = torch.rand(k, device=dev) < 0.40
      w_sin[idx] = torch.where(
        use_sin, wz_lim * (0.20 + 0.35 * torch.rand(k, device=dev)), torch.zeros(k, device=dev)
      )
      ww_sin[idx] = 2.0 * math.pi * (0.18 + 0.32 * torch.rand(k, device=dev))
      pw_sin[idx] = torch.rand(k, device=dev) * (2.0 * math.pi)
      # 25% of yaw episodes include gentle forward/backward creep.
      has_creep = torch.rand(k, device=dev) < 0.25
      vx0[idx] = torch.where(
        has_creep,
        (torch.rand(k, device=dev) * 2.0 - 1.0) * (0.25 * vx_lim),
        torch.zeros(k, device=dev),
      )

    # Regime 3: s_curve (simultaneous variable-speed translation + turning + braking).
    is_curve = regimes == 3
    if torch.any(is_curve):
      idx = torch.nonzero(is_curve, as_tuple=False).squeeze(-1)
      k = len(idx)
      s0 = torch.where(torch.rand(k, device=dev) < 0.5, 1.0, -1.0)
      v_base = s0 * vx_lim * (0.25 + 0.55 * torch.rand(k, device=dev))
      vx0[idx] = v_base
      v_sin[idx] = vx_lim * (0.15 + 0.35 * torch.rand(k, device=dev))
      wv_sin[idx] = 2.0 * math.pi * (0.12 + 0.28 * torch.rand(k, device=dev))
      pv_sin[idx] = torch.rand(k, device=dev) * (2.0 * math.pi)
      # Mid-curve braking / speed-step disturbance on 60% of s-curve episodes.
      do_mid_brake = torch.rand(k, device=dev) < 0.60
      dv_mid = torch.where(
        do_mid_brake, -v_base * (0.7 + 0.8 * torch.rand(k, device=dev)), torch.zeros(k, device=dev)
      )
      dv[idx, 0] = dv_mid
      dv[idx, 1] = -0.6 * dv_mid
      t1 = 2.0 + torch.rand(k, device=dev) * 2.5
      t2 = torch.clamp(t1 + 1.8 + torch.rand(k, device=dev) * 2.0, max=ep_s - 0.8)
      tv[idx] = torch.stack((t1, t2, torch.full_like(t1, ep_s + 5.0)), dim=-1)
      a_max_lin = 1.25 * a_scale
      tau_min = torch.abs(dv[idx]) / (2.0 * max(a_max_lin, 0.25))
      tau_v[idx] = torch.maximum(tau_min, torch.full_like(tau_min, 0.25)).clamp(
        0.18, 0.90
      )
      # Simultaneous S-curve yaw wave.
      w_sin[idx] = wz_lim * (0.35 + 0.65 * torch.rand(k, device=dev))
      ww_sin[idx] = 2.0 * math.pi * (0.15 + 0.35 * torch.rand(k, device=dev))
      pw_sin[idx] = torch.rand(k, device=dev) * (2.0 * math.pi)
      wz0[idx] = (torch.rand(k, device=dev) * 2.0 - 1.0) * (0.25 * wz_lim)

    self._vx0[env_ids] = vx0
    self._dv[env_ids] = dv
    self._tv[env_ids] = tv
    self._tau_v[env_ids] = tau_v
    self._v_sin[env_ids] = v_sin
    self._wv_sin[env_ids] = wv_sin
    self._pv_sin[env_ids] = pv_sin

    self._wz0[env_ids] = wz0
    self._dw[env_ids] = dw
    self._tw[env_ids] = tw
    self._tau_w[env_ids] = tau_w
    self._w_sin[env_ids] = w_sin
    self._ww_sin[env_ids] = ww_sin
    self._pw_sin[env_ids] = pw_sin

    if float(self.cfg.causal_preview_prob) > 0.0:
      self._causal_mask[env_ids] = torch.rand(m, device=dev) < float(
        self.cfg.causal_preview_prob
      )
    else:
      self._causal_mask[env_ids] = False

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    m = len(env_ids)
    if m == 0:
      return
    is_reset = self.command_counter[env_ids] == 0

    if self._ext_vx is None or self._ext_wz is None:
      self._sample_base_profiles(env_ids)

    super()._resample_command(env_ids)

    # Reset planar chassis & wheel states cleanly on episode reset.
    if torch.any(is_reset):
      rst_ids = env_ids[is_reset]
      zeros_chassis = torch.zeros(
        len(rst_ids), len(self._all_chassis_ids), device=self.device, dtype=torch.float32
      )
      self.robot.write_joint_state_to_sim(
        position=zeros_chassis,
        velocity=zeros_chassis,
        joint_ids=self._all_chassis_ids,
        env_ids=rst_ids,
      )
      self.base_vel_body[rst_ids] = 0.0
      self._prev_base_vel_body[rst_ids] = 0.0
      self.base_acc_body[rst_ids] = 0.0
      self._base_vel_initialized[rst_ids] = False
      # Refresh base command buffers at t=0 for reset envs.
      vx0, wz0 = self.sample_base_cmd_at(self.traj_time)
      self.base_cmd_curr[rst_ids, 0] = vx0[rst_ids]
      self.base_cmd_curr[rst_ids, 1] = wz0[rst_ids]

  def _refresh_buffers_for_all(self) -> None:
    super()._refresh_buffers_for_all()
    vx_now, wz_now = self.sample_base_cmd_at(self.traj_time)
    self.base_cmd_curr[:, 0] = vx_now
    self.base_cmd_curr[:, 1] = wz_now

    t_fut = self.traj_time.unsqueeze(-1) + self.preview_offsets.unsqueeze(0)
    fvx, fwz = self.sample_base_cmd_at(t_fut)
    fut = torch.stack((fvx, fwz), dim=-1)  # (N, K, 2)
    if torch.any(self._causal_mask):
      const_fut = self.base_cmd_curr.unsqueeze(1).expand_as(fut)
      fut = torch.where(self._causal_mask[:, None, None], const_fut, fut)
    self.future_base_cmd[:] = fut

    t_post = self.traj_time + float(self._env.step_dt)
    vx_post, wz_post = self.sample_base_cmd_at(t_post)
    self.base_cmd_post[:, 0] = vx_post
    self.base_cmd_post[:, 1] = wz_post
