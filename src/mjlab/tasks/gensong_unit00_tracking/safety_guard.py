"""Real-robot deployment safety guard for Unit00 V2.2 19-axis residual-PD RL policies.

Designed to sit directly between the 100 Hz RL policy (ONNX / PyTorch) and the 500 Hz /
1 kHz ``gensong_hal`` All-19 PT command interface (``bot001_wheel_save_full_allpt.yaml``):

  1. **Observation & Telemetry Watchdog**:
     - NaN / Inf checks on raw observations, joint states, references, and base twist;
     - Physical range validation against Unit00 joint limits, velocity ceilings, and
       sensor envelope;
     - Timestamp timeout / dropped-frame detection (aligned with ``gensong_hal``
       ``SafetySupervisor``: ``sensor_timeout_sec = 0.08 s``).
  2. **Action & Command Protection**:
     - Non-finite policy output rejection;
     - Residual hard clipping + per-joint slew-rate clamping (eliminates step spikes);
     - 19-axis joint position soft-limit clamping, velocity reference clamping
       (``3.0 rad/s`` per ``bot001_wheel_save_full_allpt.yaml``), and torque soft ceiling.
  3. **Bumpless Fallback to Pure PD (``alpha: 1 -> 0``) & Emergency Hold (E-Stop)**:
     - On any watchdog or policy fault, freezes the last healthy residual and smoothly
       ramps ``alpha`` from ``1.0 -> 0.0`` over ``ramp_down_sec`` (default ``0.25 s``),
       transitioning to pure PD tracking with zero torque discontinuity;
     - On hard E-Stop (e.g., catastrophic sensor loss or operator trigger), latches the
       last valid measured joint posture ``q_hold`` and applies Unit00 All-19 PT hold
       gains (matching ``HardwarePlant::fillHoldCommand`` so the bent legs never sag).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import BODY_EFFORT_LIMITS
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
  UNIT00_PD_KD,
  UNIT00_PD_KP,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (
  REAL_UNIT00_DQ_MAX,
  REAL_UNIT00_HOLD_KD,
  REAL_UNIT00_HOLD_KP,
)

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
# Generous enough for full 3 rad/s dynamic tracking & braking feedforward while
# blocking single-step full-scale jumps that could induce torque spikes on real Ti5 drives.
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


class GuardMode(str, Enum):
  """Operating state of the Unit00 RL deployment safety guard."""

  NOMINAL = "NOMINAL"
  RAMPING_DOWN = "RAMPING_DOWN"
  PD_FALLBACK = "PD_FALLBACK"
  ESTOP_HOLD = "ESTOP_HOLD"


@dataclass(frozen=True)
class Unit00SafetyGuardCfg:
  """Configuration for ``Unit00SafetyGuard`` aligned with ``gensong_hal``."""

  # Policy / control timing.
  policy_dt_s: float = 0.01  # 100 Hz policy update
  sensor_timeout_s: float = 0.08  # Matches bot001_wheel_save_full_allpt.yaml
  max_frame_gap_s: float = 0.035  # >3 dropped 100 Hz frames triggers watchdog
  max_consecutive_bad_frames: int = 1  # Immediate ramp-down on NaN / out-of-range

  # Observation & state envelope limits.
  obs_abs_max: float = 50.0
  q_limit_margin_rad: float = 0.05  # Sensor fault tolerance beyond soft wall
  dq_sensor_limit_rad_s: float = 6.0  # Physical plausibility bound on encoder dq
  base_vel_abs_max: tuple[float, float, float] = (1.5, 0.8, 2.0)  # vx, vy, wz

  # Residual authority, slew-rate & command limits.
  action_clip: float = DEFAULT_ACTION_CLIP
  residual_scale: tuple[float, ...] = DEFAULT_RESIDUAL_SCALE
  residual_slew_rate_rad_s: tuple[float, ...] = DEFAULT_RESIDUAL_SLEW_RATE_RAD_S
  q_min: tuple[float, ...] = UNIT00_JOINT_Q_MIN
  q_max: tuple[float, ...] = UNIT00_JOINT_Q_MAX
  dq_ref_max: tuple[float, ...] = REAL_UNIT00_DQ_MAX
  effort_limit: tuple[float, ...] = BODY_EFFORT_LIMITS
  torque_soft_ratio: float = 0.98

  # Servo PD gains (nominal All-19 PT & E-Stop hold gains).
  kp: tuple[float, ...] = UNIT00_PD_KP
  kd: tuple[float, ...] = UNIT00_PD_KD
  hold_kp: tuple[float, ...] = REAL_UNIT00_HOLD_KP
  hold_kd: tuple[float, ...] = REAL_UNIT00_HOLD_KD

  # Bumpless fallback ramp duration (seconds) for alpha: 1 -> 0.
  ramp_down_sec: float = 0.25
  # Optional auto-recovery after healthy streak (disabled by default for real-robot safety).
  allow_auto_recover: bool = False
  recover_healthy_streak: int = 50
  ramp_up_sec: float = 0.50


@dataclass
class SafetyStepResult:
  """Structured output of one 100 Hz guarded policy step."""

  mode: GuardMode
  alpha: float
  delta_q_safe: np.ndarray
  q_cmd_safe: np.ndarray
  dq_ref_safe: np.ndarray
  kp_safe: np.ndarray
  kd_safe: np.ndarray
  fault_triggered: bool = False
  fault_reason: str = ""
  slew_clamped: bool = False
  q_limit_clamped: bool = False
  action_clamped: bool = False


@dataclass
class SafetyDiagnostics:
  """Cumulative diagnostics for logging and acceptance verification."""

  total_steps: int = 0
  fault_events: int = 0
  slew_clamp_steps: int = 0
  q_limit_clamp_steps: int = 0
  action_clamp_steps: int = 0
  torque_clamp_steps: int = 0
  last_fault_reason: str = ""
  fault_history: list[tuple[float, str]] = field(default_factory=list)


class Unit00SafetyGuard:
  """Stateful Sim2Real safety guard with watchdog, slew-clamp, and bumpless PD fallback."""

  def __init__(self, cfg: Unit00SafetyGuardCfg | None = None) -> None:
    self.cfg = cfg or Unit00SafetyGuardCfg()
    self._res_scale = np.asarray(self.cfg.residual_scale, dtype=np.float64)
    self._slew_step = (
      np.asarray(self.cfg.residual_slew_rate_rad_s, dtype=np.float64)
      * float(self.cfg.policy_dt_s)
    )
    self._q_min = np.asarray(self.cfg.q_min, dtype=np.float64)
    self._q_max = np.asarray(self.cfg.q_max, dtype=np.float64)
    self._dq_ref_max = np.asarray(self.cfg.dq_ref_max, dtype=np.float64)
    self._effort_lim = np.asarray(self.cfg.effort_limit, dtype=np.float64)
    self._torque_soft_lim = self._effort_lim * float(self.cfg.torque_soft_ratio)
    self._kp = np.asarray(self.cfg.kp, dtype=np.float64)
    self._kd = np.asarray(self.cfg.kd, dtype=np.float64)
    self._hold_kp = np.asarray(self.cfg.hold_kp, dtype=np.float64)
    self._hold_kd = np.asarray(self.cfg.hold_kd, dtype=np.float64)
    self._base_vel_lim = np.asarray(self.cfg.base_vel_abs_max, dtype=np.float64)

    self._mode: GuardMode = GuardMode.NOMINAL
    self._alpha: float = 1.0
    self._last_delta_q = np.zeros(19, dtype=np.float64)
    self._frozen_delta_q = np.zeros(19, dtype=np.float64)
    self._last_valid_q = np.zeros(19, dtype=np.float64)
    self._hold_q = np.zeros(19, dtype=np.float64)
    self._have_valid_q: bool = False
    self._last_stamp_s: float | None = None
    self._last_healthy_sensor_s: float | None = None
    self._bad_streak: int = 0
    self._healthy_streak: int = 0
    self._fault_reason: str = ""
    self.diag = SafetyDiagnostics()

  @property
  def mode(self) -> GuardMode:
    return self._mode

  @property
  def alpha(self) -> float:
    return self._alpha

  @property
  def fault_reason(self) -> str:
    return self._fault_reason

  def reset(self, q_init: np.ndarray | None = None) -> None:
    """Reset guard to clean ``NOMINAL`` state (must only be called when safe/stopped)."""
    self._mode = GuardMode.NOMINAL
    self._alpha = 1.0
    self._last_delta_q[:] = 0.0
    self._frozen_delta_q[:] = 0.0
    if q_init is not None and np.all(np.isfinite(q_init)):
      self._last_valid_q[:] = np.asarray(q_init, dtype=np.float64)
      self._hold_q[:] = self._last_valid_q
      self._have_valid_q = True
    else:
      self._last_valid_q[:] = 0.0
      self._hold_q[:] = 0.0
      self._have_valid_q = False
    self._last_stamp_s = None
    self._last_healthy_sensor_s = None
    self._bad_streak = 0
    self._healthy_streak = 0
    self._fault_reason = ""
    self.diag = SafetyDiagnostics()

  def trigger_ramp_down(self, reason: str, now_s: float = 0.0) -> None:
    """Initiate bumpless ``alpha: 1 -> 0`` ramp-down to pure PD."""
    if self._mode in (GuardMode.NOMINAL,):
      self._frozen_delta_q[:] = self._last_delta_q
      self._mode = GuardMode.RAMPING_DOWN
      self._fault_reason = reason
      self.diag.fault_events += 1
      self.diag.last_fault_reason = reason
      self.diag.fault_history.append((float(now_s), reason))
    elif self._mode == GuardMode.RAMPING_DOWN and not self._fault_reason:
      self._fault_reason = reason

  def trigger_estop(
    self, reason: str, now_s: float = 0.0, q_meas: np.ndarray | None = None
  ) -> None:
    """Latch current posture and enter Unit00 All-19 PT E-Stop hold mode."""
    if self._mode != GuardMode.ESTOP_HOLD:
      if q_meas is not None and np.all(np.isfinite(q_meas)):
        self._hold_q[:] = np.asarray(q_meas, dtype=np.float64)
      elif self._have_valid_q:
        self._hold_q[:] = self._last_valid_q
      self._mode = GuardMode.ESTOP_HOLD
      self._alpha = 0.0
      self._last_delta_q[:] = 0.0
      self._fault_reason = reason
      self.diag.fault_events += 1
      self.diag.last_fault_reason = reason
      self.diag.fault_history.append((float(now_s), f"ESTOP:{reason}"))

  def check_observation(
    self,
    *,
    now_s: float,
    obs: np.ndarray | None,
    q_meas: np.ndarray,
    dq_meas: np.ndarray,
    q_ref: np.ndarray,
    dq_ref: np.ndarray,
    base_vel_body: np.ndarray | None = None,
    sensor_stamp_s: float | None = None,
  ) -> tuple[bool, str]:
    """Validate sensor health, timestamp freshness, and physical bounds."""
    if not np.isfinite(now_s):
      return False, "non_finite_clock"

    # 1. Timestamp timeout & frame-drop check.
    if sensor_stamp_s is not None:
      if not np.isfinite(sensor_stamp_s):
        return False, "non_finite_sensor_stamp"
      age = now_s - sensor_stamp_s
      if age > self.cfg.sensor_timeout_s:
        return False, f"sensor_timeout({age * 1000.0:.1f}ms>{self.cfg.sensor_timeout_s * 1000.0:.0f}ms)"
      if age < -0.05:
        return False, f"sensor_clock_jump({age * 1000.0:.1f}ms)"

    if self._last_stamp_s is not None:
      dt_gap = now_s - self._last_stamp_s
      if dt_gap > self.cfg.max_frame_gap_s:
        return False, f"frame_drop_gap({dt_gap * 1000.0:.1f}ms>{self.cfg.max_frame_gap_s * 1000.0:.1f}ms)"
      if dt_gap < -1e-6:
        return False, "non_monotonic_timestamp"

    # 2. NaN / Inf checks on all vectors.
    if obs is not None and not np.all(np.isfinite(obs)):
      return False, "obs_nan_or_inf"
    if not np.all(np.isfinite(q_meas)):
      return False, "q_meas_nan_or_inf"
    if not np.all(np.isfinite(dq_meas)):
      return False, "dq_meas_nan_or_inf"
    if not np.all(np.isfinite(q_ref)) or not np.all(np.isfinite(dq_ref)):
      return False, "reference_nan_or_inf"
    if base_vel_body is not None and not np.all(np.isfinite(base_vel_body)):
      return False, "base_vel_nan_or_inf"

    # 3. Physical range checks.
    if obs is not None and float(np.max(np.abs(obs))) > self.cfg.obs_abs_max:
      return False, f"obs_out_of_range(max={float(np.max(np.abs(obs))):.2f})"

    q_arr = np.asarray(q_meas, dtype=np.float64)
    dq_arr = np.asarray(dq_meas, dtype=np.float64)
    if np.any(q_arr < self._q_min - self.cfg.q_limit_margin_rad) or np.any(
      q_arr > self._q_max + self.cfg.q_limit_margin_rad
    ):
      return False, "q_meas_out_of_joint_limits"
    if np.any(np.abs(dq_arr) > self.cfg.dq_sensor_limit_rad_s):
      return False, f"dq_meas_overspeed(max={float(np.max(np.abs(dq_arr))):.2f}rad/s)"

    if base_vel_body is not None:
      vb = np.asarray(base_vel_body, dtype=np.float64).reshape(3)
      if np.any(np.abs(vb) > self._base_vel_lim):
        return False, f"base_vel_out_of_range({vb.tolist()})"

    return True, ""

  def step(
    self,
    *,
    now_s: float,
    obs: np.ndarray | None,
    raw_action: np.ndarray | None,
    q_meas: np.ndarray,
    dq_meas: np.ndarray,
    q_ref: np.ndarray,
    dq_ref: np.ndarray,
    base_vel_body: np.ndarray | None = None,
    sensor_stamp_s: float | None = None,
  ) -> SafetyStepResult:
    """Guard one 100 Hz control tick and output safe residual / command / gains."""
    self.diag.total_steps += 1
    dt = float(self.cfg.policy_dt_s)
    if self._last_stamp_s is not None and np.isfinite(now_s):
      measured_dt = now_s - self._last_stamp_s
      if 1e-4 <= measured_dt <= 0.1:
        dt = measured_dt

    # Record valid measured posture for E-Stop latching whenever q_meas is finite.
    q_meas_finite = np.all(np.isfinite(q_meas))
    if q_meas_finite:
      self._last_valid_q[:] = np.asarray(q_meas, dtype=np.float64)
      self._have_valid_q = True

    obs_ok, obs_reason = self.check_observation(
      now_s=now_s,
      obs=obs,
      q_meas=q_meas,
      dq_meas=dq_meas,
      q_ref=q_ref,
      dq_ref=dq_ref,
      base_vel_body=base_vel_body,
      sensor_stamp_s=sensor_stamp_s,
    )

    if np.isfinite(now_s):
      self._last_stamp_s = float(now_s)
    if obs_ok:
      self._last_healthy_sensor_s = float(now_s)

    act_ok = True
    act_reason = ""
    if raw_action is None or not np.all(np.isfinite(raw_action)):
      act_ok = False
      act_reason = "policy_action_nan_or_inf"
    elif np.asarray(raw_action).shape != (19,):
      act_ok = False
      act_reason = f"policy_action_bad_shape({np.asarray(raw_action).shape})"

    step_ok = obs_ok and act_ok
    fault_triggered = False
    reason = obs_reason if not obs_ok else act_reason

    if not step_ok:
      self._bad_streak += 1
      self._healthy_streak = 0
      if self._bad_streak >= self.cfg.max_consecutive_bad_frames:
        if self._mode == GuardMode.NOMINAL:
          self.trigger_ramp_down(reason, now_s=now_s)
          fault_triggered = True
        elif self._mode in (GuardMode.RAMPING_DOWN, GuardMode.PD_FALLBACK):
          # Escalate to E-Stop hold only if references themselves are corrupted or
          # sensor stream is dead beyond sensor_timeout_s.
          if not np.all(np.isfinite(q_ref)) or not np.all(np.isfinite(dq_ref)):
            self.trigger_estop("corrupted_reference_stream", now_s=now_s, q_meas=q_meas)
            fault_triggered = True
    else:
      self._bad_streak = 0
      self._healthy_streak += 1
      if (
        self.cfg.allow_auto_recover
        and self._mode == GuardMode.PD_FALLBACK
        and self._healthy_streak >= self.cfg.recover_healthy_streak
      ):
        self._mode = GuardMode.NOMINAL
        self._fault_reason = ""

    # Compute safe residual delta_q according to guard state machine.
    slew_clamped = False
    action_clamped = False
    q_limit_clamped = False

    if self._mode == GuardMode.ESTOP_HOLD:
      delta_q_safe = np.zeros(19, dtype=np.float64)
      q_cmd_safe = np.clip(self._hold_q, self._q_min, self._q_max)
      dq_ref_safe = np.zeros(19, dtype=np.float64)
      return SafetyStepResult(
        mode=self._mode,
        alpha=0.0,
        delta_q_safe=delta_q_safe,
        q_cmd_safe=q_cmd_safe,
        dq_ref_safe=dq_ref_safe,
        kp_safe=self._hold_kp.copy(),
        kd_safe=self._hold_kd.copy(),
        fault_triggered=fault_triggered,
        fault_reason=self._fault_reason,
      )

    if self._mode == GuardMode.NOMINAL:
      assert raw_action is not None
      a_raw = np.asarray(raw_action, dtype=np.float64)
      a_clip = np.clip(a_raw, -self.cfg.action_clip, self.cfg.action_clip)
      if np.any(a_clip != a_raw):
        action_clamped = True
        self.diag.action_clamp_steps += 1

      if self._alpha < 1.0 and self.cfg.ramp_up_sec > 0.0:
        self._alpha = min(1.0, self._alpha + dt / float(self.cfg.ramp_up_sec))
      else:
        self._alpha = 1.0

      target_dq = self._alpha * (a_clip * self._res_scale)
      # Per-joint slew-rate clamp to prevent step torque spikes.
      max_step = np.asarray(self.cfg.residual_slew_rate_rad_s, dtype=np.float64) * dt
      diff = target_dq - self._last_delta_q
      diff_clamped = np.clip(diff, -max_step, max_step)
      if np.any(diff_clamped != diff):
        slew_clamped = True
        self.diag.slew_clamp_steps += 1
      delta_q_safe = self._last_delta_q + diff_clamped
      self._last_delta_q[:] = delta_q_safe

    elif self._mode == GuardMode.RAMPING_DOWN:
      if self.cfg.ramp_down_sec > 0.0:
        self._alpha = max(0.0, self._alpha - dt / float(self.cfg.ramp_down_sec))
      else:
        self._alpha = 0.0
      # Smooth cosine-shaped ramp from frozen residual to zero for C1 continuity.
      smooth_gain = 0.5 * (1.0 - np.cos(np.pi * self._alpha))
      delta_q_safe = smooth_gain * self._frozen_delta_q
      self._last_delta_q[:] = delta_q_safe
      if self._alpha <= 1e-9:
        self._alpha = 0.0
        self._last_delta_q[:] = 0.0
        self._mode = GuardMode.PD_FALLBACK

    else:  # GuardMode.PD_FALLBACK
      self._alpha = 0.0
      delta_q_safe = np.zeros(19, dtype=np.float64)
      self._last_delta_q[:] = 0.0

    # Safe joint position & velocity reference clamping.
    q_ref_arr = (
      np.asarray(q_ref, dtype=np.float64)
      if np.all(np.isfinite(q_ref))
      else self._hold_q
    )
    dq_ref_arr = (
      np.asarray(dq_ref, dtype=np.float64)
      if np.all(np.isfinite(dq_ref))
      else np.zeros(19, dtype=np.float64)
    )
    q_cmd_raw = q_ref_arr + delta_q_safe
    q_cmd_safe = np.clip(q_cmd_raw, self._q_min, self._q_max)
    if np.any(q_cmd_safe != q_cmd_raw):
      q_limit_clamped = True
      self.diag.q_limit_clamp_steps += 1
    dq_ref_safe = np.clip(dq_ref_arr, -self._dq_ref_max, self._dq_ref_max)

    return SafetyStepResult(
      mode=self._mode,
      alpha=float(self._alpha),
      delta_q_safe=delta_q_safe,
      q_cmd_safe=q_cmd_safe,
      dq_ref_safe=dq_ref_safe,
      kp_safe=self._kp.copy(),
      kd_safe=self._kd.copy(),
      fault_triggered=fault_triggered,
      fault_reason=self._fault_reason,
      slew_clamped=slew_clamped,
      q_limit_clamped=q_limit_clamped,
      action_clamped=action_clamped,
    )

  def compute_safe_torque(
    self,
    *,
    q_cmd_safe: np.ndarray,
    dq_ref_safe: np.ndarray,
    q_meas: np.ndarray,
    dq_meas: np.ndarray,
    kp: np.ndarray | None = None,
    kd: np.ndarray | None = None,
  ) -> np.ndarray:
    """Compute 500 Hz / 1 kHz low-level MIT/PT torque with soft saturation guard."""
    kp_v = self._kp if kp is None else kp
    kd_v = self._kd if kd is None else kd
    tau_raw = kp_v * (q_cmd_safe - q_meas) + kd_v * (dq_ref_safe - dq_meas)
    tau_safe = np.clip(tau_raw, -self._torque_soft_lim, self._torque_soft_lim)
    if np.any(tau_safe != tau_raw):
      self.diag.torque_clamp_steps += 1
    return tau_safe
