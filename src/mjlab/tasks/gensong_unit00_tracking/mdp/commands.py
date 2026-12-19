"""Pure-GPU analytical 19-axis reference trajectory generator for Unit00 tracking."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import BODY_JOINTS
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.gensong_unit00_tracking.kinematics import (
  Unit00FlangeKinematics,
  quat_geodesic_angle,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

DEFAULT_PREVIEW_OFFSETS_S: tuple[float, ...] = (0.02, 0.04, 0.08, 0.16)

# Safe per-joint relative motion amplitudes (fraction of joint half-span) so torso
# motions stay physically reasonable while arms and wrists span rich dexterous arcs.
_DEFAULT_JOINT_AMP_WEIGHTS: tuple[float, ...] = (
  # ankle, knee, hip_pitch, hip_roll, waist
  0.18,
  0.14,
  0.14,
  0.70,
  0.35,
  # left arm: shoulder_pitch, roll, yaw, elbow, wrist_roll, yaw, pitch
  0.35,
  0.55,
  0.35,
  0.50,
  0.55,
  0.55,
  0.55,
  # right arm: shoulder_pitch, roll, yaw, elbow, wrist_roll, yaw, pitch
  0.35,
  0.55,
  0.35,
  0.50,
  0.55,
  0.55,
  0.55,
)


@dataclass(kw_only=True)
class Unit00TrackingCommandCfg(CommandTermCfg):
  """Configuration for GPU-vectorized 19-DoF whole-body tracking trajectories.

  Supports three curriculum stages without ever referencing held-out P2 traces:
    - Stage 1 (``static``): Static posture hold (zero + random feasible postures).
    - Stage 2a (``single``): Single-axis smooth motion on 1 randomly chosen joint.
    - Stage 2b (``multi``): Whole-body multi-joint coupled chirp / multi-harmonic.
  """

  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (100.0, 100.0)
  preview_offsets_s: tuple[float, ...] = DEFAULT_PREVIEW_OFFSETS_S

  # Curriculum stage mixture probabilities: (p_static, p_single, p_multi).
  stage_probs: tuple[float, float, float] = (0.15, 0.25, 0.60)
  # Curriculum difficulty multipliers (can be mutated at runtime by CurriculumManager).
  amplitude_scale: float = 1.0
  freq_scale: float = 1.0
  # Frequency range (Hz) before freq_scale multiplier.
  freq_range_hz: tuple[float, float] = (0.15, 0.90)
  # Linear chirp rate fraction over episode (df/f in [-chirp_frac, +chirp_frac]).
  chirp_frac: float = 0.35
  # Smooth C2 quintic ramp-in duration (s) from initial reset posture.
  ramp_duration_s: float = 0.40
  # Analytical feasibility bounds enforced strictly by construction.
  max_joint_vel: float = 2.0
  max_joint_acc: float = 8.0
  # Optional per-joint overrides (length 19); when None, scalar bounds above are used.
  max_joint_vel_per_joint: tuple[float, ...] | None = None
  max_joint_acc_per_joint: tuple[float, ...] | None = None
  joint_limit_margin_rad: float = 0.04
  joint_limit_margin_frac: float = 0.04
  # Fraction of resets starting near exact zero posture (critical for zero-hold).
  zero_posture_prob: float = 0.35
  # Initial tracking error perturbation on reset (rad, rad/s); set 0 in play/eval.
  init_pos_noise_std: float = 0.01
  init_vel_noise_std: float = 0.02
  # Maximum horizon used when enforcing chirp peak velocity/acceleration bounds.
  horizon_s: float = 12.0

  def build(self, env: ManagerBasedRlEnv) -> Unit00TrackingCommand:
    return Unit00TrackingCommand(self, env)


class Unit00TrackingCommand(CommandTerm):
  """Pure-GPU analytical trajectory generator + batched dual-flange FK."""

  cfg: Unit00TrackingCommandCfg

  def __init__(self, cfg: Unit00TrackingCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    body_ids, body_names = self.robot.find_joints(BODY_JOINTS, preserve_order=True)
    if tuple(body_names) != BODY_JOINTS:
      raise RuntimeError(f"Body joint order mismatch: {body_names}")
    self.body_joint_ids = torch.tensor(body_ids, device=self.device, dtype=torch.long)

    # Batched GPU dual-flange FK built directly from the compiled simulation model.
    self.kinematics = Unit00FlangeKinematics(
      model=env.sim.mj_model,
      device=self.device,
      dtype=torch.float32,
    )

    # Extract true mechanical joint limits and safe sampling bounds (always keeping 0).
    hard_lim = self.robot.data.joint_pos_limits[0, self.body_joint_ids]
    self.q_hard_lo = hard_lim[:, 0].clone()
    self.q_hard_hi = hard_lim[:, 1].clone()
    span = self.q_hard_hi - self.q_hard_lo
    margin = torch.minimum(
      torch.full_like(span, float(cfg.joint_limit_margin_rad)),
      span * float(cfg.joint_limit_margin_frac),
    )
    # Keep 0.0 strictly inside [q_safe_lo, q_safe_hi] (e.g., knee [0, 2.4871]).
    self.q_safe_lo = torch.minimum(self.q_hard_lo + margin, torch.zeros_like(span))
    self.q_safe_hi = torch.maximum(self.q_hard_hi - margin, torch.zeros_like(span))
    self.q_safe_span = self.q_safe_hi - self.q_safe_lo

    self._amp_weights = torch.tensor(
      _DEFAULT_JOINT_AMP_WEIGHTS, device=self.device, dtype=torch.float32
    )
    if cfg.max_joint_vel_per_joint is not None:
      if len(cfg.max_joint_vel_per_joint) != 19:
        raise ValueError("max_joint_vel_per_joint must have length 19")
      self._max_joint_vel_t = torch.tensor(
        cfg.max_joint_vel_per_joint, device=self.device, dtype=torch.float32
      ).unsqueeze(0)
    else:
      self._max_joint_vel_t = torch.full(
        (1, 19), float(cfg.max_joint_vel), device=self.device, dtype=torch.float32
      )
    if cfg.max_joint_acc_per_joint is not None:
      if len(cfg.max_joint_acc_per_joint) != 19:
        raise ValueError("max_joint_acc_per_joint must have length 19")
      self._max_joint_acc_t = torch.tensor(
        cfg.max_joint_acc_per_joint, device=self.device, dtype=torch.float32
      ).unsqueeze(0)
    else:
      self._max_joint_acc_t = torch.full(
        (1, 19), float(cfg.max_joint_acc), device=self.device, dtype=torch.float32
      )
    self.preview_offsets = torch.tensor(
      cfg.preview_offsets_s, device=self.device, dtype=torch.float32
    )
    self.num_preview = len(cfg.preview_offsets_s)

    # Mutable runtime curriculum parameters.
    self.stage_probs: tuple[float, float, float] = tuple(cfg.stage_probs)
    self.amplitude_scale: float = float(cfg.amplitude_scale)
    self.freq_scale: float = float(cfg.freq_scale)

    n = self.num_envs
    # Per-env stage id: 0=static, 1=single, 2=multi.
    self.stage_id = torch.zeros(n, device=self.device, dtype=torch.long)
    # Per-env analytical trajectory parameters.
    self.traj_time = torch.zeros(n, device=self.device, dtype=torch.float32)
    self._just_reset = torch.zeros(n, device=self.device, dtype=torch.bool)
    self._last_dt: float = 0.0

    self._q_base = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self._dq_shift = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self._amp1 = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self._amp2 = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self._omega1 = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self._chirp1 = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self._phase1 = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self._omega2 = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self._phase2 = torch.zeros(n, 19, device=self.device, dtype=torch.float32)

    # Optional external trajectory table (strictly for verification/testing, never train).
    self._ext_q: torch.Tensor | None = None
    self._ext_dq: torch.Tensor | None = None
    self._ext_dt: float = 0.002

    # Reference buffers at current obs time ``traj_time``.
    self.q_ref = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self.dq_ref = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self.future_q_ref = torch.zeros(
      n, self.num_preview, 19, device=self.device, dtype=torch.float32
    )
    self.future_dq_ref = torch.zeros(
      n, self.num_preview, 19, device=self.device, dtype=torch.float32
    )
    self.flange_pos_ref = torch.zeros(n, 2, 3, device=self.device, dtype=torch.float32)
    self.flange_quat_ref = torch.zeros(n, 2, 4, device=self.device, dtype=torch.float32)
    self.flange_quat_ref[..., 0] = 1.0

    # Reference buffers at post-decimation reward time ``traj_time + step_dt``.
    self.q_ref_post = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self.dq_ref_post = torch.zeros(n, 19, device=self.device, dtype=torch.float32)
    self.flange_pos_ref_post = torch.zeros(
      n, 2, 3, device=self.device, dtype=torch.float32
    )
    self.flange_quat_ref_post = torch.zeros(
      n, 2, 4, device=self.device, dtype=torch.float32
    )
    self.flange_quat_ref_post[..., 0] = 1.0

    # Cached current robot flange poses for observations & rewards.
    self.flange_pos_curr = torch.zeros(n, 2, 3, device=self.device, dtype=torch.float32)
    self.flange_quat_curr = torch.zeros(
      n, 2, 4, device=self.device, dtype=torch.float32
    )
    self.flange_quat_curr[..., 0] = 1.0
    self._reward_fk_step: int = -1
    self._reward_flange_pos = torch.zeros(
      n, 2, 3, device=self.device, dtype=torch.float32
    )
    self._reward_flange_quat = torch.zeros(
      n, 2, 4, device=self.device, dtype=torch.float32
    )
    self._reward_flange_quat[..., 0] = 1.0

    # Metrics logged to TensorBoard / console.
    self.metrics["q_rmse_rad"] = torch.zeros(n, device=self.device)
    self.metrics["q_max_err_rad"] = torch.zeros(n, device=self.device)
    self.metrics["dq_rmse_rad_s"] = torch.zeros(n, device=self.device)
    self.metrics["dq_max_err_rad_s"] = torch.zeros(n, device=self.device)
    self.metrics["flange_pos_err_mm"] = torch.zeros(n, device=self.device)
    self.metrics["flange_rot_err_deg"] = torch.zeros(n, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.q_ref

  def set_external_reference(
    self, q_table: torch.Tensor, dq_table: torch.Tensor, dt: float = 0.002
  ) -> None:
    """Override reference with a deterministic table (for verification tests only)."""
    if q_table.ndim != 2 or q_table.shape[1] != 19:
      raise ValueError(f"Expected q_table shape (T, 19), got {tuple(q_table.shape)}")
    if dq_table.shape != q_table.shape:
      raise ValueError("dq_table shape must match q_table shape")
    self._ext_q = q_table.to(device=self.device, dtype=torch.float32).contiguous()
    self._ext_dq = dq_table.to(device=self.device, dtype=torch.float32).contiguous()
    self._ext_dt = float(dt)
    self.time_left[:] = 1e9

  def clear_external_reference(self) -> None:
    """Restore procedural GPU trajectory generation."""
    self._ext_q = None
    self._ext_dq = None

  def sample_reference_at(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate exact ``(q_ref(t), dq_ref(t))`` on GPU for arbitrary query times.

    Args:
      t: Query timestamps in seconds. Shape ``(num_envs,)`` or ``(num_envs, K)``.

    Returns:
      ``(q_ref, dq_ref)`` with shape ``(num_envs, 19)`` or ``(num_envs, K, 19)``.
    """
    squeeze_k = t.ndim == 1
    if squeeze_k:
      t_q = t.unsqueeze(-1)  # (N, 1)
    elif t.ndim == 2:
      t_q = t  # (N, K)
    else:
      raise ValueError(f"Expected t with ndim 1 or 2, got {t.shape}")

    if self._ext_q is not None and self._ext_dq is not None:
      max_idx = self._ext_q.shape[0] - 1
      idx = torch.round(t_q / self._ext_dt).long().clamp(0, max_idx)
      q_out = self._ext_q[idx]  # (N, K, 19)
      dq_out = self._ext_dq[idx]
      if squeeze_k:
        return q_out.squeeze(1), dq_out.squeeze(1)
      return q_out, dq_out

    # Expand time to (N, K, 1) and parameters to (N, 1, 19).
    t_b = t_q.clamp_min(0.0).unsqueeze(-1)
    ramp_s = max(float(self.cfg.ramp_duration_s), 1e-4)
    u = torch.clamp(t_b / ramp_s, 0.0, 1.0)
    # C2 quintic smoothstep: w(0)=w'(0)=w''(0)=0, w(1)=1, w'(1)=w''(1)=0.
    w = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    in_ramp = (t_b > 0.0) & (t_b < ramp_s)
    dw = torch.where(
      in_ramp,
      (30.0 * u * u * (1.0 - u) * (1.0 - u)) / ramp_s,
      torch.zeros_like(u),
    )

    q_base = self._q_base.unsqueeze(1)
    dq_shift = self._dq_shift.unsqueeze(1)
    a1 = self._amp1.unsqueeze(1)
    a2 = self._amp2.unsqueeze(1)
    w1 = self._omega1.unsqueeze(1)
    c1 = self._chirp1.unsqueeze(1)
    p1 = self._phase1.unsqueeze(1)
    w2 = self._omega2.unsqueeze(1)
    p2 = self._phase2.unsqueeze(1)

    theta1 = w1 * t_b + 0.5 * c1 * t_b * t_b + p1
    dtheta1 = w1 + c1 * t_b
    theta2 = w2 * t_b + p2

    g = dq_shift + a1 * torch.sin(theta1) + a2 * torch.sin(theta2)
    dg = a1 * dtheta1 * torch.cos(theta1) + a2 * w2 * torch.cos(theta2)

    q_out = q_base + w * g
    dq_out = dw * g + w * dg

    if squeeze_k:
      return q_out.squeeze(1), dq_out.squeeze(1)
    return q_out, dq_out

  def current_flange_pose_for_reward(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact GPU FK of current post-decimation ``q_curr``, cached per RL step."""
    step = self._env.common_step_counter
    if self._reward_fk_step != step:
      q_curr = self.robot.data.joint_pos[:, self.body_joint_ids]
      pos, quat = self.kinematics.forward(q_curr)
      self._reward_flange_pos[:] = pos
      self._reward_flange_quat[:] = quat
      self._reward_fk_step = step
    return self._reward_flange_pos, self._reward_flange_quat

  def compute(self, dt: float) -> None:
    """Advance trajectory clock cleanly (keeping freshly reset envs at t=0)."""
    self._last_dt = float(dt)
    super().compute(dt)

  def _update_metrics(self) -> None:
    q_curr = self.robot.data.joint_pos[:, self.body_joint_ids]
    dq_curr = self.robot.data.joint_vel[:, self.body_joint_ids]
    # Note: _update_metrics runs right after resets & sim.forward() inside compute(dt),
    # before _update_command advances traj_time, so compare against post-step targets
    # for continuing envs and initial targets for reset envs.
    q_target = torch.where(self._just_reset.unsqueeze(-1), self.q_ref, self.q_ref_post)
    dq_target = torch.where(
      self._just_reset.unsqueeze(-1), self.dq_ref, self.dq_ref_post
    )
    fpos_target = torch.where(
      self._just_reset[:, None, None], self.flange_pos_ref, self.flange_pos_ref_post
    )
    fquat_target = torch.where(
      self._just_reset[:, None, None], self.flange_quat_ref, self.flange_quat_ref_post
    )
    fpos_curr, fquat_curr = self.kinematics.forward(q_curr)
    self.flange_pos_curr[:] = fpos_curr
    self.flange_quat_curr[:] = fquat_curr

    q_err = q_target - q_curr
    dq_err = dq_target - dq_curr
    self.metrics["q_rmse_rad"] = torch.sqrt(torch.mean(q_err * q_err, dim=-1))
    self.metrics["q_max_err_rad"] = torch.amax(q_err.abs(), dim=-1)
    self.metrics["dq_rmse_rad_s"] = torch.sqrt(torch.mean(dq_err * dq_err, dim=-1))
    self.metrics["dq_max_err_rad_s"] = torch.amax(dq_err.abs(), dim=-1)
    pos_err_m = torch.linalg.norm(fpos_target - fpos_curr, dim=-1).mean(dim=-1)
    rot_err_rad = quat_geodesic_angle(fquat_curr, fquat_target).mean(dim=-1)
    self.metrics["flange_pos_err_mm"] = pos_err_m * 1000.0
    self.metrics["flange_rot_err_deg"] = rot_err_rad * (180.0 / math.pi)

  def _sample_feasible_postures(self, m: int) -> torch.Tensor:
    """Sample 19-DoF postures that are statically gravity-torque feasible.

    Uniform independent sampling of the 3-link sagittal column (ankle, knee,
    hip_pitch) produces extreme forward/backward leans whose static gravity
    torque exceeds ankle (169 Nm) or knee (260 Nm) effort limits. Coupling
    ``knee ~= 2 * ankle`` and ``hip_pitch ~= knee - ankle`` keeps the torso
    near a balanced squat/lean manifold (< 75% static effort across all joints)
    while retaining full mechanical workspace for waist, hip_roll, and both arms.
    """
    dev = self.device
    lo = self.q_safe_lo.unsqueeze(0)
    span = self.q_safe_span.unsqueeze(0)

    q = lo + torch.rand(m, 19, device=dev) * span

    ankle_hi = torch.clamp(self.q_safe_hi[0], max=0.32)
    ankle = self.q_safe_lo[0] + torch.rand(m, device=dev) * (
      ankle_hi - self.q_safe_lo[0]
    )
    knee_hi = torch.clamp(self.q_safe_hi[1], max=0.75)
    knee = torch.clamp(
      2.0 * ankle + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.16,
      self.q_safe_lo[1],
      knee_hi,
    )
    hip_pitch = torch.clamp(
      (knee - ankle) + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.22,
      self.q_safe_lo[2],
      self.q_safe_hi[2],
    )
    q[:, 0] = ankle
    q[:, 1] = knee
    q[:, 2] = hip_pitch
    return q

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    m = len(env_ids)
    if m == 0:
      return

    dev = self.device
    is_reset = self.command_counter[env_ids] == 0

    if self._ext_q is not None and self._ext_dq is not None:
      # Deterministic external reference playback (test/verification only).
      self.time_left[env_ids] = 1e9
      self.traj_time[env_ids] = 0.0
      self._just_reset[env_ids] = True
      q0 = self._ext_q[0].unsqueeze(0).expand(m, -1)
      dq0 = self._ext_dq[0].unsqueeze(0).expand(m, -1)
      self._q_base[env_ids] = q0
      self._dq_shift[env_ids] = 0.0
      self._amp1[env_ids] = 0.0
      self._amp2[env_ids] = 0.0
      self._omega1[env_ids] = 0.0
      self._chirp1[env_ids] = 0.0
      self._phase1[env_ids] = 0.0
      self._omega2[env_ids] = 0.0
      self._phase2[env_ids] = 0.0
      self.robot.write_joint_state_to_sim(
        position=q0,
        velocity=dq0,
        joint_ids=self.body_joint_ids,
        env_ids=env_ids,
      )
      self._refresh_buffers_for_all()
      return

    # Sample stage per env according to stage_probs = (p_static, p_single, p_multi).
    p_s, p_1, p_m = self.stage_probs
    p_tot = max(p_s + p_1 + p_m, 1e-8)
    probs = torch.tensor([p_s / p_tot, p_1 / p_tot, p_m / p_tot], device=dev)
    stages = torch.multinomial(probs, num_samples=m, replacement=True)
    self.stage_id[env_ids] = stages

    lo = self.q_safe_lo.unsqueeze(0)
    hi = self.q_safe_hi.unsqueeze(0)
    span = self.q_safe_span.unsqueeze(0)
    amp_scale = max(float(self.amplitude_scale), 0.0)
    freq_scale = max(float(self.freq_scale), 0.0)

    # Sample base posture q_base: mix of exact zero posture and gravity-feasible posture.
    q_rand = self._sample_feasible_postures(m)
    # Blend toward zero for stability at low curriculum amplitude_scale.
    q_posture = q_rand * min(max(amp_scale, 0.25), 1.0)
    is_zero_init = torch.rand(m, 1, device=dev) < float(self.cfg.zero_posture_prob)
    q_base = torch.where(is_zero_init, torch.zeros_like(q_posture), q_posture)
    q_base = torch.clamp(q_base, lo, hi)

    # If mid-episode resample (rare), anchor smoothly to current q_ref.
    if torch.any(~is_reset):
      q_base = torch.where(is_reset.unsqueeze(-1), q_base, self.q_ref[env_ids])

    # Sample target center posture q_center for moving stages.
    q_center_raw = self._sample_feasible_postures(m)
    q_center = q_base + (q_center_raw - q_base) * (0.45 * amp_scale)
    q_center = torch.clamp(q_center, lo, hi)

    # Build joint activity mask by stage.
    is_static = stages == 0
    is_single = stages == 1
    is_multi = stages == 2

    active_mask = torch.zeros(m, 19, device=dev)
    if torch.any(is_single):
      single_rows = torch.nonzero(is_single, as_tuple=False).squeeze(-1)
      chosen_j = torch.randint(0, 19, (len(single_rows),), device=dev)
      active_mask[single_rows, chosen_j] = 1.0
    if torch.any(is_multi):
      multi_rows = torch.nonzero(is_multi, as_tuple=False).squeeze(-1)
      k_m = len(multi_rows)
      all_on = torch.rand(k_m, 1, device=dev) < 0.50
      rand_mask = (torch.rand(k_m, 19, device=dev) < 0.65).float()
      # Guarantee at least 2 joints active in multi-joint mode.
      too_few = rand_mask.sum(dim=-1) < 2.0
      if torch.any(too_few):
        rand_mask[too_few] = 1.0
      active_mask[multi_rows] = torch.where(
        all_on, torch.ones_like(rand_mask), rand_mask
      )

    # Zero out shift for inactive joints or static envs.
    dq_shift = (q_center - q_base) * active_mask
    q_center_eff = q_base + dq_shift

    # Position-feasible maximum wave excursion around q_center_eff.
    room = torch.minimum(q_center_eff - lo, hi - q_center_eff).clamp_min(0.0)
    desired_max = 0.5 * span * self._amp_weights.unsqueeze(0) * amp_scale
    max_wave = torch.minimum(room, desired_max) * active_mask

    # Split excursion between primary (chirp) harmonic and secondary harmonic.
    frac1 = 0.55 + 0.35 * torch.rand(m, 19, device=dev)
    frac2 = (1.0 - frac1) * (0.3 + 0.7 * torch.rand(m, 19, device=dev))
    amp1 = max_wave * frac1 * (0.35 + 0.65 * torch.rand(m, 19, device=dev))
    amp2 = max_wave * frac2 * (0.30 + 0.70 * torch.rand(m, 19, device=dev))
    # Ensure |amp1| + |amp2| <= room strictly.
    amp_sum = (amp1 + amp2).clamp_min(1e-8)
    room_scale = torch.clamp(room / amp_sum, max=1.0)
    amp1 = amp1 * room_scale
    amp2 = amp2 * room_scale

    # Frequencies (rad/s) and variable-frequency chirp rate.
    f_lo, f_hi = self.cfg.freq_range_hz
    f1 = (f_lo + torch.rand(m, 19, device=dev) * (f_hi - f_lo)) * freq_scale
    f2 = (0.5 * f_lo + torch.rand(m, 19, device=dev) * (1.25 * f_hi)) * freq_scale
    two_pi = 2.0 * math.pi
    omega1 = two_pi * f1
    omega2 = two_pi * f2

    # Chirp enabled on multi-joint and 50% of single-axis envs.
    horizon = max(float(self.cfg.horizon_s), 1.0)
    chirp_on = (is_multi | (is_single & (torch.rand(m, device=dev) < 0.5))).float()
    chirp_dir = (torch.rand(m, 19, device=dev) * 2.0 - 1.0) * float(self.cfg.chirp_frac)
    chirp1 = (omega1 * chirp_dir / horizon) * chirp_on.unsqueeze(-1)

    phase1 = torch.rand(m, 19, device=dev) * two_pi
    phase2 = torch.rand(m, 19, device=dev) * two_pi

    # Strictly enforce analytical velocity & acceleration limits by scaling (dq_shift, amp1, amp2).
    ramp_s = max(float(self.cfg.ramp_duration_s), 1e-4)
    w1_end = omega1 + chirp1 * horizon
    w1_peak = torch.maximum(torch.abs(omega1), torch.abs(w1_end))

    g_peak = torch.abs(dq_shift) + amp1 + amp2
    v_wave = amp1 * w1_peak + amp2 * omega2
    v_ramp = (1.875 / ramp_s) * g_peak
    v_bound = v_wave + v_ramp

    a_wave = amp1 * (w1_peak * w1_peak + torch.abs(chirp1)) + amp2 * (omega2 * omega2)
    a_ramp = (5.774 / (ramp_s * ramp_s)) * g_peak + (3.75 / ramp_s) * v_wave
    a_bound = a_wave + a_ramp

    s_vel = self._max_joint_vel_t / v_bound.clamp_min(1e-6)
    s_acc = self._max_joint_acc_t / a_bound.clamp_min(1e-6)
    feas_scale = torch.minimum(torch.minimum(s_vel, s_acc), torch.ones_like(s_vel))

    # Zero all motion cleanly for static stage.
    not_static = (~is_static).float().unsqueeze(-1)
    feas_scale = feas_scale * not_static

    self._q_base[env_ids] = q_base
    self._dq_shift[env_ids] = dq_shift * feas_scale
    self._amp1[env_ids] = amp1 * feas_scale
    self._amp2[env_ids] = amp2 * feas_scale
    self._omega1[env_ids] = omega1 * not_static
    self._chirp1[env_ids] = chirp1 * not_static
    self._phase1[env_ids] = phase1
    self._omega2[env_ids] = omega2 * not_static
    self._phase2[env_ids] = phase2

    # Reset trajectory time and initialize robot joint state to match q_base (+ small noise).
    if torch.any(is_reset):
      rst_ids = env_ids[is_reset]
      q_init = q_base[is_reset]
      if self.cfg.init_pos_noise_std > 0.0:
        q_init = q_init + torch.randn_like(q_init) * float(self.cfg.init_pos_noise_std)
        q_init = torch.clamp(
          q_init, self.q_hard_lo.unsqueeze(0), self.q_hard_hi.unsqueeze(0)
        )
      if self.cfg.init_vel_noise_std > 0.0:
        dq_init = torch.randn_like(q_init) * float(self.cfg.init_vel_noise_std)
      else:
        dq_init = torch.zeros_like(q_init)

      self.traj_time[rst_ids] = 0.0
      self._just_reset[rst_ids] = True
      self.robot.write_joint_state_to_sim(
        position=q_init,
        velocity=dq_init,
        joint_ids=self.body_joint_ids,
        env_ids=rst_ids,
      )
      # Refresh q_ref/flange_ref for reset envs so _update_metrics sees valid t=0 targets.
      q0, dq0 = self.sample_reference_at(self.traj_time)
      self.q_ref[rst_ids] = q0[rst_ids]
      self.dq_ref[rst_ids] = dq0[rst_ids]
      fpos0, fquat0 = self.kinematics.forward(q0[rst_ids])
      self.flange_pos_ref[rst_ids] = fpos0
      self.flange_quat_ref[rst_ids] = fquat0

  def _refresh_buffers_for_all(self) -> None:
    """Recompute current, future-preview, and post-decimation reference tensors."""
    q_now, dq_now = self.sample_reference_at(self.traj_time)
    self.q_ref[:] = q_now
    self.dq_ref[:] = dq_now

    t_fut = self.traj_time.unsqueeze(-1) + self.preview_offsets.unsqueeze(0)
    fq, fdq = self.sample_reference_at(t_fut)
    self.future_q_ref[:] = fq
    self.future_dq_ref[:] = fdq

    fpos_now, fquat_now = self.kinematics.forward(q_now)
    self.flange_pos_ref[:] = fpos_now
    self.flange_quat_ref[:] = fquat_now

    t_post = self.traj_time + float(self._env.step_dt)
    q_post, dq_post = self.sample_reference_at(t_post)
    self.q_ref_post[:] = q_post
    self.dq_ref_post[:] = dq_post
    fpos_post, fquat_post = self.kinematics.forward(q_post)
    self.flange_pos_ref_post[:] = fpos_post
    self.flange_quat_ref_post[:] = fquat_post

  def _update_command(self) -> None:
    if self._last_dt > 0.0:
      advance = (~self._just_reset).float() * self._last_dt
      self.traj_time += advance
    self._just_reset[:] = False
    self._refresh_buffers_for_all()
