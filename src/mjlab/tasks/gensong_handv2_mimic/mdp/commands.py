"""Hybrid LAFAN1 + procedural 17-DoF upper-body reference generator for gensong_handv2.

Combines:
1. Real human motion-capture trajectories from Ubisoft LAFAN1 retargeted via
   constrained ``mink`` QP-IK (``data/lafan1/handv2_lafan1_mink_upper17.npz``,
   179k frames @ 50 Hz across 116 upright clips) with random playback speed
   augmentation (0.75x–1.35x) and exact 50% L/R mirror symmetry.
2. Procedural universal 17-DoF trajectories (static holds, smooth multi-harmonic
   waves, asymmetric fast reaches, full wrist excitation) so the causal policy
   generalizes smoothly to any unseen live-camera gesture.
3. Realistic live-camera observation corruptions (Gaussian jitter, brief spike
   glitches, 30 Hz frame-hold stutter) while computing rewards against the clean
   ground-truth reference.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  DEFAULT_Q_HANDV2,
  HANDV2_UPPER_RL_JOINTS,
  HANDV2_UPPER_SAFE_HI,
  HANDV2_UPPER_SAFE_LO,
)
from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Physically reachable human-like workspace bounds for the 17 upper-body RL joints
# (exact XZ-plane L/R mirror symmetry, identical to live mink QP-IK & RL controller).
_UPPER_WORKSPACE_LO = HANDV2_UPPER_SAFE_LO
_UPPER_WORKSPACE_HI = HANDV2_UPPER_SAFE_HI

# Verified exact XZ-plane L/R mirror permutation & signs (err=0.0000 in MuJoCo FK):
# waist_low (+1), waist_up (-1), chest (-1), left arm <-> right arm (all -1).
_MIRROR_PERM = (0, 1, 2, 10, 11, 12, 13, 14, 15, 16, 3, 4, 5, 6, 7, 8, 9)
_MIRROR_SIGN = (
  1.0, -1.0, -1.0,
  -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
  -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
)


@dataclass(kw_only=True)
class UpperMimicCommandCfg(CommandTermCfg):
  """Configuration for hybrid multi-source human mocap + procedural 17-DoF upper-body command."""

  entity_name: str = "robot"
  resampling_time_range: tuple[float, float] = (2.5, 5.5)
  # 7-source real human motion library (BEAT, InterAct, SnapMoGen, CMU, Bandai, HOLD, LAFAN1)
  # retargeted via 85-pair strict self-collision wrist1 mink QP-IK with real 3D wrist orientations.
  motion_lib_path: str | None = "data/multisource/handv2_multisource_mink_upper17.npz"
  motion_lib_fraction: float = 0.80
  speed_scale_range: tuple[float, float] = (0.65, 1.40)
  mirror_prob: float = 0.50
  source_balance_power: float = 0.35
  # Fraction of environments receiving live-camera noise / glitch corruptions
  noisy_env_fraction: float = 0.75
  obs_noise_std_rad: float = 0.015
  obs_drift_std_rad: float = 0.012
  obs_drift_rho: float = 0.65
  glitch_prob_per_step: float = 0.016
  glitch_amp_rad: float = 0.26
  frame_hold_prob: float = 0.08
  arm_dropout_prob: float = 0.008
  # Smoothness filter time constants (seconds)
  waypoint_tau_s: float = 0.35
  mocap_blend_s: float = 0.30

  def build(self, env: ManagerBasedRlEnv) -> UpperMimicCommand:
    return UpperMimicCommand(self, env)


class UpperMimicCommand(CommandTerm):
  """Hybrid multi-source real-mocap + procedural 17-DoF generator."""

  cfg: UpperMimicCommandCfg

  def __init__(self, cfg: UpperMimicCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    joint_ids, _ = self.robot.find_joints(HANDV2_UPPER_RL_JOINTS, preserve_order=True)
    assert len(joint_ids) == 17
    self.upper_joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)

    # Intersect human workspace with robot mechanical soft limits.
    soft_lim = self.robot.data.soft_joint_pos_limits[0, self.upper_joint_ids]
    ws_lo = torch.tensor(_UPPER_WORKSPACE_LO, device=self.device, dtype=torch.float32)
    ws_hi = torch.tensor(_UPPER_WORKSPACE_HI, device=self.device, dtype=torch.float32)
    self.q_lo = torch.maximum(ws_lo, soft_lim[:, 0])
    self.q_hi = torch.minimum(ws_hi, soft_lim[:, 1])
    self.q_default = torch.tensor(
      [DEFAULT_Q_HANDV2[j] for j in HANDV2_UPPER_RL_JOINTS],
      device=self.device,
      dtype=torch.float32,
    )

    self._mirror_perm = torch.tensor(_MIRROR_PERM, device=self.device, dtype=torch.long)
    self._mirror_sign = torch.tensor(_MIRROR_SIGN, device=self.device, dtype=torch.float32)

    n = self.num_envs
    # Clean reference state
    self.q_ref_clean = self.q_default.unsqueeze(0).repeat(n, 1)
    self.q_ref_clean_prev = self.q_ref_clean.clone()
    self.qd_ref_clean = torch.zeros(n, 17, device=self.device)

    # Load GPU-resident multi-source mink-retargeted motion library if available.
    self._has_mocap = False
    self._is_mocap_env = torch.zeros(n, device=self.device, dtype=torch.bool)
    if cfg.motion_lib_path and cfg.motion_lib_fraction > 0.0:
      lib_path = Path(cfg.motion_lib_path)
      if not lib_path.is_file():
        fallback = Path("data/manip_super/handv2_manip_super_mink_upper17.npz")
        if fallback.is_file():
          lib_path = fallback
      if lib_path.is_file():
        d = np.load(lib_path, allow_pickle=False)
        self._lib_q = torch.tensor(d["q_clips"], device=self.device, dtype=torch.float32)
        self._lib_starts = torch.tensor(d["clip_starts"], device=self.device, dtype=torch.long)
        self._lib_lengths = torch.tensor(d["clip_lengths"], device=self.device, dtype=torch.long)
        self._lib_fps = float(d["fps"]) if "fps" in d else 50.0

        # Source-balanced clip sampling: temper source frame counts by p=source_balance_power
        # so smaller high-value manipulation/gesture sources (HOLD, BEAT, InterAct) are well represented.
        lens_np = d["clip_lengths"].astype(np.float64)
        if "clip_sources" in d:
          srcs = [str(s) for s in d["clip_sources"]]
        elif "clip_names" in d:
          srcs = [str(nm).split("/")[0].split("_")[0] for nm in d["clip_names"]]
        else:
          srcs = ["default"] * len(lens_np)
        src_totals: dict[str, float] = {}
        for s_tag, ln in zip(srcs, lens_np, strict=True):
          src_totals[s_tag] = src_totals.get(s_tag, 0.0) + float(ln)
        p_bal = float(cfg.source_balance_power)
        src_target_w = {s: (tot**p_bal) for s, tot in src_totals.items()}
        clip_w = np.array(
          [src_target_w[s] * (float(ln) / max(src_totals[s], 1.0)) for s, ln in zip(srcs, lens_np, strict=True)],
          dtype=np.float64,
        )
        clip_w = clip_w / max(float(clip_w.sum()), 1e-12)
        self._lib_probs = torch.tensor(clip_w, device=self.device, dtype=torch.float32)

        self._has_mocap = True
        n_mocap = int(round(n * cfg.motion_lib_fraction))
        # Interleave mocap & procedural envs so both cover noisy and clean subsets evenly
        if n_mocap > 0:
          stride_idx = torch.linspace(0, n - 1, n_mocap, device=self.device).long()
          self._is_mocap_env[stride_idx] = True
        src_mix = ", ".join(
          f"{s}:{100.0 * src_target_w[s] / sum(src_target_w.values()):.0f}%"
          for s in sorted(src_target_w)
        )
        print(
          f"[UpperMimicCommand] Loaded multi-source mink motion library: {lib_path} "
          f"({len(self._lib_lengths)} clips, {len(self._lib_q):,} frames @ {self._lib_fps:.0f}Hz, "
          f"mocap_envs={int(self._is_mocap_env.sum())}/{n}, mix=[{src_mix}])"
        )

    # Per-env mocap playback state
    self._clip_idx = torch.zeros(n, device=self.device, dtype=torch.long)
    self._clip_frame = torch.zeros(n, device=self.device, dtype=torch.float32)
    self._clip_speed = torch.ones(n, device=self.device, dtype=torch.float32)
    self._clip_mirror = torch.zeros(n, device=self.device, dtype=torch.bool)
    self._blend_start_q = self.q_default.unsqueeze(0).repeat(n, 1)
    self._blend_elapsed = torch.zeros(n, 1, device=self.device, dtype=torch.float32)

    # Procedural waypoint + multi-harmonic motion parameters
    self._q_center = self.q_default.unsqueeze(0).repeat(n, 1)
    self._q_center_target = self.q_default.unsqueeze(0).repeat(n, 1)
    self._amp1 = torch.zeros(n, 17, device=self.device)
    self._freq1 = torch.zeros(n, 17, device=self.device)
    self._phase1 = torch.zeros(n, 17, device=self.device)
    self._amp2 = torch.zeros(n, 17, device=self.device)
    self._freq2 = torch.zeros(n, 17, device=self.device)
    self._phase2 = torch.zeros(n, 17, device=self.device)
    self._elapsed_t = torch.zeros(n, 1, device=self.device)

    # Observed (camera-realistic) reference state seen by the causal actor
    self.q_ref_obs = self.q_ref_clean.clone()
    self.q_ref_obs_prev = self.q_ref_clean.clone()
    self.qd_ref_obs = torch.zeros(n, 17, device=self.device)

    # Glitch, correlated AR(1) camera drift, and per-arm brief dropout-hold state
    self._glitch_offset = torch.zeros(n, 17, device=self.device)
    self._glitch_steps_left = torch.zeros(n, device=self.device, dtype=torch.long)
    self._drift_noise = torch.zeros(n, 17, device=self.device)
    self._arm_hold_l_left = torch.zeros(n, device=self.device, dtype=torch.long)
    self._arm_hold_r_left = torch.zeros(n, device=self.device, dtype=torch.long)
    self._is_noisy_env = torch.zeros(n, device=self.device, dtype=torch.bool)
    n_noisy = int(round(n * cfg.noisy_env_fraction))
    if n_noisy > 0:
      self._is_noisy_env[:n_noisy] = True
    # Waist joints have high stiffness (900 Nm/rad) and heavily filtered pose estimates;
    # arms/wrists carry full live-camera MediaPipe jitter & spike glitches.
    self._noise_jnt_scale = torch.tensor(
      [0.20, 0.20, 0.45] + [1.0] * 14,
      device=self.device,
      dtype=torch.float32,
    ).unsqueeze(0)

    # Metrics for TensorBoard / console progress
    self.metrics["upper_q_err_rad"] = torch.zeros(n, device=self.device)
    self.metrics["upper_q_max_err_rad"] = torch.zeros(n, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.q_ref_obs

  def _update_metrics(self) -> None:
    q_curr = self.robot.data.joint_pos[:, self.upper_joint_ids]
    err = torch.abs(self.q_ref_clean - q_curr)
    self.metrics["upper_q_err_rad"] = torch.mean(err, dim=-1)
    self.metrics["upper_q_max_err_rad"] = torch.max(err, dim=-1).values

  def _sample_mocap_clips(self, env_ids: torch.Tensor, from_current_q: torch.Tensor) -> None:
    m = len(env_ids)
    if m == 0 or not self._has_mocap:
      return
    clip_ids = torch.multinomial(self._lib_probs, num_samples=m, replacement=True)
    lengths = self._lib_lengths[clip_ids].float()
    # Leave at least 30 frames of runway from start frame
    max_start = torch.clamp(lengths - 32.0, min=1.0)
    start_f = torch.rand(m, device=self.device) * max_start
    spd_lo, spd_hi = self.cfg.speed_scale_range
    spd = spd_lo + torch.rand(m, device=self.device) * (spd_hi - spd_lo)
    mir = torch.rand(m, device=self.device) < self.cfg.mirror_prob

    self._clip_idx[env_ids] = clip_ids
    self._clip_frame[env_ids] = start_f
    self._clip_speed[env_ids] = spd
    self._clip_mirror[env_ids] = mir
    self._blend_start_q[env_ids] = from_current_q
    self._blend_elapsed[env_ids] = 0.0

    # Mild wrist pronation/flexion excitation on 35% of mocap clips to cover extreme
    # wrist corners while preserving 65% pure real-human coordinated arm+wrist trajectories.
    wr_idx = (7, 8, 9, 14, 15, 16)
    wr_on = (torch.rand(m, 1, device=self.device) < 0.35).float()
    wr_amp_max = torch.tensor([0.55, 0.25, 0.25, 0.55, 0.25, 0.25], device=self.device)
    two_pi = 2.0 * torch.pi
    self._amp1[env_ids[:, None], wr_idx] = (
      torch.rand(m, 6, device=self.device) * wr_amp_max.unsqueeze(0) * wr_on
    )
    self._freq1[env_ids[:, None], wr_idx] = two_pi * (
      0.20 + torch.rand(m, 6, device=self.device) * 0.65
    )
    self._phase1[env_ids[:, None], wr_idx] = torch.rand(m, 6, device=self.device) * two_pi

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    m = len(env_ids)
    if m == 0:
      return

    is_reset = self.command_counter[env_ids] == 0
    if torch.any(is_reset):
      rst_ids = env_ids[is_reset]
      q_init = self.robot.data.joint_pos[rst_ids][:, self.upper_joint_ids]
      self._q_center[rst_ids] = q_init
      self.q_ref_clean[rst_ids] = q_init
      self.q_ref_clean_prev[rst_ids] = q_init
      self.qd_ref_clean[rst_ids] = 0.0
      self.q_ref_obs[rst_ids] = q_init
      self.q_ref_obs_prev[rst_ids] = q_init
      self.qd_ref_obs[rst_ids] = 0.0
      self._elapsed_t[rst_ids] = 0.0
      self._glitch_offset[rst_ids] = 0.0
      self._glitch_steps_left[rst_ids] = 0
      self._drift_noise[rst_ids] = 0.0
      self._arm_hold_l_left[rst_ids] = 0
      self._arm_hold_r_left[rst_ids] = 0

    # Partition env_ids into mocap vs procedural subsets
    if self._has_mocap:
      mocap_mask = self._is_mocap_env[env_ids]
      mocap_ids = env_ids[mocap_mask]
      proc_ids = env_ids[~mocap_mask]
      if len(mocap_ids) > 0:
        self._sample_mocap_clips(mocap_ids, self.q_ref_clean[mocap_ids].clone())
    else:
      proc_ids = env_ids

    mp = len(proc_ids)
    if mp == 0:
      return
    span = self.q_hi - self.q_lo

    # Procedural regimes: 25% static holds, 40% medium gestures, 35% fast agile gestures
    u_mode = torch.rand(mp, 1, device=self.device)
    is_static = u_mode < 0.25
    is_fast = u_mode > 0.65

    q_rand = self.q_lo.unsqueeze(0) + torch.rand(mp, 17, device=self.device) * span.unsqueeze(0)
    near_default = torch.rand(mp, 1, device=self.device) < 0.25
    q_center = torch.where(
      near_default,
      self.q_default.unsqueeze(0) + 0.15 * (q_rand - self.q_default.unsqueeze(0)),
      q_rand,
    )
    self._q_center_target[proc_ids] = q_center

    amp_scale = torch.where(
      is_static,
      torch.zeros_like(u_mode),
      torch.where(is_fast, torch.full_like(u_mode, 0.30), torch.full_like(u_mode, 0.18)),
    )
    active_mask = (torch.rand(mp, 17, device=self.device) < 0.75).float()
    self._amp1[proc_ids] = (
      torch.rand(mp, 17, device=self.device) * amp_scale * span.unsqueeze(0) * active_mask
    )
    self._amp2[proc_ids] = (
      torch.rand(mp, 17, device=self.device) * (0.45 * amp_scale) * span.unsqueeze(0) * active_mask
    )

    f_lo = torch.where(is_fast, torch.full_like(u_mode, 0.65), torch.full_like(u_mode, 0.22))
    f_hi = torch.where(is_fast, torch.full_like(u_mode, 1.45), torch.full_like(u_mode, 0.80))
    two_pi = 2.0 * torch.pi
    self._freq1[proc_ids] = two_pi * (f_lo + torch.rand(mp, 17, device=self.device) * (f_hi - f_lo))
    self._freq2[proc_ids] = two_pi * (0.5 * f_lo + torch.rand(mp, 17, device=self.device) * f_hi)
    self._phase1[proc_ids] = torch.rand(mp, 17, device=self.device) * two_pi
    self._phase2[proc_ids] = torch.rand(mp, 17, device=self.device) * two_pi

  def _eval_mocap_q(self) -> torch.Tensor:
    """Linearly interpolate current LAFAN1 mocap frames on GPU with mirror & crossfade."""
    dt = self._env.step_dt
    df = dt * self._lib_fps * self._clip_speed
    self._clip_frame = self._clip_frame + df

    lengths = self._lib_lengths[self._clip_idx].float()
    # Smoothly resample a fresh clip if any mocap env reaches the end of its clip
    ended = self._is_mocap_env & (self._clip_frame >= (lengths - 2.0))
    if torch.any(ended):
      end_ids = ended.nonzero().flatten()
      self._sample_mocap_clips(end_ids, self.q_ref_clean[end_ids].clone())
      lengths = self._lib_lengths[self._clip_idx].float()

    starts = self._lib_starts[self._clip_idx]
    f_clamped = torch.clamp(self._clip_frame, torch.zeros_like(lengths), lengths - 1.001)
    idx0 = f_clamped.long()
    frac = (f_clamped - idx0.float()).unsqueeze(-1)
    g0 = starts + idx0
    g1 = g0 + 1
    q_raw = (1.0 - frac) * self._lib_q[g0] + frac * self._lib_q[g1]

    # Apply exact L/R mirror augmentation where selected
    q_mir = q_raw[:, self._mirror_perm] * self._mirror_sign.unsqueeze(0)
    q_tgt = torch.where(self._clip_mirror.unsqueeze(-1), q_mir, q_raw)

    # Overlay smooth wrist pronation/flexion augmentation (indices 7..9, 14..16)
    wr_idx = (7, 8, 9, 14, 15, 16)
    q_tgt = q_tgt.clone()
    q_tgt[:, wr_idx] = q_tgt[:, wr_idx] + self._amp1[:, wr_idx] * torch.sin(
      self._freq1[:, wr_idx] * self._elapsed_t + self._phase1[:, wr_idx]
    )

    # Smooth cosine cross-fade from previous pose over mocap_blend_s
    self._blend_elapsed = self._blend_elapsed + dt
    u = torch.clamp(self._blend_elapsed / max(self.cfg.mocap_blend_s, 1e-3), 0.0, 1.0)
    w = 0.5 - 0.5 * torch.cos(torch.pi * u)
    return (1.0 - w) * self._blend_start_q + w * q_tgt

  def _update_command(self) -> None:
    dt = self._env.step_dt
    self._elapsed_t += dt

    # Procedural reference update
    alpha = min(1.0, dt / max(self.cfg.waypoint_tau_s, 1e-3))
    self._q_center = self._q_center + alpha * (self._q_center_target - self._q_center)
    fade = torch.clamp(self._elapsed_t / 0.25, 0.0, 1.0)
    wave = (
      self._amp1 * torch.sin(self._freq1 * self._elapsed_t + self._phase1)
      + self._amp2 * torch.sin(self._freq2 * self._elapsed_t + self._phase2)
    )
    q_proc = self._q_center + fade * wave

    if self._has_mocap:
      q_mocap = self._eval_mocap_q()
      q_clean = torch.where(self._is_mocap_env.unsqueeze(-1), q_mocap, q_proc)
    else:
      q_clean = q_proc

    self.q_ref_clean_prev[:] = self.q_ref_clean
    q_clean = torch.clamp(q_clean, self.q_lo, self.q_hi)
    self.q_ref_clean[:] = q_clean
    self.qd_ref_clean[:] = torch.clamp((q_clean - self.q_ref_clean_prev) / dt, -6.0, 6.0)

    # Synthesize realistic live-camera observation q_ref_obs
    self.q_ref_obs_prev[:] = self.q_ref_obs
    q_obs_new = q_clean.clone()

    if self.cfg.noisy_env_fraction > 0.0 and self.cfg.obs_noise_std_rad > 0.0:
      noisy_mask = self._is_noisy_env.unsqueeze(-1)
      # White jitter + temporally correlated AR(1) MediaPipe/One-Euro tracking drift
      rho = float(self.cfg.obs_drift_rho)
      innov_scale = math.sqrt(max(1.0 - rho * rho, 1e-6)) * self.cfg.obs_drift_std_rad
      self._drift_noise = (
        rho * self._drift_noise
        + torch.randn_like(self._drift_noise) * innov_scale * self._noise_jnt_scale
      )
      white = torch.randn_like(q_obs_new) * self.cfg.obs_noise_std_rad * self._noise_jnt_scale
      q_obs_new = torch.where(noisy_mask, q_obs_new + white + self._drift_noise, q_obs_new)

      active_glitch = self._glitch_steps_left > 0
      self._glitch_steps_left = torch.clamp(self._glitch_steps_left - 1, min=0)
      trigger = (
        self._is_noisy_env
        & (~active_glitch)
        & (torch.rand(self.num_envs, device=self.device) < self.cfg.glitch_prob_per_step)
      )
      if torch.any(trigger):
        trig_ids = trigger.nonzero().flatten()
        k = len(trig_ids)
        jmask = (torch.rand(k, 17, device=self.device) < 0.25).float()
        spike = (
          (torch.rand(k, 17, device=self.device) * 2.0 - 1.0)
          * self.cfg.glitch_amp_rad
          * self._noise_jnt_scale
        )
        self._glitch_offset[trig_ids] = spike * jmask
        self._glitch_steps_left[trig_ids] = torch.randint(1, 4, (k,), device=self.device)
      expired = self._glitch_steps_left == 0
      self._glitch_offset[expired] = 0.0
      q_obs_new = q_obs_new + self._glitch_offset

      # Independent per-arm brief dropout hold (1-4 steps = 20-80 ms, simulates single-arm
      # occlusion / HandLandmarker dropout while the opposite arm continues moving smoothly).
      if self.cfg.arm_dropout_prob > 0.0:
        for hold_buf, sl in ((self._arm_hold_l_left, slice(3, 10)), (self._arm_hold_r_left, slice(10, 17))):
          hold_buf.clamp_(min=0)
          new_drop = (
            self._is_noisy_env
            & (hold_buf == 0)
            & (torch.rand(self.num_envs, device=self.device) < self.cfg.arm_dropout_prob)
          )
          if torch.any(new_drop):
            d_ids = new_drop.nonzero().flatten()
            hold_buf[d_ids] = torch.randint(2, 6, (len(d_ids),), device=self.device)
          active_drop = hold_buf > 0
          if torch.any(active_drop):
            q_obs_new[:, sl] = torch.where(
              active_drop.unsqueeze(-1), self.q_ref_obs_prev[:, sl], q_obs_new[:, sl]
            )
            hold_buf[active_drop] -= 1

      # Full-frame 30 Hz -> 50 Hz camera frame-hold stutter
      hold = self._is_noisy_env & (
        torch.rand(self.num_envs, device=self.device) < self.cfg.frame_hold_prob
      )
      q_obs_new = torch.where(hold.unsqueeze(-1), self.q_ref_obs_prev, q_obs_new)

    self.q_ref_obs[:] = torch.clamp(q_obs_new, self.q_lo, self.q_hi)
    self.qd_ref_obs[:] = torch.clamp((self.q_ref_obs - self.q_ref_obs_prev) / dt, -6.0, 6.0)
