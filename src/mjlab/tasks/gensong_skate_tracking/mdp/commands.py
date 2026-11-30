"""Wheeled-humanoid single- & multi-motion tracking command for Gensong GS (2W mode)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.managers import CommandTerm
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import (
  quat_error_magnitude,
  quat_from_euler_xyz,
  quat_mul,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv


def resolve_motion_files(motion_spec: str) -> list[Path]:
  """Resolve a single `.npz`, directory of `.npz`, `.json`/`.txt` manifest, or CSV list."""
  spec = motion_spec.strip()
  if not spec:
    raise ValueError("motion_file must be non-empty.")

  path = Path(spec)
  if path.is_dir():
    files = sorted(path.glob("*.npz"))
    if not files:
      raise FileNotFoundError(f"No .npz files found in directory: {path}")
    return files

  if path.is_file() and path.suffix.lower() == ".npz":
    return [path]

  if path.is_file() and path.suffix.lower() in (".json", ".txt"):
    if path.suffix.lower() == ".json":
      raw = json.loads(path.read_text(encoding="utf-8"))
      entries = raw["clips"] if isinstance(raw, dict) else raw
    else:
      entries = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
      ]
    files: list[Path] = []
    for item in entries:
      rel_or_abs = item["path"] if isinstance(item, dict) else str(item)
      cand = Path(rel_or_abs)
      if not cand.exists():
        cand = path.parent / rel_or_abs
      if not cand.exists():
        raise FileNotFoundError(
          f"Motion clip '{rel_or_abs}' referenced in {path} does not exist."
        )
      files.append(cand)
    if not files:
      raise ValueError(f"Motion manifest {path} contains no clips.")
    return files

  if "," in spec:
    files = [Path(p.strip()) for p in spec.split(",") if p.strip()]
    for f in files:
      if not f.exists():
        raise FileNotFoundError(f"Motion file does not exist: {f}")
    return files

  raise FileNotFoundError(f"Unsupported or missing motion_file: {motion_spec}")


class MultiMotionLoader:
  """Contiguous GPU buffer holding 1 or more 2W `.npz` motion clips with boundary tables."""

  def __init__(
    self, motion_file: str, body_indexes: torch.Tensor, device: str = "cpu"
  ) -> None:
    clip_paths = resolve_motion_files(motion_file)
    self.clip_names: tuple[str, ...] = tuple(p.stem for p in clip_paths)
    self.num_clips: int = len(clip_paths)
    self._body_indexes = body_indexes

    joint_pos_list: list[np.ndarray] = []
    joint_vel_list: list[np.ndarray] = []
    body_pos_list: list[np.ndarray] = []
    body_quat_list: list[np.ndarray] = []
    body_lin_vel_list: list[np.ndarray] = []
    body_ang_vel_list: list[np.ndarray] = []

    starts: list[int] = []
    ends: list[int] = []
    lengths: list[int] = []
    frame_to_clip_list: list[np.ndarray] = []

    cursor = 0
    for clip_idx, p in enumerate(clip_paths):
      data = np.load(p)
      jp = np.asarray(data["joint_pos"], dtype=np.float32)
      n = int(jp.shape[0])
      assert n >= 2, f"Motion clip {p} must have at least 2 frames, got {n}."
      joint_pos_list.append(jp)
      joint_vel_list.append(np.asarray(data["joint_vel"], dtype=np.float32))
      body_pos_list.append(np.asarray(data["body_pos_w"], dtype=np.float32))
      body_quat_list.append(np.asarray(data["body_quat_w"], dtype=np.float32))
      body_lin_vel_list.append(np.asarray(data["body_lin_vel_w"], dtype=np.float32))
      body_ang_vel_list.append(np.asarray(data["body_ang_vel_w"], dtype=np.float32))
      starts.append(cursor)
      ends.append(cursor + n)
      lengths.append(n)
      frame_to_clip_list.append(np.full(n, clip_idx, dtype=np.int64))
      cursor += n

    self.joint_pos = torch.tensor(
      np.concatenate(joint_pos_list, axis=0), dtype=torch.float32, device=device
    )
    self.joint_vel = torch.tensor(
      np.concatenate(joint_vel_list, axis=0), dtype=torch.float32, device=device
    )
    self._body_pos_w = torch.tensor(
      np.concatenate(body_pos_list, axis=0), dtype=torch.float32, device=device
    )
    self._body_quat_w = torch.tensor(
      np.concatenate(body_quat_list, axis=0), dtype=torch.float32, device=device
    )
    self._body_lin_vel_w = torch.tensor(
      np.concatenate(body_lin_vel_list, axis=0), dtype=torch.float32, device=device
    )
    self._body_ang_vel_w = torch.tensor(
      np.concatenate(body_ang_vel_list, axis=0), dtype=torch.float32, device=device
    )
    self.body_pos_w = self._body_pos_w[:, self._body_indexes]
    self.body_quat_w = self._body_quat_w[:, self._body_indexes]
    self.body_lin_vel_w = self._body_lin_vel_w[:, self._body_indexes]
    self.body_ang_vel_w = self._body_ang_vel_w[:, self._body_indexes]

    self.clip_starts = torch.tensor(starts, dtype=torch.long, device=device)
    self.clip_ends = torch.tensor(ends, dtype=torch.long, device=device)
    self.clip_lengths = torch.tensor(lengths, dtype=torch.long, device=device)
    self.frame_to_clip = torch.tensor(
      np.concatenate(frame_to_clip_list, axis=0), dtype=torch.long, device=device
    )
    self.time_step_total: int = cursor

    if self.num_clips > 1:
      summary = ", ".join(
        f"{name}({length}f)" for name, length in zip(self.clip_names, lengths, strict=True)
      )
      print(
        f"[INFO] Loaded MultiMotionLoader: {self.num_clips} clips, "
        f"{self.time_step_total} total frames [{summary}]"
      )


class WheeledMotionCommand(MotionCommand):
  """MotionCommand tailored for single- or multi-clip 2W wheeled humanoids.

  Key differences from bipedal MotionCommand:
    - Loads single `.npz` OR multi-clip manifests (`.json`/`.txt`/dir/CSV) via
      ``MultiMotionLoader`` with strict clip-boundary isolation (an episode never
      bleeds across the boundary between two distinct clips).
    - Allocates adaptive failure-sampling bins strictly per clip with equal
      per-clip uniform floor so shorter clips are never starved by longer clips.
    - Exposes only articulated non-wheel joint positions + driven wheel velocities
      in ``command`` (never feeds continuous wheel rotation angles to the actor).
    - Applies RSI joint-position jitter only to active articulated joints so
      locked 2W joints (``leg_5``) stay strictly at 0.0 and ``wheel_1`` spawns
      with kinematically matched rolling velocity.
    - Computes joint & orientation tracking metrics only on active/non-wheel DOFs.
  """

  cfg: WheeledMotionCommandCfg

  def __init__(self, cfg: WheeledMotionCommandCfg, env: ManagerBasedRlEnv):
    CommandTerm.__init__(self, cfg, env)

    self.robot: Entity = env.scene[cfg.entity_name]
    self.robot_anchor_body_index = self.robot.body_names.index(
      self.cfg.anchor_body_name
    )
    self.motion_anchor_body_index = self.cfg.body_names.index(
      self.cfg.anchor_body_name
    )
    self.body_indexes = torch.tensor(
      self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0],
      dtype=torch.long,
      device=self.device,
    )

    self.motion = MultiMotionLoader(
      self.cfg.motion_file, self.body_indexes, device=self.device
    )
    self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.body_pos_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 3, device=self.device
    )
    self.body_quat_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 4, device=self.device
    )
    self.body_quat_relative_w[:, :, 0] = 1.0

    # Build clip-aligned ~1-second adaptive bins so NO bin straddles two clips.
    frames_per_sec = max(1, int(round(1.0 / env.step_dt)))
    bin_starts: list[int] = []
    bin_ends: list[int] = []
    bin_clips: list[int] = []
    bin_uniform: list[float] = []
    frame_to_bin = np.zeros(self.motion.time_step_total, dtype=np.int64)

    for c in range(self.motion.num_clips):
      c_start = int(self.motion.clip_starts[c].item())
      c_end = int(self.motion.clip_ends[c].item())
      c_len = c_end - c_start
      n_bins = max(1, int(c_len // frames_per_sec))
      edges = np.linspace(c_start, c_end, n_bins + 1).round().astype(np.int64)
      edges[0] = c_start
      edges[-1] = c_end
      for b_local in range(n_bins):
        b_s = int(edges[b_local])
        b_e = max(b_s + 1, int(edges[b_local + 1]))
        b_e = min(b_e, c_end)
        b_global = len(bin_starts)
        bin_starts.append(b_s)
        bin_ends.append(b_e)
        bin_clips.append(c)
        # Equal total baseline weight per clip (1 / num_clips split across its bins).
        bin_uniform.append((1.0 / self.motion.num_clips) / n_bins)
        frame_to_bin[b_s:b_e] = b_global

    self.bin_count = len(bin_starts)
    self.bin_frame_starts = torch.tensor(bin_starts, dtype=torch.long, device=self.device)
    self.bin_frame_ends = torch.tensor(bin_ends, dtype=torch.long, device=self.device)
    self.bin_clip_ids = torch.tensor(bin_clips, dtype=torch.long, device=self.device)
    self.bin_uniform_weights = torch.tensor(
      bin_uniform, dtype=torch.float32, device=self.device
    )
    self.bin_uniform_weights /= self.bin_uniform_weights.sum()
    self.frame_to_bin = torch.tensor(frame_to_bin, dtype=torch.long, device=self.device)

    self.bin_failed_count = torch.zeros(
      self.bin_count, dtype=torch.float, device=self.device
    )
    self._current_bin_failed = torch.zeros(
      self.bin_count, dtype=torch.float, device=self.device
    )
    self.kernel = torch.tensor(
      [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)],
      device=self.device,
    )
    self.kernel = self.kernel / self.kernel.sum()

    self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

    self._ghost_model = None
    self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)

    pos_ids, _ = self.robot.find_joints(
      cfg.tracked_pos_joint_names, preserve_order=True
    )
    vel_ids, _ = self.robot.find_joints(
      cfg.tracked_vel_joint_names, preserve_order=True
    )
    self.tracked_pos_joint_ids = torch.tensor(
      pos_ids, dtype=torch.long, device=self.device
    )
    self.tracked_vel_joint_ids = torch.tensor(
      vel_ids, dtype=torch.long, device=self.device
    )
    self.non_wheel_body_local_ids = torch.tensor(
      [i for i, name in enumerate(cfg.body_names) if "wheel" not in name],
      dtype=torch.long,
      device=self.device,
    )

  @property
  def command(self) -> torch.Tensor:
    return torch.cat(
      [
        self.joint_pos[:, self.tracked_pos_joint_ids],
        self.joint_vel[:, self.tracked_vel_joint_ids],
      ],
      dim=1,
    )

  def _update_metrics(self):
    super()._update_metrics()
    nw = self.non_wheel_body_local_ids
    self.metrics["error_body_rot"] = quat_error_magnitude(
      self.body_quat_relative_w[:, nw], self.robot_body_quat_w[:, nw]
    ).mean(dim=-1)
    self.metrics["error_body_ang_vel"] = torch.norm(
      self.body_ang_vel_w[:, nw] - self.robot_body_ang_vel_w[:, nw], dim=-1
    ).mean(dim=-1)
    self.metrics["error_joint_pos"] = torch.norm(
      self.joint_pos[:, self.tracked_pos_joint_ids]
      - self.robot_joint_pos[:, self.tracked_pos_joint_ids],
      dim=-1,
    )
    self.metrics["error_joint_vel"] = torch.norm(
      self.joint_vel[:, self.tracked_vel_joint_ids]
      - self.robot_joint_vel[:, self.tracked_vel_joint_ids],
      dim=-1,
    )

  def _adaptive_sampling(self, env_ids: torch.Tensor):
    episode_failed = self._env.termination_manager.terminated[env_ids]
    if torch.any(episode_failed):
      failed_ts = torch.clamp(
        self.time_steps[env_ids][episode_failed],
        0,
        self.motion.time_step_total - 1,
      )
      fail_bins = self.frame_to_bin[failed_ts]
      self._current_bin_failed += torch.bincount(
        fail_bins, minlength=self.bin_count
      ).float()

    fail_sum = self.bin_failed_count.sum()
    if float(fail_sum.item()) > 1e-6:
      fail_dist = self.bin_failed_count / fail_sum
    else:
      fail_dist = self.bin_uniform_weights

    u = float(self.cfg.adaptive_uniform_ratio)
    sampling_probabilities = (1.0 - u) * fail_dist + u * self.bin_uniform_weights
    sampling_probabilities = sampling_probabilities / sampling_probabilities.sum()

    sampled_bins = torch.multinomial(
      sampling_probabilities, len(env_ids), replacement=True
    )
    b_starts = self.bin_frame_starts[sampled_bins].float()
    b_spans = (self.bin_frame_ends[sampled_bins] - self.bin_frame_starts[sampled_bins]).float()
    rand_u = sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device)
    sampled_frames = (b_starts + rand_u * b_spans).long()
    sampled_frames = torch.minimum(sampled_frames, self.bin_frame_ends[sampled_bins] - 1)

    self.time_steps[env_ids] = sampled_frames
    self.clip_ids[env_ids] = self.bin_clip_ids[sampled_bins]

    H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
    H_norm = H / math.log(self.bin_count) if self.bin_count > 1 else 1.0
    pmax, imax = sampling_probabilities.max(dim=0)
    self.metrics["sampling_entropy"][:] = H_norm
    self.metrics["sampling_top1_prob"][:] = pmax
    self.metrics["sampling_top1_bin"][:] = imax.float() / max(self.bin_count, 1)

  def _uniform_sampling(self, env_ids: torch.Tensor):
    clips = torch.randint(
      0, self.motion.num_clips, (len(env_ids),), device=self.device
    )
    starts = self.motion.clip_starts[clips].float()
    lengths = self.motion.clip_lengths[clips].float()
    rand_u = sample_uniform(0.0, 1.0, (len(env_ids),), device=self.device)
    frames = (starts + rand_u * lengths).long()
    frames = torch.minimum(frames, self.motion.clip_ends[clips] - 1)
    self.clip_ids[env_ids] = clips
    self.time_steps[env_ids] = frames
    self.metrics["sampling_entropy"][:] = 1.0
    self.metrics["sampling_top1_prob"][:] = 1.0 / max(self.bin_count, 1)
    self.metrics["sampling_top1_bin"][:] = 0.5

  def _resample_command(self, env_ids: torch.Tensor):
    if self.cfg.sampling_mode == "start":
      clip_idx = self.cfg.eval_clip_index % self.motion.num_clips
      self.clip_ids[env_ids] = clip_idx
      self.time_steps[env_ids] = self.motion.clip_starts[clip_idx]
    elif self.cfg.sampling_mode == "uniform":
      self._uniform_sampling(env_ids)
    else:
      assert self.cfg.sampling_mode == "adaptive"
      self._adaptive_sampling(env_ids)

    root_pos = self.body_pos_w[env_ids, 0].clone()
    root_ori = self.body_quat_w[env_ids, 0].clone()
    root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
    root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

    range_list = [
      self.cfg.pose_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_pos += rand_samples[:, 0:3]
    orientations_delta = quat_from_euler_xyz(
      rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
    )
    root_ori = quat_mul(orientations_delta, root_ori)

    range_list = [
      self.cfg.velocity_range.get(key, (0.0, 0.0))
      for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand_samples = sample_uniform(
      ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device
    )
    root_lin_vel += rand_samples[:, :3]
    root_ang_vel += rand_samples[:, 3:]

    joint_pos = self.joint_pos[env_ids].clone()
    joint_vel = self.joint_vel[env_ids].clone()

    # Apply RSI position jitter ONLY to active articulated (non-wheel) joints.
    jitter = sample_uniform(
      lower=self.cfg.joint_position_range[0],
      upper=self.cfg.joint_position_range[1],
      size=(len(env_ids), len(self.tracked_pos_joint_ids)),
      device=self.device,
    )
    joint_pos[:, self.tracked_pos_joint_ids] += jitter

    self._write_reference_state_to_sim(
      env_ids,
      root_pos,
      root_ori,
      root_lin_vel,
      root_ang_vel,
      joint_pos,
      joint_vel,
    )

  def _update_command(self):
    self.time_steps += 1
    clip_ends = self.motion.clip_ends[self.clip_ids]
    env_ids = torch.where(self.time_steps >= clip_ends)[0]
    if env_ids.numel() > 0:
      self._resample_command(env_ids)

    self.update_relative_body_poses()

    if self.cfg.sampling_mode == "adaptive":
      self.bin_failed_count = (
        self.cfg.adaptive_alpha * self._current_bin_failed
        + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
      )
      self._current_bin_failed.zero_()

  def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
    self.time_steps[env_ids] = frame
    self.clip_ids[env_ids] = self.motion.frame_to_clip[frame]
    self._write_reference_state_to_sim(
      env_ids,
      self.body_pos_w[env_ids, 0],
      self.body_quat_w[env_ids, 0],
      self.body_lin_vel_w[env_ids, 0],
      self.body_ang_vel_w[env_ids, 0],
      self.joint_pos[env_ids],
      self.joint_vel[env_ids],
    )


@dataclass(kw_only=True)
class WheeledMotionCommandCfg(MotionCommandCfg):
  tracked_pos_joint_names: tuple[str, ...] = ()
  tracked_vel_joint_names: tuple[str, ...] = ()
  eval_clip_index: int = 0

  def build(self, env: ManagerBasedRlEnv) -> WheeledMotionCommand:
    return WheeledMotionCommand(self, env)
