"""Unit tests for Gensong GS 2W skating/motion imitation task."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.gensong_skate_tracking.config.env_cfgs import (
  gensong_2w_skate_tracking_env_cfg,
)
from mjlab.tasks.gensong_skate_tracking.mdp import WheeledMotionCommandCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg


def _make_dummy_motion_npz(path: Path, n_frames: int = 30, n_joints: int = 27, n_bodies: int = 28) -> Path:
  """Create a minimal valid 2W motion NPZ for unit testing without external data."""
  joint_pos = np.zeros((n_frames, n_joints), dtype=np.float32)
  joint_vel = np.zeros((n_frames, n_joints), dtype=np.float32)
  body_pos_w = np.zeros((n_frames, n_bodies, 3), dtype=np.float32)
  body_pos_w[:, :, 2] = 1.314
  body_quat_w = np.zeros((n_frames, n_bodies, 4), dtype=np.float32)
  body_quat_w[:, :, 0] = 1.0
  body_lin_vel_w = np.zeros((n_frames, n_bodies, 3), dtype=np.float32)
  body_ang_vel_w = np.zeros((n_frames, n_bodies, 3), dtype=np.float32)
  np.savez(
    path,
    fps=np.array([50], dtype=np.int64),
    joint_pos=joint_pos,
    joint_vel=joint_vel,
    body_pos_w=body_pos_w,
    body_quat_w=body_quat_w,
    body_lin_vel_w=body_lin_vel_w,
    body_ang_vel_w=body_ang_vel_w,
  )
  return path


def test_task_registered():
  tasks = list_tasks()
  assert "Mjlab-Tracking-Skate-Gensong-2W" in tasks
  assert "Mjlab-Tracking-Skate-Gensong-2W-NoStateEst" in tasks
  assert "Mjlab-Tracking-Skate-Gensong-2W-Multi" in tasks
  assert "Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst" in tasks


@pytest.mark.parametrize("has_state_est", [True, False])
def test_env_step_and_shapes(tmp_path: Path, has_state_est: bool):
  npz_path = _make_dummy_motion_npz(tmp_path / "dummy.npz")
  cfg = gensong_2w_skate_tracking_env_cfg(has_state_estimation=has_state_est)
  cfg.scene.num_envs = 4
  cmd_cfg = cfg.commands["motion"]
  assert isinstance(cmd_cfg, WheeledMotionCommandCfg)
  cmd_cfg.motion_file = str(npz_path)

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset()
    assert env.action_manager.total_action_dim == 23
    assert torch.isfinite(obs["actor"]).all()
    assert torch.isfinite(obs["critic"]).all()

    for _ in range(5):
      act = torch.zeros((4, 23), device=device)
      obs, rew, term, trunc, _ = env.step(act)
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(rew).all()
      assert term.shape == (4,)
      assert trunc.shape == (4,)
  finally:
    env.close()


def test_load_env_cfg_api():
  cfg = load_env_cfg("Mjlab-Tracking-Skate-Gensong-2W")
  assert isinstance(cfg.commands["motion"], WheeledMotionCommandCfg)
  multi_cfg = load_env_cfg("Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst")
  assert isinstance(multi_cfg.commands["motion"], WheeledMotionCommandCfg)


def test_multi_motion_manifest_and_clip_boundaries(tmp_path: Path):
  import json

  clip_a = _make_dummy_motion_npz(tmp_path / "clip_a.npz", n_frames=12)
  clip_b = _make_dummy_motion_npz(tmp_path / "clip_b.npz", n_frames=18)
  manifest = tmp_path / "multi.json"
  manifest.write_text(json.dumps({"clips": [str(clip_a), str(clip_b)]}), encoding="utf-8")

  cfg = load_env_cfg("Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst")
  cfg.scene.num_envs = 8
  cmd_cfg = cfg.commands["motion"]
  assert isinstance(cmd_cfg, WheeledMotionCommandCfg)
  cmd_cfg.motion_file = str(manifest)

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset()
    cmd = env.command_manager.get_term("motion")
    assert cmd.motion.num_clips == 2
    assert cmd.motion.time_step_total == 30
    assert torch.isfinite(obs["actor"]).all()

    # Force all envs to the final frame of clip 0 (index 11) and step once:
    # clip-boundary safety MUST resample rather than bleeding into clip 1 frame 12 without updating clip_ids.
    cmd.clip_ids[:] = 0
    cmd.time_steps[:] = 11
    act = torch.zeros((8, 23), device=device)
    env.step(act)
    assert torch.all(cmd.clip_ids == cmd.motion.frame_to_clip[cmd.time_steps])
    assert torch.all(cmd.time_steps < cmd.motion.clip_ends[cmd.clip_ids])
    assert torch.all(cmd.time_steps >= cmd.motion.clip_starts[cmd.clip_ids])
  finally:
    env.close()
