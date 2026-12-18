"""Tests for Gensong Sim2Real Stage 1 (4W) and Stage 2 (2W) RL tasks."""

from __future__ import annotations

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.gensong_sim2real.config.env_cfgs import (
  SIM2REAL_ACTOR_OBS_DIM,
  gensong_sim2real_2w_env_cfg,
  gensong_sim2real_4w_env_cfg,
)
from mjlab.tasks.registry import list_tasks


def test_sim2real_tasks_registered() -> None:
  tasks = set(list_tasks())
  assert "Mjlab-Gensong-Sim2Real-4W" in tasks
  assert "Mjlab-Gensong-Sim2Real-2W" in tasks


def test_4w_env_shapes_dr_modes_and_imu_sensor_gravity() -> None:
  cfg = gensong_sim2real_4w_env_cfg(play=False, enable_dr=True)
  cfg.scene.num_envs = 2

  # Verify inertial DR stays on startup only (no Warp set_const cliff on reset)
  for name, term in cfg.events.items():
    if term is None:
      continue
    if "inertia" in name or "payload" in name or "com" in name:
      assert term.mode == "startup", f"Inertial DR {name} must use mode='startup'"

  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    obs, _ = env.reset()
    actor_obs = obs["actor"]
    critic_obs = obs["critic"]
    assert isinstance(actor_obs, torch.Tensor)
    assert isinstance(critic_obs, torch.Tensor)
    assert actor_obs.shape == (2, SIM2REAL_ACTOR_OBS_DIM)
    assert critic_obs.shape == (2, 98)
    assert env.action_manager.total_action_dim == 12
    assert torch.all(torch.isfinite(actor_obs))

    act = torch.zeros((2, 12), dtype=torch.float32)
    for _ in range(3):
      obs, rew, term, trunc, _ = env.step(act)
      step_actor = obs["actor"]
      assert isinstance(step_actor, torch.Tensor)
      assert torch.all(torch.isfinite(step_actor))
      assert torch.all(torch.isfinite(rew))
  finally:
    env.close()


def test_2w_play_env_direct_torque_step() -> None:
  cfg = gensong_sim2real_2w_env_cfg(play=True, wheel_mode="torque")
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    obs, _ = env.reset()
    actor_obs = obs["actor"]
    assert isinstance(actor_obs, torch.Tensor)
    assert actor_obs.shape == (1, SIM2REAL_ACTOR_OBS_DIM)
    obs, rew, _, _, _ = env.step(torch.zeros((1, 12), dtype=torch.float32))
    step_actor = obs["actor"]
    assert isinstance(step_actor, torch.Tensor)
    assert torch.all(torch.isfinite(step_actor))
    assert torch.all(torch.isfinite(rew))
  finally:
    env.close()
