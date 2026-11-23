"""Tests for the Gensong 2W multi-terrain & stair-climbing task."""

from __future__ import annotations

import io
import warnings
from contextlib import redirect_stderr, redirect_stdout

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots import get_gensong_gs_2w_robot_cfg
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_LEG_JOINTS,
  GENSONG_WHEEL_1_JOINTS,
)
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

TASK_ID = "Mjlab-Gensong-2W-Stair"
FLAT_TASK_ID = "Mjlab-Gensong-2W-Stair-Flat"


def test_gensong_2w_robot_compiles_and_disables_aux_wheels() -> None:
  robot = Entity(get_gensong_gs_2w_robot_cfg())
  model = robot.compile()
  assert isinstance(model, mujoco.MjModel)
  for name in (
    "left_wheel_2_collision",
    "right_wheel_2_collision",
    "left_leg_5_collision",
    "right_leg_5_collision",
  ):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0
    assert model.geom_contype[gid] == 0
    assert model.geom_conaffinity[gid] == 0
  for name in ("left_wheel_1_collision", "right_wheel_1_collision"):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0
    assert model.geom_contype[gid] == 1
    assert model.geom_condim[gid] == 6
  for name in ("joint_left_leg_3", "joint_right_leg_3", "joint_left_leg_4", "joint_right_leg_4"):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    dof = model.jnt_dofadr[jid]
    assert model.dof_damping[dof] == pytest.approx(4.0)
    assert model.dof_armature[dof] == pytest.approx(1.5)


def test_gensong_2w_stair_registered_and_configured() -> None:
  tasks = list_tasks()
  assert TASK_ID in tasks
  assert FLAT_TASK_ID in tasks

  cfg = load_env_cfg(TASK_ID)
  joint_pos = cfg.actions["joint_pos"]
  joint_vel = cfg.actions["joint_vel"]
  assert isinstance(joint_pos, JointPositionActionCfg)
  assert isinstance(joint_vel, JointVelocityActionCfg)
  assert tuple(joint_pos.actuator_names) == GENSONG_2W_LEG_JOINTS
  assert tuple(joint_vel.actuator_names) == GENSONG_WHEEL_1_JOINTS

  # Verify dual-regime reward terms exist.
  for term in (
    "ground_parallel_x",
    "ground_leg_symmetry",
    "ground_leg_vel_l2",
    "ground_both_wheels_grounded",
    "ground_wheel_drive_align",
    "stair_staggered_stance",
    "stair_alternating_lift",
    "stair_feet_air_time",
    "stair_wheel_traction",
  ):
    assert term in cfg.rewards


def test_gensong_2w_stair_env_smoke() -> None:
  device = get_test_device()
  cfg = load_env_cfg(FLAT_TASK_ID)
  cfg.scene.num_envs = 2

  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
      env = ManagerBasedRlEnv(cfg=cfg, device=device)
      try:
        obs, _ = env.reset()
        assert "actor" in obs
        assert "perception" in obs
        assert "obsHistory" in obs
        assert "critic" in obs
        # On flat ground, stair_regime (index 0 of perception) must be ~0.
        assert torch.allclose(
          obs["perception"][:, 0], torch.zeros(2, device=env.device), atol=1e-3
        )
        action = torch.zeros(
          (env.num_envs, env.action_manager.total_action_dim), device=env.device
        )
        obs, rew, term, trunc, _ = env.step(action)
        assert torch.isfinite(rew).all()
        assert not term.any()
      finally:
        env.close()
