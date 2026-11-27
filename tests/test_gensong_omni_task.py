"""Unit tests for the unified Gensong Omni whole-body multi-mode RL task."""

from __future__ import annotations

import io
import warnings
from contextlib import redirect_stderr, redirect_stdout

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots import get_gensong_gs_omni_robot_cfg
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_ALL_WHEEL_BODIES,
  GENSONG_OMNI_POS_JOINTS,
  GENSONG_WHEEL_1_JOINTS,
)
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointVelocityActionCfg
from mjlab.tasks.gensong_omni.mdp.actions import OmniWholeBodyPositionActionCfg
from mjlab.tasks.gensong_omni.mdp.commands import (
  MODE_1W_L,
  MODE_1W_R,
  MODE_2W,
  MODE_4W,
  OmniModeCommand,
  OmniVelocityCommand,
)
from mjlab.tasks.gensong_omni.mdp.observations import _contact_body_indices_ordered
from mjlab.tasks.gensong_omni.mdp.symmetry import (
  build_flat_actor_mirror_index_and_sign,
  gensong_omni_symmetry_augmentation,
  mirror_actions,
  mirror_flat_actor_obs,
  mirror_obs_td,
)
from mjlab.tasks.registry import list_tasks, load_env_cfg

TASK_ID = "Mjlab-Gensong-Omni"
FLAT_TASK_ID = "Mjlab-Gensong-Omni-Flat"


def test_gensong_omni_robot_compiles_all_25_actuators_and_4_wheels() -> None:
  robot = Entity(get_gensong_gs_omni_robot_cfg())
  model = robot.compile()
  assert isinstance(model, mujoco.MjModel)
  assert len(GENSONG_OMNI_POS_JOINTS) == 23
  assert len(GENSONG_WHEEL_1_JOINTS) == 2
  # All 4 wheels keep real collision enabled; leg_5 thin bracket disabled.
  for name in ("left_wheel_1_collision", "right_wheel_1_collision"):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0
    assert model.geom_contype[gid] == 1
    assert model.geom_condim[gid] == 6
  for name in ("left_wheel_2_collision", "right_wheel_2_collision"):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0
    assert model.geom_contype[gid] == 1
  for name in ("left_leg_5_collision", "right_leg_5_collision"):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0
    assert model.geom_contype[gid] == 0
  # QDD agile legs verified.
  for name in ("joint_left_leg_3", "joint_right_leg_3", "joint_left_leg_4", "joint_right_leg_4"):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    dof = model.jnt_dofadr[jid]
    assert model.dof_damping[dof] == pytest.approx(4.0)
    assert model.dof_armature[dof] == pytest.approx(1.5)


def test_gensong_omni_registered_and_configured() -> None:
  tasks = list_tasks()
  assert TASK_ID in tasks
  assert FLAT_TASK_ID in tasks

  cfg = load_env_cfg(TASK_ID)
  joint_pos = cfg.actions["joint_pos"]
  joint_vel = cfg.actions["joint_vel"]
  assert isinstance(joint_pos, OmniWholeBodyPositionActionCfg)
  assert isinstance(joint_vel, JointVelocityActionCfg)
  assert tuple(joint_pos.actuator_names) == GENSONG_OMNI_POS_JOINTS
  assert tuple(joint_vel.actuator_names) == GENSONG_WHEEL_1_JOINTS

  for term in (
    "track_lin_vel_xy",
    "track_ang_vel_z",
    "track_height_exp",
    "aux_link_mode_track",
    "aux_link_parallel_pen",
    "four_wheel_preload",
    "two_wheel_ground_parallel_x",
    "stair_staggered_stance",
    "stair_alternating_lift",
    "one_wheel_stance_lift",
    "one_wheel_com_align",
    "one_wheel_hold_still",
    "arm_abduction_limit_pen",
    "arm_symmetry_pen",
    "arm_human_posture_reg",
    "arm_human_swing_track",
  ):
    assert term in cfg.rewards


def test_gensong_omni_env_modes_and_symmetry_involution() -> None:
  device = get_test_device()
  cfg = load_env_cfg(FLAT_TASK_ID)
  cfg.scene.num_envs = 4

  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
      env = ManagerBasedRlEnv(cfg=cfg, device=device)
      try:
        obs, _ = env.reset()
        assert env.action_manager.total_action_dim == 25
        # Verify position action target order strictly matches GENSONG_OMNI_POS_JOINTS!
        pos_term = env.action_manager.get_term("joint_pos")
        assert tuple(pos_term.target_names) == GENSONG_OMNI_POS_JOINTS

        # Verify ordered wheel contact slots strictly match (w1_L, w1_R, w2_L, w2_R)!
        csensor = env.scene["contact_forces"]
        sel_wheels = _contact_body_indices_ordered(csensor, GENSONG_ALL_WHEEL_BODIES)
        primary_names = []
        for slot in csensor._slots:
          if slot.primary_name not in primary_names:
            primary_names.append(slot.primary_name)
        assert tuple(primary_names[i] for i in sel_wheels) == GENSONG_ALL_WHEEL_BODIES

        # Verify flat 577D gather/sign mirror tables match mirror_flat_actor_obs 1:1.
        obs_perm, obs_sign, act_perm, act_sign = build_flat_actor_mirror_index_and_sign(device)
        rnd577 = torch.randn((4, 577), device=device)
        assert torch.allclose(
          rnd577[:, obs_perm] * obs_sign, mirror_flat_actor_obs(rnd577), atol=1e-6
        )
        rnd25 = torch.randn((4, 25), device=device)
        assert torch.allclose(rnd25[:, act_perm] * act_sign, mirror_actions(rnd25), atol=1e-6)
        obs_tensors = {k: v for k, v in obs.items() if isinstance(v, torch.Tensor)}
        assert obs_tensors["actor"].shape == (4, 79)
        assert obs_tensors["obsHistory"].shape == (4, 395)
        assert obs_tensors["perception"].shape == (4, 94)
        assert obs_tensors["commands"].shape == (4, 9)
        assert obs_tensors["critic"].shape == (4, 205)

        # Verify exact left-right mirror involution on obs and 25D actions.
        from tensordict import TensorDict

        obs_td = TensorDict(obs_tensors, batch_size=[4], device=device)
        action = torch.randn((4, 25), device=device)
        obs_m2 = mirror_obs_td(mirror_obs_td(obs_td))
        for k in obs_tensors:
          v_orig = obs_td[k]
          v_mir = obs_m2[k]
          assert isinstance(v_orig, torch.Tensor) and isinstance(v_mir, torch.Tensor)
          assert torch.allclose(v_mir, v_orig, atol=1e-5), f"Mirror failed for {k}"
        assert torch.allclose(mirror_actions(mirror_actions(action)), action, atol=1e-5)

        obs_aug, act_aug = gensong_omni_symmetry_augmentation(env, obs_td, action)
        assert obs_aug is not None and act_aug is not None
        assert obs_aug.batch_size[0] == 8
        assert act_aug.shape == (8, 25)

        # Exercise manual gamepad commands across all 4 modes + height + stair override.
        mode_term = env.command_manager.get_term("omni_mode")
        vel_term = env.command_manager.get_term("base_velocity")
        assert isinstance(mode_term, OmniModeCommand)
        assert isinstance(vel_term, OmniVelocityCommand)

        for mode, h, ov in (
          (MODE_4W, 1.20, 0.0),
          (MODE_2W, 1.05, 0.0),
          (MODE_2W, 1.25, 1.0),
          (MODE_1W_L, 1.29, 0.0),
          (MODE_1W_R, 1.29, 0.0),
        ):
          mode_term.set_manual_command(mode=mode, target_height=h, stair_override=ov)
          vel_term.set_manual_velocity(vx=0.5, wz=0.3)
          obs, rew, term, trunc, _ = env.step(torch.zeros((4, 25), device=device))
          assert torch.isfinite(rew).all()
          cmd_t = obs["commands"]
          perc_t = obs["perception"]
          assert isinstance(cmd_t, torch.Tensor) and isinstance(perc_t, torch.Tensor)
          if mode in (MODE_1W_L, MODE_1W_R):
            # 1W mode must clamp commanded velocity strictly to zero.
            assert torch.allclose(
              cmd_t[:, :3], torch.zeros((4, 3), device=device), atol=1e-5
            )
          if mode == MODE_2W and ov == 1.0:
            # Manual stair override activates effective stair regime even on flat.
            assert torch.allclose(
              perc_t[:, 0], torch.ones(4, device=device), atol=1e-3
            )
      finally:
        env.close()
