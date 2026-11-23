"""Tests for the standalone Gensong EasyWheel task."""

import io
import warnings
from contextlib import redirect_stderr, redirect_stdout

import mujoco
import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots import (
  GENSONG_GS_EASYWHEEL_JOINT_POS_SCALE,
  GENSONG_GS_EASYWHEEL_JOINT_VEL_SCALE,
  get_gensong_gs_robot_cfg,
)
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  FULL_COLLISION,
  GENSONG_LEG_JOINTS,
  GENSONG_WHEEL_1_JOINTS,
  GENSONG_WHEEL_2_JOINTS,
  LEG_GEOM_RE,
  WHEEL_GEOM_RE,
  WHEEL_GEOM_RE_2,
)
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.tasks.gensong_easywheel.mdp import WheelModeCommandCfg
from mjlab.tasks.registry import load_env_cfg

TASK_ID = "Mjlab-Gensong-EasyWheel-Flat"
SWITCH_TASK_ID = "Mjlab-Gensong-EasyWheel-Flat-Switch-2W"


def test_gensong_robot_compiles() -> None:
  robot = Entity(get_gensong_gs_robot_cfg())
  model = robot.compile()
  assert isinstance(model, mujoco.MjModel)
  assert model.nu == 25
  actuator_names = {model.actuator(i).name for i in range(model.nu)}
  assert set(GENSONG_WHEEL_1_JOINTS).issubset(actuator_names)
  assert actuator_names.isdisjoint(GENSONG_WHEEL_2_JOINTS)


def test_gensong_easywheel_config_shapes() -> None:
  cfg = load_env_cfg(TASK_ID)
  assert "joint_pos" in cfg.actions
  assert "joint_vel" in cfg.actions

  joint_pos = cfg.actions["joint_pos"]
  joint_vel = cfg.actions["joint_vel"]
  assert isinstance(joint_pos, JointPositionActionCfg)
  assert isinstance(joint_vel, JointVelocityActionCfg)
  assert joint_pos.scale == GENSONG_GS_EASYWHEEL_JOINT_POS_SCALE
  assert joint_vel.scale == GENSONG_GS_EASYWHEEL_JOINT_VEL_SCALE
  assert tuple(joint_pos.actuator_names) == GENSONG_LEG_JOINTS
  assert tuple(joint_vel.actuator_names) == GENSONG_WHEEL_1_JOINTS


def test_gensong_easywheel_reward_and_event_names() -> None:
  cfg = load_env_cfg(TASK_ID)
  reward_names = {
    "keep_balance",
    "stand_still",
    "rew_lin_vel_xy",
    "rew_ang_vel_z",
    "rew_same_foot_x_position",
    "pen_action_rate",
    "pen_action_smoothness",
    "pen_non_wheel_joint_deviation",
    "pen_joint_vel_wheel_l2",
    "pen_feet_distance",
    "pen_flat_orientation_l2",
    "pen_base_height",
  }
  event_names = {
    "add_base_mass",
    "add_link_mass",
    "radomize_rigid_body_mass_inertia",
    "robot_physics_material",
    "front_wheel_physics_material",
    "rear_wheel_physics_material",
    "robot_joint_stiffness_and_damping",
    "robot_center_of_mass",
    "reset_robot_base",
    "reset_robot_joints",
    "push_robot",
  }
  assert reward_names.issubset(cfg.rewards.keys())
  assert event_names.issubset(cfg.events.keys())


def test_gensong_easywheel_play_overrides() -> None:
  cfg = load_env_cfg(TASK_ID, play=True)
  assert cfg.episode_length_s >= 1e9
  assert not cfg.observations["actor"].enable_corruption
  assert "push_robot" not in cfg.events


def test_gensong_easywheel_push_event_config() -> None:
  cfg = load_env_cfg(TASK_ID)
  push_cfg = cfg.events["push_robot"]
  assert isinstance(push_cfg, EventTermCfg)
  assert push_cfg.mode == "interval"
  assert push_cfg.interval_range_s == (0.0, 0.0)
  assert push_cfg.func == envs_mdp.apply_external_force_torque_stochastic
  assert push_cfg.params["probability"] == 0.002


def test_gensong_full_collision_cfg() -> None:
  cfg = get_gensong_gs_robot_cfg()
  assert cfg.collisions == (FULL_COLLISION,)
  assert FULL_COLLISION.geom_names_expr == (".*_collision",)
  assert FULL_COLLISION.condim == {
    LEG_GEOM_RE: 3,
    WHEEL_GEOM_RE: 6,
    WHEEL_GEOM_RE_2: 3,
    ".*_collision": 3,
  }
  assert FULL_COLLISION.priority == {
    LEG_GEOM_RE: 1,
    WHEEL_GEOM_RE: 3,
    WHEEL_GEOM_RE_2: 2,
  }
  assert FULL_COLLISION.friction == {
    LEG_GEOM_RE: (0.6, 0.01, 0.0001),
    WHEEL_GEOM_RE: (1.0, 0.02, 0.0002),
    WHEEL_GEOM_RE_2: (0.01, 0.005, 0.00005),
  }


def test_gensong_easywheel_switch_config() -> None:
  cfg = load_env_cfg(SWITCH_TASK_ID)
  assert "joint_pos" in cfg.actions
  assert "joint_vel" in cfg.actions

  joint_pos = cfg.actions["joint_pos"]
  joint_vel = cfg.actions["joint_vel"]
  assert isinstance(joint_pos, JointPositionActionCfg)
  assert isinstance(joint_vel, JointVelocityActionCfg)
  assert tuple(joint_pos.actuator_names) == GENSONG_LEG_JOINTS
  assert tuple(joint_vel.actuator_names) == GENSONG_WHEEL_1_JOINTS

  assert "base_velocity" in cfg.commands
  assert "wheel_mode" in cfg.commands
  wheel_mode = cfg.commands["wheel_mode"]
  assert isinstance(wheel_mode, WheelModeCommandCfg)
  assert wheel_mode.resampling_time_range == (2.0, 5.0)
  assert wheel_mode.two_wheel_probability == 0.5

  assert "wheel_mode" in cfg.observations["commands"].terms
  assert "rew_front_wheel_contact_4w" in cfg.rewards
  assert "rew_front_wheel_lift_2w" in cfg.rewards
  assert "front_wheel_touchdown_in_two_wheel_mode" in cfg.terminations


def test_gensong_easywheel_switch_play_overrides() -> None:
  cfg = load_env_cfg(SWITCH_TASK_ID, play=True)
  assert cfg.episode_length_s >= 1e9
  assert not cfg.observations["actor"].enable_corruption
  assert "push_robot" not in cfg.events


@pytest.mark.slow
@pytest.mark.parametrize("task_id", [TASK_ID, SWITCH_TASK_ID])
def test_gensong_easywheel_env_smoke(task_id: str) -> None:
  device = get_test_device()
  cfg = load_env_cfg(task_id)
  cfg.scene.num_envs = 1

  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
      env = ManagerBasedRlEnv(cfg=cfg, device=device)
      try:
        env.reset()
        action = torch.zeros(
          (env.num_envs, env.action_manager.total_action_dim), device=env.device
        )
        env.step(action)
      finally:
        env.close()


def test_new_switch_task_has_transition_grace_and_independent_registration() -> None:
  cfg = load_env_cfg("Mjlab-Gensong-EasyWheel-ModeSwitch")
  assert "front_wheel_touchdown_in_two_wheel_mode" not in cfg.terminations
  assert cfg.commands["wheel_mode"].resampling_time_range == (4.0, 8.0)
  assert cfg.observations["commands"].terms["wheel_mode"] is not None
  assert load_env_cfg(SWITCH_TASK_ID).terminations["front_wheel_touchdown_in_two_wheel_mode"].params.get("grace_period_s") is None


def test_wheel_mode_elapsed_resets_only_on_mode_change() -> None:
  from types import SimpleNamespace
  from mjlab.tasks.gensong_easywheel.mdp.commands import WheelModeCommand

  command = object.__new__(WheelModeCommand)
  command._mode = torch.zeros((2, 1))
  command.mode_elapsed = torch.tensor([3.0, 4.0])
  command._env = SimpleNamespace(device="cpu")
  ids = torch.tensor([0, 1])
  command.set_mode(ids, torch.tensor([1.0, 0.0]))
  assert command.command[:, 0].tolist() == [1.0, 0.0]
  assert command.mode_elapsed.tolist() == [0.0, 4.0]


def test_new_switch_task_allows_learning_after_touchdown() -> None:
  cfg = load_env_cfg("Mjlab-Gensong-EasyWheel-ModeSwitch")
  assert "front_wheel_touchdown_in_two_wheel_mode" not in cfg.terminations
  assert cfg.rewards["pen_front_wheel_contact_2w"].weight < 0


def test_two_wheel_task_has_distinct_initial_pose() -> None:
  cfg = load_env_cfg("Mjlab-Gensong-EasyWheel-TwoWheel")
  assert cfg.scene.entities["robot"].init_state.joint_pos["joint_left_leg_3"] > 0.1
  assert cfg.scene.entities["robot"].init_state.pos[2] < 1.4
  assert "wheel_mode" not in cfg.commands
  assert cfg.actions["joint_pos"].scale > 0.03


def test_guided_switch_has_separate_auxiliary_wheel_targets() -> None:
  cfg = load_env_cfg("Mjlab-Gensong-EasyWheel-GuidedSwitch")
  assert "auxiliary_wheel_mode" in cfg.rewards
  assert cfg.rewards["auxiliary_wheel_mode"].weight > 0
  assert len(cfg.rewards["two_wheel_pose"].params["asset_cfg"].joint_names) == 4


def test_guided_switch_mode_specific_height_and_leg5_reference() -> None:
  cfg = load_env_cfg('Mjlab-Gensong-EasyWheel-GuidedSwitch')
  assert cfg.rewards['pen_base_height'].func.__name__ == 'mode_conditioned_base_height'
  assert cfg.rewards['pen_non_wheel_joint_deviation'].func.__name__ == 'mode_conditioned_joint_deviation'
  assert cfg.rewards['auxiliary_wheel_mode'].func.__name__ == 'auxiliary_wheel_mode_tracking'


def test_guided_switch_leg5_action_scale_and_limits() -> None:
  cfg = load_env_cfg('Mjlab-Gensong-EasyWheel-GuidedSwitch')
  action = cfg.actions['joint_pos']
  assert action.scale['joint_.*_leg_5'] == 0.6
  assert action.clip['joint_left_leg_5'] == (-1.30, -0.02)
  assert action.clip['joint_right_leg_5'] == (0.02, 1.30)


def test_folded_two_wheel_initial_targets() -> None:
  cfg = load_env_cfg('Mjlab-Gensong-EasyWheel-TwoWheelFolded')
  joints = cfg.scene.entities['robot'].init_state.joint_pos
  assert joints['joint_left_leg_5'] == -0.1
  assert joints['joint_right_leg_5'] == 0.1
  assert cfg.rewards['two_wheel_clearance'].params['target_height'] == 0.01


def test_lift_switch_uses_raised_wheel_reference() -> None:
  cfg = load_env_cfg('Mjlab-Gensong-EasyWheel-LiftSwitch')
  assert 'auxiliary_wheel_mode' not in cfg.rewards
  assert cfg.rewards['lift_pose'].weight > 0
  assert cfg.rewards['lift_pose'].params['asset_cfg'].joint_names == (
    'joint_left_leg_3', 'joint_left_leg_4', 'joint_left_leg_5',
    'joint_right_leg_3', 'joint_right_leg_4', 'joint_right_leg_5',
  )
