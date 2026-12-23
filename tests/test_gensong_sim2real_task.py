"""Tests for Gensong Sim2Real Stage 1 (4W) and Stage 2 (2W) RL tasks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import yaml

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  SIM2REAL_2W_WHEEL_TORQUE_SCALE,
  SIM2REAL_4W_WHEEL_VEL_CLIP,
  SIM2REAL_UPPER_JOINTS,
  SIM2REAL_WHEEL_JOINTS,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.gensong_sim2real.config.env_cfgs import (
  SIM2REAL_ACTOR_OBS_DIM,
  gensong_sim2real_2w_env_cfg,
  gensong_sim2real_4w_env_cfg,
)
from mjlab.tasks.gensong_sim2real.mdp.actions import LegPositionWithLockedUpperAction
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


def test_delay_update_period_is_500_physics_steps_for_4w_and_2w() -> None:
  """delay_update_period must be 500 (1.0 s at 500 Hz) for all delayed actuators."""
  for cfg in (
    gensong_sim2real_4w_env_cfg(play=False, enable_dr=True),
    gensong_sim2real_2w_env_cfg(play=False, enable_dr=True),
  ):
    robot_cfg = cfg.scene.entities["robot"]
    assert robot_cfg.articulation is not None
    actuators = robot_cfg.articulation.actuators
    assert len(actuators) > 0
    for act in actuators:
      assert act.delay_max_lag > 0
      assert act.delay_update_period == 500


def test_leg_position_action_subtracts_encoder_bias_and_actor_obs_is_biased() -> None:
  """LegPositionWithLockedUpperAction must subtract encoder_bias on active & locked joints."""
  cfg = gensong_sim2real_4w_env_cfg(play=True, enable_dr=False)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    env.reset()
    robot = env.scene["robot"]
    leg_term = env.action_manager.get_term("leg_pos")
    assert isinstance(leg_term, LegPositionWithLockedUpperAction)

    active_ids = leg_term._active_ids
    locked_ids = leg_term._locked_ids
    upper_ids, _ = robot.find_joints(SIM2REAL_UPPER_JOINTS)
    upper_ids_t = torch.tensor(upper_ids, dtype=torch.long)

    # Set distinct non-zero encoder_bias on env 1 only (env 0 stays 0).
    robot.data.encoder_bias.zero_()
    leg_bias = 0.015
    upper_bias = -0.012
    robot.data.encoder_bias[1, active_ids] = leg_bias
    robot.data.encoder_bias[1, upper_ids_t] = upper_bias

    # Apply identical action across both envs.
    raw_act = torch.zeros((2, 12), dtype=torch.float32)
    raw_act[:, 2] = 0.4  # non-zero leg_3 residual
    env.action_manager.process_action(raw_act)
    env.action_manager.apply_action()

    # Active leg targets in env 1 must equal env 0 targets minus leg_bias.
    torch.testing.assert_close(
      robot.data.joint_pos_target[1, active_ids],
      robot.data.joint_pos_target[0, active_ids] - leg_bias,
      atol=1e-6,
      rtol=0.0,
    )
    # Locked upper targets in env 1 must subtract upper_bias; joint_head bias is 0.
    torch.testing.assert_close(
      robot.data.joint_pos_target[1, upper_ids_t],
      robot.data.joint_pos_target[0, upper_ids_t] - upper_bias,
      atol=1e-6,
      rtol=0.0,
    )
    head_id = robot.find_joints(("joint_head",))[0][0]
    assert head_id in locked_ids.tolist()
    assert robot.data.joint_pos_target[1, head_id].item() == pytest.approx(
      robot.data.joint_pos_target[0, head_id].item(), abs=1e-6
    )

    # Verify actor joint_pos_rel uses biased=True while critic stays unbiased.
    assert cfg.observations["actor"].terms["joint_pos_rel"].params.get("biased") is True
    assert not cfg.observations["critic"].terms["joint_pos_rel"].params.get(
      "biased", False
    )
    obs_actor_term = env.observation_manager.compute_group("actor", update_history=True)
    obs_critic_term = env.observation_manager.compute_group(
      "critic", update_history=True
    )
    assert isinstance(obs_actor_term, torch.Tensor)
    assert isinstance(obs_critic_term, torch.Tensor)
    # Latest frame of joint_pos_rel in actor (Term-Major: 3*8 + 3*8 + 5*8 = 88, 8*22 = 176,
    # last frame starts at 88 + 7*22 = 242, first 12 are SIM2REAL_UPPER_JOINTS, next 10 are legs).
    actor_jpos_latest = obs_actor_term[:, 242 : 242 + 22]
    # Critic joint_pos_rel starts at 3 (lin_vel) + 3 + 3 + 5 = 14.
    critic_jpos = obs_critic_term[:, 14 : 14 + 22]
    torch.testing.assert_close(
      actor_jpos_latest[0], critic_jpos[0], atol=1e-6, rtol=0.0
    )
    torch.testing.assert_close(
      actor_jpos_latest[1, :12] - critic_jpos[1, :12],
      torch.full((12,), upper_bias),
      atol=1e-6,
      rtol=0.0,
    )
    torch.testing.assert_close(
      actor_jpos_latest[1, 12:] - critic_jpos[1, 12:],
      torch.full((10,), leg_bias),
      atol=1e-6,
      rtol=0.0,
    )
  finally:
    env.close()


def test_4w_and_2w_wheel_cmd_action_clipping() -> None:
  """4W wheel_cmd must clip to +/-15.0 rad/s; 2W wheel_cmd must clip to +/-18.0 Nm."""
  # 4W velocity mode
  cfg_4w = gensong_sim2real_4w_env_cfg(play=True, enable_dr=False)
  cfg_4w.scene.num_envs = 2
  env_4w = ManagerBasedRlEnv(cfg=cfg_4w, device="cpu")
  try:
    env_4w.reset()
    robot = env_4w.scene["robot"]
    wheel_ids, _ = robot.find_joints(SIM2REAL_WHEEL_JOINTS)
    act = torch.zeros((2, 12), dtype=torch.float32)
    act[0, 10:12] = 10.0  # 10 * 6.0 = +60 -> clipped to +15.0
    act[1, 10:12] = -10.0  # -10 * 6.0 = -60 -> clipped to -15.0
    env_4w.action_manager.process_action(act)
    env_4w.action_manager.apply_action()
    torch.testing.assert_close(
      robot.data.joint_vel_target[0, wheel_ids],
      torch.full((2,), SIM2REAL_4W_WHEEL_VEL_CLIP),
      atol=1e-6,
      rtol=0.0,
    )
    torch.testing.assert_close(
      robot.data.joint_vel_target[1, wheel_ids],
      torch.full((2,), -SIM2REAL_4W_WHEEL_VEL_CLIP),
      atol=1e-6,
      rtol=0.0,
    )
  finally:
    env_4w.close()

  # 2W direct torque mode
  cfg_2w = gensong_sim2real_2w_env_cfg(play=True, wheel_mode="torque", enable_dr=False)
  cfg_2w.scene.num_envs = 2
  env_2w = ManagerBasedRlEnv(cfg=cfg_2w, device="cpu")
  try:
    env_2w.reset()
    robot = env_2w.scene["robot"]
    wheel_ids, _ = robot.find_joints(SIM2REAL_WHEEL_JOINTS)
    act = torch.zeros((2, 12), dtype=torch.float32)
    act[0, 10:12] = 10.0
    act[1, 10:12] = -10.0
    env_2w.action_manager.process_action(act)
    env_2w.action_manager.apply_action()
    torch.testing.assert_close(
      robot.data.joint_effort_target[0, wheel_ids],
      torch.full((2,), SIM2REAL_2W_WHEEL_TORQUE_SCALE),
      atol=1e-6,
      rtol=0.0,
    )
    torch.testing.assert_close(
      robot.data.joint_effort_target[1, wheel_ids],
      torch.full((2,), -SIM2REAL_2W_WHEEL_TORQUE_SCALE),
      atol=1e-6,
      rtol=0.0,
    )
  finally:
    env_2w.close()


def test_wheel1_dr_randomizes_effort_and_4w_vel_gain_without_breaking_2w() -> None:
  """wheel_1 DR randomizes effort_limit in 4W/2W and velocity_damping in 4W only."""
  num_envs = 16
  # 4W: velocity_damping in [0.80, 1.20]*1.8 and effort_limit in [0.85, 1.05]*18.0
  cfg_4w = gensong_sim2real_4w_env_cfg(play=False, enable_dr=True)
  cfg_4w.scene.num_envs = num_envs
  env_4w = ManagerBasedRlEnv(cfg=cfg_4w, device="cpu")
  try:
    env_4w.reset()
    robot = env_4w.scene["robot"]
    local_w_ids, _ = robot.find_actuators(SIM2REAL_WHEEL_JOINTS)
    global_w_ids = robot.indexing.ctrl_ids[local_w_ids]

    kv_gain = env_4w.sim.model.actuator_gainprm[:, global_w_ids, 0]
    kv_bias = env_4w.sim.model.actuator_biasprm[:, global_w_ids, 2]
    eff_lo = env_4w.sim.model.actuator_forcerange[:, global_w_ids, 0]
    eff_hi = env_4w.sim.model.actuator_forcerange[:, global_w_ids, 1]

    torch.testing.assert_close(kv_bias, -kv_gain, atol=1e-6, rtol=0.0)
    assert float(kv_gain.min()) >= 1.8 * 0.80 - 1e-5
    assert float(kv_gain.max()) <= 1.8 * 1.20 + 1e-5
    assert float(kv_gain.std()) > 0.01

    torch.testing.assert_close(eff_lo, -eff_hi, atol=1e-6, rtol=0.0)
    assert float(eff_hi.min()) >= 18.0 * 0.85 - 1e-4
    assert float(eff_hi.max()) <= 18.0 * 1.05 + 1e-4
    assert float(eff_hi.std()) > 0.05

    # Step to confirm runtime simulation is clean
    obs, rew, _, _, _ = env_4w.step(torch.zeros((num_envs, 12), dtype=torch.float32))
    assert torch.all(torch.isfinite(obs["actor"]))
    assert torch.all(torch.isfinite(rew))
  finally:
    env_4w.close()

  # 2W: effort_limit randomized in [0.85, 1.05]*18.0; kd remains 0 / motor gain 1.0
  cfg_2w = gensong_sim2real_2w_env_cfg(play=False, enable_dr=True, wheel_mode="torque")
  cfg_2w.scene.num_envs = num_envs
  env_2w = ManagerBasedRlEnv(cfg=cfg_2w, device="cpu")
  try:
    env_2w.reset()
    robot = env_2w.scene["robot"]
    local_w_ids, _ = robot.find_actuators(SIM2REAL_WHEEL_JOINTS)
    global_w_ids = robot.indexing.ctrl_ids[local_w_ids]

    motor_gain = env_2w.sim.model.actuator_gainprm[:, global_w_ids, 0]
    eff_lo = env_2w.sim.model.actuator_forcerange[:, global_w_ids, 0]
    eff_hi = env_2w.sim.model.actuator_forcerange[:, global_w_ids, 1]

    torch.testing.assert_close(
      motor_gain, torch.ones_like(motor_gain), atol=1e-6, rtol=0.0
    )
    torch.testing.assert_close(eff_lo, -eff_hi, atol=1e-6, rtol=0.0)
    assert float(eff_hi.min()) >= 18.0 * 0.85 - 1e-4
    assert float(eff_hi.max()) <= 18.0 * 1.05 + 1e-4
    assert float(eff_hi.std()) > 0.05

    obs, rew, _, _, _ = env_2w.step(torch.zeros((num_envs, 12), dtype=torch.float32))
    assert torch.all(torch.isfinite(obs["actor"]))
    assert torch.all(torch.isfinite(rew))
  finally:
    env_2w.close()


def test_export_deployment_preserves_asymmetric_vx_clamps(tmp_path: Path) -> None:
  """Exported deploy.yaml and ros2_policy.yaml must carry min_cmd_vx & max_cmd_vx."""
  script = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "sim2real"
    / "export_deployment.py"
  )
  spec = importlib.util.spec_from_file_location("export_deployment", script)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)

  out_4w = tmp_path / "bundle_4w"
  mod.export_sim2real_bundle(out_dir=out_4w, phase="4w", allow_untrained_smoke=True)
  deploy_4w = yaml.safe_load((out_4w / "deploy.yaml").read_text(encoding="utf-8"))
  ros2_4w = yaml.safe_load((out_4w / "ros2_policy.yaml").read_text(encoding="utf-8"))
  sh_4w = ros2_4w["/**"]["ros__parameters"]

  assert deploy_4w["safety_limits"]["min_cmd_vx"] == pytest.approx(-0.50)
  assert deploy_4w["safety_limits"]["max_cmd_vx"] == pytest.approx(0.60)
  assert sh_4w["min_cmd_vx"] == pytest.approx(-0.50)
  assert sh_4w["max_cmd_vx"] == pytest.approx(0.60)
