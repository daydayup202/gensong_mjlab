"""P7.5 static mechanics, deployment ABI and real contact smoke tests."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
import pytest
import torch
from scripts.gensong_unit00_bare_flange.p75_clamp_force.evaluate import (
  VARIANTS,
  cases,
  trajectory,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS_HAL_LEGS,
  FLANGES,
  SELF_COLLISION_LINK_GEOMS,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scene import Scene
from mjlab.tasks.gensong_unit00_clamp_force import EXPERIMENT, TASK, control, env_cfg
from mjlab.tasks.gensong_unit00_clamp_force.native import RATE, GuardedClamp
from mjlab.tasks.gensong_unit00_clamp_force.physics import CAP, CENTER, TCP, solve
from mjlab.tasks.gensong_unit00_clamp_force.scene import scene_cfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def test_registration():
  cfg = load_env_cfg(TASK)
  assert load_rl_cfg(TASK).experiment_name == EXPERIMENT
  assert cfg.decimation * cfg.sim.mujoco.timestep == 0.01
  assert cfg.rewards["self_collision"].weight == -8.0
  assert cfg.scene.num_envs == 2048
  assert "privileged" not in cfg.observations["actor"].terms
  assert "privileged" in cfg.observations["critic"].terms
  assert isinstance(cfg.actions["clamp"], control.ClampCfg)
  assert not cfg.actions["clamp"].use_wrist_ft_obs
  assert cfg.actions["clamp"].tcp == TCP()


@pytest.mark.parametrize(
  ("cm", "maximum"), [(0, 82.39), (5, 70.94), (10, 51.28), (15, 38.20)]
)
def test_static_envelope_intersects_all_joints(cm, maximum):
  p = solve(0.4, TCP.extension(cm * 0.01))
  lo, hi = p.interval(0.0)
  assert lo == 0 and hi == pytest.approx(maximum, abs=0.02)
  for mass in (0.2, 0.5, 2.0, 4.0, 6.0):
    lo, hi = p.interval(mass)
    if mass == 6 and cm == 15:
      assert lo > hi
      continue
    assert lo == 0 and hi > 0
    bias = p.gravity + 4.905 * mass * p.up.sum(0)
    slope = p.inward.sum(0)
    assert np.max(np.abs(bias + hi * slope) / CAP) == pytest.approx(1.0)
    assert np.any(np.abs(bias + (hi + 0.001) * slope) > CAP)


def test_tcp_rotation_and_moment_arm():
  tcp = TCP(
    p_tcp_in_flange_L=(0.1, 0.0, 0.0),
    R_tcp_in_flange_L=(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
  )
  f = np.array([30.0, 0.0, 0.0, 0.0, 1.0, 0.0])
  flange_f = tcp.flange_wrench(0, f)
  np.testing.assert_allclose(flange_f, [0, 30, 0, -1, 0, 3])
  np.testing.assert_allclose(tcp.tcp_wrench(0, flange_f), f, atol=1e-12)
  np.testing.assert_allclose(tcp.flange_wrench(1, f), f)
  np.testing.assert_allclose(tcp.tcp_wrench(1, f), f, atol=1e-12)
  with pytest.raises(ValueError):
    TCP(R_tcp_in_flange_R=tuple((-np.eye(3)).flatten())).frame(1)


def test_mujoco_contact_force_sign_and_reference_frame():
  tcp = TCP.extension(0.05)
  m = Scene(scene_cfg(tcp, mobile=True), "cpu").compile()
  assert m.opt.noslip_iterations == 1
  np.testing.assert_allclose(m.actuator_ctrlrange[2:, 1], BODY_EFFORT_LIMITS_HAL_LEGS)
  assert len(SELF_COLLISION_LINK_GEOMS) == 10
  assert all(m.geom(f"robot/{n}").contype == 1 for n in SELF_COLLISION_LINK_GEOMS)
  d = mj.MjData(m)
  d.qpos[7:26] = solve(0.396, tcp).q
  mj.mj_forward(m, d)
  for i, name in enumerate(FLANGES):
    body = d.body("robot/" + name)
    assert m.body("robot/" + name).mass == 0
    p, r = tcp.frame(i)
    R = body.xmat.reshape(3, 3)
    np.testing.assert_allclose(
      body.xpos + R @ p, np.array(CENTER) + [0, (-1) ** i * 0.198, 0], atol=1e-6
    )
    np.testing.assert_allclose(R @ r, np.eye(3), atol=1e-6)
    assert d.sensor(f"pads_pad{i}_found").data[0] == 1
    assert d.sensor(f"pads_pad{i}_force").data[1] * (-1) ** i < 0


def test_deploy_guard_and_variable_command():
  seen = []

  def predict(obs):
    seen.append(obs)
    return 10.0

  ctrl = GuardedClamp(0.4, TCP.extension(0.1), predict, 60.0)
  for cmd in [0.0, 15.0, 40.0, 10.0, 0.0]:
    before = ctrl.delta.copy()
    ctrl.tick(ctrl.initial_q, np.ones(19), cmd, 0.0, None)
    assert seen[-1].shape == (62,)
    assert seen[-1][57] == pytest.approx(cmd / 60)
    assert ctrl.last == 1 and np.all(np.abs(ctrl.delta - before) <= RATE + 1e-9)
    assert np.all(np.abs(ctrl.torque(np.ones(19), np.ones(19) * 10)) <= CAP)
  with pytest.raises(ValueError):
    ctrl.tick(ctrl.initial_q, np.zeros(19), 60.0, 0.0, None)


def test_pairing_and_lift_floor():
  a, b = (list(cases(v)) for v in VARIANTS)
  for left, right in zip(a, b, strict=True):
    assert vars(left) | {"variant": right.variant} == vars(right)
    cmd, _, speed = trajectory(left)
    assert 0 <= cmd.min() <= cmd.max() <= left.cap_N
    if left.offset_cm == 10:
      assert cmd.max() <= 51.28
    if left.scenario == "carry":
      assert left.command_N >= control.ALPHA * left.mass_kg * 4.905 / left.mu
      assert speed.max() == 0.35 and speed[-1] == 0.0
    if left.scenario in ("step", "ramp"):
      assert cmd[0] == cmd[-1] == 0 and cmd.max() == 40.0


@pytest.mark.parametrize("ft", [False, True])
def test_gpu_actor_and_measurements(ft):
  cfg = env_cfg(num_envs=64, use_wrist_ft_obs=ft)
  cfg.seed = 75
  env = ManagerBasedRlEnv(
    cfg=cfg, device="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  try:
    obs, _ = env.reset()
    c = control.state(env)
    actor = obs["actor"]
    critic = obs["critic"]
    assert isinstance(actor, torch.Tensor) and isinstance(critic, torch.Tensor)
    assert actor.shape == (64, 62 + 12 * ft) and critic.shape == (64, 72 + 12 * ft)
    assert c.mass.min() >= 0.2 and c.mass.max() <= 6.0
    assert c.mu.min() >= 0.35 and c.mu.max() <= 1.0
    assert c.tc.min() >= 0.005 and c.tc.max() <= 0.030
    model = env.sim.mj_model
    g = model.geom("payload/surface").id
    actual = env.sim.model.geom_size[:, g, 1] * 2
    assert (c.width[:, 0] - actual).abs().max() <= 0.015001
    assert (c.plan <= c.crush).all() and (c.plan >= 0).all()
    assert (
      (c.transport == 0) | (c.plan * c.mu >= control.ALPHA * c.mass * 4.905)
    ).all()
    before = control.actor(env)
    c.mass.add_(1)
    after = control.actor(env)
    torch.testing.assert_close(before[:, :62], after[:, :62])
    if ft:
      assert not torch.equal(before[:, 62:], after[:, 62:])
    c.mass.sub_(1)
    c.command(torch.full_like(c.cmd, 35.0))
    assert torch.equal(c.goal, torch.minimum(c.crush, torch.full_like(c.goal, 35.0)))
    robot = env.scene["robot"].data
    native = GuardedClamp(
      float(c.width[0, 0]), TCP(), lambda _: 0.0, float(c.crush[0, 0])
    )
    for _ in range(30):
      q = robot.joint_pos[0, c.ids].cpu().numpy()
      v = robot.joint_vel[0, c.ids].cpu().numpy()
      native.tick(q, v, float(c.goal[0, 0]), 0.0, None)
      obs, rew, *_ = env.step(torch.zeros_like(c.cmd))
      assert torch.isfinite(rew).all()
      c.apply_actions()
      expected = native.torque(
        robot.joint_pos[0, c.ids].cpu().numpy(), robot.joint_vel[0, c.ids].cpu().numpy()
      )
      np.testing.assert_allclose(
        robot.joint_effort_target[0, c.ids].cpu().numpy(), expected, atol=1e-4
      )
    assert env.scene["pads"].data.force[:, :, 1].abs().mean() > 2.0
    c.command(torch.zeros_like(c.cmd))
    assert control.actor(env)[:, 57].abs().max() == 0
    assert not control.dropped(env).any()
    payload = env.scene["payload"]
    dropped_pose = payload.data.root_link_pose_w.clone()
    dropped_pose[0, 2] -= 0.10
    payload.write_root_link_pose_to_sim(dropped_pose)
    env.sim.forward()
    assert control.dropped(env).sum() == 1
  finally:
    env.close()


@pytest.mark.parametrize("name", VARIANTS)
def test_export_contract(name):
  root = Path("docs/benchmarks/unit00_p75_clamp_force") / name
  manifest = json.loads((root / "deploy.json").read_text())
  dim = 74 if name == "with_wrist_ft" else 62
  assert manifest["F_cmd"]["index"] == 57
  assert manifest["tcp"]["parents"] == list(FLANGES)
  assert manifest["verification"]["samples"] == 1000
  assert manifest["verification"]["max_abs_error"] < 1e-5
  assert manifest["verification"]["1T_CPU_ORT_us"]["p99"] < 100
  options = ort.SessionOptions()  # ty: ignore[possibly-missing-attribute]
  options.intra_op_num_threads = 1
  session = ort.InferenceSession(
    str(root / "policy.onnx"), options, providers=["CPUExecutionProvider"]
  )
  assert session.get_inputs()[0].shape == [1, dim]
  result = np.asarray(session.run(None, {"obs": np.zeros((1, dim), np.float32)})[0])
  assert result.shape == (1, 1) and np.isfinite(result).all()
