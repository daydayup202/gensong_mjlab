"""Unit00 contract tests, requiring only this repository."""

import mujoco as mj
import numpy as np
import torch

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BASE_JOINTS,
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  DRIVE_JOINTS,
  FLANGES,
  PASSIVE_WHEELS,
  SCENE_XML,
  get_unit00_scene_cfg,
  get_unit00_sim_cfg,
)
from mjlab.scene import Scene
from mjlab.sim import Simulation


def test_unit00_contract():
  m = mj.MjModel.from_xml_path(str(SCENE_XML))
  names = BASE_JOINTS + DRIVE_JOINTS + PASSIVE_WHEELS + BODY_JOINTS
  assert tuple(m.joint(i).name for i in range(m.njnt)) == names
  assert (m.nq, m.nv, m.nu) == (26, 26, 21)
  np.testing.assert_array_equal(m.jnt_type[:2], mj.mjtJoint.mjJNT_SLIDE)
  np.testing.assert_array_equal(m.jnt_type[2:], mj.mjtJoint.mjJNT_HINGE)
  np.testing.assert_array_equal(m.jnt_axis[:3], np.eye(3))
  np.testing.assert_array_equal(m.jnt_axis[3:5, 1], [-1, 1])
  np.testing.assert_array_equal(m.jnt_limited, [False] * 7 + [True] * 19)
  np.testing.assert_array_equal(m.qpos0, 0)
  assert np.all(m.jnt_range[:, 0] <= 0) and np.all(m.jnt_range[:, 1] >= 0)
  assert m.opt.timestep == 0.002 and m.opt.noslip_iterations == 1
  assert m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
  np.testing.assert_allclose(m.body_mass.sum(), 150.76152234, rtol=1e-10)
  np.testing.assert_array_equal(np.flatnonzero(m.geom_contype), [0, 3, 5, 7, 9])
  np.testing.assert_array_equal(m.geom("floor").friction, [2, 0.3, 0.01])
  np.testing.assert_array_equal(m.geom_condim[[3, 5, 7, 9]], [3, 3, 1, 1])
  np.testing.assert_array_equal(m.actuator_trnid[:, 0], [3, 4, *range(7, 26)])
  np.testing.assert_array_equal(m.actuator_gear[:, 0], [5, 5] + [1] * 19)
  np.testing.assert_array_equal(
    m.actuator_ctrlrange[:, 1], (169, 169) + BODY_EFFORT_LIMITS
  )
  data = mj.MjData(m)
  for sign in (-1, 1):
    data.ctrl[:] = 999 * sign
    mj.mj_forward(m, data)
    np.testing.assert_allclose(
      data.qfrc_actuator,
      sign * np.array([0, 0, 0, 10, 10, 0, 0, *BODY_EFFORT_LIMITS]),
    )
  for name, xyz in zip(
    FLANGES,
    (
      [0.466628497, 0.215615028, 1.043521989],
      [0.468463618, -0.212503769, 1.042840551],
    ),
    strict=True,
  ):
    np.testing.assert_array_equal(m.body(name).pos, [0.046, 0, -0.04])
    np.testing.assert_array_equal(m.body(name).quat, [1, 0, 0, 0])
    np.testing.assert_allclose(data.body(name).xpos, xyz, rtol=0, atol=1e-8)


def test_native_scene():
  model = Scene(get_unit00_scene_cfg(), device="cpu").compile()
  assert model.opt.noslip_iterations == 1
  d = mj.MjData(model)
  mj.mj_resetDataKeyframe(model, d, 0)
  np.testing.assert_array_equal(d.qpos, 0)
  d.ctrl[:2] = [-0.25, 0.25]
  mj.mj_step(model, d, nstep=100)
  assert np.isfinite(d.qvel).all() and d.ncon > 0
  assert d.qpos[3] < 0 < d.qpos[4]


def test_mjwarp_effort_targets():
  scene = Scene(get_unit00_scene_cfg(mjwarp=True), device="cpu")
  sim = Simulation(
    num_envs=1, cfg=get_unit00_sim_cfg(), model=scene.compile(), device="cpu"
  )
  scene.initialize(sim.mj_model, sim.model, sim.data)
  assert sim.mj_model.opt.noslip_iterations == 0
  robot = scene["robot"]
  ids, names = robot.find_joints(BODY_JOINTS, preserve_order=True)
  assert tuple(names) == BODY_JOINTS
  tau = torch.arange(1, 20, dtype=torch.float32).unsqueeze(0)
  robot.set_joint_effort_target(tau, joint_ids=ids)
  wheels, _ = robot.find_joints(DRIVE_JOINTS, preserve_order=True)
  robot.set_joint_effort_target(torch.tensor([[-3.0, 3.0]]), joint_ids=wheels)
  scene.write_data_to_sim()
  torch.testing.assert_close(sim.data.ctrl[:, 2:], tau)
  for _ in range(32):
    sim.step()
  assert torch.isfinite(sim.data.qpos[:]).all()
  torch.testing.assert_close(
    sim.data.qfrc_actuator[:, 3:5], torch.tensor([[-10.0, 10.0]])
  )
  torch.testing.assert_close(
    sim.data.qfrc_actuator[:, 7:], torch.minimum(tau, torch.tensor(BODY_EFFORT_LIMITS))
  )


def test_original_handv2_task():
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg("Mjlab-UpperMimic-Gensong-Handv2", play=True)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    env.reset()
    obs, reward, *_ = env.step(torch.zeros(1, 17))
    assert obs["actor"].shape == (1, 91)
    assert torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all()
  finally:
    env.close()
