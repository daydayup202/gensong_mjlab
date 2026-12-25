"""Unit-01 V3 (twofinger_id) self-collision, kinematics, and P7.2 env tests."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  BODY_JOINTS,
  SELF_COLLISION_LINK_GEOMS,
  UNIT01_HOME_Q19,
  get_unit01_scene_cfg,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scene import Scene
from mjlab.tasks.gensong_unit01_tracking import mdp
from mjlab.tasks.gensong_unit01_tracking.ik import Unit01WholeBodyIK
from mjlab.tasks.gensong_unit01_tracking.kinematics import Unit01FlangeKinematics
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

# Verified Unit-01 self-collision pose: inward shoulder yaw brings both
# twofinger_id grippers / wrists into contact with each other and waist/elbows.
COLLISION_Q = (
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  0.85,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  -0.85,
  0.0,
  0.0,
  0.0,
  0.0,
)


def _self_contact_pairs(
  model: mujoco.MjModel, q19: tuple[float, ...] | None = None
) -> list[tuple[str, str]]:
  data = mujoco.MjData(model)
  mujoco.mj_resetData(model, data)
  if q19 is not None:
    data.qpos[-19:] = q19
  mujoco.mj_forward(model, data)
  pairs = []
  for i in range(data.ncon):
    c = data.contact[i]
    g1 = model.geom(c.geom1).name
    g2 = model.geom(c.geom2).name
    if "floor" not in (g1, g2):
      pairs.append((g1, g2))
  return pairs


def test_unit01_self_collision_geoms_enabled_without_mass_change():
  plain = Scene(get_unit01_scene_cfg(), device="cpu").compile()
  coll = Scene(get_unit01_scene_cfg(self_collision=True), device="cpu").compile()

  np.testing.assert_allclose(coll.body_mass, plain.body_mass, rtol=0, atol=0)
  np.testing.assert_allclose(coll.body_inertia, plain.body_inertia, rtol=0, atol=0)

  for name in SELF_COLLISION_LINK_GEOMS:
    geom = coll.geom(f"robot/{name}")
    assert geom.contype == 1 and geom.conaffinity == 1
    assert geom.group == 5
    assert geom.margin == 0.001

  plain_ids = [plain.geom(f"robot/{name}").id for name in SELF_COLLISION_LINK_GEOMS]
  assert np.all(plain.geom_contype[plain_ids] == 0)
  assert np.all(plain.geom_conaffinity[plain_ids] == 0)

  # Both zero pose and calibrated startup home_q19 must have 0 self-collisions.
  assert _self_contact_pairs(coll) == []
  assert _self_contact_pairs(coll, UNIT01_HOME_Q19) == []

  # Known colliding pose triggers upper-body / gripper contact.
  col_pairs = _self_contact_pairs(coll, COLLISION_Q)
  assert len(col_pairs) >= 1
  assert any("gripper" in a or "gripper" in b for a, b in col_pairs)


def test_unit01_fk_and_ik_parity():
  fk = Unit01FlangeKinematics.from_unit01_xml(device="cpu", dtype=torch.float64)
  ik = Unit01WholeBodyIK()

  for q_arr in (np.zeros(19), np.asarray(UNIT01_HOME_Q19, dtype=np.float64)):
    p_fk, q_fk = fk.forward(torch.from_numpy(q_arr))
    p_mj, q_mj = ik.forward_kinematics(q_arr)
    np.testing.assert_allclose(p_fk.numpy(), p_mj, atol=1e-6)
    dots = np.abs(np.sum(q_fk.numpy() * q_mj, axis=-1))
    np.testing.assert_allclose(dots, np.ones(2), atol=1e-6)

  # Verify IK solves Unit-01 sweetspot [0.44, +-0.20, 1.08] with sub-0.1 mm accuracy.
  target_pos = np.array(
    [[0.440, 0.200, 1.080], [0.440, -0.200, 1.080]], dtype=np.float64
  )
  _, q_zero = ik.forward_kinematics(np.zeros(19))
  sol = ik.solve(target_pos, q_zero, q_init=np.zeros(19))
  assert sol.converged
  assert float(np.max(sol.pos_err_m)) < 1e-4
  assert float(np.max(sol.rot_err_rad)) < 1e-4


def test_unit01_p72_registration_and_unit00_intact():
  tasks = set(list_tasks())
  assert "Mjlab-Tracking-Gensong-Unit01-Sim2Real-P72-100Hz" in tasks
  assert "Mjlab-Tracking-Gensong-Unit00-Sim2Real-P72-100Hz" in tasks
  assert (
    load_rl_cfg("Mjlab-Tracking-Gensong-Unit01-Sim2Real-P72-100Hz").experiment_name
    == "gensong_unit01_sim2real_p72_100hz"
  )

  p72 = load_env_cfg("Mjlab-Tracking-Gensong-Unit01-Sim2Real-P72-100Hz", play=False)
  assert p72.rewards["self_collision"].weight == -8.0
  assert p72.rewards["torque_envelope_78"].weight == -8.0
  assert p72.sim.nconmax == 48 and p72.sim.njmax == 192
  sensor = p72.scene.sensors[0]
  assert sensor.name == "self_collision"
  assert sensor.reduce == "maxforce"
  assert sensor.history_length == 5


def test_unit01_p72_env_zero_pose_clean_and_collision_penalized():
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit01-Sim2Real-P72-100Hz", play=True)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset()
    assert obs["actor"].shape == (2, 370)
    assert obs["critic"].shape == (2, 422)
    sensor = env.scene["self_collision"]

    # Force exact zero pose and check 0 self-collisions across 3 steps.
    robot = env.scene["robot"]
    jids, _ = robot.find_joints(BODY_JOINTS, preserve_order=True)
    cmd = env.command_manager.get_term("tracking")
    zeros_q = torch.zeros(100, 19, device=device)
    zeros_v = torch.zeros(100, device=device)
    cmd.set_external_mobile_reference(zeros_q, zeros_q, zeros_v, zeros_v)
    obs, _ = env.reset()
    assert float(sensor.data.found.max()) == 0.0
    assert float(mdp.self_collision_cost(env, "self_collision").max()) == 0.0

    for _ in range(3):
      obs, rew, *_ = env.step(torch.zeros(2, 19, device=device))
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(rew).all()
      assert float(sensor.data.found.max()) == 0.0

    # Inject known colliding pose and verify ContactSensor & self_collision_cost fire.
    q_col = torch.tensor(COLLISION_Q, device=device).unsqueeze(0).repeat(2, 1)
    robot.write_joint_state_to_sim(q_col, torch.zeros_like(q_col), joint_ids=jids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    env.scene.update(dt=env.physics_dt)
    assert float(sensor.data.found.min()) >= 1.0
    cost = mdp.self_collision_cost(env, "self_collision", force_threshold=10.0)
    assert float(cost.min()) >= 1.0
  finally:
    env.close()
