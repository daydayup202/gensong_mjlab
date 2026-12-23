"""P7.2 Unit00 upper-body self-collision geometry, sensor, and reward tests."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_JOINTS,
  SELF_COLLISION_LINK_GEOMS,
  get_unit00_scene_cfg,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scene import Scene
from mjlab.tasks.gensong_unit00_tracking import mdp
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

# Verified collision pose: left_elbow_link_hull vs camera_wrist_left_link_hull.
COLLISION_Q = (
  -0.001,
  0.0,
  0.219,
  0.175,
  -0.688,
  -0.971,
  0.0,
  0.872,
  -0.212,
  1.192,
  -1.553,
  1.016,
  0.931,
  -1.277,
  0.138,
  1.094,
  0.079,
  0.9,
  1.553,
)


def _self_contact_pairs(model: mujoco.MjModel) -> list[tuple[str, str]]:
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  mujoco.mj_forward(model, data)
  pairs = []
  for i in range(data.ncon):
    c = data.contact[i]
    g1 = model.geom(c.geom1).name
    g2 = model.geom(c.geom2).name
    if "floor" not in (g1, g2):
      pairs.append((g1, g2))
  return pairs


def test_self_collision_geoms_enabled_without_mass_change():
  plain = Scene(get_unit00_scene_cfg(), device="cpu").compile()
  coll = Scene(get_unit00_scene_cfg(self_collision=True), device="cpu").compile()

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

  # Zero pose only touches wheel-ground; collision pose triggers upper-body contact.
  assert _self_contact_pairs(coll) == []
  data = mujoco.MjData(coll)
  mujoco.mj_resetDataKeyframe(coll, data, 0)
  data.qpos[7:26] = COLLISION_Q
  mujoco.mj_forward(coll, data)
  names = {(coll.geom(data.contact[i].geom1).name, coll.geom(data.contact[i].geom2).name) for i in range(data.ncon)}
  assert any(
    a.lstrip("robot/") == "left_elbow_link_hull"
    and b.lstrip("robot/") == "camera_wrist_left_link_hull"
    or a.lstrip("robot/") == "camera_wrist_left_link_hull"
    and b.lstrip("robot/") == "left_elbow_link_hull"
    for a, b in names
  )


def test_p72_registration_and_p71_unchanged():
  tasks = set(list_tasks())
  assert "Mjlab-Tracking-Gensong-Unit00-Sim2Real-P71-100Hz" in tasks
  assert "Mjlab-Tracking-Gensong-Unit00-Sim2Real-P72-100Hz" in tasks
  assert (
    load_rl_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P72-100Hz").experiment_name
    == "gensong_unit00_sim2real_p72_100hz"
  )

  p71 = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P71-100Hz", play=False)
  assert "self_collision" not in p71.rewards
  assert p71.scene.sensors == ()
  assert p71.sim.nconmax == 24 and p71.sim.njmax == 96

  p72 = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P72-100Hz", play=False)
  assert p72.rewards["self_collision"].weight == -8.0
  assert p72.sim.nconmax == 40 and p72.sim.njmax == 160
  sensor = p72.scene.sensors[0]
  assert sensor.name == "self_collision"
  assert sensor.reduce == "maxforce"
  assert sensor.history_length == 5


def test_p72_env_zero_pose_clean_and_collision_penalized():
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P72-100Hz", play=True)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset()
    assert obs["actor"].shape == (2, 370)
    assert obs["critic"].shape == (2, 422)
    sensor = env.scene["self_collision"]
    assert float(sensor.data.found.max()) == 0.0
    assert float(mdp.self_collision_cost(env, "self_collision").max()) == 0.0

    for _ in range(3):
      obs, rew, *_ = env.step(torch.zeros(2, 19, device=device))
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(rew).all()
      assert float(sensor.data.found.max()) == 0.0

    robot = env.scene["robot"]
    jids, _ = robot.find_joints(BODY_JOINTS, preserve_order=True)
    q = torch.tensor(COLLISION_Q, device=device).unsqueeze(0).repeat(2, 1)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=jids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    env.scene.update(dt=env.physics_dt)
    assert float(sensor.data.found.min()) >= 1.0
    cost = mdp.self_collision_cost(env, "self_collision", force_threshold=10.0)
    assert float(cost.min()) >= 1.0
  finally:
    env.close()
