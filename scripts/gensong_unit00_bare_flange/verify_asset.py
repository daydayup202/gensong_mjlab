"""Compare the WBC scene and independent calibrated URDF to mjlab's compiled model."""

import argparse
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BASE_JOINTS,
  BODY_JOINTS,
  DRIVE_JOINTS,
  FLANGES,
  PASSIVE_WHEELS,
  get_unit00_scene_cfg,
  get_unit00_sim_cfg,
)
from mjlab.scene import Scene
from mjlab.sim import Simulation

SEEDS = (13, 14, 2026)


def calibrated_model(assets: Path) -> mj.MjModel:
  unit = assets / "robots/unit00"
  config = yaml.safe_load((unit / "robot.yaml").read_text())
  joints = config["joints"]
  chassis = config["chassis"]
  np.testing.assert_array_equal(chassis["wheel_joint_names"], DRIVE_JOINTS)
  np.testing.assert_array_equal(
    [chassis["scene_left_wheel_sign"], chassis["scene_right_wheel_sign"]], [-1, 1]
  )
  np.testing.assert_array_equal(
    [config["mpc"]["flange_frames"][side] for side in ("left", "right")], FLANGES
  )
  np.testing.assert_array_equal(
    joints["body_joint_names"] + joints["arm_joint_names"], BODY_JOINTS
  )
  np.testing.assert_array_equal(
    config["poses"]["safe_home_body_rad"] + config["poses"]["safe_home_arm_rad"],
    np.zeros(19),
  )
  # Load URDF joint origins and axes independently, without mesh paths or fusion.
  root = ET.parse(unit / "body.urdf").getroot()
  for link in root.findall("link"):
    for obj in link.findall("visual") + link.findall("collision"):
      link.remove(obj)
  ET.SubElement(ET.SubElement(root, "mujoco"), "compiler", fusestatic="false")
  return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def check_parameters(source, model, urdf):
  names = BASE_JOINTS + DRIVE_JOINTS + PASSIVE_WHEELS + BODY_JOINTS
  np.testing.assert_array_equal(
    [source.joint(i).name for i in range(source.njnt)], names
  )
  np.testing.assert_array_equal(
    [model.joint(i).name for i in range(model.njnt)], ["robot/" + n for n in names]
  )
  for name in BODY_JOINTS:
    joint = model.joint("robot/" + name)
    np.testing.assert_allclose(joint.axis, urdf.joint(name).axis, rtol=0, atol=1e-10)
    np.testing.assert_allclose(joint.range, urdf.joint(name).range, rtol=0, atol=5e-7)

  # mjlab inserts one massless mocap parent above base_link.
  np.testing.assert_array_equal(
    ["robot/" + source.body(i).name for i in range(1, source.nbody)],
    [model.body(i).name for i in range(2, model.nbody)],
  )
  np.testing.assert_array_equal(source.body_parentid[1:] + 1, model.body_parentid[2:])
  np.testing.assert_array_equal(source.geom_bodyid[1:] + 1, model.geom_bodyid[1:])
  for field in ("mass", "inertia", "ipos", "iquat", "pos", "quat", "gravcomp"):
    attr = "body_" + field
    np.testing.assert_array_equal(
      getattr(source, attr)[1:], getattr(model, attr)[2:], attr
    )
  for attr in """
    qpos0 jnt_qposadr jnt_dofadr jnt_type jnt_axis jnt_pos jnt_range jnt_limited jnt_actfrclimited
    jnt_actfrcrange dof_armature dof_damping dof_frictionloss dof_solref dof_solimp
    geom_type geom_size geom_pos geom_quat geom_contype geom_conaffinity geom_condim
    geom_priority geom_friction geom_solimp geom_solref geom_margin geom_gap
    actuator_trnid actuator_trntype actuator_gear actuator_gainprm actuator_biasprm
    actuator_ctrlrange actuator_ctrllimited actuator_forcerange actuator_forcelimited
  """.split():
    np.testing.assert_array_equal(getattr(source, attr), getattr(model, attr), attr)
  for field in """
    timestep integrator gravity solver cone impratio iterations tolerance
    noslip_iterations noslip_tolerance ls_iterations ls_tolerance ccd_iterations
  """.split():
    np.testing.assert_array_equal(
      getattr(source.opt, field), getattr(model.opt, field), field
    )


def samples(model):
  yield np.zeros(model.nq), np.zeros(model.nv), np.zeros(model.nu)
  for i, (_, hi) in enumerate(model.jnt_range):
    q = np.zeros(model.nq)
    q[i] = -0.05 if model.jnt_limited[i] and hi < 0.05 else 0.05
    yield q, np.zeros(model.nv), np.zeros(model.nu)
  for seed in SEEDS:
    rng = np.random.default_rng(seed)
    for _ in range(32):
      q = rng.uniform(-0.3, 0.3, model.nq)
      q[7:] = rng.uniform(*model.jnt_range[7:].T)
      yield q, rng.uniform(-0.2, 0.2, model.nv), rng.uniform(-2, 2, model.nu)


def pose(data, name):
  body = data.body(name)
  return body.xpos.copy(), Rotation.from_matrix(body.xmat.reshape(3, 3))


def record(errors, key, diff):
  value = float(np.max(np.abs(diff)))
  if not np.isfinite(value):
    raise ValueError(f"Non-finite {key}")
  errors[key] = max(errors[key], value)


def compare_pose(errors, key, expected, actual):
  p, r = expected
  xyz, rot = actual
  record(errors, key + "_m", np.linalg.norm(p - xyz))
  record(errors, key + "_rad", (r.inv() * rot).magnitude())


def warp_batch(states):
  cfg = get_unit00_scene_cfg(mjwarp=True)
  cfg.num_envs = len(states)
  scene = Scene(cfg, device="cpu")
  sim = Simulation(
    num_envs=len(states), cfg=get_unit00_sim_cfg(), model=scene.compile(), device="cpu"
  )
  scene.initialize(sim.mj_model, sim.model, sim.data)
  q, v, ctrl = (
    torch.tensor(np.stack(values), dtype=torch.float32)
    for values in zip(*states, strict=True)
  )
  sim.data.qpos[:] = q
  sim.data.qvel[:] = v
  robot = scene["robot"]
  for names, targets in ((DRIVE_JOINTS, ctrl[:, :2]), (BODY_JOINTS, ctrl[:, 2:])):
    ids, _ = robot.find_joints(names, preserve_order=True)
    robot.set_joint_effort_target(targets, joint_ids=ids)
  scene.write_data_to_sim()
  torch.testing.assert_close(sim.data.ctrl[:], ctrl)
  # As in mj_step, kinematics and forces precede integration.
  sim.step()
  return sim


def verify(wbc: Path):
  assets = wbc / "gensong_asseets"
  source = mj.MjModel.from_xml_path(
    str(assets / "composed/unit00/bare_flange/scene_friction.xml")
  )
  urdf = calibrated_model(assets)
  model = Scene(get_unit00_scene_cfg(), device="cpu").compile()
  get_unit00_sim_cfg().mujoco.apply(model)
  check_parameters(source, model, urdf)
  ref, dst, kin = (mj.MjData(m) for m in (source, model, urdf))
  errors = defaultdict(float)
  zero = {}
  states = list(samples(source))
  sim = warp_batch(states)
  warp_errors = defaultdict(float)
  no_slip_off = mj.MjData(sim.mj_model)
  for i_state, (q, v, ctrl) in enumerate(states):
    for m, d in ((source, ref), (model, dst)):
      mj.mj_resetData(m, d)
      d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, ctrl
      mj.mj_forward(m, d)
    for i, name in enumerate(BODY_JOINTS, 7):
      kin.joint(name).qpos[0] = q[i]
    mj.mj_kinematics(urdf, kin)
    base_pos, base_rot = pose(dst, "robot/base_link")
    for name in FLANGES:
      body_id = sim.mj_model.body("robot/" + name).id
      warp_pose = (
        sim.data.xpos[i_state, body_id].numpy(),
        Rotation.from_matrix(sim.data.xmat[i_state, body_id].numpy().reshape(3, 3)),
      )
      compare_pose(warp_errors, name, pose(ref, name), warp_pose)
      actual = pose(dst, "robot/" + name)
      compare_pose(errors, name, pose(ref, name), actual)
      p, r = pose(kin, name)
      compare_pose(
        errors, "urdf_" + name, (base_pos + base_rot.apply(p), base_rot * r), actual
      )
      if i_state == 0:
        zero[name] = {"xyz": actual[0].tolist(), "wxyz": ref.body(name).xquat.tolist()}
    for field in (
      "qM",
      "qfrc_bias",
      "qfrc_passive",
      "qfrc_actuator",
      "qfrc_constraint",
      "qacc",
    ):
      record(errors, field, getattr(ref, field) - getattr(dst, field))
    mj.mj_step(source, ref)
    mj.mj_step(model, dst)
    record(errors, "step_qpos", ref.qpos - dst.qpos)
    record(errors, "step_qvel", ref.qvel - dst.qvel)

    mj.mj_resetData(sim.mj_model, no_slip_off)
    no_slip_off.qpos[:], no_slip_off.qvel[:], no_slip_off.ctrl[:] = q, v, ctrl
    mj.mj_step(sim.mj_model, no_slip_off)
    for field in ("qfrc_bias", "qfrc_actuator", "qacc", "qpos", "qvel"):
      expected = getattr(ref, field)
      record(warp_errors, field, expected - getattr(sim.data, field)[i_state].numpy())
    for field in ("qacc", "qpos", "qvel"):
      native_off = getattr(no_slip_off, field)
      warp = getattr(sim.data, field)[i_state].numpy()
      record(
        warp_errors, "native_noslip_off_" + field, getattr(ref, field) - native_off
      )
      record(warp_errors, "vs_noslip_off_" + field, warp - native_off)
      record(warp_errors, "body_" + field, (warp - getattr(ref, field))[7:])

  print(
    json.dumps(
      {
        "samples": len(states),
        "zero": zero,
        "max_abs": errors,
        "mjwarp_max_abs": warp_errors,
      },
      indent=2,
    )
  )
  # Compare integrated states with matched NoSlip settings. Keep the difference
  # to the unmodified WBC solver visible as a separate diagnostic.
  warp_limits = {
    "qfrc_bias": 1e-3,
    "qfrc_actuator": 1e-5,
    "vs_noslip_off_qpos": 1e-6,
    "vs_noslip_off_qvel": 2e-4,
    "vs_noslip_off_qacc": 0.1,
    **{name + suffix: 1e-5 for name in FLANGES for suffix in ("_m", "_rad")},
  }
  for key, limit in warp_limits.items():
    if warp_errors[key] > limit:
      raise AssertionError(f"MJWarp {key}: {warp_errors[key]} > {limit}")
  for key, value in errors.items():
    limit = 1e-6 if key.startswith("urdf_") else 1e-10
    if value > limit:
      raise AssertionError(f"{key}: {value} > {limit}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--wbc", type=Path, required=True)
  verify(parser.parse_args().wbc)
