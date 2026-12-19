"""P2.5 regression tests: fixed-base wheel-floor over-constraint & MJWarp parity."""

import os

import mujoco as mj
import numpy as np
import torch
from scripts.gensong_unit00_bare_flange.benchmark.protocol import (
  WHEEL_COLLISION_GEOMS,
  plant,
  reference,
)
from scripts.gensong_unit00_bare_flange.benchmark.simulate import pd, rollout

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_JOINTS,
  DRIVE_JOINTS,
  SCENE_XML,
  fix_base_spec,
  get_unit00_robot_cfg,
  get_unit00_scene_cfg,
  get_unit00_sim_cfg,
)
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation
from mjlab.terrains import TerrainEntityCfg


def _contact_force_and_cost(model: mj.MjModel, data: mj.MjData) -> tuple[float, float]:
  max_f = 0.0
  for i in range(data.ncon):
    f = np.zeros(6)
    mj.mj_contactForce(model, data, i, f)
    max_f = max(max_f, float(np.linalg.norm(f[:3])))
  contact_min = int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
  cost = 0.0
  for i in range(data.nefc):
    if int(data.efc_type[i]) >= contact_min:
      j_row = (
        data.efc_J[i * model.nv : (i + 1) * model.nv]
        if data.efc_J.ndim == 1
        else data.efc_J[i]
      )
      jaref = float(j_row @ data.qacc - data.efc_aref[i])
      cost += 0.5 * float(data.efc_D[i]) * jaref * jaref
  return max_f, cost


def test_root_cause_reproduction_legacy_fixed_wheel_contacts():
  """Legacy fixed base keeping wheel-floor contacts creates ~8.55e9 N / ~4.5e10 cost."""
  m = plant(SCENE_XML, fixed=True, noslip=0, wheel_contacts=True)
  d = mj.MjData(m)
  mj.mj_forward(m, d)
  assert d.ncon == 6
  wheel_id = m.body("left_wheel_drive_link").id
  assert m.body_invweight0[wheel_id, 0] < 1e-8
  max_f, con_cost = _contact_force_and_cost(m, d)
  assert max_f > 1e9
  assert con_cost > 1e10


def test_fixed_base_removes_only_wheel_contacts_and_preserves_general_contacts():
  """Default fixed base disables only the 4 wheel geoms; global & self contacts remain active."""
  m = plant(SCENE_XML, fixed=True, noslip=0)
  d = mj.MjData(m)
  mj.mj_forward(m, d)
  assert d.ncon == 0
  assert (m.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_CONTACT)) == 0
  assert m.geom("floor").contype[0] == 1 and m.geom("floor").conaffinity[0] == 1
  for gname in WHEEL_COLLISION_GEOMS:
    assert m.geom(gname).contype[0] == 0 and m.geom(gname).conaffinity[0] == 0

  # Verify real self-collision geoms still generate contacts on the fixed-base model.
  spec = mj.MjSpec.from_file(str(SCENE_XML))
  fix_base_spec(spec)
  spec.body("waist_link").add_geom(
    name="probe_a",
    type=mj.mjtGeom.mjGEOM_SPHERE,
    size=[0.2, 0, 0],
    pos=[0, 0.1, 0.1],
    contype=1,
    conaffinity=1,
  )
  spec.body("left_elbow_link").add_geom(
    name="probe_b",
    type=mj.mjtGeom.mjGEOM_SPHERE,
    size=[0.2, 0, 0],
    pos=[0, 0, 0],
    contype=1,
    conaffinity=1,
  )
  m_probe = spec.compile()
  d_probe = mj.MjData(m_probe)
  mj.mj_forward(m_probe, d_probe)
  assert d_probe.ncon > 0


def test_planar_base_preserves_physical_wheel_contacts():
  """Planar mobile base keeps wheel-floor contacts with physical ~495 N loads."""
  m = plant(SCENE_XML, fixed=False, noslip=0)
  d = mj.MjData(m)
  mj.mj_forward(m, d)
  assert d.ncon == 6
  wheel_id = m.body("left_wheel_drive_link").id
  assert m.body_invweight0[wheel_id, 0] > 1e-3
  max_f, con_cost = _contact_force_and_cost(m, d)
  assert 100.0 < max_f < 1000.0
  assert con_cost < 5e3


def test_fixed_base_body19_equivalence_with_native():
  """Disabling wheel-floor contacts preserves 19-body native dynamics to machine precision."""
  full_ref = reference()
  # Slice around static -> single-axis left-elbow onset (0..3.0s).
  ref = {k: v[:1501] for k, v in full_ref.items()}
  for noslip in (0, 1):
    m_fixed = plant(SCENE_XML, fixed=True, noslip=noslip)
    m_legacy = plant(SCENE_XML, fixed=True, noslip=noslip, wheel_contacts=True)
    tr_fixed = rollout(ref, m_fixed, warp=False)
    tr_legacy = rollout(ref, m_legacy, warp=False)
    q_diff = np.abs(tr_fixed["state"][:, -19:] - tr_legacy["state"][:, -19:]).max()
    dq_diff = np.abs(tr_fixed["vel"][:, -19:] - tr_legacy["vel"][:, -19:]).max()
    assert q_diff < 1e-12
    assert dq_diff < 1e-12
    # Passive wheels no longer spin up from 1.48e8 N phantom floor forces.
    assert np.abs(tr_fixed["vel"][:, 2:4]).max() < 1.0


def test_mjlab_fixed_base_scene_and_terrain_configs():
  """Fixed-base Unit00 has zero bogus wheel contacts in both custom floor and TerrainEntityCfg."""
  configs = [
    get_unit00_scene_cfg(mjwarp=True, fixed_base=True),
    SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_unit00_robot_cfg(fixed_base=True)},
    ),
  ]
  for cfg in configs:
    scene = Scene(cfg, device="cpu")
    model = scene.compile()
    assert model.nq == 23 and model.nv == 23 and model.nu == 21
    assert (model.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_CONTACT)) == 0
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    assert d.ncon == 0


def test_mjlab_simulation_parity_fixed_and_planar():
  """mjlab Simulation (ls_parallel=True) matches native NoSlip=0 across elbow startup."""
  use_cuda = torch.cuda.is_available() and os.getenv("FORCE_CPU") != "1"
  device = "cuda:0" if use_cuda else "cpu"
  full_ref = reference()
  # Cover static + left-elbow startup peak (0..2.6s) on CUDA, or a fast slice on CPU.
  n_steps = 1301 if use_cuda else 200
  start = 0 if use_cuda else 1000
  ref = {k: v[start : start + n_steps] for k, v in full_ref.items()}

  for fixed_base in (True, False):
    native_model = plant(SCENE_XML, fixed=fixed_base, noslip=0)
    # Run native rollout from zero initial state on the selected window.
    d = mj.MjData(native_model)
    nat_q, nat_v = [], []
    for goal, speed in zip(ref["q"], ref["dq"], strict=True):
      nat_q.append(d.qpos[-19:].copy())
      nat_v.append(d.qvel[-19:].copy())
      d.ctrl[2:] = pd(d.qpos[-19:], d.qvel[-19:], goal, speed)
      mj.mj_step(native_model, d)
    nat_q = np.asarray(nat_q)
    nat_v = np.asarray(nat_v)

    scene = Scene(
      get_unit00_scene_cfg(mjwarp=True, fixed_base=fixed_base), device=device
    )
    sim = Simulation(
      num_envs=1, cfg=get_unit00_sim_cfg(), model=scene.compile(), device=device
    )
    scene.initialize(sim.mj_model, sim.model, sim.data)
    robot = scene["robot"]
    body_ids, _ = robot.find_joints(BODY_JOINTS, preserve_order=True)
    wheel_ids, _ = robot.find_joints(DRIVE_JOINTS, preserve_order=True)
    sim.data.qpos.zero_()
    sim.data.qvel.zero_()
    sim.forward()

    wp_q, wp_v = [], []
    zero_w = torch.zeros((1, 2), device=device, dtype=torch.float32)
    for goal, speed in zip(ref["q"], ref["dq"], strict=True):
      q = sim.data.qpos[0, -19:].cpu().numpy().copy()
      v = sim.data.qvel[0, -19:].cpu().numpy().copy()
      wp_q.append(q)
      wp_v.append(v)
      tau = pd(q, v, goal, speed)
      robot.set_joint_effort_target(
        torch.as_tensor(tau[None], device=device, dtype=torch.float32),
        joint_ids=body_ids,
      )
      robot.set_joint_effort_target(zero_w, joint_ids=wheel_ids)
      scene.write_data_to_sim()
      sim.step()
    wp_q = np.asarray(wp_q)
    wp_v = np.asarray(wp_v)

    q_err = float(np.abs(nat_q - wp_q).max())
    dq_err = float(np.abs(nat_v - wp_v).max())
    assert q_err < 1e-4, f"fixed_base={fixed_base} q_err={q_err}"
    assert dq_err < 1e-3, f"fixed_base={fixed_base} dq_err={dq_err}"
