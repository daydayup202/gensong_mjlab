"""Paired ONNX rollouts with native MuJoCo contact, wheel physics and NoSlip=1."""

import argparse
import csv
import json
import multiprocessing
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
  FLANGES,
)
from mjlab.scene import Scene
from mjlab.tasks.gensong_unit00_clamp_force.control import ALPHA, FT_NOISE, LIFT
from mjlab.tasks.gensong_unit00_clamp_force.native import GuardedClamp
from mjlab.tasks.gensong_unit00_clamp_force.physics import CENTER, TCP, solve
from mjlab.tasks.gensong_unit00_clamp_force.scene import scene_cfg
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (
  UNIT00_REAL_SYSID_DAMPING,
  UNIT00_REAL_SYSID_FRICTION_NM,
)

ROOT = Path("docs/benchmarks/unit00_p75_clamp_force")
VARIANTS = ("proprio_only", "with_wrist_ft")
PROFILES = ("S1_nominal", "S_REAL_SYSID")
BODY = slice(7, 26)
RATED = np.array(BODY_EFFORT_LIMITS_HAL_LEGS)
STEPS = np.array([0.0, 15.0, 40.0, 10.0, 0.0])
LEVELS = (0, 5, 10, 15, 20, 35, 40, 50, 60)


@dataclass(frozen=True)
class Case:
  variant: str
  profile: str
  offset_cm: int
  scenario: str
  command_N: int
  cap_N: int
  width_m: float
  error_mm: int
  mass_kg: float
  mu: float
  tc_s: float
  seed: int


def cases(variant: str):
  rng = np.random.default_rng(7500)
  # Reuse exactly the same workpieces for every controller, system and TCP.
  objects = [
    (float(w), error, mass, mu, float(rng.uniform(0.005, 0.03)), 7500 + i)
    for i, ((mu, error, mass), w) in enumerate(
      zip(
        product((0.35, 0.6, 0.9), (-15, 15), (0.5, 2.0, 4.0, 6.0)),
        rng.permutation(np.round(np.linspace(0.25, 0.55, 24) / 0.005) * 0.005),
        strict=True,
      )
    )
  ]
  for cm, profile in product((0, 5, 10), PROFILES):
    for obj in objects:
      for f in LEVELS:
        if cm == 10 and f > 50:
          continue
        cap = next(limit for limit in (15, 20, 40, 50, 60) if f <= limit)
        yield Case(variant, profile, cm, "hold", f, cap, *obj)
        if f in (15, 20, 40, 50) and f >= ALPHA * obj[2] * 4.905 / obj[3]:
          yield Case(variant, profile, cm, "carry", f, cap, *obj)
      for mode in ("step", "ramp"):
        yield Case(variant, profile, cm, mode, -1, 50, *obj)


@lru_cache(maxsize=6)
def model(tcp: TCP, profile: str):
  m = Scene(scene_cfg(tcp, mobile=True), "cpu").compile()
  assert m.opt.noslip_iterations == 1 and m.opt.timestep == 0.002
  assert [m.joint(f"robot/{n}").id for n in BODY_JOINTS] == list(range(7, 26))
  if profile == "S_REAL_SYSID":
    m.dof_damping[BODY] = UNIT00_REAL_SYSID_DAMPING
    m.dof_frictionloss[BODY] = UNIT00_REAL_SYSID_FRICTION_NM
  return m


def configure(m: mj.MjModel, c: Case):
  d = mj.MjData(m)
  g = m.geom("payload/surface").id
  b = m.body("payload/box").id
  m.geom_size[g, 1] = c.width_m / 2
  size = m.geom_size[g]
  m.geom_rbound[g] = np.linalg.norm(size)
  m.geom_aabb[g, 3:] = size
  m.bvh_aabb[m.body_bvhadr[b], 3:] = size
  m.geom_friction[g, 0] = c.mu
  m.geom_solref[g, 0] = c.tc_s
  m.body_mass[b] = c.mass_kg
  m.body_inertia[b] = c.mass_kg * ((size**2).sum() - size**2) / 3
  mj.mj_setConst(m, d)
  mj.mj_resetData(m, d)
  return d


@lru_cache(maxsize=2)
def policy(path: Path):
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  ort_model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

  def predict(x: np.ndarray):
    return float(np.asarray(ort_model.run(None, {"obs": x[None]})[0]).item())

  return predict


def trajectory(c: Case):
  if c.scenario in ("step", "ramp"):
    phase = np.arange(325) / 65
    cmd = STEPS[phase.astype(int)]
    if c.scenario == "ramp":
      # Retain the initial release and half-segment holds.
      cmd = np.interp(
        phase, [0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5], [0, 0, 15, 15, 40, 40, 10, 10, 0]
      )
    return cmd, np.zeros_like(cmd), np.zeros_like(cmd)
  if c.scenario == "carry":
    t = np.arange(420) * 0.01
    return (
      np.full_like(t, c.command_N),
      np.clip((t - 0.8) / 0.9, 0, 1),
      np.interp(t, [0, 2.0, 2.5, 3.2, 3.7], [0, 0, 0.35, 0.35, 0]),
    )
  cmd = np.full(150, float(c.command_N))
  return cmd, np.zeros_like(cmd), np.zeros_like(cmd)


def feasible_case(c: Case, tcp: TCP):
  """Check a custom TCP before sending the first dynamic command."""
  width = round(c.width_m + c.error_mm * 0.001, 6)
  mass = c.mass_kg if c.scenario == "carry" else 0.0
  commands, _, _ = trajectory(c)
  for z in (0.0, LIFT):
    low, high = solve(width, tcp, z).interval(mass)
    if low > commands.min() or high < commands.max():
      return False
  return True


def evaluate(job: tuple[Case, Path], *, override: TCP | None = None):
  c, root = job
  tcp = override or TCP.extension(c.offset_cm / 100)
  m = model(tcp, c.profile)
  d = configure(m, c)
  ctrl = GuardedClamp(
    c.width_m + c.error_mm * 0.001,
    tcp,
    policy(root / c.variant / "policy.onnx"),
    c.cap_N,
  )
  if c.scenario == "carry":
    for z in (0.0, LIFT):
      low, high = solve(ctrl.width, tcp, z).interval(c.mass_kg)
      if not max(low, ALPHA * c.mass_kg * 4.905 / c.mu) <= c.command_N <= high:
        raise ValueError(f"Infeasible lift {c}")
  rng = np.random.default_rng(c.seed)
  d.qpos[BODY] = ctrl.initial_q
  d.qpos[26:28] += rng.uniform(-0.002, 0.002, 2)
  mj.mj_forward(m, d)
  ids = [m.body("robot/" + name).id for name in FLANGES]
  pads = [m.geom(f"robot/pad{i}").id for i in range(2)]
  box = m.body("payload/box").id
  addr = int(m.sensor_adr[m.sensor("pads_pad0_found").id])
  sensor = d.sensordata[addr : addr + 8].reshape(2, 4)
  self_contact = d.sensor("self_collision_base_link_force").data
  offsets = np.array([tcp.frame(i)[0] for i in range(2)])
  sigma = np.array(FT_NOISE)
  drift = (rng.random((2, 6)) - 0.5) * sigma
  commands, lift, speed = trajectory(c)
  n = len(commands) * 5
  forces = np.zeros((n, 2))
  tangential = np.zeros_like(forces)
  local = np.zeros((n, 2, 3))
  torques = np.empty((n, 19))
  z = np.zeros(n)
  x = np.zeros(n)
  base = np.zeros(n)
  collision = np.zeros(n)
  wheel_sign = np.array([-10.0, 10.0])
  for k, cmd in enumerate(commands):
    wrist = None
    if c.variant == "with_wrist_ft":
      # Contact netforce is world-frame pad-on-object. Transform into each
      # flange before adding calibrated sensor noise and random-walk bias.
      f = np.einsum("nij,ni->nj", d.xmat[ids].reshape(2, 3, 3), sensor[:, 1:])
      wrench = np.column_stack((f, np.cross(offsets, f)))
      wrist = wrench + drift + rng.normal(size=(2, 6)) * sigma
      drift += rng.normal(size=(2, 6)) * sigma * 0.015
    ctrl.tick(d.qpos[BODY], d.qvel[BODY], float(cmd), float(lift[k]), wrist)
    wheel = wheel_sign * speed[k]
    for i in range(k * 5, k * 5 + 5):
      d.ctrl[:2] = np.clip(20.0 * (wheel - d.qvel[3:5]), -169.0, 169.0)
      d.ctrl[2:] = ctrl.torque(d.qpos[BODY], d.qvel[BODY])
      mj.mj_step(m, d)
      torques[i] = d.qfrc_actuator[BODY]
      rotation = d.xmat[box].reshape(3, 3)
      contact = sensor[:, 1:] @ rotation
      forces[i] = np.abs(contact[:, 1])
      tangential[i] = np.hypot(contact[:, 0], contact[:, 2])
      local[i] = (d.geom_xpos[pads] - d.xpos[box]) @ rotation
      collision[i] = self_contact @ self_contact
      z[i] = d.xpos[box, 2] - CENTER[2]
      x[i] = d.xpos[box, 0] - CENTER[0]
      base[i] = d.qvel[0]
  err = forces - np.repeat(commands, 5)[:, None]
  if not np.isfinite(err).all() or d.time < n * 0.002 - 0.001:
    raise RuntimeError(c)
  ratios = np.max(np.abs(torques), axis=0) / RATED * 100
  contact_mask = forces > 1.0
  onset = contact_mask[1:] & ~contact_mask[:-1]
  relative = np.diff(local, axis=0) * 500
  approach = np.maximum(relative[:, :, 1] * [-1.0, 1.0], 0.0)
  slip_speed = np.hypot(relative[:, :, 0], relative[:, :, 2])
  # Integrate only tangential motion while touching. Also count complete
  # grip loss after lift separately, including falling off the stand.
  distance = (slip_speed * contact_mask[1:]).sum(axis=0) * 0.002
  steady = np.arange(n) >= (n - 150)
  if c.scenario in ("step", "ramp"):
    steady = np.arange(n) % 325 >= 250
  carry = c.scenario == "carry"
  lifted = carry and z[950:1000].mean() > 0.015
  drop = bool((z < -0.06).any() or (lifted and (z[1000:] < 0.005).any()))
  success = bool(
    lifted and not drop and x[-1] > 0.30 and z[-1] > 0.015 and abs(base[-1]) < 0.05
  )
  return {
    **asdict(c),
    "offset_cm": c.offset_cm if override is None else "custom",
    "samples": 2 * n,
    "rmse_N": np.sqrt(np.mean(err**2)),
    "steady_bias_N": err[steady].mean(),
    "steady_rmse_N": np.sqrt(np.mean(err[steady] ** 2)),
    "peak_N": forces.max(),
    "overshoot_N": err.max(initial=0.0),
    "impact_N": forces[1:][onset].max(initial=0.0),
    "peak_approach_m_s": approach[onset].max(initial=0.0),
    "approach_exceeded": int(approach[onset].max(initial=0.0) > 0.08),
    "peak_tangential_N": tangential.max(),
    "crush": int(forces.max() > c.cap_N),
    "crush_fraction": np.mean(forces > c.cap_N),
    "slip_mm": distance.max() * 1000,
    "slip": int(distance.max() > 0.01),
    "drop": int(drop),
    "lifted": int(lifted),
    "carry_success": int(success),
    "safe_carry": int(
      success
      and forces.max() <= c.cap_N
      and distance.max() <= 0.01
      and collision.max() <= 100.0
      and approach[onset].max(initial=0.0) <= 0.08
    ),
    "peak_arm_pct": ratios[5:].max(),
    "peak_wrist_pct": ratios[[9, 10, 11, 16, 17, 18]].max(),
    "peak_leg_pct": ratios[:5].max(),
    "self_collision": int(collision.max() > 100.0),
    "peak_vx_m_s": base.max(),
    "end_vx_m_s": base[-1],
    "end_x_m": x[-1],
    "end_z_m": z[-1],
    "release_N": forces[-100:].mean() if commands[-1] == 0 else "",
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=ROOT)
  parser.add_argument("--variant", choices=["both", *VARIANTS], default="both")
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--limit", type=int)
  parser.add_argument(
    "--tcp-json",
    type=Path,
    help="Run one custom TCP (four frame fields) in place of bare flange",
  )
  args = parser.parse_args()
  override = None
  if args.tcp_json:
    override = TCP(
      **{k: tuple(v) for k, v in json.loads(args.tcp_json.read_text()).items()}
    )

  for variant in VARIANTS:
    if args.variant not in ("both", variant):
      continue
    selected = [c for c in cases(variant) if override is None or c.offset_cm == 0][
      : args.limit
    ]
    target = args.root / variant / ("custom.csv" if override else "episodes.csv")
    if override:
      eligible = [c for c in selected if feasible_case(c, override)]
      print("Infeasible commands excluded", len(selected) - len(eligible))
      selected = eligible
      target.with_suffix(".json").write_text(
        json.dumps(asdict(override), indent=2) + "\n"
      )
    if args.limit is not None:
      target = target.with_suffix(".preview.csv")
    print(variant, len(selected), flush=True)
    with (
      multiprocessing.get_context("fork").Pool(args.workers) as pool,
      target.open("w", newline="") as file,
    ):
      jobs = [(c, args.root) for c in selected]
      writer = None
      for i, row in enumerate(
        pool.imap(partial(evaluate, override=override), jobs, chunksize=8)
      ):
        if writer is None:
          writer = csv.DictWriter(file, fieldnames=list(row))
          writer.writeheader()
        writer.writerow(row)
        if i % 100 == 0:
          print(variant, i, flush=True)


if __name__ == "__main__":
  main()
