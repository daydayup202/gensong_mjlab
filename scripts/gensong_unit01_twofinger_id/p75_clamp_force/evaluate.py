"""Paired Unit-01 ONNX + Open-Loop rollouts with native MuJoCo contact & NoSlip=1."""

import argparse
import csv
import multiprocessing
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
  FLANGES,
)
from mjlab.scene import Scene
from mjlab.tasks.gensong_unit01_clamp_force import EXPERIMENT
from mjlab.tasks.gensong_unit01_clamp_force.control import ALPHA, FT_NOISE, LIFT
from mjlab.tasks.gensong_unit01_clamp_force.native import GuardedClamp
from mjlab.tasks.gensong_unit01_clamp_force.physics import (
  BARE,
  CENTER,
  DEFAULT_LEGS,
  TCP,
  solve,
  solve_squat_posture,
)
from mjlab.tasks.gensong_unit01_clamp_force.scene import scene_cfg
from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (
  UNIT01_REAL_SYSID_DAMPING,
  UNIT01_REAL_SYSID_FRICTION_NM,
)

ROOT = Path("docs/benchmarks/unit01_p75_clamp_force")
EVAL_DIR = Path("logs/rsl_rl") / EXPERIMENT / "eval"
VARIANTS = ("proprio_only", "with_wrist_ft", "open_loop")
PROFILES = ("S1_nominal", "S_REAL_SYSID")
BODY = slice(7, 26)
RATED = np.array(BODY_EFFORT_LIMITS_HAL_LEGS)
STEPS = np.array([0.0, 15.0, 40.0, 10.0, 0.0])
STEPS_35 = np.array([0.0, 15.0, 35.0, 10.0, 0.0])
LEVELS = (0, 5, 10, 15, 20, 35, 40, 50, 60)

# Unit-01 bare-flange static ceilings by TCP extension (78% of 9.6 Nm wrist_yaw):
#   0 cm -> 68.46 N (cap 60 N), +5 cm -> 47.01 N (cap 40 N), +10 cm -> 35.76 N (cap 35 N).
TCP_MAX_CMD = {0: 60, 5: 40, 10: 35}

ROTATED_5CM_TCP = TCP(
  p_tcp_in_flange_L=(0.05, 0.0, 0.0),
  p_tcp_in_flange_R=(0.05, 0.0, 0.0),
  R_tcp_in_flange_L=tuple(Rotation.from_euler("yz", [0.1, -0.1]).as_matrix().ravel()),
  R_tcp_in_flange_R=tuple(Rotation.from_euler("yz", [-0.1, 0.1]).as_matrix().ravel()),
)

SQUAT_SPECS = (
  ("P0_upright", 0.0, 0.0, 0.0),
  ("P2_300_180_20", -0.30, 0.18, 20.0),
  ("P3_400_200_25", -0.40, 0.20, 25.0),
  ("P5_520_250_30", -0.52, 0.25, 30.0),
  ("P6_vert_491", -0.491, 0.0, 0.0),
)


@dataclass(frozen=True)
class Case:
  variant: str
  profile: str
  offset_cm: int
  scenario: str
  posture: str
  command_N: int
  cap_N: int
  width_m: float
  error_mm: int
  mass_kg: float
  mu: float
  tc_s: float
  seed: int


def _objects():
  rng = np.random.default_rng(7500)
  return [
    (float(w), error, mass, mu, float(rng.uniform(0.005, 0.03)), 7500 + i)
    for i, ((mu, error, mass), w) in enumerate(
      zip(
        product((0.35, 0.6, 0.9), (-15, 15), (0.5, 2.0, 4.0, 6.0)),
        rng.permutation(np.round(np.linspace(0.25, 0.55, 24) / 0.005) * 0.005),
        strict=True,
      )
    )
  ]


def cases(variant: str):
  objects = _objects()
  for cm, profile in product((0, 5, 10), PROFILES):
    max_cmd = TCP_MAX_CMD[cm]
    for obj in objects:
      for f in LEVELS:
        if f > max_cmd:
          continue
        cap = next(limit for limit in (15, 20, 35, 40, 50, 60) if f <= limit)
        yield Case(variant, profile, cm, "hold", "P0_upright", f, cap, *obj)
        if f in (15, 20, 35, 40, 50) and f >= ALPHA * obj[2] * 4.905 / obj[3]:
          yield Case(variant, profile, cm, "carry", "P0_upright", f, cap, *obj)
      for mode in ("step", "ramp"):
        step_cap = 35 if cm == 10 else 40
        yield Case(variant, profile, cm, mode, "P0_upright", -1, step_cap, *obj)


def rotated_cases(variant: str):
  """Zero-shot rotated +5 cm (+-0.1 rad) TCP offset generalization slice."""
  objects = _objects()[:6]
  for profile in PROFILES:
    for obj in objects:
      for f in (0, 10, 15, 20, 35, 40):
        cap = next(limit for limit in (15, 20, 35, 40, 50, 60) if f <= limit)
        c = Case(variant, profile, 5, "hold_rot5", "P0_upright", f, cap, *obj)
        if feasible_case(c, ROTATED_5CM_TCP):
          yield c


def squat_cases(variant: str):
  """Multi-posture torso squat grid (P0 upright through P5 -520/+250/30 & P6 -491)."""
  squat_objs = [
    (0.30, -10, 2.0, 0.6, 0.012, 8100),
    (0.40, 10, 2.0, 0.6, 0.012, 8101),
    (0.50, -10, 2.0, 0.6, 0.012, 8102),
  ]
  for posture, _, _, _ in SQUAT_SPECS:
    for profile in PROFILES:
      for obj in squat_objs:
        for f in (0, 15, 20, 40, 60):
          cap = next(limit for limit in (15, 20, 40, 60) if f <= limit)
          yield Case(variant, profile, 0, "squat", posture, f, cap, *obj)


@lru_cache(maxsize=16)
def posture_params(posture: str):
  for name, dz, dx, pitch_deg in SQUAT_SPECS:
    if name == posture:
      return solve_squat_posture(dz, dx, pitch_deg)
  raise ValueError(f"Unknown posture: {posture}")


@lru_cache(maxsize=24)
def model(tcp: TCP, profile: str, center: tuple[float, float, float] = CENTER):
  m = Scene(scene_cfg(tcp, mobile=True, center=center), "cpu").compile()
  assert m.opt.noslip_iterations == 1 and m.opt.timestep == 0.002
  assert [m.joint(f"robot/{n}").id for n in BODY_JOINTS] == list(range(7, 26))
  if profile == "S_REAL_SYSID":
    m.dof_damping[BODY] = UNIT01_REAL_SYSID_DAMPING
    m.dof_frictionloss[BODY] = UNIT01_REAL_SYSID_FRICTION_NM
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


@lru_cache(maxsize=4)
def policy(root: Path, variant: str):
  if variant == "open_loop":
    return lambda _: 0.0
  path = root / f"unit01_clamp_force_{variant}_100hz.onnx"
  opts = ort.SessionOptions()  # ty: ignore[possibly-missing-attribute]
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  ort_model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

  def predict(x: np.ndarray):
    return float(np.asarray(ort_model.run(None, {"obs": x[None]})[0]).item())

  return predict


def trajectory(c: Case):
  if c.scenario in ("step", "ramp"):
    steps = STEPS_35 if c.cap_N < 40 else STEPS
    phase = np.arange(325) / 65
    cmd = steps[phase.astype(int)]
    if c.scenario == "ramp":
      peak = float(steps[2])
      cmd = np.interp(
        phase,
        [0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5],
        [0, 0, 15, 15, peak, peak, 10, 10, 0],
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
  if override is not None:
    tcp = override
  elif c.scenario == "hold_rot5":
    tcp = ROTATED_5CM_TCP
  else:
    tcp = TCP.extension(c.offset_cm / 100) if c.offset_cm > 0 else BARE

  if c.posture == "P0_upright":
    q_legs, center = DEFAULT_LEGS, CENTER
  else:
    q_legs, center = posture_params(c.posture)

  m = model(tcp, c.profile, center)
  d = configure(m, c)
  ctrl = GuardedClamp(
    c.width_m + c.error_mm * 0.001,
    tcp,
    policy(root, c.variant),
    c.cap_N,
    q_legs=q_legs,
    center=center,
  )
  if c.scenario == "carry":
    for z in (0.0, LIFT):
      low, high = solve(ctrl.width, tcp, z, q_legs, center).interval(c.mass_kg)
      if not max(low, ALPHA * c.mass_kg * 4.905 / c.mu) <= c.command_N <= high:
        raise ValueError(f"Infeasible lift {c}")
  rng = np.random.default_rng(c.seed)
  d.qpos[BODY] = ctrl.initial_q
  d.qpos[26:28] += rng.uniform(-0.002, 0.002, 2)
  mj.mj_forward(m, d)
  ids = [m.body("robot/" + name).id for name in FLANGES]
  pads = [m.geom(f"robot/pad{i}").id for i in range(2)]
  box = m.body("payload/box").id
  base_body = m.body("robot/base_link").id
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
  leg_err_rad = np.zeros(n)
  zmp_margin = np.zeros(n)
  z = np.zeros(n)
  x = np.zeros(n)
  base = np.zeros(n)
  collision = np.zeros(n)
  wheel_sign = np.array([-10.0, 10.0])
  q_legs_arr = np.array(q_legs)
  for k, cmd in enumerate(commands):
    wrist = None
    if c.variant == "with_wrist_ft":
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
      leg_err_rad[i] = np.sqrt(np.mean((d.qpos[BODY][:5] - q_legs_arr) ** 2))
      com_x = float(d.subtree_com[base_body][0] - d.qpos[0])
      zmp_margin[i] = min(com_x - (-0.225), 0.266 - com_x)
      rotation = d.xmat[box].reshape(3, 3)
      contact = sensor[:, 1:] @ rotation
      forces[i] = np.abs(contact[:, 1])
      tangential[i] = np.hypot(contact[:, 0], contact[:, 2])
      local[i] = (d.geom_xpos[pads] - d.xpos[box]) @ rotation
      collision[i] = self_contact @ self_contact
      z[i] = d.xpos[box, 2] - center[2]
      x[i] = d.xpos[box, 0] - center[0]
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
    "offset_cm": "rot5"
    if c.scenario == "hold_rot5"
    else (c.offset_cm if override is None else "custom"),
    "samples": 2 * n,
    "rmse_N": float(np.sqrt(np.mean(err**2))),
    "steady_bias_N": float(err[steady].mean()),
    "steady_rmse_N": float(np.sqrt(np.mean(err[steady] ** 2))),
    "peak_N": float(forces.max()),
    "overshoot_N": float(err.max(initial=0.0)),
    "impact_N": float(forces[1:][onset].max(initial=0.0)),
    "peak_approach_m_s": float(approach[onset].max(initial=0.0)),
    "approach_exceeded": int(approach[onset].max(initial=0.0) > 0.08),
    "peak_tangential_N": float(tangential.max()),
    "crush": int(forces.max() > c.cap_N),
    "crush_fraction": float(np.mean(forces > c.cap_N)),
    "slip_mm": float(distance.max() * 1000),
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
    "peak_arm_pct": float(ratios[5:].max()),
    "peak_wrist_pct": float(ratios[[9, 10, 11, 16, 17, 18]].max()),
    "peak_leg_pct": float(ratios[:5].max()),
    "leg_rmse_mrad": float(np.sqrt(np.mean(leg_err_rad**2)) * 1000.0),
    "zmp_min_m": float(zmp_margin.min()),
    "self_collision": int(collision.max() > 100.0),
    "peak_vx_m_s": float(base.max()),
    "end_vx_m_s": float(base[-1]),
    "end_x_m": float(x[-1]),
    "end_z_m": float(z[-1]),
    "release_N": float(forces[-100:].mean()) if commands[-1] == 0 else "",
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=ROOT)
  parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
  parser.add_argument("--variant", choices=["all", *VARIANTS], default="all")
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()
  args.eval_dir.mkdir(parents=True, exist_ok=True)

  for variant in VARIANTS:
    if args.variant not in ("all", variant):
      continue
    selected = (
      list(cases(variant)) + list(rotated_cases(variant)) + list(squat_cases(variant))
    )
    if args.limit is not None:
      selected = selected[: args.limit]
    target = args.eval_dir / f"{variant}_episodes.csv"
    print(f"EVAL_START {variant} episodes={len(selected)}", flush=True)
    with (
      multiprocessing.get_context("fork").Pool(args.workers) as pool,
      target.open("w", newline="") as file,
    ):
      jobs = [(c, args.root) for c in selected]
      writer = None
      for i, row in enumerate(pool.imap(partial(evaluate), jobs, chunksize=8)):
        if writer is None:
          writer = csv.DictWriter(file, fieldnames=list(row))
          writer.writeheader()
        writer.writerow(row)
        if i % 200 == 0:
          print(f"  {variant} {i}/{len(selected)}", flush=True)
    print(f"EVAL_DONE {variant} -> {target}", flush=True)


if __name__ == "__main__":
  main()
