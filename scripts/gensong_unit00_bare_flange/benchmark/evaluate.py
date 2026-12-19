"""Reject unpaired traces before scoring raw errors at the physical sample times."""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.gensong_unit00_bare_flange.benchmark.protocol import (
  DT,
  KD,
  KP,
  PREFIX,
  WINDOWS,
  command_id,
  knots,
  plant,
  reference,
)
from scripts.gensong_unit00_bare_flange.benchmark.simulate import pd

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
)


def require(ok, message):
  if not ok:
    raise ValueError(message)


def read_trace(path):
  with np.load(path, allow_pickle=False) as z:
    return {k: z[k] for k in z.files}


def validate(data, ref, fixed=True, warp=False):
  n = len(ref["t"])
  for key, width in (
    ("state", 23 if fixed else 26),
    ("vel", 23 if fixed else 26),
    ("tau", 19),
  ):
    a = data[key]
    require(a.shape == (n, width) and np.isfinite(a).all(), key)
  require(tuple(data["names"]) == BODY_JOINTS, "axis order")
  require(str(data["version"]) == mj.__version__ == "3.7.0", "MuJoCo version")
  require(str(data["command"]) == command_id(*knots()), "input path")
  t = data["t"]
  require(t.shape == (n,) and np.all(np.diff(t) > 0), "timestamps")
  # Warp accumulates dt in float32. Validate against that exact counter.
  clock = np.cumsum(np.full(n, DT, dtype="f4")) if warp else ref["t"]
  if warp:
    clock = np.r_[np.float32(0), clock[:-1]]
  require(np.allclose(t, clock, atol=1e-9, rtol=0), "clock coverage")
  require(not data["state"][0].any() and not data["vel"][0].any(), "initial state")
  require(np.all(abs(data["tau"]) <= BODY_EFFORT_LIMITS), "torque cap")


def replay(data, model):
  d = mj.MjData(model)
  states = []
  for tau in data["tau"]:
    states.append(np.r_[d.qpos, d.qvel])
    d.ctrl[2:] = tau
    mj.mj_step(model, d)
  delta = np.max(abs(np.array(states) - np.c_[data["state"], data["vel"]]))
  require(delta <= 1e-8, f"native dynamics replay mismatch {delta}")
  return float(delta)


def base_drift(model, states):
  d = mj.MjData(model)
  base = model.body("base_link").id
  samples = []
  for state in states:
    d.qpos[:] = state
    mj.mj_kinematics(model, d)
    rot = d.xmat[base]
    samples.append((*d.xpos[base, :2], np.arctan2(rot[3], rot[0])))
  delta = np.array(samples) - samples[0]
  return dict(
    base_xy_m=float(np.max(np.linalg.norm(delta[:, :2], axis=1))),
    base_yaw_rad=float(np.max(abs(delta[:, 2]))),
  )


def verify_wbc(data, mrt):
  start = int(data["origin"])
  debug = data["debug"]
  require(
    start >= 500 and mrt.shape == (start + len(data["t"]), 27), "incomplete WBC log"
  )
  require(
    np.isfinite(mrt).all() and np.array_equal(mrt[:, 0], np.arange(len(mrt))),
    "controller ticks",
  )
  require(
    np.isfinite(debug).all() and len(debug) > 1 and debug.shape[1] == 22,
    "missing debug",
  )
  epoch = start * DT - PREFIX
  require(
    np.allclose(debug[:, 1], epoch, atol=1e-9, rtol=0)
    and np.all(debug[:, 2] == knots()[0][-1])
    and np.all(debug[:, 3:] == knots()[1][-1]),
    "activation mismatch",
  )
  require(
    debug[0, 0] < start * DT
    and debug[-1, 0] > mrt[-1, 0] * DT - 0.2
    and np.all((np.diff(debug[:, 0]) > 0) & (np.diff(debug[:, 0]) < 0.2)),
    "reference manager stalled",
  )
  active = mrt[start:]
  require(np.all(active[:, 1:5] == [5, 0, 0, 1]), "external or non-MPC control")
  require(
    np.all(active[:, 25] == 1) and np.max(abs(active[:, 26])) < 1e-8, "unpaired clock"
  )
  age = active[:, 0] * DT - active[:, 5]
  require(
    age.min() > -1e-8 and age.max() < 0.3 and np.all(np.diff(active[:, 5]) >= 0),
    "stale policy",
  )
  require(np.all(np.ptp(active[:, 6:25], axis=0) > 0.02), "frozen MRT output")
  drive = data["drive"]
  require(
    drive.shape == (len(active), 5, 19) and np.all(np.isfinite(drive)), "invalid drive"
  )
  q, v, ff, kp, kd = drive.transpose(1, 0, 2)
  require(np.all(kp == KP) and np.all(kd == KD) and np.any(ff), "drive gains/FF")
  limit = np.asarray(BODY_EFFORT_LIMITS)
  expected = ff + kp * (q - data["state"][:, -19:]) + kd * (v - data["vel"][:, -19:])
  np.testing.assert_allclose(
    data["tau"], np.clip(expected, -limit, limit), rtol=0, atol=1e-10
  )
  return dict(
    epoch_s=epoch,
    release_tick=start,
    updates=len(np.unique(active[:, 5])),
    debug_count=len(debug),
    max_policy_age_ms=float(age.max() * 1000),
    clock_offset_max_s=float(abs(active[:, 26]).max()),
    ticket=str(data["ticket"]),
  )


def pose(model, state):
  d = mj.MjData(model)
  ids = [model.body(name).id for name in FLANGES]
  xyz, rot = [], []
  for row in state:
    d.qpos[:] = row
    mj.mj_kinematics(model, d)
    xyz.append(d.xpos[ids])
    rot.append(d.xmat[ids])
  return np.asarray(xyz), np.asarray(rot).reshape(-1, 2, 3, 3)


def angle(a, b):
  return (
    Rotation.from_matrix((a.swapaxes(-2, -1) @ b).reshape(-1, 3, 3))
    .magnitude()
    .reshape(-1, 2)
  )


def errors(a, b, pa, pb):
  x, r = pa
  y, s = pb
  return np.c_[
    a["state"][:, -19:] - b["state"][:, -19:],
    a["vel"][:, -19:] - b["vel"][:, -19:],
    np.linalg.norm(x - y, axis=2),
    angle(r, s),
  ]


def stats(e):
  return np.stack(
    [
      np.sqrt(np.mean(e**2, axis=0)),
      np.percentile(abs(e), 95, axis=0),
      np.max(abs(e), axis=0),
    ],
    axis=-1,
  )


def channels():
  for kind, unit, names in [
    ("q", "rad", BODY_JOINTS),
    ("dq", "rad/s", BODY_JOINTS),
    ("position", "m", FLANGES),
    ("rotation", "rad", FLANGES),
  ]:
    for name in names:
      yield kind, unit, name


def write(path, rows):
  with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def compare(ref, trial, baseline, candidate):
  rows = []
  for window in ["all", *WINDOWS]:
    mask = np.ones(len(trial), bool) if window == "all" else ref["trajectory"] == window
    for meta, x, y in zip(
      channels(), stats(trial[mask]), stats(baseline[mask]), strict=True
    ):
      kind, unit, name = meta
      for measure, u, v in zip(["rmse", "p95_abs", "peak_abs"], x, y, strict=True):
        rows.append(
          dict(
            window=window,
            signal=kind,
            unit=unit,
            axis=name,
            metric=measure,
            candidate=candidate,
            value=u,
            wbc=v,
            delta=u - v,
            passed=int(u <= v),
          )
        )
  return rows


def diagnostics(ref, data, label, model):
  # First signed half-excursion crossing. Never feed this lag back into scoring.
  rows = []
  for window in WINDOWS:
    mask = ref["trajectory"] == window
    for i, name in enumerate(BODY_JOINTS):
      q = ref["q"][mask, i]
      actual = data["state"][mask, 4 + i]
      target = q[np.argmax(abs(q))]
      delay = ""
      if abs(target) > 1e-6:
        first = np.flatnonzero(actual / target >= 0.5)
        if len(first):
          delay = 1000 * DT * (first[0] - np.flatnonzero(q / target >= 0.5)[0])
      low, high = model.jnt_range[4 + i]
      rows.append(
        dict(
          window=window,
          controller=label,
          axis=name,
          half_crossing_lag_ms=delay,
          envelope_overshoot_rad=max(
            0.0, actual.max() - q.max(), q.min() - actual.min()
          ),
          soft_limit_excess_rad=max(0.0, actual.max() - high, low - actual.min()),
          peak_Nm=max(abs(data["tau"][mask, i])),
          saturated=int(np.sum(abs(data["tau"][mask, i]) >= BODY_EFFORT_LIMITS[i])),
        )
      )
  return rows


def engines(out, ref):
  rows = []
  for fixed in [True, False]:
    tag = "fixed" if fixed else "free"
    model = plant(SCENE_XML, fixed)
    traces = {}
    for name in ["native", "off", "warp"]:
      path = out / ("pd.npz" if fixed and name == "native" else f"{tag}_{name}.npz")
      if not path.exists() and name == "warp":
        continue
      data = read_trace(path)
      validate(data, ref, fixed, name == "warp")
      np.testing.assert_allclose(
        data["tau"],
        pd(data["state"][:, -19:], data["vel"][:, -19:], ref["q"], ref["dq"]),
        rtol=0,
        atol=1e-10,
      )
      traces[name] = (data, pose(model, data["state"]))
    for a, b in [("native", "off"), ("off", "warp"), ("native", "warp")]:
      if b not in traces:
        continue
      x, px = traces[a]
      y, py = traces[b]
      signals = errors(x, y, px, py)
      labels = list(channels())
      if not fixed:
        delta = x["state"][:, :3] - y["state"][:, :3]
        signals = np.c_[signals, np.linalg.norm(delta[:, :2], axis=1), delta[:, 2]]
        labels.extend([("base_xy", "m", "base"), ("base_yaw", "rad", "base")])
      for (kind, unit, axis), (r, p, h) in zip(labels, stats(signals), strict=True):
        rows.append(
          dict(
            base=tag,
            a=a,
            b=b,
            signal=kind,
            axis=axis,
            unit=unit,
            rmse=r,
            p95_abs=p,
            peak_abs=h,
          )
        )
  write(out / "engines.csv", rows)


def _archive_wheel_contacts(out):
  cfg_path = out / "config.json"
  if cfg_path.exists():
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("fixed") == "remove planar joints":
      return True
  return False


def score(out, candidate=None):
  raw = read_trace(out / "command.npz")
  expected = knots()
  for arr, goal in zip([raw["times"], raw["pos"]], expected, strict=True):
    np.testing.assert_array_equal(arr, goal)
  ref = read_trace(out / "reference.npz")
  for k, a in reference().items():
    np.testing.assert_array_equal(a, ref[k])
  model = plant(SCENE_XML, wheel_contacts=_archive_wheel_contacts(out))
  candidate_model = plant(SCENE_XML)
  target = dict(state=np.pad(ref["q"], ((0, 0), (4, 0))), vel=ref["dq"])
  truth = pose(model, target["state"])
  report = {}
  err = {}
  diag = []
  inputs = {"wbc": out / "wbc.npz", "pd": out / "pd.npz"}
  if candidate:
    inputs["rl"] = candidate
  for label, path in inputs.items():
    data = read_trace(path)
    validate(data, ref)
    if label == "rl":
      for name in ["q", "dq", "trajectory"]:
        np.testing.assert_array_equal(data["ref_" + name], ref[name])
      require(float(data["preview_s"]) == 0.3, "preview")
    if label == "wbc":
      require(str(data["ticket"]) in (out / "ticket.log").read_text(), "ticket")
      log = (out / "launch.log").read_text()
      for token in [
        "WBC stationary mode",
        "Applied tool=bare_flange",
        "unit00/task.info",
        "MPC Control mode changed from 4 to 5",
        "enable_mpc: 1",
      ]:
        require(token in log, token)
      report.update(verify_wbc(data, np.loadtxt(out / "mrt.csv", delimiter=",")))
    if label == "pd":
      np.testing.assert_allclose(
        data["tau"],
        pd(data["state"][:, 4:], data["vel"][:, 4:], ref["q"], ref["dq"]),
        rtol=0,
        atol=1e-10,
      )
    replay_model = candidate_model if label == "rl" else model
    diag.extend(diagnostics(ref, data, label, replay_model))
    err[label] = errors(data, target, pose(replay_model, data["state"]), truth)
    e = err[label]
    report[label] = dict(
      replay_max=replay(data, replay_model),
      q_rmse_rad=float(np.sqrt(np.mean(e[:, :19] ** 2))),
      dq_rmse_rad_s=float(np.sqrt(np.mean(e[:, 19:38] ** 2))),
      flange_rmse=stats(e[:, 38:])[:, 0].tolist(),
      **base_drift(model, data["state"]),
    )
    if label != "wbc":
      rows = compare(ref, e, err["wbc"], label)
      write(out / f"{label}_vs_wbc.csv", rows)
      report[label]["passed"] = {
        w: sum(r["passed"] for r in rows if r["window"] == w) for w in ["all", *WINDOWS]
      }
  write(out / "diagnostics.csv", diag)
  summary = json.dumps(report, indent=2)
  (out / "summary.json").write_text(summary + "\n")
  print(summary)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("out", type=Path)
  parser.add_argument("--candidate", type=Path)
  parser.add_argument("--engines", action="store_true")
  args = parser.parse_args()
  score(args.out, args.candidate)
  if args.engines:
    engines(args.out, reference())
