"""Run PD and an independent backend sensitivity experiment."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import mujoco as mj
import numpy as np
from scripts.gensong_unit00_bare_flange.benchmark.protocol import (
  DT,
  KD,
  KP,
  command_id,
  knots,
  plant,
  reference,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  SCENE_XML,
)


def pd(q, v, goal, speed):
  limit = np.array(BODY_EFFORT_LIMITS)
  return np.clip(KP * (goal - q) + KD * (speed - v), -limit, limit)


def rollout(ref, model, warp=False):
  limit = np.array(BODY_EFFORT_LIMITS)
  np.testing.assert_array_equal(
    model.actuator_ctrlrange[2:], np.stack([-limit, limit], axis=1)
  )
  if warp:
    import mujoco_warp as mw
    import warp as wp

    wp.init()
    wp.set_device("cuda:0")
    wm = mw.put_model(model)
    wd = mw.make_data(model, nconmax=32, njmax=128)
    with wp.ScopedCapture() as cap:
      mw.step(wm, wd)
  else:
    d = mj.MjData(model)
  rows = []
  for _t, goal, speed in zip(ref["t"], ref["q"], ref["dq"], strict=True):
    if warp:
      q, v = wd.qpos.numpy()[0], wd.qvel.numpy()[0]
      clock = float(wd.time.numpy()[0])
    else:
      q, v, clock = d.qpos, d.qvel, d.time
    tau = pd(q[-19:], v[-19:], goal, speed)
    rows.append(np.r_[clock, q, v, tau])
    if warp:
      wd.ctrl.assign(np.r_[0, 0, tau][None].astype("f4"))
      wp.capture_launch(cap.graph)
    else:
      d.ctrl[2:] = tau
      mj.mj_step(model, d)
  data = np.asarray(rows)
  assert np.isfinite(data).all()
  np.testing.assert_allclose(
    data[:, 0], ref["t"], rtol=0, atol=0.001 if warp else 1e-10
  )
  return dict(
    t=data[:, 0],
    state=data[:, 1 : 1 + model.nq],
    vel=data[:, 1 + model.nq : -19],
    tau=data[:, -19:],
    command=command_id(*knots()),
    names=BODY_JOINTS,
    version=mj.__version__,
  )


def contact_probe():
  """Sensitivity only. No scores are produced with floor contacts disabled."""
  model = plant(SCENE_XML, True, 0)
  model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
  native = rollout(reference(), model)
  warp = rollout(reference(), model, True)
  for key in ("state", "vel"):
    print(
      key,
      "peak 19-axis difference with contacts disabled",
      abs(native[key][:, -19:] - warp[key][:, -19:]).max(),
    )


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("out", type=Path)
  parser.add_argument("--warp", action="store_true")
  parser.add_argument(
    "--contact-probe", action="store_true", help="Also isolate contact effects on CUDA"
  )
  args = parser.parse_args()
  out = args.out
  out.mkdir(exist_ok=True, parents=True)
  if (out / "command.npz").exists():
    parser.error("Use a fresh output directory")
  times, pos = knots()
  model = plant(SCENE_XML)
  low, high = model.jnt_range[-19:].T
  assert np.all((low <= pos) & (pos <= high))
  np.savez(out / "command.npz", times=times, pos=pos)
  ref = reference()
  np.savez_compressed(out / "reference.npz", **ref)
  for fixed in (True, False):
    for backend, ns in [("native", 1), ("off", 0), ("warp", 0)]:
      if backend == "warp" and not args.warp:
        continue
      label = ("fixed_" if fixed else "free_") + backend
      if fixed and ns:
        label = "pd"
      data = rollout(ref, plant(SCENE_XML, fixed, ns), warp=backend == "warp")
      np.savez_compressed(out / f"{label}.npz", **data)
      print(label, data["t"][-1], np.max(abs(data["state"])), flush=True)
  if args.contact_probe:
    contact_probe()
  config = dict(
    command=command_id(times, pos),
    dt=DT,
    kp=KP.tolist(),
    kd=KD.tolist(),
    limits=BODY_EFFORT_LIMITS,
    order=BODY_JOINTS,
    initial="zero",
    fixed="remove planar joints and wheel contacts",
    preview_s=0.3,
    version={
      pkg: version(pkg) for pkg in ["numpy", "mujoco", "mujoco-warp", "warp-lang"]
    },
  )
  (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
  main()
