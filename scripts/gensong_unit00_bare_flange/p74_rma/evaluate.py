"""Reuse every native P7.3 rollout including the legacy knee-cap negative control."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mujoco as mj
import numpy as np
import onnxruntime as ort
import torch
from scripts.gensong_unit00_bare_flange.p73_probe import eval_p73_probe as probe
from scripts.gensong_unit00_bare_flange.p73_workspace_payload import eval_p73 as suite

from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (
  UNIT00_REAL_SYSID_DAMPING_RATIOS,
  UNIT00_REAL_SYSID_FRICTION_RATIOS,
)

from .policy import PRIV, History, load_model


class Privileged:
  """Reconstruct the training vector in plant coordinates, for teacher only."""

  def __init__(self, job: dict[str, Any]) -> None:
    self.p = np.zeros(PRIV, dtype=np.float32)
    p = self.p
    if job.get("posture") == "d_forearm_braced":
      p[8:10] = job["mass_per_side_kg"] / 15
      p[17] = 2 / 3
    elif job.get("posture") == "c_vertical_hang":
      p[:2] = job["mass_per_side_kg"] / 5
      p[[2, 5]] = 0.05 / 0.12
      p[17] = 1
    elif job.get("left_kg") or job.get("right_kg"):
      p[:2] = np.array([job.get("left_kg", 0), job.get("right_kg", 0)]) / 5
      p[[2, 5]] = job["com_forward_m"] / 0.12
      p[17] = 1 / 3
    self.pick = job.get("dyn_pickup_kg", 0.0)
    p[10] = job.get("torso_kg", 0.0) / 12
    p[24:62] = 1
    if job["use_real_sysid"]:
      p[24:43] = UNIT00_REAL_SYSID_FRICTION_RATIOS
      p[43:62] = UNIT00_REAL_SYSID_DAMPING_RATIOS
    m = suite.plant(suite.SCENE_XML, fixed=True, noslip=1)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    points = np.stack(
      [
        d.xpos[m.body(name + "_link").id, [0, 2]]
        for name in ("ankle", "knee", "hip_pitch", "waist")
      ]
    )
    self.links = np.diff(points, axis=0)

  def build(self, obs: np.ndarray, step: int) -> np.ndarray:
    t = 0.01 * step
    self.p[[13, 16]] = (
      -9.81 * self.pick * max(0, min(1, (t - 2) / 0.2, (6.2 - t) / 0.2)) / 30
    )
    angles = np.cumsum(obs[[0, 1, 2, 38, 39, 40]].reshape(2, 3) * [-1, 1, -1], axis=1)
    x, z = self.links.T
    dx, dz = np.cos(angles) - 1, np.sin(angles)
    xoff = dx @ x + dz @ z
    zoff = dx @ z - dz @ x
    com = 0.026 + 0.35 * xoff[0]
    self.p[18:24] = [
      xoff[0] / 0.25,
      zoff[0] / 0.52,
      angles[0, 2] / 0.52,
      zoff[1] / 0.52,
      angles[1, 2] / 0.52,
      min(com + 0.225, 0.266 - com) / 0.25,
    ]
    return self.p[None]


def session(path: Path) -> ort.InferenceSession:
  if not hasattr(ort, "SessionOptions") or not hasattr(ort, "ExecutionMode"):
    raise RuntimeError("ONNX Runtime CPU bindings unavailable")
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
  return ort.InferenceSession(
    str(path), sess_options=opts, providers=["CPUExecutionProvider"]
  )


class Runner:
  def __init__(self, path: Path, job: dict[str, Any]) -> None:
    self.s = session(path)
    self.context = self.s.get_inputs()[1].name
    self.priv = Privileged(job) if self.context == "priv_env" else None
    self.history = History()
    self.step = 0

  def act(self, obs: np.ndarray) -> np.ndarray:
    aux = self.priv.build(obs, self.step) if self.priv else self.history.read()
    a = self.s.run(
      ["action"], {"obs_370": obs[None].astype(np.float32), self.context: aux}
    )[0]
    self.history.push(obs)
    self.step += 1
    return np.asarray(a)[0].astype(np.float64)


def run(job: dict[str, Any]) -> tuple[str, dict[str, Any]]:
  def make(path: Path) -> Runner:
    return Runner(path, job)

  # Each process owns its rollout, including L0's internal runner constructor.
  with (
    patch.object(probe, "PolicyRunner", make),
    patch.object(suite, "PolicyRunner", make),
  ):
    return suite._run_job(job)


def rmse(r: dict[str, Any]) -> float:
  return float(
    r["combo_mean_3d_rmse_mm"]
    if "combo_mean_3d_rmse_mm" in r
    else r["flange_pos_rmse_mm"]
  )


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("model", type=Path, help="Teacher checkpoint or final student ONNX")
  ap.add_argument("--out", required=True, type=Path)
  ap.add_argument("--workers", type=int, default=8)
  a = ap.parse_args()
  path = a.model
  if path.suffix == ".pt":
    path = a.out.with_suffix(".onnx")
    torch.onnx.export(
      load_model(a.model),
      (torch.zeros(1, 370), torch.zeros(1, PRIV)),
      str(path),
      input_names=["obs_370", "priv_env"],
      output_names=["action"],
      opset_version=17,
      dynamo=False,
    )
  results = {}
  with ProcessPoolExecutor(a.workers) as pool:
    jobs = suite.build_p73_eval_jobs(path)
    for f in as_completed([pool.submit(run, job) for job in jobs]):
      k, r = f.result()
      print(k, rmse(r), r["self_collision_pct"], r["diverged"], flush=True)
      results[k] = r
  a.out.write_text(json.dumps(dict(sorted(results.items())), indent=2) + "\n")


if __name__ == "__main__":
  main()
