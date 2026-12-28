"""Run the unchanged 44 Phase 1 jobs plus two separate L3b diagnostics."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
from scripts.gensong_unit00_bare_flange.p74_rma.evaluate import session
from scripts.gensong_unit01_twofinger_id.p73_workspace_payload import eval_p73 as suite

from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (
  UNIT01_REAL_SYSID_DAMPING_RATIOS,
  UNIT01_REAL_SYSID_FRICTION_RATIOS,
)

from .policy import PRIV, ROOT, History, load_model

CACHE = ROOT / "logs/p74_ref"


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
      p[[2, 5]] = 0.0
      p[17] = 1
    elif job.get("left_tcp_kg") or job.get("right_tcp_kg"):
      p[:2] = np.array([job.get("left_tcp_kg", 0), job.get("right_tcp_kg", 0)]) / 5
      p[[2, 5]] = job.get("com_forward_m", 0.0) / 0.05
      p[17] = 1 / 3
    self.pick = job.get("dyn_pickup_kg", 0.0)
    p[10] = job.get("torso_kg", 0.0) / 10
    p[24:62] = 1
    if job["use_real_sysid"]:
      p[24:43] = UNIT01_REAL_SYSID_FRICTION_RATIOS
      p[43:62] = UNIT01_REAL_SYSID_DAMPING_RATIOS
    m = suite.make_unit01_plant(fixed=True, self_collision=False)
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
      -9.81 * self.pick * max(0, min(1, (t - 2) / 0.25, (7.25 - t) / 0.25)) / 30
    )
    angles = np.cumsum(obs[[0, 1, 2, 38, 39, 40]].reshape(2, 3) * -1, axis=1)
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


class Runner(suite.PolicyWrapper):
  def __init__(self, path: Path, job: dict[str, Any]) -> None:
    self.s = session(path)
    self.context = (
      self.s.get_inputs()[1].name if len(self.s.get_inputs()) == 2 else None
    )
    self.priv = Privileged(job) if self.context == "priv_env" else None
    self.history = History()
    self.step = 0

  def act(self, obs: np.ndarray) -> np.ndarray:
    if self.context is None:
      return np.asarray(
        self.s.run(["action"], {"obs": obs[None].astype(np.float32)})[0]
      )[0].astype(np.float64)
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

  if "op_ratio" in job:
    q, dq, hold = suite.build_unit01_carry_traj(max_vel_rad_s=job["max_vel_rad_s"])
    cfg = suite.P73RolloutCfg(
      name=job["name"],
      fixed=True,
      left_tcp_kg=job["left_tcp_kg"],
      right_tcp_kg=job["right_tcp_kg"],
      use_real_sysid=job["use_real_sysid"],
      op_torque_ratio=job["op_ratio"],
    )
    return job["key"], suite.run_p73_rollout(
      cfg, q, dq, make(Path(job["onnx_path"])), hold_slice=hold
    )

  # The Phase 1 function constructs one runner per rollout inside its process.
  with (
    patch.object(suite, "PolicyWrapper", make),
    patch.object(suite, "REF_CACHE_DIR", CACHE),
  ):
    return suite._run_job(job)


def jobs(path: Path) -> list[dict[str, Any]]:
  rows = suite.build_unit01_p73_eval_jobs(path)
  heavy = next(row for row in rows if row["key"] == "pay::L3b_2p5kg_tcp")
  return rows + [
    dict(heavy, key="extra::L3b_S1_op078", use_real_sysid=False, op_ratio=0.78),
    dict(heavy, key="extra::L3b_SYSID_op098", op_ratio=0.98),
  ]


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("model", type=Path, help="Teacher checkpoint or deployed ONNX")
  ap.add_argument("--out", required=True, type=Path)
  ap.add_argument("--workers", type=int, default=8)
  ap.add_argument("--only", nargs="+", help="Scenario keys for a partial run")
  a = ap.parse_args()
  a.out.parent.mkdir(exist_ok=True, parents=True)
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
  selected = [j for j in jobs(path) if not a.only or j["key"] in a.only]
  if a.only and len(selected) != len(set(a.only)):
    ap.error("Unknown scenario key")
  if any(j["kind"] == "L0_official" for j in selected):
    stream = suite.build_unit01_official_stream(
      suite.make_unit01_plant(fixed=True, self_collision=False)
    )
    for lock, filename in (
      (True, "ik_official_locked_leg.npz"),
      (False, "ik_official_whole_body.npz"),
    ):
      suite.solve_unit01_official_ik(
        stream, lock_legs=lock, cache_path=CACHE / filename
      )
  if any(j["kind"] in ("L1_mobile_20s", "mobile_20s_payload") for j in selected):
    suite.build_mobile_20s_ref(CACHE / "mobile_20s_ref.npz")
  results = {}
  with ProcessPoolExecutor(a.workers) as pool:
    for f in as_completed([pool.submit(run, job) for job in selected]):
      k, r = f.result()
      print(
        k,
        r.get("combo_fit_3d_mm", r.get("flange_rmse_mm", r.get("flange_pos_rmse_mm"))),
        r["sc_frames_gt10n"],
        r.get("diverged"),
        flush=True,
      )
      results[k] = r
  a.out.write_text(
    json.dumps(dict(sorted(results.items())), indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
