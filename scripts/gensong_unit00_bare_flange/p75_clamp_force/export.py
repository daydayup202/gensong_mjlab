"""Export policy and explicit low-level contract and benchmark 1T CPU inference."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
  FLANGES,
)
from mjlab.tasks.gensong_unit00_clamp_force import EXPERIMENT, TASK
from mjlab.tasks.gensong_unit00_clamp_force.control import (
  ALPHA,
  APPROACH_DAMPING,
  APPROACH_THRESH,
  BASE_DIM,
  BIAS_MAX,
  BIAS_MIN,
  BIAS_RATE,
  FT_NOISE,
  FT_SCALE,
  GRID,
  LIFT,
  OPEN,
  SAG_CLIP,
  SAG_GAIN,
  SLEW,
  SOFTEN,
)
from mjlab.tasks.gensong_unit00_clamp_force.native import (
  KD,
  KP,
  LOWER,
  RATE,
  UPPER,
  reference,
)
from mjlab.tasks.gensong_unit00_clamp_force.physics import CAP, CENTER, TCP, solve

DEST = Path("docs/benchmarks/unit00_p75_clamp_force")
VARIANTS = ("proprio_only", "with_wrist_ft")


def metadata(ft: bool, tcp: TCP):
  dim = BASE_DIM + 12 * int(ft)
  fields = [
    [0, 19, "20 * (q - q_ref) [rad]"],
    [19, 38, "dq [rad/s]"],
    [38, 57, "previous 20 * (q - q_ref), initially 0"],
    [57, 58, "F_cmd_N_per_side / 60"],
    [58, 59, "estimated width [m] on IK grid"],
    [59, 60, "lift fraction [0,1]"],
    [60, 61, "previous slewed virtual force [N] / 60, initially 0"],
    [61, 62, "previous clipped action, initially 0"],
  ]
  if ft:
    fields.extend(
      [
        [62, 68, "left wrist scaled Fx Fy Fz Mx My Mz"],
        [68, 74, "right wrist scaled Fx Fy Fz Mx My Mz"],
      ]
    )
  return {
    "schema_version": 1,
    "task": TASK,
    "experiment_name": EXPERIMENT,
    "variant": VARIANTS[int(ft)],
    "use_wrist_ft_obs": ft,
    "policy_hz": 100,
    "servo_hz": 500,
    "joint_order": BODY_JOINTS,
    "input": {
      "name": "obs",
      "shape": [1, dim],
      "dtype": "float32",
      "fields_half_open": fields,
    },
    "output": {
      "name": "action",
      "shape": [1, 1],
      "dtype": "float32",
      "clip": [-1, 1],
      "bias_rate_N_per_tick": BIAS_RATE,
      "bias_range_N": [BIAS_MIN, BIAS_MAX],
    },
    "F_cmd": {
      "index": 57,
      "scale": 1 / 60,
      "unit": "N per side, symmetric",
      "range": [0, 60],
      "max": "min(60, object cap, feasible torque ceiling)",
      "zero": "release on support only",
    },
    "tcp": {
      "parents": FLANGES,
      "translation_unit": "m",
      "rotation": "row-major TCP axes expressed in flange",
      "added_mass_kg": 0.0,
      **asdict(tcp),
      "force": "R @ F_tcp",
      "moment": "R @ M_tcp + p cross (R @ F_tcp)",
      "flange_to_tcp_force": "R.T @ F_flange",
      "flange_to_tcp_moment": "R.T @ (M_flange - p cross F_flange)",
    },
    "wrist": {
      "required": ft,
      "frame": "measured in flange frame (pad on object), transformed into TCP frame via TCP.tcp_wrench before scaling",
      "divide_by": FT_SCALE,
      "noise_sigma": FT_NOISE,
      "bias_uniform_halfwidth_sigma": 0.5,
      "drift_sigma_per_tick": 0.015,
    },
    "guard": {
      "joint_min_rad": LOWER.tolist(),
      "joint_max_rad": UPPER.tolist(),
      "dq_ref_rad_s": 0,
      "residual_slew_rad_per_tick": RATE.tolist(),
      "hal_rated_Nm": BODY_EFFORT_LIMITS_HAL_LEGS,
      "operating_cap_Nm": CAP.tolist(),
      "alpha_s": ALPHA,
      "approach_limit_m_s": 0.08,
      "release_virtual_N": OPEN,
      "bias_rate_N_per_tick": BIAS_RATE,
      "bias_range_N": [BIAS_MIN, BIAS_MAX],
      "virtual_slew_N_per_tick": SLEW,
      "normal_softening": SOFTEN,
      "approach_damping_Ns_m": APPROACH_DAMPING,
      "damping_threshold_m_s": APPROACH_THRESH,
      "sag_integral_gain": SAG_GAIN,
      "sag_integral_clip_rad": SAG_CLIP,
      "kp": KP.tolist(),
      "kd": KD.tolist(),
    },
    "reference": {
      "center_m": CENTER,
      "lift_m": LIFT,
      "orientation": "identity in base frame",
      "width_grid_m": GRID.tolist(),
      "table": "../bare_reference.json",
      "implementation": "mjlab.tasks.gensong_unit00_clamp_force.native.GuardedClamp",
    },
    "hardware": "Simulation only. Requires independent contact, crush, slip, torque and release interlocks, calibrated encoders, width and object pose. B also requires two calibrated six-axis flange wrench sensors.",
  }


def export(checkpoint: Path, out: Path, ft: bool):
  out.mkdir(exist_ok=True, parents=True)
  dim = BASE_DIM + 12 * int(ft)
  actor = nn.Sequential(
    nn.Linear(dim, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 1)
  ).eval()
  saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
  actor.load_state_dict(
    {
      k.removeprefix("mlp."): v
      for k, v in saved["actor_state_dict"].items()
      if k.startswith("mlp.")
    },
    strict=True,
  )
  model = out / "policy.onnx"
  torch.onnx.export(
    actor,
    (torch.zeros(1, dim),),
    str(model),
    input_names=["obs"],
    output_names=["action"],
    opset_version=18,
    dynamo=False,
    external_data=False,
  )
  onnx.checker.check_model(str(model))
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
  rng = np.random.default_rng(75)
  data = rng.standard_normal((1000, dim), dtype=np.float32) * 0.5
  data[:, 57] = rng.uniform(0.0, 1.0, 1000)
  data[:6, 57] = np.array([0, 5, 10, 20, 35, 50]) / 60
  data[:, 58] = rng.uniform(0.235, 0.565, 1000)
  data[:, 59] = rng.uniform(0, 1, 1000)
  with torch.no_grad():
    expected = actor(torch.from_numpy(data)).numpy().ravel()
  actual = np.array(
    [np.asarray(sess.run(None, {"obs": row[None]})[0]).item() for row in data]
  )
  elapsed = []
  for row in data:
    start = time.perf_counter_ns()
    sess.run(None, {"obs": row[None]})
    elapsed.append((time.perf_counter_ns() - start) / 1e3)
  error = float(np.abs(expected - actual).max())
  verification = {
    "max_abs_error": error,
    "samples": len(data),
    "1T_CPU_ORT_us": {
      "p50": np.median(elapsed),
      "p95": np.percentile(elapsed, 95),
      "p99": np.percentile(elapsed, 99),
      "mean": np.mean(elapsed),
    },
    "ort_version": ort.__version__,
    "torch_version": torch.__version__,
  }
  print(out, verification, flush=True)
  if not error < 1e-5 or np.percentile(elapsed, 99) >= 100:
    raise AssertionError(verification)
  meta = metadata(ft, TCP())
  meta.update(
    {
      "checkpoint_iteration": saved["iter"],
      "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
      "onnx_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
      "verification": verification,
    }
  )
  (out / "deploy.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--logs", type=Path, default=Path("logs/rsl_rl") / EXPERIMENT)
  parser.add_argument("--out", type=Path, default=DEST)
  parser.add_argument("--variant", choices=["both", *VARIANTS], default="both")
  parser.add_argument("--checkpoint", default="final.pt")
  args = parser.parse_args()
  torch.set_num_threads(1)
  for name in VARIANTS:
    if args.variant in (name, "both"):
      export(
        args.logs / name / args.checkpoint, args.out / name, name == "with_wrist_ft"
      )
  table = [
    {
      "width_m": float(w),
      "initial_q": solve(float(w + 0.024)).q.tolist(),
      "start": reference(solve(float(w))).tolist(),
      "end": reference(solve(float(w), lift=LIFT)).tolist(),
    }
    for w in GRID
  ]
  (args.out / "bare_reference.json").write_text(
    json.dumps(table, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
