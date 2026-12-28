"""Matched SYSID mobile rollouts with independent sensor and transport perturbations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from scripts.gensong_unit01_twofinger_id import eval_unit01_sim as sim

from .evaluate import CACHE, Runner
from .policy import ART, ROOT, V1


def measure(args: tuple[Path, bool, int, int, int, float]) -> dict[str, Any]:
  path, noisy, obs, act, seed, scale = args
  scenario = sim.EvalScenario(
    key="SYSID",
    label="Mobile ablation",
    use_real_sysid=True,
    obs_delay_substeps=obs,
    act_delay_substeps=act,
    sensor_noise=noisy,
    seed=seed,
    q_noise_std=0.0008 * scale,
    dq_noise_std=0.015 * scale,
    base_vel_noise_std=(0.012 * scale, 0.012 * scale, 0.015 * scale),
    base_acc_noise_std=(0.20 * scale, 0.10 * scale, 0.10 * scale),
  )
  reference = sim.build_mobile_20s_ref(CACHE / "mobile_20s_ref.npz")
  result = sim.run_mobile_20s_eval(scenario, reference, Runner(path, {}))
  return dict(sensor_noise=noisy, obs_ms=2 * obs, act_ms=2 * act, **result)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--student", type=Path, default=ART / "unit01_sim2real_p74_rma_100hz.onnx"
  )
  ap.add_argument("--seed", type=int, default=8374)
  ap.add_argument("--noise-scale", type=float, default=1.0)
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument("--out", required=True, type=Path)
  args = ap.parse_args()
  sim.build_mobile_20s_ref(CACHE / "mobile_20s_ref.npz")
  models = {
    "p73": ROOT / json.loads(V1.read_text())["onnx_path"],
    "student": args.student,
  }
  # 2 ms physics substeps. Include isolated sensor lag, residual lag and split delay.
  delays = ((0, 0), (5, 0), (10, 0), (0, 5), (0, 10), (2, 3), (5, 5))
  results = {}
  with ProcessPoolExecutor(args.workers) as pool:
    for label, path in models.items():
      cases = [
        (path, noisy, obs, act, args.seed, args.noise_scale)
        for noisy in (False, True)
        for obs, act in delays
      ]
      results[label] = list(pool.map(measure, cases))
      for row in results[label]:
        print(
          label,
          row["sensor_noise"],
          row["obs_ms"],
          row["act_ms"],
          row["flange_rmse_mm"],
          row["diverged"],
          row["sc_frames_any"],
          flush=True,
        )
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
