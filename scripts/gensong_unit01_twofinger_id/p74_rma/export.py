"""Write the single-file P7.4 student, v2 deployment contract and parity results."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from scripts.gensong_unit00_bare_flange.p74_rma.evaluate import session
from scripts.gensong_unit01_twofinger_id import eval_unit01_sim as sim

from mjlab.tasks.gensong_unit01_tracking.config.p74_rma import TASK

from .evaluate import CACHE
from .policy import (
  ART,
  CHANNELS,
  HISTORY,
  HORIZON,
  ROOT,
  V1,
  Adapter,
  History,
  HistoryEncoder,
  load_model,
)


@torch.no_grad()
def verify(model: Adapter, path: Path) -> dict[str, Any]:
  s = session(path)
  rng = np.random.default_rng(74)
  # Preserve temporal correlations on a contiguous closed-loop mobile trajectory.
  samples: list[np.ndarray] = []

  class Recorder(sim.PolicyWrapper):
    def act(self, obs: np.ndarray) -> np.ndarray:
      samples.append(obs.copy())
      return super().act(obs)

  baseline = Recorder(ROOT / json.loads(V1.read_text())["onnx_path"])
  sim.run_mobile_20s_eval(
    sim.EvalScenario(key="SYSID", label="Parity", use_real_sysid=True),
    sim.build_mobile_20s_ref(CACHE / "mobile_20s_ref.npz"),
    baseline,
  )
  real = np.asarray(samples[250:750], dtype=np.float32)
  assert real.shape == (500, 370)
  synthetic = (
    rng.normal(size=(500, 370)) * 0.6 * model.obs_denom.numpy() + model.obs_mean.numpy()
  ).astype(np.float32)
  obs = np.vstack([real[:500], synthetic])
  ring = History()
  histories = []
  for i, o in enumerate(obs):
    if i % 100 == 0:
      ring.reset()
    histories.append(ring.read())
    ring.push(o)
  history = np.vstack(histories)
  feeds = [
    {"obs_370": o[None], "proprio_history": h[None]}
    for o, h in zip(obs, history, strict=True)
  ]
  expected = model(torch.from_numpy(obs), torch.from_numpy(history)).numpy()
  actual = np.vstack([np.asarray(s.run(["action"], feed)[0]) for feed in feeds])
  delta = np.abs(expected - actual)
  base = model.control(torch.from_numpy(obs), torch.zeros(len(obs), 19)).numpy()
  reset_error = np.abs(actual[::100] - base[::100]).max()
  adapted = np.any(np.abs(expected - base) > 1e-5, axis=1)
  for feed in feeds[:100]:
    s.run(None, feed)
  elapsed = []
  for feed in feeds * 3:
    start = time.perf_counter_ns()
    s.run(None, feed)
    elapsed.append((time.perf_counter_ns() - start) * 1e-3)
  return dict(
    num_samples=len(obs),
    num_mobile_sysid=500,
    num_random=500,
    max_abs_err_vs_pytorch=float(delta.max()),
    adapted_samples=int(adapted.sum()),
    mean_abs_err_vs_pytorch=float(delta.mean()),
    max_reset_error_vs_base=float(reset_error),
    ort_cpu_threads=1,
    ort_iterations=len(elapsed),
    mean_us=float(np.mean(elapsed)),
    p95_us=float(np.percentile(elapsed, 95)),
    p99_us=float(np.percentile(elapsed, 99)),
    max_us=float(max(elapsed)),
  )


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("checkpoint", type=Path)
  ap.add_argument("--out", type=Path, default=ART)
  a = ap.parse_args()
  torch.set_num_threads(1)
  model = load_model(a.checkpoint)
  assert isinstance(model.encoder, HistoryEncoder)
  a.out.mkdir(exist_ok=True, parents=True)
  path = a.out / "unit01_sim2real_p74_rma_100hz.onnx"
  torch.onnx.export(
    model,
    (torch.zeros(1, 370), torch.zeros(1, HISTORY)),
    str(path),
    input_names=["obs_370", "proprio_history"],
    output_names=["action"],
    opset_version=17,
    dynamo=False,
    external_data=False,
  )
  onnx.checker.check_model(str(path))
  results = verify(model, path)
  print(json.dumps(results, indent=2))
  if not (
    results["max_abs_err_vs_pytorch"] < 1e-5
    and results["max_reset_error_vs_base"] < 1e-5
    and results["adapted_samples"] > 400
    and results["mean_us"] < 100
  ):
    raise RuntimeError("Deployment verification failed")
  spec = json.loads(V1.read_text())
  spec.pop("p73_notes")
  spec.update(
    schema_version="unit01_sim2real_deploy_v2",
    task_id=TASK,
    cpp_abi_compatible=False,
    hal_ethercat_hz=1000.0,
    history_len=HORIZON,
    history_step_dim=CHANNELS,
    checkpoint_path=str(a.checkpoint),
    checkpoint_iter=torch.load(a.checkpoint, map_location="cpu", weights_only=True)[
      "iteration"
    ],
    onnx_path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
    onnx_size_bytes=path.stat().st_size,
    onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    verification=results,
    inputs={"obs_370": [1, 370], "proprio_history": [1, HISTORY]},
    outputs={"action": [1, 19]},
    dtype="float32",
    history=dict(
      steps=HORIZON,
      width=CHANNELS,
      order="oldest_first_row_major",
      initial="all_zero",
      reset="zero ring, cursor, previous action and v1 observation state on episode reset",
      update="once per valid 100 Hz tick after inference using current obs_370, before replacing last_action",
      channels=[
        dict(name="q_minus_ref", start=0, end=19, source="obs[0:19] - obs[38:57]"),
        dict(name="joint_vel", start=19, end=38, source="obs[19:38]"),
        dict(name="last_action", start=38, end=57, source="obs[335:354]"),
        dict(name="base_vel_body", start=57, end=60, source="obs[354:357]"),
        dict(name="base_acc_body", start=60, end=63, source="obs[357:360]"),
      ],
    ),
  )
  path.with_name(path.stem + "_deploy.json").write_text(
    json.dumps(spec, indent=2) + "\n"
  )


if __name__ == "__main__":
  main()
