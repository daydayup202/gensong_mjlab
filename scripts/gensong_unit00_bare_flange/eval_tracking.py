"""Native MuJoCo (NoSlip=1) P2 closed-loop evaluation bridge for Unit00 RL policies.

Runs a trained ``gensong_unit00_tracking`` RSL-RL checkpoint (or ``--zero-action``)
through the exact 16 s / 8001-frame / 500 Hz P2 reference trajectory in native
MuJoCo 3.7.0, exports a P2-compliant candidate trace ``rl_candidate.npz``, and
invokes ``scripts/gensong_unit00_bare_flange/benchmark/evaluate.py`` to score all
84 RMSE/P95 (and 126 incl. peak) per-axis and dual-flange channels against MPC+WBC.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from scripts.gensong_unit00_bare_flange.benchmark.evaluate import score
from scripts.gensong_unit00_bare_flange.benchmark.protocol import (
  DT,
  WINDOWS,
  command_id,
  knots,
  plant,
  preview,
  reference,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import BODY_JOINTS, SCENE_XML
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
  Unit00NativeController,
  Unit00RslRlPolicy,
)

_BENCHMARK_ARCHIVE_FILES = (
  "command.npz",
  "config.json",
  "launch.log",
  "mrt.csv",
  "pd.npz",
  "reference.npz",
  "ticket.log",
  "wbc.npz",
)


def rollout_native_p2(
  controller: Unit00NativeController,
  model: mj.MjModel | None = None,
  ref: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
  """Run closed-loop native MuJoCo (NoSlip=1) rollout on the 16 s P2 trajectory."""
  if model is None:
    model = plant(SCENE_XML, fixed=True, noslip=1)
  if ref is None:
    ref = reference()

  controller.reset()
  d = mj.MjData(model)
  n = len(ref["t"])
  rows = np.empty((n, 1 + model.nq + model.nv + 19), dtype=np.float64)

  for step in range(n):
    q_full = d.qpos.copy()
    v_full = d.qvel.copy()
    clock = float(d.time)
    prev_q, prev_dq = preview(ref, step)
    tau = controller.compute_torque(
      step_idx=step,
      q=q_full[-19:],
      dq=v_full[-19:],
      preview_q=prev_q,
      preview_dq=prev_dq,
    )
    rows[step, 0] = clock
    rows[step, 1 : 1 + model.nq] = q_full
    rows[step, 1 + model.nq : 1 + model.nq + model.nv] = v_full
    rows[step, -19:] = tau

    d.ctrl[:2] = 0.0
    d.ctrl[2:] = tau
    mj.mj_step(model, d)

  if not np.isfinite(rows).all():
    raise RuntimeError("Non-finite values encountered during native P2 rollout")
  np.testing.assert_allclose(rows[:, 0], ref["t"], rtol=0, atol=1e-10)

  return dict(
    t=rows[:, 0],
    state=rows[:, 1 : 1 + model.nq],
    vel=rows[:, 1 + model.nq : -19],
    tau=rows[:, -19:],
    command=command_id(*knots()),
    names=np.asarray(BODY_JOINTS),
    version=mj.__version__,
    ref_q=ref["q"],
    ref_dq=ref["dq"],
    ref_trajectory=ref["trajectory"],
    preview_s=0.3,
  )


def _prepare_score_workspace(benchmark_dir: Path, score_dir: Path) -> None:
  """Create an isolated scoring directory symlinking read-only P2 archive files."""
  score_dir.mkdir(parents=True, exist_ok=True)
  for fname in _BENCHMARK_ARCHIVE_FILES:
    src = (benchmark_dir / fname).resolve()
    if not src.exists():
      raise FileNotFoundError(f"Missing P2 benchmark artifact: {src}")
    dst = score_dir / fname
    if dst.exists() or dst.is_symlink():
      dst.unlink()
    os.symlink(src, dst)


def summarize_84_metrics(csv_path: Path) -> dict[str, dict[str, int]]:
  """Compute pass counts for both 84-item (RMSE+P95) and 126-item (+peak) tables."""
  counts_84: dict[str, int] = {w: 0 for w in ("all", *WINDOWS)}
  total_84: dict[str, int] = {w: 0 for w in ("all", *WINDOWS)}
  counts_126: dict[str, int] = {w: 0 for w in ("all", *WINDOWS)}
  total_126: dict[str, int] = {w: 0 for w in ("all", *WINDOWS)}

  with csv_path.open("r", newline="") as f:
    for row in csv.DictReader(f):
      w = row["window"]
      passed = int(row["passed"])
      counts_126[w] += passed
      total_126[w] += 1
      if row["metric"] in ("rmse", "p95_abs"):
        counts_84[w] += passed
        total_84[w] += 1

  return {
    "passed_84": counts_84,
    "total_84": total_84,
    "passed_126": counts_126,
    "total_126": total_126,
  }


def evaluate_candidate(
  *,
  checkpoint: Path | None,
  zero_action: bool,
  output_dir: Path,
  benchmark_dir: Path,
  decimation: int = 10,
  action_scale_mult: float = 1.0,
  skip_score: bool = False,
) -> dict[str, object]:
  """Run native P2 rollout, write candidate trace, and run official P2 scoring."""
  if zero_action and checkpoint is not None:
    raise ValueError("Specify either --checkpoint or --zero-action, not both")
  if not zero_action and checkpoint is None:
    raise ValueError("Must specify either --checkpoint PATH or --zero-action")

  output_dir.mkdir(parents=True, exist_ok=True)
  model = plant(SCENE_XML, fixed=True, noslip=1)
  policy = None if zero_action else Unit00RslRlPolicy(checkpoint)  # type: ignore[arg-type]
  controller = Unit00NativeController(
    model=model,
    policy=policy,
    decimation=decimation,
    dt=DT,
    action_scale_mult=action_scale_mult,
  )

  trace = rollout_native_p2(controller=controller, model=model)
  candidate_path = output_dir / "rl_candidate.npz"
  np.savez_compressed(candidate_path, **trace)

  result: dict[str, object] = {
    "mode": "zero_action" if zero_action else "checkpoint",
    "checkpoint": None if checkpoint is None else str(checkpoint),
    "decimation": decimation,
    "policy_hz": round(1.0 / (DT * decimation), 2),
    "candidate_npz": str(candidate_path),
  }

  if not skip_score:
    score_dir = output_dir / "p2_score"
    _prepare_score_workspace(benchmark_dir=benchmark_dir, score_dir=score_dir)
    score(score_dir, candidate=candidate_path)
    summary = json.loads((score_dir / "summary.json").read_text())
    metrics_84 = summarize_84_metrics(score_dir / "rl_vs_wbc.csv")
    result["score_dir"] = str(score_dir)
    result["summary"] = summary
    result["metrics_84"] = metrics_84
    (output_dir / "eval_report.json").write_text(json.dumps(result, indent=2) + "\n")

  return result


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Evaluate Unit00 tracking RL policy in native MuJoCo against P2 benchmark."
  )
  group = parser.add_mutually_exclusive_group(required=True)
  group.add_argument("--checkpoint", type=Path, help="Path to RSL-RL model_*.pt file.")
  group.add_argument(
    "--zero-action",
    action="store_true",
    help="Run with delta_q_RL = 0 (strict P2 pure-PD equivalence check).",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    required=True,
    help="Directory to save rl_candidate.npz and isolated P2 score outputs.",
  )
  parser.add_argument(
    "--benchmark-dir",
    type=Path,
    default=Path("docs/benchmarks/unit00_p2"),
    help="Read-only directory containing archived P2 benchmark traces.",
  )
  parser.add_argument(
    "--decimation",
    type=int,
    default=10,
    help="Physics substeps per policy step at 500 Hz (10=50 Hz, 5=100 Hz).",
  )
  parser.add_argument(
    "--action-scale-mult",
    type=float,
    default=1.0,
    help="Multiplier on residual action scale (matches training curriculum).",
  )
  parser.add_argument(
    "--skip-score",
    action="store_true",
    help="Only export rl_candidate.npz without running P2 evaluate.py scoring.",
  )
  args = parser.parse_args()

  result = evaluate_candidate(
    checkpoint=args.checkpoint,
    zero_action=args.zero_action,
    output_dir=args.output_dir,
    benchmark_dir=args.benchmark_dir,
    decimation=args.decimation,
    action_scale_mult=args.action_scale_mult,
    skip_score=args.skip_score,
  )

  if not args.skip_score:
    summary = result["summary"]
    m84 = result["metrics_84"]
    rl = summary["rl"]  # type: ignore[index]
    wbc = summary["wbc"]  # type: ignore[index]
    pd_s = summary["pd"]  # type: ignore[index]
    print("\n=== Unit00 P2 Native Closed-Loop Evaluation Summary ===")
    print(f"Mode: {result['mode']} | Policy Hz: {result['policy_hz']}")
    print(f"Replay max mismatch: {rl['replay_max']:.3e}")
    print(
      f"q_rmse_rad:    RL={rl['q_rmse_rad']:.6f} | "
      f"PD={pd_s['q_rmse_rad']:.6f} | WBC={wbc['q_rmse_rad']:.6f}"
    )
    print(
      f"dq_rmse_rad_s: RL={rl['dq_rmse_rad_s']:.6f} | "
      f"PD={pd_s['dq_rmse_rad_s']:.6f} | WBC={wbc['dq_rmse_rad_s']:.6f}"
    )
    print(
      f"Flange pos RMSE (mm) [L, R]: "
      f"RL=[{rl['flange_rmse'][0] * 1e3:.3f}, {rl['flange_rmse'][1] * 1e3:.3f}] | "
      f"PD=[{pd_s['flange_rmse'][0] * 1e3:.3f}, {pd_s['flange_rmse'][1] * 1e3:.3f}] | "
      f"WBC=[{wbc['flange_rmse'][0] * 1e3:.3f}, {wbc['flange_rmse'][1] * 1e3:.3f}]"
    )
    print(
      f"Flange rot RMSE (rad) [L, R]: "
      f"RL=[{rl['flange_rmse'][2]:.5f}, {rl['flange_rmse'][3]:.5f}] | "
      f"PD=[{pd_s['flange_rmse'][2]:.5f}, {pd_s['flange_rmse'][3]:.5f}] | "
      f"WBC=[{wbc['flange_rmse'][2]:.5f}, {wbc['flange_rmse'][3]:.5f}]"
    )
    print("Passed (84-item RMSE+P95 vs WBC):", m84["passed_84"])  # type: ignore[index]
    print("Passed (126-item incl. peak vs WBC):", m84["passed_126"])  # type: ignore[index]


if __name__ == "__main__":
  main()
