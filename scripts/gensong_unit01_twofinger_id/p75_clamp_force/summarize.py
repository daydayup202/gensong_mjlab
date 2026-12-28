"""Aggregate paired Unit-01 P7.5 episodes (Option A vs Option B vs Open-Loop FF)."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mjlab.tasks.gensong_unit01_clamp_force import EXPERIMENT

VARIANTS = ("proprio_only", "with_wrist_ft", "open_loop")
ROOT = Path("docs/benchmarks/unit01_p75_clamp_force")
EVAL_DIR = Path("logs/rsl_rl") / EXPERIMENT / "eval"


def stats(rows):
  def values(field):
    return np.array([float(r[field]) for r in rows])

  samples = values("samples")

  def rms(field):
    return math.sqrt(float(np.average(values(field) ** 2, weights=samples)))

  release = [float(r["release_N"]) for r in rows if r["release_N"] != ""]
  carry = [r for r in rows if r["scenario"] == "carry"]
  return {
    "episodes": len(rows),
    "samples": int(samples.sum()),
    "rmse_N": round(rms("rmse_N"), 4),
    "steady_rmse_N": round(float(math.sqrt(np.mean(values("steady_rmse_N") ** 2))), 4),
    "steady_bias_N": round(float(values("steady_bias_N").mean()), 4),
    "mean_release_N": round(float(np.mean(release)), 4) if release else None,
    "peak_release_N": round(float(max(release)), 4) if release else None,
    **{
      k: round(float(values(k).max()), 4)
      for k in (
        "overshoot_N",
        "peak_N",
        "impact_N",
        "peak_approach_m_s",
        "peak_tangential_N",
        "peak_arm_pct",
        "peak_wrist_pct",
        "peak_leg_pct",
        "peak_vx_m_s",
      )
    },
    "leg_rmse_mrad_mean": round(float(values("leg_rmse_mrad").mean()), 4),
    "leg_rmse_mrad_max": round(float(values("leg_rmse_mrad").max()), 4),
    "zmp_min_m": round(float(values("zmp_min_m").min()), 4),
    **{
      k + "_pct": round(float(values(k).mean() * 100.0), 3)
      for k in ("crush", "approach_exceeded", "slip", "drop", "self_collision")
    },
    "crush_sample_pct": round(
      float(np.average(values("crush_fraction"), weights=samples) * 100.0), 3
    ),
    "carries": len(carry),
    **{
      k + "_pct": round(float(np.mean([int(r[k]) for r in carry]) * 100.0), 3)
      if carry
      else None
      for k in ("lifted", "carry_success", "safe_carry")
    },
  }


def groups(r):
  scenario = r["scenario"]
  cm = r["offset_cm"]
  profile = r["profile"]
  posture = r["posture"]
  yield "all"
  if scenario in ("hold", "step", "ramp", "carry"):
    yield "core_paired"
  yield scenario
  yield f"{profile}/{scenario}"
  if scenario in ("hold", "step", "ramp", "carry", "hold_rot5"):
    yield f"tcp{cm}/{scenario}"
    yield f"{profile}/tcp{cm}/{scenario}"
  if scenario == "hold":
    yield f"hold/{r['command_N']}N"
    yield f"tcp{cm}/hold/{r['command_N']}N"
    yield f"{profile}/tcp{cm}/hold/{r['command_N']}N"
    yield f"{profile}/hold/{r['command_N']}N"
    yield f"hold/error{r['error_mm']}mm"
    if int(r["command_N"]) in (0, 5, 10, 15, 20, 35):
      yield "common_sweep"
      yield f"tcp{cm}/common_sweep"
      yield f"{profile}/tcp{cm}/common_sweep"
      yield f"{profile}/common_sweep"
  if scenario == "hold_rot5":
    yield f"hold_rot5/{r['command_N']}N"
  if scenario == "carry":
    for key in ("command_N", "mass_kg", "mu"):
      yield f"carry/{key}/{r[key]}"
  if scenario == "squat":
    yield f"squat/{posture}"
    yield f"{profile}/squat/{posture}"
    yield f"squat/{posture}/{r['command_N']}N"


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=ROOT)
  parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
  args = parser.parse_args()
  paired = []
  for name in VARIANTS:
    with (args.eval_dir / f"{name}_episodes.csv").open() as file:
      paired.append(list(csv.DictReader(file)))
  totals: dict[str, list[tuple[dict, dict, dict]]] = defaultdict(list)
  match_keys = (
    "profile",
    "offset_cm",
    "scenario",
    "posture",
    "command_N",
    "cap_N",
    "width_m",
    "error_mm",
    "mass_kg",
    "mu",
    "tc_s",
    "seed",
    "samples",
  )
  for row_a, row_b, row_ol in zip(*paired, strict=True):
    for key in match_keys:
      if not (row_a[key] == row_b[key] == row_ol[key]):
        raise ValueError(
          f"Unmatched {key}: {row_a[key]} vs {row_b[key]} vs {row_ol[key]}"
        )
    for key in groups(row_a):
      totals[key].append((row_a, row_b, row_ol))

  summary_json: dict[str, Any] = {"variants": list(VARIANTS), "groups": {}}
  csv_rows = []
  for key, triples in sorted(totals.items()):
    a, b, ol = (stats(col) for col in zip(*triples, strict=True))
    summary_json["groups"][key] = {
      "proprio_only": a,
      "with_wrist_ft": b,
      "open_loop": ol,
      "A_minus_B_rmse_N": round(a["rmse_N"] - b["rmse_N"], 4),
      "A_minus_B_steady_rmse_N": round(a["steady_rmse_N"] - b["steady_rmse_N"], 4),
      "OL_minus_A_steady_rmse_N": round(ol["steady_rmse_N"] - a["steady_rmse_N"], 4),
      "OL_minus_B_steady_rmse_N": round(ol["steady_rmse_N"] - b["steady_rmse_N"], 4),
    }
    for variant, row in zip(VARIANTS, (a, b, ol), strict=True):
      csv_rows.append({"group": key, "variant": variant, **row})
    if "/" not in key:
      print(
        f"{key:14s} n={a['episodes']:4d} | steady_rmse A={a['steady_rmse_N']:5.2f} B={b['steady_rmse_N']:5.2f} OL={ol['steady_rmse_N']:5.2f} | rmse A={a['rmse_N']:5.2f} B={b['rmse_N']:5.2f} OL={ol['rmse_N']:5.2f}"
      )

  args.root.mkdir(parents=True, exist_ok=True)
  (args.root / "summary.json").write_text(
    json.dumps(summary_json, indent=2, allow_nan=False) + "\n"
  )
  with (args.root / "summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)


if __name__ == "__main__":
  main()
