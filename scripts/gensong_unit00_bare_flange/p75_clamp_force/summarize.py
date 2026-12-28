"""Aggregate matched native episodes without discarding drops or torque saturation."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

VARIANTS = ("proprio_only", "with_wrist_ft")
ROOT = Path("docs/benchmarks/unit00_p75_clamp_force")


def stats(rows):
  def values(field):
    return np.array([float(r[field]) for r in rows])

  samples = values("samples")

  def rms(field):
    return math.sqrt(float(np.average(values(field) ** 2, weights=samples)))

  release = [float(r["release_N"]) for r in rows if r["release_N"]]
  carry = [r for r in rows if r["scenario"] == "carry"]
  return {
    "episodes": len(rows),
    "samples": int(samples.sum()),
    "rmse_N": rms("rmse_N"),
    "steady_rmse_N": math.sqrt(np.mean(values("steady_rmse_N") ** 2)),
    "steady_bias_N": values("steady_bias_N").mean(),
    "mean_release_N": np.mean(release) if release else "",
    "peak_release_N": max(release) if release else "",
    **{
      k: values(k).max()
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
    **{
      k + "_pct": values(k).mean() * 100
      for k in ("crush", "approach_exceeded", "slip", "drop", "self_collision")
    },
    "crush_sample_pct": np.average(values("crush_fraction"), weights=samples) * 100,
    "carries": len(carry),
    **{
      k + "_pct": float(np.mean([int(r[k]) for r in carry])) * 100 if carry else ""
      for k in ("lifted", "carry_success", "safe_carry")
    },
  }


def groups(r):
  scenario = r["scenario"]
  cm = r["offset_cm"]
  profile = r["profile"]
  yield "all"
  yield scenario
  yield f"{profile}/{scenario}"
  yield f"tcp{cm}/{scenario}"
  yield f"{profile}/tcp{cm}/{scenario}"
  if scenario == "hold":
    yield f"hold/{r['command_N']}N"
    yield f"tcp{cm}/hold/{r['command_N']}N"
    yield f"{profile}/tcp{cm}/hold/{r['command_N']}N"
    yield f"{profile}/hold/{r['command_N']}N"
    yield f"hold/cap{r['cap_N']}N"
    yield f"hold/error{r['error_mm']}mm"
    if int(r["command_N"]) in (0, 5, 10, 20, 35, 50):
      yield "common_sweep"
      yield f"tcp{cm}/common_sweep"
      yield f"{profile}/tcp{cm}/common_sweep"
      yield f"{profile}/common_sweep"
  if scenario == "carry":
    for key in ("command_N", "mass_kg", "mu"):
      yield f"carry/{key}/{r[key]}"


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=ROOT)
  args = parser.parse_args()
  paired = []
  for name in VARIANTS:
    with (args.root / name / "episodes.csv").open() as file:
      paired.append(list(csv.DictReader(file)))
  totals = defaultdict(list)
  for left, right in zip(*paired, strict=True):
    for key in (
      "profile",
      "offset_cm",
      "scenario",
      "command_N",
      "cap_N",
      "width_m",
      "error_mm",
      "mass_kg",
      "mu",
      "tc_s",
      "seed",
      "samples",
    ):
      if left[key] != right[key]:
        raise ValueError(f"Unmatched {key}")
    for key in groups(left):
      totals[key].append((left, right))
  output = []
  for key, pairs in sorted(totals.items()):
    a, b = map(stats, zip(*pairs, strict=True))
    delta = a["rmse_N"] - b["rmse_N"]
    for variant, row in zip(VARIANTS, (a, b), strict=True):
      output.append(
        {"group": key, "variant": variant, **row, "A_minus_B_rmse_N": delta}
      )
    if "/" not in key:
      print(key, a["episodes"], a["rmse_N"], b["rmse_N"], delta)
  with (args.root / "summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)


if __name__ == "__main__":
  main()
