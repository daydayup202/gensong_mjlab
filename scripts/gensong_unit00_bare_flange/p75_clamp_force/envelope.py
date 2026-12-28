"""Static torque and dry-friction feasible intervals on the actual IK grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import BODY_JOINTS
from mjlab.tasks.gensong_unit00_clamp_force.control import ALPHA, GRID, LIFT
from mjlab.tasks.gensong_unit00_clamp_force.physics import CAP, TCP, solve


def envelope(tcp: TCP, mass: float):
  rows = []
  for z in (0.0, LIFT):
    for width in GRID:
      p = solve(float(width), tcp, z)
      lo, hi = p.interval(mass)
      if lo > hi:
        return {
          "mass_kg": mass,
          "feasible": False,
          "width_m": float(width),
          "lift_m": z,
        }
      torque = p.gravity + p.up.sum(0) * mass * 4.905 + p.inward.sum(0) * hi
      limiting = BODY_JOINTS[int(np.argmax(np.abs(torque) / CAP))]
      rows.append((hi, lo, width, z, limiting))
  hi, _, width, z, limiting = min(rows)
  lo = max(r[1] for r in rows)
  return {
    "mass_kg": mass,
    "feasible": bool(lo <= hi),
    "max_N": hi,
    "min_N": lo,
    "limiting_joint": limiting,
    "width_m": width,
    "lift_m": z,
    "command_ceiling_N": min(60.0, hi),
    "min_lift_N_by_mu": {
      str(mu): mass * 4.905 * ALPHA / mu for mu in (0.35, 0.6, 0.9, 1.0)
    },
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--out",
    type=Path,
    default=Path("docs/benchmarks/unit00_p75_clamp_force/envelope.json"),
  )
  args = parser.parse_args()
  results = {
    str(cm): [
      envelope(TCP.extension(cm / 100), mass) for mass in (0.0, 0.2, 0.5, 2.0, 4.0, 6.0)
    ]
    for cm in (0, 5, 10, 15)
  }
  args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
  for cm, rows in results.items():
    print(cm, [(r["mass_kg"], r.get("max_N"), r.get("limiting_joint")) for r in rows])


if __name__ == "__main__":
  main()
