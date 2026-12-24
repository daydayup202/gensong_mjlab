"""Assemble one aligned acceptance matrix from raw native rollout results."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .evaluate import rmse
from .policy import ART

Results = dict[str, dict[str, Any]]
GATES = {
  "L0_S1": ("L0_official_181s_S1", 0.65),
  "L0_SYSID": ("L0_official_181s_SYSID", 0.90),
  "L1_S1": ("L1_mobile_20s_S1", 1.45),
  "L1_SYSID": ("L1_mobile_20s_SYSID", 2.65),
  "L8": ("L8_torso", 3.0),
  "W3a": ("W3a_", 2.0),
  "W4_HAL": ("W4_dyn", 1.5),
  "W5": ("W5_", 2.0),
  "W6": ("W6_", 1.2),
  "L2_carry": ("L2_1p5kg_carry", 2.0),
  "L3": ("L3_", 2.0),
  "L4": ("L4_", 2.5),
  "L5": ("L5_", 3.0),
  "L6": ("L6_", 1.5),
  "L7": ("L7_", 3.0),
  "30kg_c": ("C_hang_dz520", 1.0),
  "30kg_d": ("D_forearm_dz520", 1.0),
}


def grade(rows: Results) -> dict[str, Any]:
  accepted = {k: v for k, v in rows.items() if not k.endswith("SIM260")}
  if len(accepted) != 37:
    raise ValueError("Expected all 37 cases")
  gates = {}
  for name, (pattern, limit) in GATES.items():
    matches = {k: rmse(v) for k, v in accepted.items() if pattern in k}
    expected = 4 if name in {"W3a", "W4_HAL"} else 2 if name in {"W5", "W6"} else 1
    if len(matches) != expected or not all(math.isfinite(v) for v in matches.values()):
      raise ValueError(name)
    gates[name] = dict(
      limit_mm=limit,
      by_case_mm=matches,
      worst_mm=max(matches.values()),
      passed=max(matches.values()) <= limit,
    )
  sc = max(row["self_collision_pct"] for row in accepted.values())
  divergences = sum(row["diverged"] for row in accepted.values())
  return dict(
    gates=gates,
    max_self_collision_pct=sc,
    divergences=divergences,
    guard_trips=sum(row["guard_trips"] for row in accepted.values()),
    passed=sc == 0 and divergences == 0 and all(g["passed"] for g in gates.values()),
  )


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("runs", type=Path)
  ap.add_argument("--out", type=Path, default=ART)
  a = ap.parse_args()
  runs = a.runs
  base = json.loads((runs / "baselines.json").read_text())["models"]
  models = {
    f"P7.{n}": next(
      d["results"] for path, d in base.items() if f"unit00_p7{n}/" in path
    )
    for n in (2, 3)
  }
  models["Teacher"] = json.loads((runs / "teacher.json").read_text())
  models["Student"] = json.loads((runs / "taper.json").read_text())
  keys = set(models["Student"])
  if not all(keys == set(rows) for rows in models.values()):
    raise ValueError("Scenario keys differ")
  acceptance = {k: grade(v) for k, v in models.items()}
  wbc = json.loads((runs / "mobile/wbc.json").read_text())
  for tag in ("l0", "p5", "p6", "heavy"):
    for path in (runs / tag).glob("*/result.json"):
      wbc.update(json.loads(path.read_text()))
  expected = {k for k in keys if not k.endswith("SIM260")}
  if set(wbc) != expected:
    raise ValueError(f"Missing WBC results: {expected - set(wbc)}")
  spec = json.loads(next(a.out.glob("*deploy.json")).read_text())
  report = dict(
    acceptance=acceptance,
    models=models,
    mpc_wbc=wbc,
    deploy=spec["verification"],
    sha256=spec["onnx_sha256"],
    ablation=json.loads((runs / "ablation.json").read_text()),
  )
  (a.out / "p74_sim_eval_summary.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  lines = [
    "# Native MuJoCo comparison",
    "",
    "Dual bare-flange RMSE in mm. The two L0 rows use the official COMBO metric. The other rows average left and right RMSE in the base frame. MPC+WBC chooses its joint posture independently. See the README for controller modes, saturation and timing caveats.",
    "",
    "| Scenario | P7.2 | P7.3 | Teacher | Student | MPC+WBC | Student gate |",
    "|---|---:|---:|---:|---:|---:|---|",
  ]
  for key in sorted(expected):
    vals = [rmse(rows[key]) for rows in (*models.values(), wbc)]
    label = "—"
    for g in acceptance["Student"]["gates"].values():
      if key in g["by_case_mm"]:
        label = (
          f"{'PASS' if vals[3] <= g['limit_mm'] else 'FAIL'} ≤ {g['limit_mm']:.2f}"
        )
    lines.append(f"| {key} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {label} |")
  (a.out / "comparison.md").write_text("\n".join(lines) + "\n")
  print({k: v["passed"] for k, v in acceptance.items()})
  if not all(acceptance[k]["passed"] for k in ("Teacher", "Student")):
    raise RuntimeError("Acceptance failed")


if __name__ == "__main__":
  main()
