"""Static Unit-01 bare-flange torque, dry-friction, Ti5 deadband & squat envelope."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
)
from mjlab.tasks.gensong_unit01_clamp_force.control import ALPHA, GRID, LIFT
from mjlab.tasks.gensong_unit01_clamp_force.physics import (
  BARE,
  CAP,
  TCP,
  reference_model,
  solve,
  solve_squat_posture,
)
from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (
  UNIT01_NOMINAL_FRICTION_NM,
  UNIT01_REAL_SYSID_FRICTION_NM,
)

SQUAT_POSTURES = (
  ("P0_upright", 0.0, 0.0, 0.0),
  ("P2_300_180_20", -0.30, 0.18, 20.0),
  ("P3_400_200_25", -0.40, 0.20, 25.0),
  ("P5_520_250_30", -0.52, 0.25, 30.0),
  ("P6_vert_491", -0.491, 0.0, 0.0),
)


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
    "max_N": float(hi),
    "min_N": float(lo),
    "limiting_joint": limiting,
    "width_m": float(width),
    "lift_m": float(z),
    "command_ceiling_N": float(min(60.0, hi)),
    "min_lift_N_by_mu": {
      str(mu): float(mass * 4.905 * ALPHA / mu) for mu in (0.35, 0.6, 0.9, 1.0)
    },
  }


def breakaway_deadband(friction_nm: tuple[float, ...], tcp: TCP = BARE):
  """First-axis static breakaway clamping force min_i(friction_i / |J_in,i|) on arms."""
  fric = np.array(friction_nm[5:])
  vals = []
  for width in GRID:
    p = solve(float(width), tcp, 0.0)
    slope = np.abs(p.inward.sum(0)[5:])
    active = slope > 1e-4
    vals.append(float(np.min(fric[active] / slope[active])))
  return {
    "min_N": float(min(vals)),
    "max_N": float(max(vals)),
    "mean_N": float(np.mean(vals)),
  }


def squat_envelope():
  m = reference_model()
  d = mj.MjData(m)
  ids = np.array([m.joint(n).id for n in BODY_JOINTS])
  rated = np.array(BODY_EFFORT_LIMITS_HAL_LEGS)
  out = {}
  for name, dz, dx, pitch_deg in SQUAT_POSTURES:
    q_legs, center = solve_squat_posture(dz, dx, pitch_deg)
    p = solve(0.40, BARE, 0.0, q_legs, center)
    lo, hi = p.interval(0.0)
    d.qpos[ids] = p.q
    mj.mj_forward(m, d)
    com_x = float(d.subtree_com[m.body("base_link").id][0])
    zmp_margin = float(min(com_x - (-0.225), 0.266 - com_x))
    out[name] = {
      "dz_m": dz,
      "dx_m": dx,
      "pitch_deg": pitch_deg,
      "q_legs": [float(v) for v in q_legs],
      "center_m": [float(v) for v in center],
      "min_N": float(lo),
      "max_N": float(hi),
      "command_ceiling_N": float(min(60.0, hi)),
      "static_leg_peak_pct": float(np.max(np.abs(p.gravity[:5]) / rated[:5]) * 100.0),
      "com_x_m": com_x,
      "zmp_margin_m": zmp_margin,
    }
  return out


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--out",
    type=Path,
    default=Path("docs/benchmarks/unit01_p75_clamp_force/envelope.json"),
  )
  args = parser.parse_args()
  args.out.parent.mkdir(parents=True, exist_ok=True)
  tcp_results = {
    str(cm): [
      envelope(TCP.extension(cm / 100), mass) for mass in (0.0, 0.2, 0.5, 2.0, 4.0, 6.0)
    ]
    for cm in (0, 5, 10, 15)
  }
  results = {
    "tcp_extensions_cm": tcp_results,
    "breakaway_deadband_bare_N": {
      "S1_nominal": breakaway_deadband(UNIT01_NOMINAL_FRICTION_NM, BARE),
      "S_REAL_SYSID": breakaway_deadband(UNIT01_REAL_SYSID_FRICTION_NM, BARE),
    },
    "squat_postures": squat_envelope(),
  }
  args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
  for cm, rows in tcp_results.items():
    print(
      cm,
      [
        (r["mass_kg"], round(r.get("max_N", -1.0), 2), r.get("limiting_joint"))
        for r in rows
      ],
    )
  print("deadband:", results["breakaway_deadband_bare_N"])
  for name, row in results["squat_postures"].items():
    print(
      f"squat {name}: max_N={row['max_N']:.2f} leg={row['static_leg_peak_pct']:.1f}% zmp={row['zmp_margin_m']:.3f}m"
    )


if __name__ == "__main__":
  main()
