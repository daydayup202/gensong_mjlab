"""L1 SysID for SteadyWin CAN MIT main drive wheels (`wheel_1`) & tire-ground contact.

Identifies:
  1. Equivalent wheel inertia (`armature = J_total - I_wheel_yy`), dead-zone Coulomb
     friction D_c (target precision +/-0.02 Nm to eliminate 2W limit-cycle jitter),
     and viscous damping D_v from suspended torque ramp + chirp test.
  2. Rolling resistance coefficient mu_roll from 4W coast-down deceleration test.
  3. Vertical tire stiffness k_tire and MuJoCo `solref` time constant from 2W drop
     deflection measurement (408.8 N single-wheel static load for 83.34 kg robot).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt

WHEEL_1_LINK_IYY: float = 0.01097  # kg*m^2 from gs_sim2real.xml
WHEEL_1_RADIUS: float = 0.107  # m
WHEEL_2_RADIUS: float = 0.075  # m
ROBOT_MASS_KG: float = 83.3356
GRAVITY: float = 9.81


def fit_wheel_suspended(
  t: np.ndarray,
  dq: np.ndarray,
  tau_cmd: np.ndarray,
  ddq: np.ndarray | None = None,
  smooth_cutoff_hz: float | None = None,
) -> dict[str, float]:
  """Fit total inertia J_total, dead-zone Coulomb friction D_c, viscous damping D_v."""
  t = np.asarray(t, dtype=np.float64).ravel()
  dq = np.asarray(dq, dtype=np.float64).ravel()
  tau = np.asarray(tau_cmd, dtype=np.float64).ravel()

  if smooth_cutoff_hz is not None and smooth_cutoff_hz > 0.0 and len(t) > 30:
    dt_med = float(np.median(np.diff(t)))
    fs = 1.0 / max(dt_med, 1e-6)
    wn = min(0.95, smooth_cutoff_hz / (0.5 * fs))
    if wn > 0.005:
      ba = butter(3, wn, btype="low", output="ba")
      assert ba is not None
      b, a = ba[0], ba[1]
      dq_f = filtfilt(b, a, dq)
      tau_f = filtfilt(b, a, tau)
      ddq_f = (
        np.gradient(dq_f, t)
        if ddq is None
        else filtfilt(b, a, np.asarray(ddq, dtype=np.float64).ravel())
      )
      sl = slice(15, -15) if len(t) > 60 else slice(None)
      dq, ddq_use, tau = dq_f[sl], ddq_f[sl], tau_f[sl]
    else:
      ddq_use = (
        np.gradient(dq, t) if ddq is None else np.asarray(ddq, dtype=np.float64).ravel()
      )
  else:
    ddq_use = (
      np.gradient(dq, t) if ddq is None else np.asarray(ddq, dtype=np.float64).ravel()
    )

  def _pred(p: np.ndarray) -> np.ndarray:
    j_tot, d_c, d_v = p
    return j_tot * ddq_use + d_v * dq + d_c * np.tanh(dq / 0.05)

  sol = least_squares(
    lambda p: _pred(p) - tau,
    x0=np.array([0.018, 0.25, 0.01], dtype=np.float64),
    bounds=(np.array([0.005, 0.0, 0.0]), np.array([0.2, 3.0, 1.0])),
    loss="soft_l1",
  )
  j_tot, d_c, d_v = [float(x) for x in sol.x]
  rmse = float(np.sqrt(np.mean((_pred(sol.x) - tau) ** 2)))
  armature = max(0.0, j_tot - WHEEL_1_LINK_IYY)
  return {
    "j_total_kg_m2": j_tot,
    "armature": armature,
    "frictionloss": d_c,
    "viscous_damping": d_v,
    "rmse_nm": rmse,
  }


def fit_coast_down_rolling(
  t: np.ndarray,
  v_lin: np.ndarray,
  mass_kg: float = ROBOT_MASS_KG,
  wheel1_joint_friction_nm: float = 0.0,
  wheel1_joint_damping_nms: float = 0.0,
  wheel2_joint_friction_nm: float = 0.0,
  wheel2_joint_damping_nms: float = 0.0,
  wheel1_j_total_kg_m2: float = 0.0,
  smooth_cutoff_hz: float | None = None,
  fit_viscous: bool = True,
) -> dict[str, float]:
  """Separate pure tire rolling resistance mu_roll from zero-torque coast-down.

  Model:
    m_eff * (-dv/dt) = mu_roll * m * g + F_bearing_coulomb + (c_visc_tire + c_bearing_visc) * v
  where m_eff = mass_kg + 2 * J_wheel1 / R_w1^2 accounts for wheel rotational inertia,
  and known motor/bearing friction from the suspended wheel test is subtracted so
  bearing friction is NOT double-counted into MuJoCo tire rolling friction.
  """
  t = np.asarray(t, dtype=np.float64).ravel()
  v = np.asarray(v_lin, dtype=np.float64).ravel()
  if smooth_cutoff_hz is not None and smooth_cutoff_hz > 0.0 and len(t) > 30:
    dt_med = float(np.median(np.diff(t)))
    fs = 1.0 / max(dt_med, 1e-6)
    wn = min(0.95, smooth_cutoff_hz / (0.5 * fs))
    if wn > 0.005:
      ba = butter(3, wn, btype="low", output="ba")
      assert ba is not None
      b, a = ba[0], ba[1]
      v = filtfilt(b, a, v)

  mask = np.abs(v) > 0.08
  t_m, v_m = t[mask], np.abs(v[mask])
  if len(t_m) < 5:
    raise ValueError("Need at least 5 samples with |v| > 0.08 m/s for coast-down fit.")
  # Trim edges of active coast window to avoid initial release / final stop artifacts
  if len(t_m) > 30:
    t_m, v_m = t_m[10:-10], v_m[10:-10]

  a_decel = -np.gradient(v_m, t_m)
  m_eff = mass_kg + 2.0 * wheel1_j_total_kg_m2 / (WHEEL_1_RADIUS**2)
  # Total retarding force [N] minus known bearing friction forces
  f_bearing_coul = (
    2.0 * wheel1_joint_friction_nm / WHEEL_1_RADIUS
    + 2.0 * wheel2_joint_friction_nm / WHEEL_2_RADIUS
  )
  c_bearing_visc = 2.0 * wheel1_joint_damping_nms / (
    WHEEL_1_RADIUS**2
  ) + 2.0 * wheel2_joint_damping_nms / (WHEEL_2_RADIUS**2)
  f_tire_net = m_eff * a_decel - f_bearing_coul - c_bearing_visc * v_m
  a_tire_net = f_tire_net / mass_kg

  if fit_viscous:
    design = np.column_stack([np.full_like(v_m, GRAVITY), v_m])
    sol = least_squares(
      lambda p: design @ p - a_tire_net,
      x0=np.array([0.004, 0.02]),
      bounds=(np.array([0.0, 0.0]), np.array([0.2, 5.0])),
      loss="soft_l1",
    )
    mu_roll, c_visc = float(sol.x[0]), float(sol.x[1])
  else:
    mu_roll = max(0.0, float(np.median(a_tire_net)) / GRAVITY)
    c_visc = 0.0
  # MuJoCo rolling friction coefficient approx mu_roll * R_wheel (units of length)
  mj_rolling = mu_roll * WHEEL_1_RADIUS
  return {
    "mu_roll_dimensionless": mu_roll,
    "mujoco_rolling_friction": mj_rolling,
    "viscous_decel_coeff_1_s": c_visc,
    "rolling_force_n": mu_roll * mass_kg * GRAVITY,
    "bearing_coulomb_subtracted_n": f_bearing_coul,
  }


def compute_tire_solref(
  deflection_mm: float,
  single_wheel_mass_kg: float = 0.5 * ROBOT_MASS_KG,
  dampratio: float = 1.0,
  solimp: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
  """Convert measured vertical tire deflection under static load to MuJoCo solref.

  When `solimp=(d0, dmax, width)` is provided (e.g. `(0.85, 0.99, 0.003)` in
  `gs_sim2real.xml`), accounts for MuJoCo's exact static constraint impedance
  relation `r_static = ((1 - d(r)) / d(r)) * dmax^2 * tc^2 * g_eff` so the
  returned `solref[0]` reproduces the true measured deflection `deflection_mm`
  in MuJoCo instead of being overly stiff.
  """
  dz_m = float(deflection_mm) / 1000.0
  if dz_m <= 1e-5:
    raise ValueError("deflection_mm must be > 0.01 mm")
  load_n = single_wheel_mass_kg * GRAVITY
  k_tire = load_n / dz_m
  omega_n = math.sqrt(k_tire / single_wheel_mass_kg)
  timeconst_ideal = 1.0 / omega_n

  if solimp is not None:
    d0, dmax, width = [float(x) for x in solimp]
    # MuJoCo power=2 sigmoid interpolation d(r) between d0 and dmax over [0, width]
    x = min(1.0, max(0.0, dz_m / max(width, 1e-6)))
    y = 2.0 * x * x if x < 0.5 else 1.0 - 2.0 * (1.0 - x) ** 2
    d_r = d0 + y * (dmax - d0)
    imp_scale = dmax * math.sqrt(max((1.0 - d_r) / max(d_r, 1e-6), 1e-6))
    timeconst = timeconst_ideal / max(imp_scale, 1e-3)
  else:
    timeconst = timeconst_ideal

  # MuJoCo direct mode solref=[-k_acc, -b_acc] uses acceleration-level stiffness (1/s^2)
  k_acc = omega_n * omega_n
  b_acc = 2.0 * dampratio * omega_n
  return {
    "single_wheel_load_n": round(load_n, 2),
    "k_tire_n_m": round(k_tire, 1),
    "natural_freq_hz": round(omega_n / (2.0 * math.pi), 2),
    "solref_timeconst_dampratio": [round(timeconst, 5), round(dampratio, 3)],
    "solref_direct_acc_kb": [round(-k_acc, 1), round(-b_acc, 2)],
  }


def main() -> None:
  parser = argparse.ArgumentParser(description="L1 SteadyWin wheel_1 & tire SysID.")
  parser.add_argument("--air-npz", type=Path, default=None)
  parser.add_argument("--coast-npz", type=Path, default=None)
  parser.add_argument("--tire-defl-mm", type=float, default=None)
  parser.add_argument("--write-yaml", type=Path, default=None)
  args = parser.parse_args()

  out: dict[str, Any] = {}
  if args.air_npz is not None:
    d = np.load(args.air_npz)
    out["suspended_wheel"] = fit_wheel_suspended(
      t=d["t"],
      dq=d["dq"],
      tau_cmd=d["tau_cmd"],
      ddq=d["ddq"] if "ddq" in d else None,
    )
  if args.coast_npz is not None:
    d = np.load(args.coast_npz)
    out["coast_down"] = fit_coast_down_rolling(t=d["t"], v_lin=d["v_lin"])
  if args.tire_defl_mm is not None:
    out["tire_stiffness"] = compute_tire_solref(args.tire_defl_mm)

  if args.write_yaml is not None and out:
    data = yaml.safe_load(args.write_yaml.read_text(encoding="utf-8"))
    if "suspended_wheel" in out:
      sw = out["suspended_wheel"]
      data["actuators"]["wheel_1"]["armature"] = round(sw["armature"], 6)
      data["actuators"]["wheel_1"]["frictionloss"] = round(sw["frictionloss"], 6)
      data["actuators"]["wheel_1"]["viscous_damping"] = round(sw["viscous_damping"], 6)
    if "coast_down" in out:
      fric = list(data["contact"]["wheel_1"]["friction"])
      fric[2] = round(out["coast_down"]["mujoco_rolling_friction"], 6)
      data["contact"]["wheel_1"]["friction"] = fric
    if "tire_stiffness" in out:
      data["contact"]["wheel_1"]["solref"] = out["tire_stiffness"][
        "solref_timeconst_dampratio"
      ]
    data["source"] = "sysid"
    data["calibrated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    args.write_yaml.write_text(
      yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    out["updated_yaml"] = str(args.write_yaml)

  print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
