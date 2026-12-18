"""L1 SysID for Ti5 CRA-PRO-2 harmonic joints (friction, armature, viscous damping, ARX).

Input NPZ schemas:
  1. Constant-velocity friction sweep (`--const-vel-npz`):
     - `dq`: (N,) joint angular velocity [rad/s] (positive & negative sweeps)
     - `tau_meas`: (N,) electromagnetic torque [Nm] (= I_q * KT * N)
     - `q`: (N,) optional joint angle [rad] for symmetric gravity cancellation
  2. Multi-sine / Chirp dynamic PT sweep (`--chirp-npz`):
     - `t`: (M,) monotonic timestamps [s]
     - `q`: (M,) measured joint angle [rad]
     - `dq`: (M,) measured joint angular velocity [rad/s]
     - `ddq`: (M,) optional angular acceleration [rad/s^2] (computed if omitted)
     - `tau_meas`: (M,) measured electromagnetic torque [Nm]
     - `q_des`: (M,) optional commanded position [rad] (for effective PT Kp/Kd check)
     - `tau_grav`: (M,) optional known gravity torque [Nm] (defaults to 0)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.signal import butter, filtfilt


def fit_friction_stribeck(
  dq: np.ndarray,
  tau_meas: np.ndarray,
  q: np.ndarray | None = None,
) -> dict[str, float]:
  """Identify Coulomb friction D_c, viscous damping D_v, Stribeck peak & velocity.

  When `q` is provided, positive/negative passes at matched positions are averaged
  to cancel link gravity torque before fitting.
  """
  dq = np.asarray(dq, dtype=np.float64).ravel()
  tau = np.asarray(tau_meas, dtype=np.float64).ravel()

  if q is not None:
    q = np.asarray(q, dtype=np.float64).ravel()
    # Subtract smooth gravity curve g(q) = c0 + c1*sin(q) + c2*cos(q) + c3*sin(2q) + c4*cos(2q)
    # jointly with odd velocity friction terms so +v and -v passes cleanly separate gravity
    # even without exact point-by-point angle matching or coarse bin discretization error.
    moving_m = np.abs(dq) > 0.005
    if np.any(dq > 0.005) and np.any(dq < -0.005):
      qm = q[moving_m]
      vm = dq[moving_m]
      tm = tau[moving_m]
      g_basis = np.column_stack(
        [np.ones_like(qm), np.sin(qm), np.cos(qm), np.sin(2.0 * qm), np.cos(2.0 * qm)]
      )
      f_basis = np.column_stack([np.sign(vm), vm])
      A = np.column_stack([g_basis, f_basis])
      coef, *_ = np.linalg.lstsq(A, tm, rcond=None)
      g_all = (
        coef[0]
        + coef[1] * np.sin(q)
        + coef[2] * np.cos(q)
        + coef[3] * np.sin(2.0 * q)
        + coef[4] * np.cos(2.0 * q)
      )
      tau = tau - g_all

  moving = np.abs(dq) > 0.005
  v = dq[moving]
  y = tau[moving]
  if len(v) < 6:
    raise ValueError(
      "Need at least 6 moving samples (|dq| > 0.005 rad/s) to fit friction."
    )

  # Only fit Stribeck breakaway hump if low-speed data (< 0.12 rad/s) is actually present;
  # otherwise Stribeck exp(-(v/v_s)^2) is collinear with Coulomb d_c.
  has_low_speed = bool(np.any(np.abs(v) < 0.12))

  def _model(p: np.ndarray, vel: np.ndarray) -> np.ndarray:
    d_c, d_v, d_s, v_s = p
    sgn = np.sign(vel)
    return sgn * (d_c + d_s * np.exp(-((vel / max(v_s, 1e-3)) ** 2))) + d_v * vel

  def _res(p: np.ndarray) -> np.ndarray:
    return _model(p, v) - y

  if has_low_speed:
    x0 = np.array([1.0, 0.5, 0.15, 0.04], dtype=np.float64)
    lb = np.array([0.0, 0.0, 0.0, 0.005], dtype=np.float64)
    ub = np.array([60.0, 50.0, 30.0, 0.15], dtype=np.float64)
  else:
    x0 = np.array([1.0, 0.5, 0.0, 0.04], dtype=np.float64)
    lb = np.array([0.0, 0.0, 0.0, 0.005], dtype=np.float64)
    ub = np.array([60.0, 50.0, 1e-6, 0.15], dtype=np.float64)
  sol = least_squares(_res, x0, bounds=(lb, ub), loss="soft_l1")
  d_c, d_v, d_s, v_s = [float(x) for x in sol.x]

  # Bidirectional asymmetry metric (forward vs reverse friction ratio)
  pos_res = float(np.mean(np.abs(y[v > 0]))) if np.any(v > 0) else 0.0
  neg_res = float(np.mean(np.abs(y[v < 0]))) if np.any(v < 0) else 0.0
  rmse = float(np.sqrt(np.mean((_model(sol.x, v) - y) ** 2)))
  return {
    "frictionloss": d_c,
    "viscous_damping": d_v,
    "stribeck_peak_nm": d_s,
    "stribeck_vel_rad_s": v_s,
    "rmse_nm": rmse,
    "pos_neg_ratio": pos_res / max(neg_res, 1e-6),
  }


def fit_dynamic_armature_and_arx(
  t: np.ndarray,
  q: np.ndarray,
  dq: np.ndarray,
  tau_meas: np.ndarray,
  ddq: np.ndarray | None = None,
  tau_grav: np.ndarray | None = None,
  q_des: np.ndarray | None = None,
  link_inertia_kg_m2: float = 0.0,
  fit_gravity_affine: bool = False,
  smooth_cutoff_hz: float | None = None,
) -> dict[str, Any]:
  """Jointly fit effective armature, viscous damping, Coulomb friction & ARX check.

  Model: tau_meas - tau_grav = J_total * ddq + D_v * dq + D_c * tanh(dq / 0.02)
                               [+ g0 + g1 * (q - q_mean) if fit_gravity_affine]
  Pure rotor armature = max(0, J_total - link_inertia_kg_m2) to avoid double-counting
  CAD link inertia already present in the MuJoCo model.
  """
  t = np.asarray(t, dtype=np.float64).ravel()
  q = np.asarray(q, dtype=np.float64).ravel()
  dq = np.asarray(dq, dtype=np.float64).ravel()
  tau = np.asarray(tau_meas, dtype=np.float64).ravel()
  if tau_grav is not None:
    tau = tau - np.asarray(tau_grav, dtype=np.float64).ravel()

  # Optional identical zero-phase smoothing on (q, dq, tau) to prevent
  # errors-in-variables attenuation bias when differentiating noisy dq -> ddq.
  if smooth_cutoff_hz is not None and smooth_cutoff_hz > 0.0 and len(t) > 30:
    dt_med = float(np.median(np.diff(t)))
    fs = 1.0 / max(dt_med, 1e-6)
    wn = min(0.95, smooth_cutoff_hz / (0.5 * fs))
    if wn > 0.005:
      ba = butter(3, wn, btype="low", output="ba")
      assert ba is not None
      b, a = ba[0], ba[1]
      q_f = filtfilt(b, a, q)
      dq_f = filtfilt(b, a, dq)
      tau_f = filtfilt(b, a, tau)
      ddq_f = (
        np.gradient(dq_f, t)
        if ddq is None
        else filtfilt(b, a, np.asarray(ddq, dtype=np.float64).ravel())
      )
      # Trim filter boundary transients
      sl = slice(15, -15) if len(t) > 60 else slice(None)
      q_fit, dq_fit, ddq_fit, tau_fit = q_f[sl], dq_f[sl], ddq_f[sl], tau_f[sl]
    else:
      q_fit, dq_fit, tau_fit = q, dq, tau
      ddq_fit = (
        np.gradient(dq, t) if ddq is None else np.asarray(ddq, dtype=np.float64).ravel()
      )
  else:
    q_fit, dq_fit, tau_fit = q, dq, tau
    ddq_fit = (
      np.gradient(dq, t) if ddq is None else np.asarray(ddq, dtype=np.float64).ravel()
    )

  q_centered = q_fit - float(np.mean(q_fit))

  if fit_gravity_affine:

    def _pred(p: np.ndarray) -> np.ndarray:
      j_tot, damp, fric, g0, g1 = p
      return (
        j_tot * ddq_fit
        + damp * dq_fit
        + fric * np.tanh(dq_fit / 0.02)
        + g0
        + g1 * q_centered
      )

    sol = least_squares(
      lambda p: _pred(p) - tau_fit,
      x0=np.array([1.0, 0.5, 1.5, float(np.mean(tau_fit)), 0.0], dtype=np.float64),
      bounds=(
        np.array([0.0, 0.0, 0.0, -300.0, -300.0]),
        np.array([30.0, 50.0, 60.0, 300.0, 300.0]),
      ),
      loss="soft_l1",
    )
    j_tot, damp, fric = [float(x) for x in sol.x[:3]]
  else:

    def _pred(p: np.ndarray) -> np.ndarray:
      j_tot, damp, fric = p
      return j_tot * ddq_fit + damp * dq_fit + fric * np.tanh(dq_fit / 0.02)

    sol = least_squares(
      lambda p: _pred(p) - tau_fit,
      x0=np.array([1.0, 0.5, 1.5], dtype=np.float64),
      bounds=(np.array([0.0, 0.0, 0.0]), np.array([30.0, 50.0, 60.0])),
      loss="soft_l1",
    )
    j_tot, damp, fric = [float(x) for x in sol.x]

  arm = max(0.0, j_tot - float(link_inertia_kg_m2))
  tau_hat = _pred(sol.x)
  rmse = float(np.sqrt(np.mean((tau_hat - tau_fit) ** 2)))
  rms_tau = float(np.sqrt(np.mean(tau_fit**2)))
  rel_rmse_pct = 100.0 * rmse / max(rms_tau, 1e-6)

  result: dict[str, Any] = {
    "j_total_kg_m2": j_tot,
    "link_inertia_subtracted_kg_m2": float(link_inertia_kg_m2),
    "armature": arm,
    "viscous_damping": damp,
    "frictionloss": fric,
    "torque_rmse_nm": rmse,
    "torque_rel_rmse_pct": rel_rmse_pct,
    "recommend_learned_actuator": rel_rmse_pct > 8.0,
  }

  # Optional effective PT (kp, kd) check when q_des is recorded
  if q_des is not None:
    qd = np.asarray(q_des, dtype=np.float64).ravel()
    design = np.column_stack([qd - q, -dq])
    gains, *_ = np.linalg.lstsq(design, tau_meas, rcond=None)
    result["pt_effective_kp"] = float(gains[0])
    result["pt_effective_kd"] = float(gains[1])

  # Always compute 2nd-order ARX residual filter coefficients for diagnostic readiness
  if len(tau_fit) > 10:
    y_arx = tau_fit[2:]
    phi = np.column_stack(
      [tau_fit[1:-1], tau_fit[:-2], tau_hat[2:], tau_hat[1:-1], tau_hat[:-2]]
    )
    theta, *_ = np.linalg.lstsq(phi, y_arx, rcond=None)
    arx_pred = phi @ theta
    arx_rmse = float(np.sqrt(np.mean((arx_pred - y_arx) ** 2)))
    result["arx2_coeffs"] = {
      "a1": float(theta[0]),
      "a2": float(theta[1]),
      "b0": float(theta[2]),
      "b1": float(theta[3]),
      "b2": float(theta[4]),
      "arx_rmse_nm": arx_rmse,
      "arx_rel_rmse_pct": 100.0 * arx_rmse / max(rms_tau, 1e-6),
    }

  return result


def update_sysid_yaml(
  yaml_path: Path, joint_group: str, fitted: dict[str, Any]
) -> None:
  """Write identified actuator parameters into `sysid_params.yaml`."""
  data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
  if joint_group not in data["actuators"]:
    raise KeyError(
      f"Unknown joint group {joint_group!r}; valid: {list(data['actuators'].keys())}"
    )
  act = data["actuators"][joint_group]
  for key in ("armature", "viscous_damping", "frictionloss"):
    if key in fitted:
      act[key] = round(float(fitted[key]), 6)
  data["source"] = "sysid"
  data["calibrated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
  yaml_path.write_text(
    yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
  )


def main() -> None:
  parser = argparse.ArgumentParser(description="L1 Ti5 harmonic actuator SysID.")
  parser.add_argument("--joint-group", type=str, required=True)
  parser.add_argument("--const-vel-npz", type=Path, default=None)
  parser.add_argument("--chirp-npz", type=Path, default=None)
  parser.add_argument("--write-yaml", type=Path, default=None)
  args = parser.parse_args()

  summary: dict[str, Any] = {"joint_group": args.joint_group}
  merged: dict[str, float] = {}

  if args.const_vel_npz is not None:
    d = np.load(args.const_vel_npz)
    fric_res = fit_friction_stribeck(
      dq=d["dq"],
      tau_meas=d["tau_meas"],
      q=d["q"] if "q" in d else None,
    )
    summary["const_vel_friction"] = fric_res
    merged["frictionloss"] = fric_res["frictionloss"]
    merged["viscous_damping"] = fric_res["viscous_damping"]

  if args.chirp_npz is not None:
    d = np.load(args.chirp_npz)
    dyn_res = fit_dynamic_armature_and_arx(
      t=d["t"],
      q=d["q"],
      dq=d["dq"],
      tau_meas=d["tau_meas"],
      ddq=d["ddq"] if "ddq" in d else None,
      tau_grav=d["tau_grav"] if "tau_grav" in d else None,
      q_des=d["q_des"] if "q_des" in d else None,
    )
    summary["dynamic_fit"] = dyn_res
    merged["armature"] = dyn_res["armature"]
    if "viscous_damping" not in merged:
      merged["viscous_damping"] = dyn_res["viscous_damping"]
    if "frictionloss" not in merged:
      merged["frictionloss"] = dyn_res["frictionloss"]

  if args.write_yaml is not None and merged:
    update_sysid_yaml(args.write_yaml, args.joint_group, merged)
    summary["updated_yaml"] = str(args.write_yaml)

  print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
