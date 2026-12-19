"""Strict integrity validation, 3-way scoring, and IK/RL error decomposition for P5."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  DT,
  KD,
  KP,
  PREFIX,
  WINDOWS,
  cartesian_knots,
  cartesian_reference,
  command_id,
  plant,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
)


def require(ok: bool, message: str) -> None:
  if not ok:
    raise ValueError(message)


def read_trace(path: Path) -> dict[str, np.ndarray]:
  with np.load(path, allow_pickle=False) as z:
    return {k: z[k] for k in z.files}


def fk_flanges(
  model: mj.MjModel, states: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Compute exact MuJoCo dual bare-flange poses ``(pos[N,2,3], rot[N,2,3,3])``."""
  d = mj.MjData(model)
  ids = [model.body(name).id for name in FLANGES]
  n = len(states)
  xyz = np.empty((n, 2, 3), dtype=np.float64)
  rot = np.empty((n, 2, 3, 3), dtype=np.float64)
  for k in range(n):
    d.qpos[:] = states[k]
    mj.mj_kinematics(model, d)
    xyz[k] = d.xpos[ids]
    rot[k] = d.xmat[ids].reshape(2, 3, 3)
  return xyz, rot


def geodesic_angle(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
  """Exact geodesic rotation angle (rad), shape ``(N, 2)``."""
  return (
    Rotation.from_matrix((rot_a.swapaxes(-2, -1) @ rot_b).reshape(-1, 3, 3))
    .magnitude()
    .reshape(-1, 2)
  )


def pose_errors(
  pos_a: np.ndarray,
  rot_a: np.ndarray,
  pos_b: np.ndarray,
  rot_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
  """Return ``(pos_err_mm[N, 2], rot_err_rad[N, 2])`` without any time shift."""
  pos_mm = np.linalg.norm(pos_a - pos_b, axis=-1) * 1000.0
  rot_rad = geodesic_angle(rot_a, rot_b)
  return pos_mm, rot_rad


def stats_1d(arr: np.ndarray) -> dict[str, float]:
  """Return raw unshifted RMSE, P95, Peak for a 1D non-negative error array."""
  return {
    "rmse": float(np.sqrt(np.mean(arr**2))),
    "p95": float(np.percentile(np.abs(arr), 95)),
    "peak": float(np.max(np.abs(arr))),
  }


def replay(data: dict[str, np.ndarray], model: mj.MjModel) -> float:
  """Verify exact open-loop torque replay in native MuJoCo (NoSlip=1)."""
  d = mj.MjData(model)
  n = len(data["tau"])
  states = np.empty((n, model.nq + model.nv), dtype=np.float64)
  for k in range(n):
    states[k, : model.nq] = d.qpos
    states[k, model.nq :] = d.qvel
    d.ctrl[:2] = 0.0
    d.ctrl[2:] = data["tau"][k]
    mj.mj_step(model, d)
  delta = float(np.max(np.abs(states - np.c_[data["state"], data["vel"]])))
  require(delta <= 1e-8, f"native dynamics replay mismatch {delta:.3e}")
  return delta


def base_drift(model: mj.MjModel, states: np.ndarray) -> dict[str, float]:
  d = mj.MjData(model)
  base = model.body("base_link").id
  samples = np.empty((len(states), 3), dtype=np.float64)
  for k, st in enumerate(states):
    d.qpos[:] = st
    mj.mj_kinematics(model, d)
    rot = d.xmat[base]
    samples[k] = (d.xpos[base, 0], d.xpos[base, 1], np.arctan2(rot[3], rot[0]))
  delta = samples - samples[0]
  return {
    "base_xy_m": float(np.max(np.linalg.norm(delta[:, :2], axis=1))),
    "base_yaw_rad": float(np.max(np.abs(delta[:, 2]))),
  }


def validate_trace(
  data: dict[str, np.ndarray],
  ref: dict[str, np.ndarray],
  expected_cmd: str,
) -> dict[str, float | int]:
  n = len(ref["t"])
  for key, width in (("state", 23), ("vel", 23), ("tau", 19)):
    a = data[key]
    require(a.shape == (n, width) and bool(np.isfinite(a).all()), f"bad {key}")
  require(tuple(data["names"]) == BODY_JOINTS, "axis order mismatch")
  require(str(data["version"]) == mj.__version__ == "3.7.0", "MuJoCo version mismatch")
  require(str(data["command"]) == expected_cmd, "command hash mismatch")
  t = data["t"]
  require(t.shape == (n,) and bool(np.all(np.diff(t) > 0)), "timestamps")
  require(bool(np.allclose(t, ref["t"], atol=1e-9, rtol=0)), "clock coverage")
  require(not data["state"][0].any() and not data["vel"][0].any(), "non-zero init state")
  limits = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  require(bool(np.all(np.abs(data["tau"]) <= limits)), "torque cap exceeded")
  sat = int(np.sum(np.abs(data["tau"]) >= limits - 1e-9))
  max_tau_pct = float(np.max(np.abs(data["tau"]) / limits) * 100.0)
  return {"saturated_samples": sat, "max_torque_pct": max_tau_pct}


def verify_wbc_p5(
  out: Path, data: dict[str, np.ndarray], ref: dict[str, np.ndarray]
) -> dict[str, object]:
  """Verify full MPC + WBC Cartesian EE lockstep integrity."""
  log = (out / "launch.log").read_text()
  for token in (
    "WBC stationary mode",
    "Applied tool=bare_flange",
    "unit00/task.info",
    "MPC Control mode changed from 4 to 5",
    "enable_mpc: 1",
    "focus_ee: [ 1 ]",
    "use_focus_z: [ 0 ]",
  ):
    require(token in log, f"missing launch.log token: {token}")

  mrt = np.loadtxt(out / "mrt.csv", delimiter=",")
  start = int(data["origin"])
  n = len(ref["t"])
  require(
    start >= 500 and len(mrt) >= start + n and mrt.shape[1] == 27,
    f"incomplete mrt.csv: shape={mrt.shape}, start={start}",
  )
  require(
    bool(np.isfinite(mrt).all())
    and bool(np.array_equal(mrt[:, 0], np.arange(len(mrt)))),
    "mrt tick sequence",
  )

  ee_debug = data["ee_debug"]
  require(
    bool(np.isfinite(ee_debug).all()) and len(ee_debug) > 10 and ee_debug.shape[1] == 42,
    f"invalid ee_debug: shape={ee_debug.shape}",
  )
  epoch = start * DT - PREFIX
  require(
    bool(np.allclose(ee_debug[:, 1], epoch, atol=1e-9, rtol=0)),
    "ee_debug epoch mismatch",
  )
  require(
    bool(np.all(ee_debug[:, 2:6] == [1.0, 1.0, 1.0, 1.0])),
    "ee_debug dual-arm local frame flags mismatch",
  )
  _, left_k, right_k = cartesian_knots()
  require(
    bool(np.allclose(ee_debug[:, 18:24], left_k[-1], atol=1e-6))
    and bool(np.allclose(ee_debug[:, 36:42], right_k[-1], atol=1e-6)),
    "ee_debug terminal poses mismatch",
  )
  require(
    ee_debug[0, 0] < start * DT
    and ee_debug[-1, 0] > (start + n - 1) * DT - 0.3
    and bool(np.all((np.diff(ee_debug[:, 0]) > 0) & (np.diff(ee_debug[:, 0]) < 0.3))),
    "ee reference manager stalled",
  )

  c_usage = data["constraint_usage"]
  require(len(c_usage) > 100 and c_usage.shape[1] == 6, "missing constraint_usage")
  # [base, legJoint, torsoPose, armJoint, eeWorld, eeLocal]
  require(bool(np.all(c_usage[:, 0] == 0)), "base tracking unexpectedly enabled")
  require(bool(np.all(c_usage[:, 1] == 0)), "legJoint tracking unexpectedly enabled")
  require(bool(np.all(c_usage[:, 3] == 0)), "arm joint tracking unexpectedly enabled")
  require(bool(np.all(c_usage[:, 5] == 1)), "local EE Cartesian tracking not active")

  active = mrt[start : start + n]
  require(
    bool(np.all(active[:, 1:5] == [5, 0, 0, 1])),
    "expected BodyEeOnly(5), quick=0, ext_arm=0, enable_mpc=1",
  )
  require(
    bool(np.all(active[:, 25] == 1)) and float(np.max(np.abs(active[:, 26]))) < 1e-8,
    "unpaired MPC/WBC clock",
  )
  age = active[:, 0] * DT - active[:, 5]
  require(
    float(age.min()) > -1e-8
    and float(age.max()) < 0.3
    and bool(np.all(np.diff(active[:, 5]) >= 0)),
    f"stale MPC policy: min={age.min():.4f}, max={age.max():.4f}",
  )
  require(float(np.max(np.ptp(active[:, 6:25], axis=0))) > 0.1, "frozen MRT output")

  drive = data["drive"]
  require(
    drive.shape == (n, 5, 19) and bool(np.isfinite(drive).all()), "invalid WBC drive"
  )
  q_cmd, v_cmd, ff, kp, kd = drive.transpose(1, 0, 2)
  require(
    bool(np.all(kp == KP)) and bool(np.all(kd == KD)) and bool(np.any(ff != 0.0)),
    "WBC drive gains or feedforward mismatch",
  )
  limits = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  expected = ff + kp * (q_cmd - data["state"][:, -19:]) + kd * (v_cmd - data["vel"][:, -19:])
  np.testing.assert_allclose(data["tau"], np.clip(expected, -limits, limits), rtol=0, atol=1e-10)

  return {
    "control_mode": 5,
    "mode_name": "BodyEeOnly",
    "frame": "base_link_local (frame=1)",
    "focus_ee": True,
    "focus_z": False,
    "epoch_s": float(epoch),
    "release_tick": int(start),
    "mpc_policy_updates": int(len(np.unique(active[:, 5]))),
    "ee_debug_samples": int(len(ee_debug)),
    "constraint_usage_unique": [row.tolist() for row in np.unique(c_usage, axis=0)],
    "max_policy_age_ms": float(age.max() * 1000.0),
    "clock_offset_max_s": float(np.max(np.abs(active[:, 26]))),
    "mrt_torso_ptp_deg": np.degrees(np.ptp(active[:, 6:11], axis=0)).round(2).tolist(),
  }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
  if not rows:
    return
  with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def evaluate_p5(out: Path) -> dict[str, Any]:
  """Run full P5 validation, 3-way comparison, and error decomposition."""
  raw_cmd = read_trace(out / "command.npz")
  times, left_k, right_k = cartesian_knots()
  np.testing.assert_array_equal(raw_cmd["times"], times)
  np.testing.assert_array_equal(raw_cmd["left"], left_k)
  np.testing.assert_array_equal(raw_cmd["right"], right_k)
  expected_cmd = command_id(times, left_k, right_k)

  ref = read_trace(out / "reference.npz")
  expected_ref = cartesian_reference()
  for k, arr in expected_ref.items():
    np.testing.assert_array_equal(ref[k], arr)

  ik_ref = read_trace(out / "ik_reference.npz")
  model = plant(SCENE_XML, fixed=True, noslip=1)

  # FK of IK joint reference
  ik_state = np.pad(ik_ref["q"], ((0, 0), (4, 0)))
  ik_pos, ik_rot = fk_flanges(model, ik_state)
  ik_pos_err_mm, ik_rot_err_rad = pose_errors(ik_pos, ik_rot, ref["pos"], ref["rot"])

  controllers = ["ik_pd", "wbc", "ik_rl"]
  present = [c for c in controllers if (out / f"{c}.npz").exists()]
  require("ik_pd" in present and "ik_rl" in present, "missing ik_pd.npz or ik_rl.npz")

  summary: dict[str, Any] = {
    "command_id": expected_cmd,
    "duration_s": float(ref["t"][-1]),
    "frames": int(len(ref["t"])),
    "windows": WINDOWS,
    "controllers_evaluated": present,
  }
  if (out / "timing.json").exists():
    summary["timing"] = json.loads((out / "timing.json").read_text())

  comp_rows: list[dict[str, Any]] = []
  decomp_rows: list[dict[str, Any]] = []
  diag_rows: list[dict[str, Any]] = []

  scopes: list[tuple[str, np.ndarray]] = [("all", np.ones(len(ref["t"]), dtype=bool))]
  for w in WINDOWS:
    scopes.append((w, ref["trajectory"] == w))
  # Diagnostic pure static-hold sub-window (after 0.9 s ramp inside static_pose)
  scopes.append(("static_hold_1_3s", (ref["t"] >= 1.0) & (ref["t"] <= 3.0)))

  # Record IK solver residual across scopes
  ik_windows: dict[str, Any] = {}
  ik_summary: dict[str, Any] = {
    "converged_all": bool(np.all(ik_ref["converged"])),
    "mean_iters": float(np.mean(ik_ref["iters"])),
    "max_iters": int(np.max(ik_ref["iters"])),
    "max_dq_rad_s": float(np.max(np.abs(ik_ref["dq"]))),
    "windows": ik_windows,
  }
  for scope_name, mask in scopes:
    ik_windows[scope_name] = {
      "left_pos_mm": stats_1d(ik_pos_err_mm[mask, 0]),
      "right_pos_mm": stats_1d(ik_pos_err_mm[mask, 1]),
      "left_rot_deg": stats_1d(np.degrees(ik_rot_err_rad[mask, 0])),
      "right_rot_deg": stats_1d(np.degrees(ik_rot_err_rad[mask, 1])),
    }
  summary["ik_solver"] = ik_summary

  ctrl_summary: dict[str, Any] = {}
  for label in present:
    data = read_trace(out / f"{label}.npz")
    val_info = validate_trace(data, ref, expected_cmd)
    rep_max = replay(data, model)
    drift = base_drift(model, data["state"])

    entry_windows: dict[str, Any] = {}
    entry: dict[str, Any] = {
      "replay_max": rep_max,
      **val_info,
      **drift,
      "torso_ptp_deg": np.degrees(np.ptp(data["state"][:, 4:9], axis=0))
      .round(2)
      .tolist(),
      "windows": entry_windows,
    }
    if label == "wbc":
      entry["wbc_integrity"] = verify_wbc_p5(out, data, ref)
    else:
      np.testing.assert_array_equal(data["q_ref"], ik_ref["q"])
      np.testing.assert_array_equal(data["dq_ref"], ik_ref["dq"])

    act_pos, act_rot = fk_flanges(model, data["state"])
    e2e_pos_mm, e2e_rot_rad = pose_errors(act_pos, act_rot, ref["pos"], ref["rot"])
    e2e_rot_deg = np.degrees(e2e_rot_rad)

    if label != "wbc":
      ctrl_pos_mm, ctrl_rot_rad = pose_errors(act_pos, act_rot, ik_pos, ik_rot)
      ctrl_rot_deg = np.degrees(ctrl_rot_rad)
      q_err = data["state"][:, -19:] - ik_ref["q"]
      dq_err = data["vel"][:, -19:] - ik_ref["dq"]
    else:
      ctrl_pos_mm = ctrl_rot_rad = ctrl_rot_deg = q_err = dq_err = None

    for scope_name, mask in scopes:
      w_entry: dict[str, object] = {}
      for side_idx, side in enumerate(("left", "right")):
        ps = stats_1d(e2e_pos_mm[mask, side_idx])
        rs_deg = stats_1d(e2e_rot_deg[mask, side_idx])
        rs_rad = stats_1d(e2e_rot_rad[mask, side_idx])
        w_entry[f"{side}_pos_mm"] = ps
        w_entry[f"{side}_rot_deg"] = rs_deg
        w_entry[f"{side}_rot_rad"] = rs_rad
        comp_rows.append(
          {
            "window": scope_name,
            "controller": label,
            "flange": FLANGES[side_idx],
            "pos_rmse_mm": ps["rmse"],
            "pos_p95_mm": ps["p95"],
            "pos_peak_mm": ps["peak"],
            "rot_rmse_deg": rs_deg["rmse"],
            "rot_p95_deg": rs_deg["p95"],
            "rot_peak_deg": rs_deg["peak"],
            "rot_rmse_rad": rs_rad["rmse"],
            "rot_p95_rad": rs_rad["p95"],
            "rot_peak_rad": rs_rad["peak"],
          }
        )

        if label != "wbc":
          assert ctrl_pos_mm is not None and ctrl_rot_deg is not None
          assert q_err is not None and dq_err is not None
          ik_ps = stats_1d(ik_pos_err_mm[mask, side_idx])
          ik_rs = stats_1d(np.degrees(ik_rot_err_rad[mask, side_idx]))
          ct_ps = stats_1d(ctrl_pos_mm[mask, side_idx])
          ct_rs = stats_1d(ctrl_rot_deg[mask, side_idx])
          q_rmse = float(np.sqrt(np.mean(q_err[mask] ** 2)))
          dq_rmse = float(np.sqrt(np.mean(dq_err[mask] ** 2)))
          decomp_rows.append(
            {
              "window": scope_name,
              "controller": label,
              "flange": FLANGES[side_idx],
              "e2e_pos_rmse_mm": ps["rmse"],
              "ik_pos_rmse_mm": ik_ps["rmse"],
              "ctrl_pos_rmse_mm": ct_ps["rmse"],
              "ik_pos_share_pct": 100.0 * ik_ps["rmse"] / max(ps["rmse"], 1e-12),
              "ctrl_pos_share_pct": 100.0 * ct_ps["rmse"] / max(ps["rmse"], 1e-12),
              "e2e_rot_rmse_deg": rs_deg["rmse"],
              "ik_rot_rmse_deg": ik_rs["rmse"],
              "ctrl_rot_rmse_deg": ct_rs["rmse"],
              "ik_rot_share_pct": 100.0 * ik_rs["rmse"] / max(rs_deg["rmse"], 1e-12),
              "ctrl_rot_share_pct": 100.0 * ct_rs["rmse"] / max(rs_deg["rmse"], 1e-12),
              "q_rmse_rad": q_rmse,
              "dq_rmse_rad_s": dq_rmse,
            }
          )
      if label != "wbc":
        assert q_err is not None and dq_err is not None
        w_entry["q_rmse_rad"] = float(np.sqrt(np.mean(q_err[mask] ** 2)))
        w_entry["dq_rmse_rad_s"] = float(np.sqrt(np.mean(dq_err[mask] ** 2)))
      entry_windows[scope_name] = w_entry

    # Per-joint torque & limit diagnostics across main windows
    limits = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
    for w in WINDOWS:
      mask = ref["trajectory"] == w
      for j, jname in enumerate(BODY_JOINTS):
        lo, hi = model.jnt_range[4 + j]
        qj = data["state"][mask, 4 + j]
        tj = data["tau"][mask, j]
        diag_rows.append(
          {
            "window": w,
            "controller": label,
            "joint": jname,
            "q_min_rad": float(qj.min()),
            "q_max_rad": float(qj.max()),
            "limit_excess_rad": float(max(0.0, qj.max() - hi, lo - qj.min())),
            "peak_tau_Nm": float(np.max(np.abs(tj))),
            "peak_tau_pct": float(np.max(np.abs(tj)) / limits[j] * 100.0),
            "saturated": int(np.sum(np.abs(tj) >= limits[j] - 1e-9)),
          }
        )

    ctrl_summary[label] = entry

  summary["controllers"] = ctrl_summary
  write_csv(out / "comparison.csv", comp_rows)
  write_csv(out / "decomposition.csv", decomp_rows)
  write_csv(out / "diagnostics.csv", diag_rows)
  (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

  # Print concise summary table
  print("\n=== Unit00 P5 Three-Way Dual Bare-Flange Cartesian Evaluation ===")
  print(
    f"IK solver: converged={ik_summary['converged_all']} "
    f"pos_max={ik_pos_err_mm.max():.6f} mm, rot_max={np.degrees(ik_rot_err_rad.max()):.6f} deg"
  )
  for label in present:
    cs = ctrl_summary[label]
    print(
      f"\n[{label}] replay_max={cs['replay_max']:.2e} | "
      f"sat={cs['saturated_samples']} | max_tau={cs['max_torque_pct']:.1f}% | "
      f"base_drift_xy={cs['base_xy_m']:.1e} m | torso_ptp_deg={cs['torso_ptp_deg']}"
    )
    for scope_name in ("all", *WINDOWS, "static_hold_1_3s"):
      w = cs["windows"][scope_name]
      lp, rp = w["left_pos_mm"], w["right_pos_mm"]
      lr, rr = w["left_rot_deg"], w["right_rot_deg"]
      print(
        f"  {scope_name:16s} | pos_mm RMSE=[{lp['rmse']:.3f},{rp['rmse']:.3f}] "
        f"P95=[{lp['p95']:.3f},{rp['p95']:.3f}] Peak=[{lp['peak']:.3f},{rp['peak']:.3f}] | "
        f"rot_deg RMSE=[{lr['rmse']:.3f},{rr['rmse']:.3f}] Peak=[{lr['peak']:.3f},{rr['peak']:.3f}]"
      )
  return summary


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  evaluate_p5(args.out)


if __name__ == "__main__":
  main()
