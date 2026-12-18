"""Dual-Track Real-to-Sim Closed-Loop Debugger (No mjlab/PyTorch dependency).

Consumes a release bundle (`compiled_scene.xml`, `policy.onnx`, `deploy.yaml`) and
a real-robot telemetry NPZ log recorded at 500 Hz / 1 kHz to isolate issues:
  - Track 1 (Policy-in-the-Loop Observation Replay): Feeds logged `obs_vector` into
    `policy.onnx` and compares against `action_raw_logged`. Max error > 1e-4 isolates
    a 100% deployment software bug (history order, scaling, sign table).
  - Track 2 (Compiled CPU MuJoCo Open-Loop Action Replay): Resets CPU MuJoCo to the
    logged real pose and replays `cmd_sent` open-loop (with measured delay shift) to
    compute q/dq/tau/pitch residuals and localize physical SysID mismatch.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
import yaml


def _quat_to_pitch_deg(q_wxyz: np.ndarray) -> float:
  w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
  sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
  return math.degrees(math.asin(float(sinp)))


def run_real2sim_replay(
  release_dir: Path,
  telemetry_npz: Path,
  delay_ms: float = 0.0,
) -> dict[str, Any]:
  """Run Track 1 (observation replay) & Track 2 (open-loop action replay)."""
  release_dir = Path(release_dir)
  contract = yaml.safe_load((release_dir / "deploy.yaml").read_text(encoding="utf-8"))
  log = np.load(telemetry_npz)

  report: dict[str, Any] = {
    "release_dir": str(release_dir),
    "telemetry_npz": str(telemetry_npz),
  }

  # --- Track 1: Observation Replay ---
  if "obs_vector" in log and "action_raw" in log:
    obs_vec = np.asarray(log["obs_vector"], dtype=np.float32)
    act_real = np.asarray(log["action_raw"], dtype=np.float32)
    sess = ort.InferenceSession(
      str(release_dir / contract["onnx_model"]), providers=["CPUExecutionProvider"]
    )
    inp_name = sess.get_inputs()[0].name
    act_onnx = np.asarray(sess.run(None, {inp_name: obs_vec})[0], dtype=np.float32)
    max_err = float(np.max(np.abs(act_onnx - act_real)))
    mean_err = float(np.mean(np.abs(act_onnx - act_real)))
    sw_ok = max_err <= 1e-4
    report["track1_observation_replay"] = {
      "num_frames": int(obs_vec.shape[0]),
      "max_abs_err": max_err,
      "mean_abs_err": mean_err,
      "software_parity_pass": sw_ok,
      "diagnosis": (
        "OK: Deployment inference & obs packing match ONNX."
        if sw_ok
        else "SOFTWARE BUG: Check history order (oldest->newest), scaling, or sign table!"
      ),
    }

  # --- Track 2: Compiled CPU MuJoCo Open-Loop Action Replay ---
  if "q" in log and "cmd_ctrl" in log:
    model = mujoco.MjModel.from_xml_path(
      str(release_dir / contract["compiled_scene_xml"])
    )
    data = mujoco.MjData(model)
    prefix = contract.get("entity_prefix", "robot/")
    jn24: list[str] = contract["joint_names_24"]

    def _jid(jn: str) -> int:
      i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + jn)
      return int(
        i if i >= 0 else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
      )

    def _aid(jn: str) -> int:
      i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, prefix + jn)
      return int(
        i if i >= 0 else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
      )

    q_adrs = [int(model.jnt_qposadr[_jid(j)]) for j in jn24]
    dq_adrs = [int(model.jnt_dofadr[_jid(j)]) for j in jn24]
    a_ids = [_aid(j) for j in jn24]
    quat_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, prefix + "imu_quat")
    if quat_sid < 0:
      quat_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
    quat_adr = int(model.sensor_adr[quat_sid])

    q_real = np.asarray(log["q"], dtype=np.float64)  # (T, 24)
    dq_real = (
      np.asarray(log["dq"], dtype=np.float64) if "dq" in log else np.zeros_like(q_real)
    )
    cmd_ctrl = np.asarray(log["cmd_ctrl"], dtype=np.float64)  # (T, 24)
    imu_quat_real = (
      np.asarray(log["imu_quat"], dtype=np.float64) if "imu_quat" in log else None
    )
    t_s = np.asarray(log["t_s"], dtype=np.float64) if "t_s" in log else None

    # Initialize simulation state at frame 0
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = contract["init_base_pos"]
    if imu_quat_real is not None:
      data.qpos[3:7] = imu_quat_real[0]
    for i, adr in enumerate(q_adrs):
      data.qpos[adr] = q_real[0, i]
      data.qvel[dq_adrs[i]] = dq_real[0, i]
    mujoco.mj_forward(model, data)

    dt_log = (
      float(np.median(np.diff(t_s)))
      if t_s is not None and len(t_s) > 1
      else model.opt.timestep
    )
    substeps = max(1, int(round(dt_log / model.opt.timestep)))
    delay_frames = max(0, int(round(delay_ms * 1e-3 / max(dt_log, 1e-6))))

    n_frames = len(q_real)
    q_sim = np.zeros_like(q_real)
    pitch_sim = np.zeros(n_frames, dtype=np.float64)
    pitch_real = np.zeros(n_frames, dtype=np.float64)

    for k in range(n_frames):
      src_k = max(0, k - delay_frames)
      for i, aid in enumerate(a_ids):
        data.ctrl[aid] = cmd_ctrl[src_k, i]
      for _ in range(substeps):
        mujoco.mj_step(model, data)
      for i, adr in enumerate(q_adrs):
        q_sim[k, i] = data.qpos[adr]
      pitch_sim[k] = _quat_to_pitch_deg(data.sensordata[quat_adr : quat_adr + 4])
      if imu_quat_real is not None:
        pitch_real[k] = _quat_to_pitch_deg(imu_quat_real[k])

    # Exclude continuous wheels from position RMSE
    non_wheel = [i for i, j in enumerate(jn24) if "wheel" not in j]
    q_rmse = float(np.sqrt(np.mean((q_sim[:, non_wheel] - q_real[:, non_wheel]) ** 2)))
    pitch_rmse = (
      float(np.sqrt(np.mean((pitch_sim - pitch_real) ** 2)))
      if imu_quat_real is not None
      else None
    )
    report["track2_open_loop_replay"] = {
      "num_frames": int(n_frames),
      "delay_ms_applied": float(delay_ms),
      "non_wheel_q_rmse_rad": round(q_rmse, 5),
      "pitch_rmse_deg": round(pitch_rmse, 4) if pitch_rmse is not None else None,
      "physics_alignment_hint": (
        "Good physical fidelity."
        if q_rmse < 0.05 and (pitch_rmse is None or pitch_rmse < 1.5)
        else "Physical mismatch detected: re-check L1 friction/armature, L2 CoM, or latency."
      ),
    }

  return report


def main() -> None:
  parser = argparse.ArgumentParser(description="Real-to-Sim dual-track log debugger.")
  parser.add_argument("--release-dir", type=Path, required=True)
  parser.add_argument("--telemetry-npz", type=Path, required=True)
  parser.add_argument("--delay-ms", type=float, default=0.0)
  parser.add_argument("--save-json", type=Path, default=None)
  args = parser.parse_args()

  rep = run_real2sim_replay(
    args.release_dir, args.telemetry_npz, delay_ms=args.delay_ms
  )
  if args.save_json is not None:
    args.save_json.write_text(
      json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
    )
  print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
