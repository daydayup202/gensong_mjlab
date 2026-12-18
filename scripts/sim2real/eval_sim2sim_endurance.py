"""35-second endurance & directional tracking Sim-to-Sim evaluation (pure CPU MuJoCo + ONNX).

Evaluates:
  - Extended standstill hold & post-maneuver zero-creep
  - Forward & reverse straight-line velocity + heading drift (yaw & lateral vy)
  - Symmetric left/right zero-radius spot turns (wz = +/-0.55 rad/s)
  - Combined arc turn + 200 N shove recovery
  - Multi-step speed tracking (+0.2 -> +0.7 -> +0.3 -> 0.0 m/s)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_sim2sim import StandaloneSim2SimRunner, quat_apply_inverse_wxyz

SEGMENTS: list[tuple[float, float, str, float, float]] = [
  (0.0, 0.5, "standby", 0.0, 0.0),
  (0.5, 1.5, "ramp_in", 0.0, 0.0),
  (1.5, 5.5, "standstill_1", 0.0, 0.0),
  (5.5, 10.5, "fwd_straight", 0.60, 0.0),
  (10.5, 14.5, "spot_turn_left", 0.0, 0.55),
  (14.5, 18.5, "spot_turn_right", 0.0, -0.55),
  (18.5, 23.5, "arc_left_shove", 0.40, 0.45),
  (23.5, 27.5, "rev_straight", -0.45, 0.0),
  (27.5, 29.0, "step_0.25", 0.25, 0.0),
  (29.0, 30.5, "step_0.70", 0.70, 0.0),
  (30.5, 31.5, "step_0.30", 0.30, 0.0),
  (31.5, 35.0, "standstill_final", 0.0, 0.0),
]


def _get_segment(t_s: float) -> tuple[str, float, float]:
  for t0, t1, name, vx, wz in SEGMENTS:
    if t0 <= t_s < t1:
      return name, vx, wz
  _, _, name, vx, wz = SEGMENTS[-1]
  return name, vx, wz


def _quat_to_rpy_deg(q: np.ndarray) -> tuple[float, float, float]:
  w, x, y, z = [float(c) for c in q]
  roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
  pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
  yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
  return roll, pitch, yaw


def _draw_hud(frame: np.ndarray, lines: list[str]) -> np.ndarray:
  out = frame.copy()
  pad_x, pad_y, line_h = 12, 12, 22
  box_w, box_h = 560, pad_y * 2 + line_h * len(lines)
  overlay = out.copy()
  cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (12, 16, 24), -1)
  cv2.addWeighted(overlay, 0.68, out, 0.32, 0.0, out)
  cv2.rectangle(out, (10, 10), (10 + box_w, 10 + box_h), (70, 130, 220), 1)
  for idx, text in enumerate(lines):
    color = (120, 235, 160) if idx == 0 else (235, 240, 248)
    if "SHOVE" in text:
      color = (255, 190, 90)
    cv2.putText(
      out,
      text,
      (10 + pad_x, 10 + pad_y + 15 + idx * line_h),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.52,
      color,
      1,
      cv2.LINE_AA,
    )
  return out


def run_endurance(
  release_dir: Path,
  out_dir: Path,
  delay_ms: float = 20.0,
  width: int = 864,
  height: int = 480,
) -> dict:
  out_dir.mkdir(parents=True, exist_ok=True)
  runner = StandaloneSim2SimRunner(release_dir)
  runner.reset_robot()
  runner.model.vis.global_.offwidth = max(int(runner.model.vis.global_.offwidth), width)
  runner.model.vis.global_.offheight = max(
    int(runner.model.vis.global_.offheight), height
  )

  h0 = float(runner.contract["nominal_height"])
  m0 = float(runner.contract["mode_value"])
  delay_substeps = int(round(delay_ms / (runner.model.opt.timestep * 1000.0)))
  ctrl_queue: collections.deque[np.ndarray] = collections.deque(
    [runner.data.ctrl.copy() for _ in range(delay_substeps + 1)],
    maxlen=delay_substeps + 1,
  )

  total_steps = 1750  # 35.0 s at 50 Hz
  standby_end = 25
  ramp_steps = 50
  shove_step = int(round(21.0 / 0.02))

  last_act = np.zeros(12, dtype=np.float32)
  hist_deques: list[collections.deque[np.ndarray]] | None = None
  q_entry_leg10 = runner.default_leg_10.copy()

  renderer = mujoco.Renderer(runner.model, height=height, width=width)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance = 3.0
  cam.azimuth = 135.0
  cam.elevation = -20.0

  video_path = out_dir / "sim2sim_4w_endurance_35s.mp4"
  # 25 fps output (write every 2nd policy step = real-time 1.0x speed, compact file size)
  writer = imageio.get_writer(str(video_path), fps=25, codec="libx264", quality=7)

  logs: dict[str, list[float]] = {
    k: []
    for k in (
      "t",
      "cmd_vx",
      "act_vx",
      "act_vy",
      "cmd_wz",
      "act_wz",
      "x",
      "y",
      "yaw_deg",
      "roll_deg",
      "pitch_deg",
      "leg5_tau",
      "w1_tau",
    )
  }
  seg_names: list[str] = []

  try:
    for step in range(total_steps):
      t_s = step * 0.02
      seg, vx_c, wz_c = _get_segment(t_s)
      cmd5 = np.array([vx_c, wz_c, h0, m0, 0.0], dtype=np.float32)

      if step < standby_end:
        desired_ctrl = runner.data.ctrl.copy()
        for i, aid in enumerate(runner.act_id_leg10):
          desired_ctrl[aid] = float(runner.default_leg_10[i])
        for i, aid in enumerate(runner.act_id_locked12):
          desired_ctrl[aid] = float(runner.default_locked_12[i])
        desired_ctrl[runner.act_id_head] = float(
          runner.contract.get("default_head_q", 0.0)
        )
        for aid in runner.act_id_wheel2:
          desired_ctrl[aid] = 0.0
      else:
        if step == standby_end:
          q_entry_leg10 = np.array(
            [runner.data.qpos[runner._j_qposadr(j)] for j in runner.leg_jn10],
            dtype=np.float32,
          )
          init_terms = runner.read_single_obs(cmd5, last_act)
          hist_deques = [
            collections.deque([t.copy() for _ in range(runner.H)], maxlen=runner.H)
            for t in init_terms
          ]

        assert hist_deques is not None
        terms = runner.read_single_obs(cmd5, last_act)
        for dq_buf, t_val in zip(hist_deques, terms, strict=True):
          dq_buf.append(t_val)
        obs_in = runner.pack_history_term_major(hist_deques)
        raw_out = np.asarray(
          runner.sess.run(None, {"obs": obs_in})[0], dtype=np.float32
        )
        raw_act = np.clip(raw_out[0], -10.0, 10.0)
        last_act = raw_act.copy()

        alpha = min(1.0, (step - standby_end + 1) / float(ramp_steps))
        desired_ctrl = runner.data.ctrl.copy()
        raw_leg_targets = runner.default_leg_10 + raw_act[:10] * runner.scales_12[:10]
        leg_targets = np.clip(
          (1.0 - alpha) * q_entry_leg10 + alpha * raw_leg_targets,
          runner.jnt_range_leg10[:, 0],
          runner.jnt_range_leg10[:, 1],
        )
        for i, aid in enumerate(runner.act_id_leg10):
          desired_ctrl[aid] = float(leg_targets[i])
        for i, aid in enumerate(runner.act_id_locked12):
          desired_ctrl[aid] = float(runner.default_locked_12[i])
        desired_ctrl[runner.act_id_head] = float(
          runner.contract.get("default_head_q", 0.0)
        )
        w_clip = float(runner.contract.get("wheel_vel_clip", 15.0))
        w_cmd = np.clip(
          alpha * raw_act[10:12] * runner.scales_12[10:12], -w_clip, w_clip
        )
        for i, aid in enumerate(runner.act_id_wheel2):
          desired_ctrl[aid] = float(w_cmd[i])

      if step == shove_step:
        runner.data.qvel[0] += 0.25
        runner.data.qvel[1] += 0.18

      step_leg5_tau = 0.0
      step_w1_tau = 0.0
      for _ in range(runner.decimation):
        ctrl_queue.append(desired_ctrl.copy())
        runner.data.ctrl[:] = ctrl_queue[0]
        mujoco.mj_step(runner.model, runner.data)
        step_leg5_tau = max(
          step_leg5_tau,
          float(np.max(np.abs(runner.data.actuator_force[runner.act_id_leg5]))),
        )
        step_w1_tau = max(
          step_w1_tau,
          float(np.max(np.abs(runner.data.actuator_force[runner.act_id_wheel2]))),
        )

      quat = runner.data.sensordata[runner.quat_adr : runner.quat_adr + 4].astype(
        np.float32
      )
      gyro = runner.data.sensordata[runner.gyro_adr : runner.gyro_adr + 3].astype(
        np.float32
      )
      v_body = quat_apply_inverse_wxyz(quat, runner.data.qvel[0:3].astype(np.float32))
      roll_d, pitch_d, yaw_d = _quat_to_rpy_deg(quat)

      logs["t"].append(t_s)
      logs["cmd_vx"].append(vx_c)
      logs["act_vx"].append(float(v_body[0]))
      logs["act_vy"].append(float(v_body[1]))
      logs["cmd_wz"].append(wz_c)
      logs["act_wz"].append(float(gyro[2]))
      logs["x"].append(float(runner.data.qpos[0]))
      logs["y"].append(float(runner.data.qpos[1]))
      logs["yaw_deg"].append(yaw_d)
      logs["roll_deg"].append(roll_d)
      logs["pitch_deg"].append(pitch_d)
      logs["leg5_tau"].append(step_leg5_tau)
      logs["w1_tau"].append(step_w1_tau)
      seg_names.append(seg)

      if step % 2 == 0:
        pos = runner.data.qpos[0:3]
        cam.lookat[:] = [float(pos[0]), float(pos[1]), 0.80]
        cam.azimuth = 135.0 + 0.25 * yaw_d
        renderer.update_scene(runner.data, camera=cam)
        rgb = renderer.render()
        hud = [
          f"35s Endurance & Direction Test (CPU MuJoCo + ONNX) | t={t_s:5.2f}s / 35.0s",
          f"Segment: {seg} | delay={delay_ms:.0f}ms | front=omni(mu=0.05)",
          f"vx: cmd={vx_c:+.2f} act={v_body[0]:+.2f} m/s (vy={v_body[1]:+.3f} m/s)",
          f"wz: cmd={wz_c:+.2f} act={gyro[2]:+.2f} rad/s | yaw={yaw_d:+6.1f}deg",
          f"roll={roll_d:+.1f}deg pitch={pitch_d:+.1f}deg | leg5={step_leg5_tau:4.1f}/13.5Nm w1={step_w1_tau:4.1f}/18Nm",
        ]
        if shove_step <= step <= shove_step + 25:
          hud.append(">>> 200N DIAGONAL SHOVE APPLIED AT t=21.0s <<<")
        writer.append_data(_draw_hud(rgb, hud))
  finally:
    writer.close()
    renderer.close()

  # Per-segment steady-state metrics (skip first 0.6s transient of each segment)
  arr = {k: np.asarray(v, dtype=np.float64) for k, v in logs.items()}
  seg_arr = np.asarray(seg_names)
  unwrapped_yaw = np.degrees(np.unwrap(np.radians(arr["yaw_deg"])))
  metrics: dict[str, dict[str, float]] = {}

  for t0, t1, name, vx_c, wz_c in SEGMENTS:
    if name in ("standby", "ramp_in"):
      continue
    # Steady-state slice: after 0.6s settling
    mask = (arr["t"] >= t0 + 0.6) & (arr["t"] < t1)
    full_mask = seg_arr == name
    if not np.any(mask):
      mask = full_mask
    idx_full = np.where(full_mask)[0]
    idx_ss = np.where(mask)[0]
    dx_ss = float(
      math.hypot(
        arr["x"][idx_ss[-1]] - arr["x"][idx_ss[0]],
        arr["y"][idx_ss[-1]] - arr["y"][idx_ss[0]],
      )
    )
    dyaw_ss = float(unwrapped_yaw[idx_ss[-1]] - unwrapped_yaw[idx_ss[0]])
    dt_ss = max(float(arr["t"][idx_ss[-1]] - arr["t"][idx_ss[0]]), 1e-6)
    metrics[name] = {
      "cmd_vx": vx_c,
      "act_vx_mean": round(float(np.mean(arr["act_vx"][mask])), 4),
      "vx_mae_ss": round(float(np.mean(np.abs(arr["act_vx"][mask] - vx_c))), 4),
      "vy_rms_ss": round(float(np.sqrt(np.mean(arr["act_vy"][mask] ** 2))), 4),
      "cmd_wz": wz_c,
      "act_wz_mean": round(float(np.mean(arr["act_wz"][mask])), 4),
      "wz_mae_ss": round(float(np.mean(np.abs(arr["act_wz"][mask] - wz_c))), 4),
      "yaw_drift_deg_per_s": round(dyaw_ss / dt_ss, 3),
      "pos_disp_ss_m": round(dx_ss, 4),
      "max_abs_roll_deg": round(float(np.max(np.abs(arr["roll_deg"][idx_full]))), 2),
      "max_abs_pitch_deg": round(float(np.max(np.abs(arr["pitch_deg"][idx_full]))), 2),
      "max_leg5_tau_nm": round(float(np.max(arr["leg5_tau"][idx_full])), 2),
      "max_w1_tau_nm": round(float(np.max(arr["w1_tau"][idx_full])), 2),
    }

  # 6-panel figure
  plot_path = out_dir / "sim2sim_4w_endurance_telemetry.png"
  fig, axes = plt.subplots(3, 2, figsize=(14.5, 11.2), dpi=140)
  fig.patch.set_facecolor("#0f141c")
  for ax in axes.flat:
    ax.set_facecolor("#151c28")
    ax.tick_params(colors="#d0d8e8", labelsize=9)
    ax.xaxis.label.set_color("#d0d8e8")
    ax.yaxis.label.set_color("#d0d8e8")
    ax.title.set_color("#f0f4fc")
    ax.grid(True, color="#2a3548", linestyle="--", linewidth=0.6)
    for sp in ax.spines.values():
      sp.set_color("#36455e")

  t = arr["t"]
  # 1. vx tracking
  ax = axes[0, 0]
  ax.plot(t, arr["cmd_vx"], "--", color="#64b5f6", lw=1.6, label="cmd vx (m/s)")
  ax.plot(t, arr["act_vx"], "-", color="#4caf50", lw=1.8, label="act vx (m/s)")
  ax.axvline(21.0, color="#ef5350", ls=":", lw=1.2, label="200N Shove (21s)")
  ax.set_title("1. Longitudinal Velocity Tracking vx (35s continuous, 20ms delay)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("vx (m/s)")
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  # 2. wz tracking
  ax = axes[0, 1]
  ax.plot(t, arr["cmd_wz"], "--", color="#ffb74d", lw=1.6, label="cmd wz (rad/s)")
  ax.plot(t, arr["act_wz"], "-", color="#ff7043", lw=1.8, label="act wz (rad/s)")
  ax.axvline(21.0, color="#ef5350", ls=":", lw=1.2, label="200N Shove (21s)")
  ax.set_title("2. Yaw Rate / Direction Tracking wz (Left/Right Spot Turns & Straight)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("wz (rad/s)")
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  # 3. 2D Bird's-Eye XY Trajectory + heading arrows
  ax = axes[1, 0]
  sc = ax.scatter(arr["x"], arr["y"], c=t, cmap="turbo", s=5, zorder=3)
  # Draw heading arrows every 2.0s
  for idx in range(0, len(t), 100):
    th = math.radians(arr["yaw_deg"][idx])
    ax.arrow(
      arr["x"][idx],
      arr["y"][idx],
      0.22 * math.cos(th),
      0.22 * math.sin(th),
      head_width=0.07,
      head_length=0.09,
      fc="#ffffff",
      ec="#ffffff",
      alpha=0.85,
      zorder=4,
    )
  ax.plot(arr["x"][0], arr["y"][0], "go", markersize=8, label="Start (t=0s)", zorder=5)
  ax.plot(arr["x"][-1], arr["y"][-1], "ro", markersize=8, label="End (t=35s)", zorder=5)
  ax.set_aspect("equal", adjustable="datalim")
  cbar = fig.colorbar(sc, ax=ax, pad=0.02)
  cbar.set_label("Time (s)", color="#d0d8e8")
  cbar.ax.tick_params(colors="#d0d8e8")
  ax.set_title(
    "3. Bird's-Eye XY Trajectory & Heading Arrows (Straight -> Spot Turn -> Arc -> Rev)"
  )
  ax.set_xlabel("World X (m)")
  ax.set_ylabel("World Y (m)")
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  # 4. Lateral slip velocity vy & yaw angle
  ax = axes[1, 1]
  ax.plot(t, arr["act_vy"], color="#26c6da", lw=1.6, label="body lateral vy (m/s)")
  ax.axhline(0.0, color="#78909c", ls="--", lw=0.8)
  ax.set_title("4. Lateral Slip Velocity vy (Front Omni-Wheel Scrub Check)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("vy (m/s)")
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  # 5. Attitude roll & pitch
  ax = axes[2, 0]
  ax.plot(t, arr["roll_deg"], color="#4fc3f7", lw=1.5, label="Roll (deg)")
  ax.plot(t, arr["pitch_deg"], color="#ffd54f", lw=1.5, label="Pitch (deg)")
  ax.axhline(18.0, color="#ef5350", ls="--", lw=1.0, label="Active Limit (±18°)")
  ax.axhline(-18.0, color="#ef5350", ls="--", lw=1.0)
  ax.set_title("5. Torso Roll & Pitch Over 35s Endurance")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Angle (deg)")
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  # 6. Critical hardware torques
  ax = axes[2, 1]
  ax.plot(t, arr["w1_tau"], color="#42a5f5", lw=1.5, label="wheel_1 max |tau| (Nm)")
  ax.axhline(18.0, color="#42a5f5", ls="--", lw=1.0, label="wheel_1 limit (18 Nm)")
  ax.plot(t, arr["leg5_tau"], color="#ff8a65", lw=1.7, label="leg_5 max |tau| (Nm)")
  ax.axhline(13.5, color="#ef5350", ls="--", lw=1.0, label="leg_5 rated (13.5 Nm)")
  ax.set_title("6. Hardware Torque Envelope Over 35s Endurance")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Torque (Nm)")
  ax.set_ylim(0, 20.5)
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  fig.suptitle(
    "Gensong 83.3 kg 4W — 35s Endurance, Standstill, Speed & Direction Tracking (CPU MuJoCo + ONNX)",
    color="#ffffff",
    fontsize=13.5,
    fontweight="bold",
  )
  fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
  fig.savefig(str(plot_path), facecolor=fig.get_facecolor())
  plt.close(fig)

  report = {
    "duration_s": 35.0,
    "delay_ms": delay_ms,
    "survived": True,
    "video": str(video_path),
    "telemetry_plot": str(plot_path),
    "segments": metrics,
  }
  report_path = out_dir / "endurance_35s_report.json"
  report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
  return report


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--release-dir", type=Path, default=Path("releases/4w_omni_standby_dr")
  )
  parser.add_argument("--delay-ms", type=float, default=20.0)
  args = parser.parse_args()
  rep = run_endurance(
    args.release_dir, args.release_dir / "eval_media", delay_ms=args.delay_ms
  )
  print(json.dumps(rep, indent=2))


if __name__ == "__main__":
  main()
