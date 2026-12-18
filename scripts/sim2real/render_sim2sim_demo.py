"""Pure-CPU MuJoCo + ONNX Runtime Sim-to-Sim visual demo & telemetry renderer.

Zero `mjlab` or `torch` imports: loads only the exported deployment bundle
(`compiled_scene.xml`, `policy.onnx`, `deploy.yaml`, `gate_report.json`) and renders:
  1. `sim2sim_4w_demo.mp4` — live tracking-camera rollout with telemetry HUD overlay
  2. `sim2sim_4w_storyboard.png` — 6-frame key-moment storyboard
  3. `sim2sim_4w_telemetry.png` — tracking, attitude, hardware redline & delay-sweep plots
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


def _scenario_cmd(step: int, h0: float, m0: float) -> tuple[str, np.ndarray, bool]:
  """Return (stage_label, cmd5, trigger_shove) for a 50 Hz rollout (11.5s = 575 steps)."""
  t_s = step * 0.02
  if t_s < 0.5:
    return (
      "1. Standby Hold (0.5s)",
      np.array([0.0, 0.0, h0, m0, 0.0], np.float32),
      False,
    )
  if t_s < 1.5:
    return (
      "2. Ramp-in (1.0s) Standstill",
      np.array([0.0, 0.0, h0, m0, 0.0], np.float32),
      False,
    )
  if t_s < 4.5:
    return (
      "3. Forward Cruise vx=+0.50 m/s",
      np.array([0.50, 0.0, h0, m0, 0.0], np.float32),
      False,
    )
  if t_s < 7.5:
    shove = step == 300  # t = 6.0s diagonal shove
    lbl = (
      "4. Omni-Wheel Turn + 200N Shove"
      if t_s >= 5.8
      else "4. Omni-Wheel Turn vx=+0.20 wz=+0.55"
    )
    return lbl, np.array([0.20, 0.55, h0, m0, 0.0], np.float32), shove
  if t_s < 9.5:
    return (
      "5. Reverse Cruise vx=-0.35 m/s",
      np.array([-0.35, 0.0, h0, m0, 0.0], np.float32),
      False,
    )
  if t_s < 10.5:
    return "6. Stop Hold vx=0.00", np.array([0.0, 0.0, h0, m0, 0.0], np.float32), False
  return (
    "7. No-Brake Soft-Stop (kp->0, kd kept)",
    np.array([0.0, 0.0, h0, m0, 0.0], np.float32),
    False,
  )


def _draw_hud(frame: np.ndarray, lines: list[str]) -> np.ndarray:
  out = frame.copy()
  pad_x, pad_y = 14, 14
  line_h = 24
  box_w = 560
  box_h = pad_y * 2 + line_h * len(lines)
  overlay = out.copy()
  cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (12, 16, 24), -1)
  cv2.addWeighted(overlay, 0.68, out, 0.32, 0.0, out)
  cv2.rectangle(out, (10, 10), (10 + box_w, 10 + box_h), (70, 130, 220), 1)
  for idx, text in enumerate(lines):
    color = (120, 235, 160) if idx == 0 else (235, 240, 248)
    if "SHOVE" in text or "SOFT-STOP" in text:
      color = (255, 190, 90)
    cv2.putText(
      out,
      text,
      (10 + pad_x, 10 + pad_y + 16 + idx * line_h),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.56,
      color,
      1,
      cv2.LINE_AA,
    )
  return out


def render_demo(
  release_dir: Path,
  out_dir: Path,
  delay_ms: float = 20.0,
  width: int = 960,
  height: int = 540,
) -> dict[str, str]:
  out_dir.mkdir(parents=True, exist_ok=True)
  runner = StandaloneSim2SimRunner(release_dir)
  runner.reset_robot()

  # Ensure offscreen framebuffer is large enough
  runner.model.vis.global_.offwidth = max(int(runner.model.vis.global_.offwidth), width)
  runner.model.vis.global_.offheight = max(
    int(runner.model.vis.global_.offheight), height
  )

  h0 = float(runner.contract["nominal_height"])
  m0 = float(runner.contract["mode_value"])
  orig_gain = runner.model.actuator_gainprm.copy()
  orig_bias = runner.model.actuator_biasprm.copy()

  delay_substeps = int(round(delay_ms / (runner.model.opt.timestep * 1000.0)))
  ctrl_queue: collections.deque[np.ndarray] = collections.deque(
    [runner.data.ctrl.copy() for _ in range(delay_substeps + 1)],
    maxlen=delay_substeps + 1,
  )

  total_steps = 575  # 11.5 seconds at 50 Hz
  standby_end = 25  # 0.5 s
  ramp_steps = 50  # 1.0 s (steps 25..75)
  soft_stop_step = 525  # 10.5 s -> 11.5 s

  last_act = np.zeros(12, dtype=np.float32)
  hist_deques: list[collections.deque[np.ndarray]] | None = None
  q_entry_leg10 = runner.default_leg_10.copy()
  soft_stop_hold_leg10 = runner.default_leg_10.copy()

  renderer = mujoco.Renderer(runner.model, height=height, width=width)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance = 2.65
  cam.azimuth = 135.0
  cam.elevation = -16.0

  video_path = out_dir / "sim2sim_4w_demo.mp4"
  writer = imageio.get_writer(str(video_path), fps=50, codec="libx264", quality=8)

  # Telemetry log arrays
  t_log: list[float] = []
  cmd_vx_log: list[float] = []
  act_vx_log: list[float] = []
  cmd_wz_log: list[float] = []
  act_wz_log: list[float] = []
  roll_log: list[float] = []
  pitch_log: list[float] = []
  leg5_tau_log: list[float] = []
  w1_tau_log: list[float] = []

  keyframe_steps = {
    12: "1. Standby (0.24s)",
    60: "2. Ramp-in (1.20s)",
    165: "3. Forward vx=+0.50",
    275: "4. Omni Turn wz=+0.55",
    315: "5. Post-Shove Recovery",
    555: "6. No-Brake Soft-Stop",
  }
  keyframes: dict[int, tuple[str, np.ndarray]] = {}

  try:
    for step in range(total_steps):
      t_s = step * 0.02
      stage_lbl, cmd5, do_shove = _scenario_cmd(step, h0, m0)

      if step < standby_end:
        # Pure passive Standby (hold default_q, wheel_vel=0)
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
        eff_act = alpha * raw_act

        if step >= soft_stop_step:
          if step == soft_stop_step:
            soft_stop_hold_leg10 = np.array(
              [runner.data.qpos[runner._j_qposadr(j)] for j in runner.leg_jn10],
              dtype=np.float32,
            )
          frac = min(1.0, (step - soft_stop_step + 1) / 50.0)
          kp_scale = max(0.0, 1.0 - frac)
          for aid in runner.act_id_leg10 + runner.act_id_locked12:
            runner.model.actuator_gainprm[aid, 0] = orig_gain[aid, 0] * kp_scale
            runner.model.actuator_biasprm[aid, 1] = orig_bias[aid, 1] * kp_scale
          eff_act = np.zeros_like(eff_act)

        desired_ctrl = runner.data.ctrl.copy()
        if step >= soft_stop_step:
          leg_targets = soft_stop_hold_leg10
        else:
          raw_leg_targets = runner.default_leg_10 + raw_act[:10] * runner.scales_12[:10]
          leg_targets = (1.0 - alpha) * q_entry_leg10 + alpha * raw_leg_targets
        leg_targets = np.clip(
          leg_targets, runner.jnt_range_leg10[:, 0], runner.jnt_range_leg10[:, 1]
        )
        for i, aid in enumerate(runner.act_id_leg10):
          desired_ctrl[aid] = float(leg_targets[i])
        for i, aid in enumerate(runner.act_id_locked12):
          desired_ctrl[aid] = float(runner.default_locked_12[i])
        desired_ctrl[runner.act_id_head] = float(
          runner.contract.get("default_head_q", 0.0)
        )

        w_clip = float(runner.contract.get("wheel_vel_clip", 15.0))
        w_cmd = np.clip(eff_act[10:12] * runner.scales_12[10:12], -w_clip, w_clip)
        for i, aid in enumerate(runner.act_id_wheel2):
          desired_ctrl[aid] = float(w_cmd[i])

      if do_shove:
        # ~200 N * 0.1s impulse on 83.3 kg robot => ~0.24 m/s diagonal perturbation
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

      # Compute body-frame forward velocity vx and yaw rate wz
      quat = runner.data.sensordata[runner.quat_adr : runner.quat_adr + 4].astype(
        np.float32
      )
      gyro = runner.data.sensordata[runner.gyro_adr : runner.gyro_adr + 3].astype(
        np.float32
      )
      v_world = runner.data.qvel[0:3].astype(np.float32)
      v_body = quat_apply_inverse_wxyz(quat, v_world)
      grav = quat_apply_inverse_wxyz(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
      tilt_deg = math.degrees(math.acos(float(np.clip(-grav[2], -1.0, 1.0))))
      w, x, y, z = [float(c) for c in quat]
      roll_deg = math.degrees(
        math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
      )
      pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))

      t_log.append(t_s)
      cmd_vx_log.append(float(cmd5[0]))
      act_vx_log.append(float(v_body[0]))
      cmd_wz_log.append(float(cmd5[1]))
      act_wz_log.append(float(gyro[2]))
      roll_log.append(roll_deg)
      pitch_log.append(pitch_deg)
      leg5_tau_log.append(step_leg5_tau)
      w1_tau_log.append(step_w1_tau)

      # Smooth tracking camera centered on robot torso
      base_pos = runner.data.qpos[0:3]
      cam.lookat[:] = [float(base_pos[0]), float(base_pos[1]), 0.85]
      cam.azimuth = 132.0 + 18.0 * math.sin(t_s * 0.35)
      renderer.update_scene(runner.data, camera=cam)
      rgb = renderer.render()

      hud_lines = [
        f"Gensong 83.3kg 4W Sim-to-Sim (CPU MuJoCo + ONNX) | t={t_s:4.2f}s",
        f"Stage: {stage_lbl}",
        f"cmd vx={cmd5[0]:+.2f} m/s  wz={cmd5[1]:+.2f} rad/s | act vx={v_body[0]:+.2f}  wz={gyro[2]:+.2f}",
        f"tilt={tilt_deg:4.1f}deg (r={roll_deg:+.1f} p={pitch_deg:+.1f}) | delay={delay_ms:.0f}ms | wheel2=omni(mu=0.05)",
        f"leg5_tau={step_leg5_tau:4.1f}/13.5Nm | wheel1_tau={step_w1_tau:4.1f}/18.0Nm",
      ]
      if 300 <= step <= 325:
        hud_lines.append(">>> EXTERNAL DIAGONAL SHOVE APPLIED (+0.25, +0.18 m/s) <<<")
      elif step >= soft_stop_step:
        hud_lines.append(">>> NO-BRAKE SOFT-STOP ACTIVE (kp -> 0, kd damped) <<<")

      frame_hud = _draw_hud(rgb, hud_lines)
      writer.append_data(frame_hud)
      if step in keyframe_steps:
        keyframes[step] = (keyframe_steps[step], frame_hud.copy())
  finally:
    writer.close()
    renderer.close()
    runner.model.actuator_gainprm[:] = orig_gain
    runner.model.actuator_biasprm[:] = orig_bias

  # Build 2x3 storyboard image
  storyboard_path = out_dir / "sim2sim_4w_storyboard.png"
  ordered = [keyframes[k] for k in sorted(keyframes)]
  thumb_w, thumb_h = 640, 360
  tiles = []
  for title, img in ordered:
    t_img = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(t_img, (0, thumb_h - 30), (thumb_w, thumb_h), (15, 20, 28), -1)
    cv2.putText(
      t_img,
      title,
      (12, thumb_h - 9),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.65,
      (240, 245, 255),
      2,
      cv2.LINE_AA,
    )
    tiles.append(t_img)
  grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
  imageio.imwrite(str(storyboard_path), grid)

  # Build 4-panel telemetry figure
  telemetry_path = out_dir / "sim2sim_4w_telemetry.png"
  fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=140)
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

  t_arr = np.asarray(t_log)
  # 1. Velocity tracking
  ax = axes[0, 0]
  ax.plot(t_arr, cmd_vx_log, "--", color="#64b5f6", lw=1.6, label="cmd vx (m/s)")
  ax.plot(t_arr, act_vx_log, "-", color="#4caf50", lw=2.0, label="act vx (m/s)")
  ax.plot(t_arr, cmd_wz_log, "--", color="#ffb74d", lw=1.6, label="cmd wz (rad/s)")
  ax.plot(t_arr, act_wz_log, "-", color="#ff7043", lw=1.8, label="act wz (rad/s)")
  ax.axvline(6.0, color="#ef5350", ls=":", lw=1.4, label="200N Shove (6.0s)")
  ax.axvline(10.5, color="#ab47bc", ls=":", lw=1.4, label="Soft-Stop (10.5s)")
  ax.set_title("1. Velocity & Yaw Tracking (delay = 20 ms, front omni-wheel)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("m/s  or  rad/s")
  ax.legend(
    facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8, ncol=2
  )

  # 2. Attitude roll & pitch
  ax = axes[0, 1]
  ax.plot(t_arr, roll_log, color="#4fc3f7", lw=1.8, label="Roll (deg)")
  ax.plot(t_arr, pitch_log, color="#ffd54f", lw=1.8, label="Pitch (deg)")
  ax.axhline(18.0, color="#ef5350", ls="--", lw=1.0, label="Active Tilt Limit (±18°)")
  ax.axhline(-18.0, color="#ef5350", ls="--", lw=1.0)
  ax.axvline(1.5, color="#81c784", ls=":", lw=1.2, label="Ramp-in End (1.5s)")
  ax.axvline(10.5, color="#ab47bc", ls=":", lw=1.4, label="Soft-Stop (10.5s)")
  ax.set_title("2. Torso Attitude (Standby -> Ramp-in -> Shove -> Soft-Stop)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Angle (deg)")
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  # 3. Hardware torque redlines
  ax = axes[1, 0]
  ax.plot(t_arr, w1_tau_log, color="#42a5f5", lw=1.8, label="wheel_1 max |tau| (Nm)")
  ax.axhline(
    18.0, color="#42a5f5", ls="--", lw=1.1, label="wheel_1 SteadyWin limit (18 Nm)"
  )
  ax.plot(t_arr, leg5_tau_log, color="#ff8a65", lw=2.0, label="leg_5 max |tau| (Nm)")
  ax.axhline(
    13.5, color="#ef5350", ls="--", lw=1.1, label="leg_5 Ti5 rated limit (13.5 Nm)"
  )
  ax.axhline(
    11.5, color="#ffd54f", ls=":", lw=1.1, label="leg_5 Gate redline (11.5 Nm)"
  )
  ax.set_title("3. Critical Hardware Torque Redlines (leg_5 & wheel_1)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Torque (Nm)")
  ax.set_ylim(0, 20.5)
  ax.legend(facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8)

  # 4. M5 Delay Sweep comparison (from gate_report.json)
  ax = axes[1, 1]
  gate_json = release_dir / "gate_report.json"
  if gate_json.exists():
    rep = json.loads(gate_json.read_text(encoding="utf-8"))
    sweep = rep["gates"]["M5_delay_sweep"]["sweep"]
    xs = [int(k.replace("ms", "")) for k in sweep]
    ys = [float(v["vx_mae"]) for v in sweep.values()]
    ax.plot(
      xs,
      ys,
      "o-",
      color="#66bb6a",
      lw=2.2,
      markersize=6,
      label="4w_omni_standby_dr (Full DR)",
    )
    # Baseline comparison if available
    base_json = release_dir.parent / "4w_nodr_baseline" / "gate_report.json"
    if base_json.exists():
      brep = json.loads(base_json.read_text(encoding="utf-8"))
      bsweep = brep["gates"]["M5_delay_sweep"]["sweep"]
      bys = [float(v["vx_mae"]) for v in bsweep.values()]
      ax.plot(
        xs,
        bys,
        "s--",
        color="#ef5350",
        lw=1.8,
        markersize=5,
        label="4w_nodr_baseline (No DR)",
      )
    ax.set_title("4. M5 Latency Sweep (0–50 ms, 100% Survival All Points)")
    ax.set_xlabel("End-to-End Delay (ms)")
    ax.set_ylabel("Velocity Tracking MAE (m/s)")
    ax.legend(
      facecolor="#1b2434", edgecolor="#36455e", labelcolor="#e2e8f4", fontsize=8
    )

  fig.suptitle(
    "Gensong 83.3 kg 4W Sim-to-Sim Pure-CPU MuJoCo Verification (releases/4w_omni_standby_dr)",
    color="#ffffff",
    fontsize=13,
    fontweight="bold",
  )
  fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
  fig.savefig(str(telemetry_path), facecolor=fig.get_facecolor())
  plt.close(fig)

  return {
    "video": str(video_path),
    "storyboard": str(storyboard_path),
    "telemetry": str(telemetry_path),
  }


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Render pure-CPU MuJoCo Sim2Sim demo video & plots."
  )
  parser.add_argument(
    "--release-dir",
    type=Path,
    default=Path("releases/4w_omni_standby_dr"),
  )
  parser.add_argument(
    "--out-dir",
    type=Path,
    default=None,
  )
  parser.add_argument("--delay-ms", type=float, default=20.0)
  args = parser.parse_args()
  out_dir = args.out_dir or (args.release_dir / "eval_media")
  res = render_demo(args.release_dir, out_dir, delay_ms=args.delay_ms)
  print(json.dumps(res, indent=2))


if __name__ == "__main__":
  main()
