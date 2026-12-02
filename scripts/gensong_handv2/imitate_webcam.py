#!/usr/bin/env python3
"""Real-time local webcam / RealSense RGB-D -> gensong_handv2 MuJoCo imitation.

Use your PC webcam to test face-to-face upper-body + waist/chest + dexterous-hand
imitation live in MuJoCo, or switch ``--source realsense`` when connected to a
head RGB-D camera.

Interactive hotkeys (when OpenCV preview window is focused):
  [m] Toggle Mirror / Anatomical mode
  [h] Toggle Head mode (mimic vs gaze counter-tracking)
  [w] Toggle Waist/Chest tracking ON/OFF
  [c] Cycle MuJoCo render camera (front_view / three_quarter_view / head_rgb_cam)
  [r] Start/Stop recording retargeted .npz motion clip (saved to outputs/)
  [q / ESC] Quit

Usage:
  uv run --no-sync python scripts/gensong_handv2/imitate_webcam.py --camera-id 0
  uv run --no-sync python scripts/gensong_handv2/imitate_webcam.py --source realsense --head-mode gaze
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  HANDV2_HAND_JOINTS,
  HANDV2_HEAD_JOINTS,
  HANDV2_MAPPED_JOINTS,
  HANDV2_UPPER_RL_JOINTS,
)
from mjlab.imitation.handv2 import (
  BerxelRGBDSource,
  Handv2UpperBodyRetargeter,
  MediaPipeUpperBodyEstimator,
  RealSenseRGBDSource,
  RetargeterConfig,
  WebcamSource,
  draw_pose_overlay,
)
from mjlab.imitation.handv2.sim_runner import Handv2MuJoCoRunner


def _save_recording(
  out_dir: Path,
  fps: float,
  mirror: bool,
  records: dict[str, list],
) -> Path:
  out_dir.mkdir(parents=True, exist_ok=True)
  stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  out_path = out_dir / f"handv2_live_{stamp}.npz"
  np.savez_compressed(
    out_path,
    fps=np.array(fps, dtype=np.float32),
    mirror=np.array(mirror, dtype=np.bool_),
    timestamps=np.array(records["timestamps"], dtype=np.float32),
    valid=np.array(records["valid"], dtype=np.bool_),
    upper_rl_joint_names=np.array(HANDV2_UPPER_RL_JOINTS),
    hand_joint_names=np.array(HANDV2_HAND_JOINTS),
    head_joint_names=np.array(HANDV2_HEAD_JOINTS),
    mapped_joint_names=np.array(HANDV2_MAPPED_JOINTS),
    upper_rl_target=np.stack(records["upper_rl_target"], axis=0),
    hand_target=np.stack(records["hand_target"], axis=0),
    head_target=np.stack(records["head_target"], axis=0),
    mapped_target=np.stack(records["mapped_target"], axis=0),
    mapped_qpos_sim=np.stack(records["mapped_qpos_sim"], axis=0),
  )
  return out_path


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Live Berxel RGB-D, RealSense RGB-D, or webcam imitation on gensong_handv2 in MuJoCo."
  )
  parser.add_argument(
    "--source",
    choices=("berxel", "webcam", "realsense"),
    default="berxel",
    help="berxel=Berxel iHawk RGB-D; webcam=UVC webcam (RGB); realsense=Intel RealSense RGB-D.",
  )
  parser.add_argument(
    "--berxel-root",
    type=Path,
    default=None,
    help="Optional path to BerxelPython SDK root (auto-detected if omitted).",
  )
  parser.add_argument(
    "--depth",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Enable hardware-aligned depth fusion on Berxel/RealSense RGB-D cameras.",
  )
  parser.add_argument("--camera-id", type=int, default=0, help="OpenCV webcam / Berxel device index.")
  parser.add_argument("--width", type=int, default=640)
  parser.add_argument(
    "--height",
    type=int,
    default=None,
    help="Panel height (defaults to 400 for berxel 16:10 RGB-D, 480 for webcam/realsense).",
  )
  parser.add_argument("--fps", type=int, default=30)
  parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--waist", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--hands", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument(
    "--head-mode",
    choices=("mimic", "gaze"),
    default="mimic",
    help="mimic=mirror head pose (external webcam/desk camera); gaze=active counter-tracking (head-mounted camera).",
  )
  parser.add_argument(
    "--camera-on-head",
    action="store_true",
    help="Enable full waist+head FK transform (use when camera is physically mounted on the robot head).",
  )
  parser.add_argument(
    "--ik-backend",
    choices=("mink", "dls"),
    default="mink",
    help="Arm IK backend: mink (constrained GMR-style QP-IK with self-collision avoidance) or dls.",
  )
  parser.add_argument(
    "--rl-checkpoint",
    type=str,
    default="auto",
    help="Path to trained 17-DoF upper-body RL checkpoint ('auto' loads latest trained model).",
  )
  parser.add_argument(
    "--rl",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Enable 50 Hz causal RL tracking policy when checkpoint is available (toggle live with [p]).",
  )
  parser.add_argument(
    "--record-dir",
    type=Path,
    default=Path("outputs/live_recordings"),
    help="Directory to save recorded .npz clips when pressing [r].",
  )
  args = parser.parse_args()
  if args.height is None:
    args.height = 400 if args.source == "berxel" else 480

  if args.source == "berxel":
    src = BerxelRGBDSource(
      berxel_root=args.berxel_root,
      device_index=args.camera_id,
      enable_depth=args.depth,
      fps=args.fps,
    )
  elif args.source == "realsense":
    src = RealSenseRGBDSource(width=args.width, height=args.height, fps=args.fps)
  else:
    src = WebcamSource(
      camera_id=args.camera_id, width=args.width, height=args.height, fps=args.fps
    )

  estimator = MediaPipeUpperBodyEstimator(enable_hands=args.hands)
  cfg = RetargeterConfig(
    mirror=args.mirror,
    head_mode=args.head_mode,
    camera_mounted_on_head=args.camera_on_head,
    enable_waist=args.waist,
    enable_hands=args.hands,
    ik_backend=args.ik_backend,
  )
  retargeter = Handv2UpperBodyRetargeter(cfg)
  sim = Handv2MuJoCoRunner(
    render_width=args.width,
    render_height=args.height,
    enable_renderer=True,
    rl_checkpoint=None if args.rl_checkpoint.lower() == "none" else args.rl_checkpoint,
    use_rl=args.rl,
  )
  if sim.has_rl_policy:
    print(f"[RL] Loaded 17-DoF causal RL policy: {sim.rl_checkpoint_path} (active={sim.use_rl})")
  else:
    print("[RL] No RL checkpoint found; running direct MuJoCo PD.")

  cameras = ("front_view", "three_quarter_view", "head_rgb_cam")
  cam_idx = 0
  show_collision_geoms = False
  recording = False
  records: dict[str, list] = {}

  def _init_records() -> dict[str, list]:
    return {
      "timestamps": [],
      "valid": [],
      "upper_rl_target": [],
      "hand_target": [],
      "head_target": [],
      "mapped_target": [],
      "mapped_qpos_sim": [],
    }

  win_name = "gensong_handv2 Live Imitation (Left: Camera | Right: MuJoCo)"
  cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
  cv2.resizeWindow(win_name, args.width * 2, args.height)

  last_t = time.perf_counter()
  fps_ema = float(args.fps)

  try:
    while True:
      frame = src.read()
      if frame is None:
        time.sleep(0.005)
        continue

      now = time.perf_counter()
      dt = max(min(now - last_t, 0.1), 1e-3)
      last_t = now
      fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

      human = estimator.process(frame)
      ret = retargeter.step(human, robot_q_live=sim.get_live_joint_positions())
      sim.step(ret.joint_targets, duration_s=dt)
      q_err_deg = sim.get_upper_tracking_err_rad(ret.joint_targets) * (180.0 / np.pi)
      n_sc, sim_clr_m = sim.get_self_collision_stats()

      if recording and ret.upper_rl_target is not None:
        records["timestamps"].append(frame.timestamp_s)
        records["valid"].append(ret.valid)
        records["upper_rl_target"].append(ret.upper_rl_target)
        records["hand_target"].append(ret.hand_target)
        records["head_target"].append(ret.head_target)
        records["mapped_target"].append(
          np.array([ret.joint_targets[j] for j in HANDV2_MAPPED_JOINTS], dtype=np.float32)
        )
        records["mapped_qpos_sim"].append(sim.get_mapped_qpos())

      ctrl_tag = "RL-50Hz" if (sim.has_rl_policy and sim.use_rl) else "PD-ONLY"
      ik_tag = "MINK-QP" if cfg.ik_backend == "mink" else "DLS-IK"
      hud = [
        f"FPS:{fps_ema:.1f} | {'RGB-D' if human.used_depth else 'RGB'} | {ik_tag} | {ctrl_tag} | "
        f"{'MIRROR' if cfg.mirror else 'ANAT'} | head={cfg.head_mode}",
        f"qErr={q_err_deg:.1f}deg | clr={sim_clr_m*100:.1f}cm SC={n_sc} | "
        f"{'REC(' + str(len(records.get('timestamps', []))) + ')' if recording else '[p]RL [k]IK [t]tare [g]col [m]mir [c]cam [r]rec [q]quit'}",
      ]
      left_rgb = draw_pose_overlay(frame.rgb, human, status_lines=None)
      if cfg.mirror:
        # Selfie-mirror the left preview image so it visually aligns with mirror robot motion
        left_rgb = cv2.flip(left_rgb, 1)
      left_rgb = cv2.resize(left_rgb, (args.width, args.height))
      y_txt = 24
      for idx_l, line in enumerate(hud):
        txt_col = (255, 190, 80) if (idx_l == 1 and (n_sc > 0 or sim_clr_m < 0.01)) else (240, 255, 240)
        cv2.putText(
          left_rgb, line, (10, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 0, 0), 3, cv2.LINE_AA
        )
        cv2.putText(
          left_rgb, line, (10, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.47, txt_col, 1, cv2.LINE_AA
        )
        y_txt += 20
      right_rgb = sim.render(
        camera=cameras[cam_idx], show_collision_geoms=show_collision_geoms
      )
      panel_bgr = cv2.cvtColor(np.concatenate([left_rgb, right_rgb], axis=1), cv2.COLOR_RGB2BGR)
      cv2.imshow(win_name, panel_bgr)

      key = cv2.waitKey(1) & 0xFF
      if key in (ord("q"), 27):
        break
      elif key == ord("p"):
        if sim.has_rl_policy:
          sim.use_rl = not sim.use_rl
          print(f"[hotkey] controller={'RL-50Hz' if sim.use_rl else 'PD-ONLY'}")
        else:
          print("[hotkey] No RL checkpoint loaded.")
      elif key == ord("k"):
        cfg.ik_backend = "dls" if cfg.ik_backend == "mink" else "mink"
        retargeter = Handv2UpperBodyRetargeter(cfg)
        print(f"[hotkey] ik_backend={cfg.ik_backend}")
      elif key == ord("t"):
        off = retargeter.calibrate_neutral()
        print(
          f"[hotkey] neutral torso tare set: pitch={np.degrees(off[0]):+.1f}deg "
          f"roll={np.degrees(off[1]):+.1f}deg yaw={np.degrees(off[2]):+.1f}deg"
        )
      elif key == ord("g"):
        show_collision_geoms = not show_collision_geoms
        print(f"[hotkey] show_collision_geoms={show_collision_geoms}")
      elif key == ord("m"):
        cfg.mirror = not cfg.mirror
        retargeter.reset()
        print(f"[hotkey] mirror={cfg.mirror}")
      elif key == ord("h"):
        cfg.head_mode = "gaze" if cfg.head_mode == "mimic" else "mimic"
        print(f"[hotkey] head_mode={cfg.head_mode}")
      elif key == ord("w"):
        cfg.enable_waist = not cfg.enable_waist
        print(f"[hotkey] enable_waist={cfg.enable_waist}")
      elif key == ord("c"):
        cam_idx = (cam_idx + 1) % len(cameras)
        print(f"[hotkey] camera={cameras[cam_idx]}")
      elif key == ord("r"):
        if not recording:
          records = _init_records()
          recording = True
          print("[hotkey] Recording started...")
        else:
          recording = False
          if records["timestamps"]:
            p = _save_recording(args.record_dir, fps_ema, cfg.mirror, records)
            print(f"[hotkey] Saved recording ({len(records['timestamps'])} frames) -> {p.resolve()}")
  finally:
    if recording and records.get("timestamps"):
      p = _save_recording(args.record_dir, fps_ema, cfg.mirror, records)
      print(f"Saved recording on exit -> {p.resolve()}")
    cv2.destroyAllWindows()
    src.close()
    estimator.close()
    sim.close()


if __name__ == "__main__":
  main()
