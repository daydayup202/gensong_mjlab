#!/usr/bin/env python3
"""Offline video -> 31-DoF gensong_handv2 imitation + .npz export + side-by-side MP4.

Usage:
  MUJOCO_GL=egl uv run --no-sync python scripts/gensong_handv2/imitate_video.py \
      --video path/to/human_demo.mp4 \
      --out-video outputs/handv2_demo_compare.mp4 \
      --out-npz outputs/handv2_demo_motion.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import imageio.v2 as imageio
import numpy as np

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  HANDV2_HAND_JOINTS,
  HANDV2_HEAD_JOINTS,
  HANDV2_MAPPED_JOINTS,
  HANDV2_UPPER_RL_JOINTS,
)
from mjlab.imitation.handv2 import (
  Handv2UpperBodyRetargeter,
  MediaPipeUpperBodyEstimator,
  RetargeterConfig,
  VideoFileSource,
  draw_pose_overlay,
)
from mjlab.imitation.handv2.sim_runner import Handv2MuJoCoRunner


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
  h, w = img.shape[:2]
  if h == target_h:
    return img
  new_w = max(1, int(round(w * (target_h / h))))
  return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Extract 3D upper-body/hand pose from a video and imitate on gensong_handv2."
  )
  parser.add_argument("--video", type=Path, required=True, help="Input RGB video (MP4/MOV).")
  parser.add_argument(
    "--out-video",
    type=Path,
    default=None,
    help="Output side-by-side comparison MP4 (default: outputs/<stem>_handv2.mp4).",
  )
  parser.add_argument(
    "--out-npz",
    type=Path,
    default=None,
    help="Output retargeted motion .npz for Phase 3 RL training (default: outputs/<stem>_handv2.npz).",
  )
  parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--waist", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--hands", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument(
    "--head-mode",
    choices=("mimic", "gaze"),
    default="mimic",
    help="mimic=follow human head pose; gaze=keep head camera locked forward/centered.",
  )
  parser.add_argument(
    "--camera",
    choices=("front_view", "three_quarter_view", "head_rgb_cam"),
    default="front_view",
  )
  parser.add_argument("--ik-backend", choices=("mink", "dls"), default="mink")
  parser.add_argument("--rl-checkpoint", type=str, default="auto")
  parser.add_argument("--rl", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--max-frames", type=int, default=None)
  parser.add_argument("--render-height", type=int, default=480)
  parser.add_argument("--render-width", type=int, default=640)
  args = parser.parse_args()

  stem = args.video.stem
  out_video = args.out_video or Path(f"outputs/{stem}_handv2.mp4")
  out_npz = args.out_npz or Path(f"outputs/{stem}_handv2.npz")
  out_video.parent.mkdir(parents=True, exist_ok=True)
  out_npz.parent.mkdir(parents=True, exist_ok=True)

  src = VideoFileSource(args.video, max_frames=args.max_frames)
  estimator = MediaPipeUpperBodyEstimator(enable_hands=args.hands)
  retargeter = Handv2UpperBodyRetargeter(
    RetargeterConfig(
      mirror=args.mirror,
      head_mode=args.head_mode,
      camera_mounted_on_head=False,
      enable_waist=args.waist,
      enable_hands=args.hands,
      ik_backend=args.ik_backend,
    )
  )
  sim = Handv2MuJoCoRunner(
    render_width=args.render_width,
    render_height=args.render_height,
    enable_renderer=True,
    rl_checkpoint=None if args.rl_checkpoint.lower() == "none" else args.rl_checkpoint,
    use_rl=args.rl,
  )

  timestamps: list[float] = []
  valid_flags: list[bool] = []
  upper_rl_targets: list[np.ndarray] = []
  hand_targets: list[np.ndarray] = []
  head_targets: list[np.ndarray] = []
  mapped_targets: list[np.ndarray] = []
  mapped_qpos_sim: list[np.ndarray] = []
  palm_l_hist: list[np.ndarray] = []
  palm_r_hist: list[np.ndarray] = []

  writer = imageio.get_writer(
    str(out_video), fps=min(src.fps, 60.0), codec="libx264", quality=8
  )

  dt_frame = 1.0 / src.fps
  t0 = time.perf_counter()
  n_processed = 0
  n_valid = 0

  try:
    while True:
      frame = src.read()
      if frame is None:
        break
      human = estimator.process(frame)
      ret = retargeter.step(human, robot_q_live=sim.get_live_joint_positions())
      sim.step(ret.joint_targets, duration_s=dt_frame)

      timestamps.append(frame.timestamp_s)
      valid_flags.append(ret.valid)
      assert ret.upper_rl_target is not None
      assert ret.hand_target is not None
      assert ret.head_target is not None
      upper_rl_targets.append(ret.upper_rl_target)
      hand_targets.append(ret.hand_target)
      head_targets.append(ret.head_target)
      mapped_targets.append(
        np.array([ret.joint_targets[j] for j in HANDV2_MAPPED_JOINTS], dtype=np.float32)
      )
      mapped_qpos_sim.append(sim.get_mapped_qpos())
      pl, pr = sim.get_palm_positions()
      palm_l_hist.append(pl)
      palm_r_hist.append(pr)

      if ret.valid:
        n_valid += 1
      n_processed += 1

      # Render side-by-side frame (left: source + pose overlay; right: handv2 sim)
      mode_str = "MIRROR" if args.mirror else "ANATOMICAL"
      ctrl_str = "RL-50Hz" if (sim.has_rl_policy and sim.use_rl) else "PD-ONLY"
      hud = [
        f"Frame {n_processed} | {args.ik_backend.upper()} | {ctrl_str} | {mode_str}",
        f"Pose={'OK' if ret.valid else 'LOST'} | L={ret.left_palm_err_m*100:.1f}cm R={ret.right_palm_err_m*100:.1f}cm | clr={ret.min_clearance_m*100:.1f}cm",
      ]
      left_vis = draw_pose_overlay(frame.rgb, human, status_lines=hud)
      left_vis = _resize_to_height(left_vis, args.render_height)
      right_sim = sim.render(camera=args.camera)
      # Ensure even width for libx264
      panel = np.concatenate([left_vis, right_sim], axis=1)
      if panel.shape[1] % 2 == 1:
        panel = panel[:, :-1]
      writer.append_data(panel)

      if n_processed % 30 == 0:
        elapsed = time.perf_counter() - t0
        print(
          f"Processed {n_processed} frames ({n_processed/max(elapsed,1e-3):.1f} fps, "
          f"valid={n_valid}/{n_processed})"
        )
  finally:
    writer.close()
    src.close()
    estimator.close()
    sim.close()

  np.savez_compressed(
    out_npz,
    fps=np.array(src.fps, dtype=np.float32),
    mirror=np.array(args.mirror, dtype=np.bool_),
    timestamps=np.array(timestamps, dtype=np.float32),
    valid=np.array(valid_flags, dtype=np.bool_),
    upper_rl_joint_names=np.array(HANDV2_UPPER_RL_JOINTS),
    hand_joint_names=np.array(HANDV2_HAND_JOINTS),
    head_joint_names=np.array(HANDV2_HEAD_JOINTS),
    mapped_joint_names=np.array(HANDV2_MAPPED_JOINTS),
    upper_rl_target=np.stack(upper_rl_targets, axis=0) if upper_rl_targets else np.zeros((0, 17), np.float32),
    hand_target=np.stack(hand_targets, axis=0) if hand_targets else np.zeros((0, 12), np.float32),
    head_target=np.stack(head_targets, axis=0) if head_targets else np.zeros((0, 2), np.float32),
    mapped_target=np.stack(mapped_targets, axis=0) if mapped_targets else np.zeros((0, 31), np.float32),
    mapped_qpos_sim=np.stack(mapped_qpos_sim, axis=0) if mapped_qpos_sim else np.zeros((0, 31), np.float32),
    palm_pos_left=np.stack(palm_l_hist, axis=0) if palm_l_hist else np.zeros((0, 3), np.float32),
    palm_pos_right=np.stack(palm_r_hist, axis=0) if palm_r_hist else np.zeros((0, 3), np.float32),
  )

  elapsed = time.perf_counter() - t0
  print(
    f"Done! {n_processed} frames ({n_valid} valid) in {elapsed:.2f}s.\n"
    f"  Comparison video: {out_video.resolve()}\n"
    f"  Motion clip .npz: {out_npz.resolve()}"
  )


if __name__ == "__main__":
  main()
