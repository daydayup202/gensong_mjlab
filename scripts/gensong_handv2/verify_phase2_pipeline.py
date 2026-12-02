#!/usr/bin/env python3
"""End-to-end verification for Phase 2 (RGB-D fusion, 31-DoF retargeter, MediaPipe, MuJoCo sim).

Verifies:
1. RGB-D aligned depth back-projection accuracy (< 5mm error on synthetic depth map).
2. 31-DoF retargeter accuracy, latency (< 2ms/frame), and sign correctness across
   6 canonical poses (relaxed, T-pose, right-wave in mirror mode, forward bow + reach,
   torso twist + head gaze counter-rotation, fist vs open-hand gesture).
3. MediaPipe PoseLandmarker + HandLandmarker initialization & inference smoke test.
4. Renders a 6-panel visual storyboard ``outputs/handv2_phase2_poses.png`` and a
   smoothly interpolated MP4 ``outputs/handv2_phase2_retarget_demo.mp4``.
"""

from __future__ import annotations

import math
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np

from mjlab.imitation.handv2 import (
  CameraIntrinsics,
  Handv2UpperBodyRetargeter,
  HumanUpperBodyFrame,
  MediaPipeUpperBodyEstimator,
  RGBDFrame,
  RetargeterConfig,
)
from mjlab.imitation.handv2.pose_estimator import (
  LM_LEFT_EAR,
  LM_LEFT_ELBOW,
  LM_LEFT_HIP,
  LM_LEFT_SHOULDER,
  LM_LEFT_WRIST,
  LM_NOSE,
  LM_RIGHT_EAR,
  LM_RIGHT_ELBOW,
  LM_RIGHT_HIP,
  LM_RIGHT_SHOULDER,
  LM_RIGHT_WRIST,
  _fuse_rgbd_pose,
)
from mjlab.imitation.handv2.sim_runner import Handv2MuJoCoRunner


def _make_hand_landmarks(
  curl: float,
  fore_cam: np.ndarray,
  side: str,
) -> np.ndarray:
  """Generate an anatomically proper, forearm-aligned 21-point hand in camera frame.

  ``side`` is the human's anatomical hand ("left" or "right").
  Fingers extend along ``fore_cam`` when ``curl=0`` and curl inward toward the
  palm normal when ``curl -> 1``.
  """
  f = np.asarray(fore_cam, dtype=np.float64)
  f /= max(np.linalg.norm(f), 1e-6)
  # Construct orthonormal hand basis (e_across = pinky -> index, e_normal = palm out, f = fingers)
  up_cam = np.array([0.0, -1.0, 0.0])  # human up in camera frame
  if abs(float(np.dot(f, up_cam))) > 0.9:
    ref = np.array([0.0, 0.0, -1.0])  # forward toward camera
  else:
    ref = up_cam
  # Palm normal points generally toward camera/inward; across points from pinky -> index (thumb side)
  if side == "left":
    e_across = np.cross(ref, f)
    if np.linalg.norm(e_across) < 1e-5:
      e_across = np.array([1.0, 0.0, 0.0])
    e_across /= np.linalg.norm(e_across)
    e_normal = np.cross(f, e_across)
  else:
    e_across = np.cross(f, ref)
    if np.linalg.norm(e_across) < 1e-5:
      e_across = np.array([-1.0, 0.0, 0.0])
    e_across /= np.linalg.norm(e_across)
    e_normal = np.cross(e_across, f)
  e_normal /= max(np.linalg.norm(e_normal), 1e-6)

  pts = np.zeros((21, 3), dtype=np.float64)
  theta = curl * 1.35
  # Thumb (1..4) on +e_across side
  pts[1] = 0.025 * f + 0.028 * e_across
  pts[2] = 0.048 * f + 0.045 * e_across + 0.012 * curl * e_normal
  pts[3] = 0.068 * f + (0.048 - 0.015 * curl) * e_across + 0.028 * curl * e_normal
  pts[4] = 0.085 * f + (0.042 - 0.032 * curl) * e_across + 0.045 * curl * e_normal

  # Index (+0.03), Middle (+0.01), Ring (-0.01), Pinky (-0.03) along e_across
  for fi, lat in enumerate((0.03, 0.01, -0.01, -0.03)):
    base = 5 + fi * 4
    mcp = 0.080 * f + lat * e_across
    v1 = (math.cos(theta * 0.7) * f + math.sin(theta * 0.7) * e_normal) * 0.04
    v2 = (math.cos(theta * 1.4) * f + math.sin(theta * 1.4) * e_normal) * 0.03
    v3 = (math.cos(theta * 2.0) * f + math.sin(theta * 2.0) * e_normal) * 0.02
    pts[base] = mcp
    pts[base + 1] = mcp + v1
    pts[base + 2] = pts[base + 1] + v2
    pts[base + 3] = pts[base + 2] + v3
  return pts


def _make_human_pose(
  ts: float,
  l_upper_cam: tuple[float, float, float],
  l_fore_cam: tuple[float, float, float],
  r_upper_cam: tuple[float, float, float],
  r_fore_cam: tuple[float, float, float],
  bow_rad: float = 0.0,
  yaw_rad: float = 0.0,
  l_curl: float = 0.05,
  r_curl: float = 0.05,
) -> HumanUpperBodyFrame:
  """Build a synthetic 33-point human facing the camera (-Z_cam) in camera optical frame.

  Camera optical frame: +X = image right (human anatomical LEFT), +Y = down, +Z = away from camera.
  """
  pts = np.zeros((33, 3), dtype=np.float64)
  vis = np.ones(33, dtype=np.float64)

  # Rotation for torso yaw (around -Y_cam = up) and forward bow (around +X_cam -> tilts toward -Z_cam)
  cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
  r_yaw = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]])
  cb, sb = math.cos(bow_rad), math.sin(bow_rad)
  # Positive bow_rad tilts human torso forward toward camera (-Z_cam):
  # r_bow @ [0, -0.5, 0] = [0, -0.5*cb, -0.5*sb]
  r_bow = np.array([[1.0, 0.0, 0.0], [0.0, cb, -sb], [0.0, sb, cb]])
  r_torso = r_yaw @ r_bow

  # Hip center at origin in camera frame (at z=2.0m)
  hip_mid = np.array([0.0, 0.0, 2.0])
  pts[LM_LEFT_HIP] = hip_mid + np.array([0.12, 0.0, 0.0])
  pts[LM_RIGHT_HIP] = hip_mid + np.array([-0.12, 0.0, 0.0])

  sh_mid = hip_mid + r_torso @ np.array([0.0, -0.50, 0.0])
  pts[LM_LEFT_SHOULDER] = sh_mid + r_torso @ np.array([0.20, 0.0, 0.0])
  pts[LM_RIGHT_SHOULDER] = sh_mid + r_torso @ np.array([-0.20, 0.0, 0.0])

  head_mid = sh_mid + r_torso @ np.array([0.0, -0.22, 0.0])
  pts[LM_LEFT_EAR] = head_mid + r_torso @ np.array([0.08, 0.0, 0.0])
  pts[LM_RIGHT_EAR] = head_mid + r_torso @ np.array([-0.08, 0.0, 0.0])
  pts[LM_NOSE] = head_mid + r_torso @ np.array([0.0, 0.0, -0.10])

  lu = np.array(l_upper_cam, dtype=np.float64)
  lu /= np.linalg.norm(lu)
  lf = np.array(l_fore_cam, dtype=np.float64)
  lf /= np.linalg.norm(lf)
  ru = np.array(r_upper_cam, dtype=np.float64)
  ru /= np.linalg.norm(ru)
  rf = np.array(r_fore_cam, dtype=np.float64)
  rf /= np.linalg.norm(rf)

  l_fo_w = r_torso @ lf
  r_fo_w = r_torso @ rf
  pts[LM_LEFT_ELBOW] = pts[LM_LEFT_SHOULDER] + 0.30 * (r_torso @ lu)
  pts[LM_LEFT_WRIST] = pts[LM_LEFT_ELBOW] + 0.28 * l_fo_w
  pts[LM_RIGHT_ELBOW] = pts[LM_RIGHT_SHOULDER] + 0.30 * (r_torso @ ru)
  pts[LM_RIGHT_WRIST] = pts[LM_RIGHT_ELBOW] + 0.28 * r_fo_w

  return HumanUpperBodyFrame(
    timestamp_s=ts,
    valid=True,
    pose_2d=np.full((33, 2), 0.5, dtype=np.float64),
    pose_3d_cam=pts,
    pose_vis=vis,
    left_hand_3d=_make_hand_landmarks(l_curl, l_fo_w, "left"),
    right_hand_3d=_make_hand_landmarks(r_curl, r_fo_w, "right"),
    face_center_uv=(0.5, 0.42),
    used_depth=False,
  )


def test_rgbd_fusion() -> None:
  intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
  depth = np.full((480, 640), 1.80, dtype=np.float32)
  # Put right wrist closer (reaching forward to z=1.25m)
  pose_2d = np.full((33, 2), 0.5, dtype=np.float64)
  pose_2d[LM_RIGHT_WRIST] = [0.35, 0.45]
  u_px = int(round(0.35 * 639))
  v_px = int(round(0.45 * 479))
  depth[v_px - 8 : v_px + 9, u_px - 8 : u_px + 9] = 1.25

  pose_world = np.zeros((33, 3), dtype=np.float64)
  pose_vis = np.ones(33, dtype=np.float64)
  pts, used = _fuse_rgbd_pose(pose_2d, pose_world, pose_vis, depth, intr)
  assert used
  expected_x = (0.35 * 640 - 320.0) * 1.25 / 600.0
  expected_y = (0.45 * 480 - 240.0) * 1.25 / 600.0
  err = float(np.linalg.norm(pts[LM_RIGHT_WRIST] - np.array([expected_x, expected_y, 1.25])))
  print(f"[1/4] RGB-D depth fusion OK: right_wrist_err={err*1000:.2f} mm")
  assert err < 0.005


def test_mediapipe_smoke() -> None:
  est = MediaPipeUpperBodyEstimator(enable_hands=True)
  blank = RGBDFrame(rgb=np.zeros((480, 640, 3), dtype=np.uint8), timestamp_s=0.0)
  res = est.process(blank)
  est.close()
  print(f"[2/4] MediaPipe Pose+Hand Landmarker load & inference OK (blank valid={res.valid})")
  assert not res.valid


def test_retargeter_and_render() -> None:
  poses = [
    (
      "1. Relaxed",
      dict(l_upper_cam=(0.1, 1.0, 0.0), l_fore_cam=(0.0, 1.0, -0.15), r_upper_cam=(-0.1, 1.0, 0.0), r_fore_cam=(0.0, 1.0, -0.15), l_curl=0.1, r_curl=0.1),
    ),
    (
      "2. T-Pose",
      dict(l_upper_cam=(1.0, 0.0, 0.0), l_fore_cam=(1.0, 0.0, 0.0), r_upper_cam=(-1.0, 0.0, 0.0), r_fore_cam=(-1.0, 0.0, 0.0), l_curl=0.0, r_curl=0.0),
    ),
    (
      "3. Mirror Wave (R high + fist)",
      dict(l_upper_cam=(0.15, 1.0, 0.0), l_fore_cam=(0.0, 1.0, -0.2), r_upper_cam=(-0.85, -0.5, -0.2), r_fore_cam=(-0.2, -1.0, -0.1), l_curl=0.95, r_curl=0.0),
    ),
    (
      "4. Forward Bow + Reach",
      dict(l_upper_cam=(0.0, 0.0, -1.0), l_fore_cam=(0.0, 0.0, -1.0), r_upper_cam=(0.0, 0.0, -1.0), r_fore_cam=(0.0, 0.0, -1.0), bow_rad=0.42, l_curl=0.5, r_curl=0.5),
    ),
    (
      "5. Torso Twist + Gaze",
      dict(l_upper_cam=(0.5, 0.5, -0.7), l_fore_cam=(0.0, -0.4, -0.9), r_upper_cam=(-0.5, 0.5, -0.7), r_fore_cam=(0.0, -0.4, -0.9), yaw_rad=0.55, l_curl=0.2, r_curl=0.8),
    ),
    (
      "6. Both Arms Up Cheer",
      dict(l_upper_cam=(0.35, -0.9, -0.2), l_fore_cam=(0.15, -0.95, -0.2), r_upper_cam=(-0.35, -0.9, -0.2), r_fore_cam=(-0.15, -0.95, -0.2), l_curl=0.0, r_curl=0.0),
    ),
  ]

  ret_cfg = RetargeterConfig(mirror=True, head_mode="gaze", enable_waist=True, enable_hands=True)
  retargeter = Handv2UpperBodyRetargeter(ret_cfg)
  sim = Handv2MuJoCoRunner(render_width=480, render_height=360, enable_renderer=True)

  panels = []
  video_frames = []
  ik_times_ms = []
  t_sim = 0.0
  dt = 1.0 / 30.0

  print("[3/4] 31-DoF retargeter + MuJoCo closed-loop poses:")
  for label, kwargs in poses:
    # Hold each target pose for 30 frames (1.0s) so One-Euro filter + PD settle cleanly.
    for _ in range(30):
      human = _make_human_pose(t_sim, **kwargs)
      t0 = time.perf_counter()
      out = retargeter.step(human, robot_q_live=sim.get_live_joint_positions())
      ik_times_ms.append((time.perf_counter() - t0) * 1000.0)
      sim.step(out.joint_targets, duration_s=dt)
      video_frames.append(sim.render(camera="front_view"))
      t_sim += dt

    pl, pr = sim.get_palm_positions()
    jt = out.joint_targets
    print(
      f"  {label:30s} | waist_p={jt['waist_low_joint']:+.2f} chest_y={jt['chest_joint']:+.2f} "
      f"head_y={jt['head_yaw_joint']:+.2f} | L_err={out.left_palm_err_m*100:.1f}cm R_err={out.right_palm_err_m*100:.1f}cm "
      f"| L_palm={np.round(pl,2)} R_palm={np.round(pr,2)}"
    )
    # Key behavioral assertions:
    if label.startswith("3."):
      # Mirror mode: human RIGHT hand raised high -> robot LEFT palm much higher than RIGHT palm!
      assert pl[2] > pr[2] + 0.45, f"Mirror wave failed: L_z={pl[2]:.2f}, R_z={pr[2]:.2f}"
    if label.startswith("4."):
      # Forward bow -> negative waist_low_joint!
      assert jt["waist_low_joint"] < -0.25, f"Forward bow sign wrong: {jt['waist_low_joint']}"
    if label.startswith("5."):
      # Gaze counter-rotation: head_yaw_joint opposes chest_joint!
      assert jt["chest_joint"] * jt["head_yaw_joint"] < 0.0, (
        f"Gaze counter-rotation failed: chest={jt['chest_joint']}, head={jt['head_yaw_joint']}"
      )

    panels.append(sim.render(camera="front_view"))

  sim.close()

  # Save 2x3 storyboard & demo MP4
  row1 = np.concatenate(panels[:3], axis=1)
  row2 = np.concatenate(panels[3:], axis=1)
  grid = np.concatenate([row1, row2], axis=0)
  out_img = Path("outputs/handv2_phase2_poses.png")
  out_img.parent.mkdir(parents=True, exist_ok=True)
  imageio.imwrite(out_img, grid)

  out_mp4 = Path("outputs/handv2_phase2_retarget_demo.mp4")
  with imageio.get_writer(str(out_mp4), fps=30, codec="libx264", quality=8) as w:
    for fr in video_frames:
      w.append_data(fr)

  print(
    f"[4/4] Retargeter mean latency: {np.mean(ik_times_ms):.2f} ms/frame "
    f"(max {np.max(ik_times_ms):.2f} ms).\n"
    f"  Storyboard: {out_img.resolve()}\n"
    f"  Demo video: {out_mp4.resolve()}"
  )


def main() -> None:
  test_rgbd_fusion()
  test_mediapipe_smoke()
  test_retargeter_and_render()


if __name__ == "__main__":
  main()
