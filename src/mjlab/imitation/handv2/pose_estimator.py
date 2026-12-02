"""MediaPipe Tasks Pose + Hand 3D estimator with optional RGB-D metric depth fusion."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import numpy as np

from mjlab.imitation.handv2.filters import OneEuroFilter
from mjlab.imitation.handv2.types import (
  CameraIntrinsics,
  HumanUpperBodyFrame,
  RGBDFrame,
)

MODEL_CACHE_DIR = Path.home() / ".cache" / "gensong_handv2" / "mediapipe"
POSE_MODEL_URL = (
  "https://storage.googleapis.com/mediapipe-models/"
  "pose_landmarker/pose_landmarker_full/float16/latest/"
  "pose_landmarker_full.task"
)
HAND_MODEL_URL = (
  "https://storage.googleapis.com/mediapipe-models/"
  "hand_landmarker/hand_landmarker/float16/latest/"
  "hand_landmarker.task"
)

# MediaPipe Pose 33-landmark indices used for upper-body + waist/head retargeting.
LM_NOSE = 0
LM_LEFT_EYE = 2
LM_RIGHT_EYE = 5
LM_LEFT_EAR = 7
LM_RIGHT_EAR = 8
LM_LEFT_SHOULDER = 11
LM_RIGHT_SHOULDER = 12
LM_LEFT_ELBOW = 13
LM_RIGHT_ELBOW = 14
LM_LEFT_WRIST = 15
LM_RIGHT_WRIST = 16
LM_LEFT_PINKY = 17
LM_RIGHT_PINKY = 18
LM_LEFT_INDEX = 19
LM_RIGHT_INDEX = 20
LM_LEFT_THUMB = 21
LM_RIGHT_THUMB = 22
LM_LEFT_HIP = 23
LM_RIGHT_HIP = 24

_UPPER_BODY_EDGES = (
  (LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER),
  (LM_LEFT_SHOULDER, LM_LEFT_HIP),
  (LM_RIGHT_SHOULDER, LM_RIGHT_HIP),
  (LM_LEFT_HIP, LM_RIGHT_HIP),
  (LM_LEFT_SHOULDER, LM_LEFT_ELBOW),
  (LM_LEFT_ELBOW, LM_LEFT_WRIST),
  (LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW),
  (LM_RIGHT_ELBOW, LM_RIGHT_WRIST),
  (LM_LEFT_EAR, LM_NOSE),
  (LM_RIGHT_EAR, LM_NOSE),
)

_HAND_EDGES = (
  (0, 1), (1, 2), (2, 3), (3, 4),
  (0, 5), (5, 6), (6, 7), (7, 8),
  (0, 9), (9, 10), (10, 11), (11, 12),
  (0, 13), (13, 14), (14, 15), (15, 16),
  (0, 17), (17, 18), (18, 19), (19, 20),
  (5, 9), (9, 13), (13, 17),
)


def ensure_mediapipe_model(filename: str, url: str) -> Path:
  """Return cached path to a MediaPipe .task model, downloading if missing."""
  MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
  dst = MODEL_CACHE_DIR / filename
  if dst.exists() and dst.stat().st_size > 100_000:
    return dst
  tmp = dst.with_suffix(".tmp")
  if shutil.which("curl"):
    subprocess.run(
      ["curl", "-fsSL", "-o", str(tmp), url],
      check=True,
    )
  else:
    urllib.request.urlretrieve(url, tmp)
  tmp.replace(dst)
  return dst


def _sample_patch_depth(
  depth_m: np.ndarray,
  u_norm: float,
  v_norm: float,
  radius: int = 3,
  min_depth: float = 0.35,
  max_depth: float = 4.5,
  percentile: float = 50.0,
) -> float | None:
  h, w = depth_m.shape[:2]
  px = int(round(u_norm * (w - 1)))
  py = int(round(v_norm * (h - 1)))
  if not (0 <= px < w and 0 <= py < h):
    return None
  x0, x1 = max(0, px - radius), min(w, px + radius + 1)
  y0, y1 = max(0, py - radius), min(h, py + radius + 1)
  patch = depth_m[y0:y1, x0:x1]
  valid = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
  if valid.size == 0:
    return None
  return float(np.percentile(valid, percentile))


def _point_to_seg_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
  ab = b - a
  denom = float(np.dot(ab, ab))
  if denom < 1e-8:
    return float(np.linalg.norm(p - a))
  t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
  return float(np.linalg.norm(p - (a + t * ab)))


def _smooth_band_weight(
  val: float, lo_zero: float, lo_full: float, hi_full: float, hi_zero: float
) -> float:
  """Continuous trapezoid confidence weight in [0, 1] (eliminates binary jumps)."""
  if val <= lo_zero or val >= hi_zero:
    return 0.0
  if val < lo_full:
    return (val - lo_zero) / max(lo_full - lo_zero, 1e-6)
  if val > hi_full:
    return (hi_zero - val) / max(hi_zero - hi_full, 1e-6)
  return 1.0


def _is_torso_lm_occluded(
  pt_uv: np.ndarray,
  pose_2d: np.ndarray,
  pose_vis: np.ndarray,
  hand_bboxes: list[tuple[float, float, float, float]],
  radius_norm: float = 0.085,
) -> bool:
  """Return True if a forearm, wrist, or hand overlaps a torso/shoulder keypoint."""
  for x0, y0, x1, y1 in hand_bboxes:
    pad = 0.035
    if (x0 - pad) <= pt_uv[0] <= (x1 + pad) and (y0 - pad) <= pt_uv[1] <= (y1 + pad):
      return True
  for i_el, i_wr in (
    (LM_LEFT_ELBOW, LM_LEFT_WRIST),
    (LM_RIGHT_ELBOW, LM_RIGHT_WRIST),
  ):
    if pose_vis[i_el] > 0.35 and pose_vis[i_wr] > 0.35:
      if _point_to_seg_dist_2d(pt_uv, pose_2d[i_el], pose_2d[i_wr]) < radius_norm:
        return True
  for idx in (
    LM_LEFT_WRIST,
    LM_RIGHT_WRIST,
    LM_LEFT_INDEX,
    LM_RIGHT_INDEX,
    LM_LEFT_PINKY,
    LM_RIGHT_PINKY,
  ):
    if pose_vis[idx] > 0.35:
      if float(np.linalg.norm(pt_uv - pose_2d[idx])) < radius_norm * 1.15:
        return True
  return False


def _fuse_rgbd_pose(
  pose_2d: np.ndarray,
  pose_world: np.ndarray,
  pose_vis: np.ndarray,
  depth_m: np.ndarray,
  intr: CameraIntrinsics,
  hand_bboxes: list[tuple[float, float, float, float]] | None = None,
  z_torso_prev: float | None = None,
) -> tuple[np.ndarray, bool, float | None]:
  """Lift 2D pose landmarks to metric 3D camera optical coordinates using aligned depth.

  Protects shoulders/hips against foreground hand/forearm occlusion (so raising a
  hand in front of a shoulder never snaps torso yaw/pitch) and smoothly blends
  arm depth with MediaPipe world vectors to eliminate Z-axis hard-switch twitch.
  """
  bboxes = hand_bboxes or []

  # 1. Estimate torso anchor depth from UNOCCLUDED torso keypoints only.
  torso_ids = (LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER, LM_LEFT_HIP, LM_RIGHT_HIP)
  torso_depths: list[float] = []
  occluded_torso: set[int] = set()
  for idx in (LM_NOSE, *torso_ids):
    if _is_torso_lm_occluded(pose_2d[idx], pose_2d, pose_vis, bboxes):
      occluded_torso.add(idx)

  for idx in torso_ids:
    if idx in occluded_torso or pose_vis[idx] <= 0.4:
      continue
    z = _sample_patch_depth(depth_m, float(pose_2d[idx, 0]), float(pose_2d[idx, 1]))
    if z is not None:
      torso_depths.append(z)
  if not torso_depths:
    # Fallback: sample chest center between shoulders if all 4 corners occluded.
    sh_mid_uv = 0.5 * (pose_2d[LM_LEFT_SHOULDER] + pose_2d[LM_RIGHT_SHOULDER])
    if not _is_torso_lm_occluded(sh_mid_uv, pose_2d, pose_vis, bboxes, radius_norm=0.06):
      z_c = _sample_patch_depth(depth_m, float(sh_mid_uv[0]), float(sh_mid_uv[1]))
      if z_c is not None:
        torso_depths.append(z_c)
  if not torso_depths:
    if z_torso_prev is None:
      return pose_world.copy(), False, None
    z_torso = z_torso_prev
  else:
    z_raw = float(np.median(torso_depths))
    if z_torso_prev is not None:
      # Reject sudden foreground jump (e.g. both hands crossing chest simultaneously).
      if z_raw < z_torso_prev - 0.18:
        z_torso = 0.92 * z_torso_prev + 0.08 * z_raw
      else:
        z_torso = 0.70 * z_torso_prev + 0.30 * z_raw
    else:
      z_torso = z_raw

  # Anchor MediaPipe world origin (mid-hip) at torso metric position.
  mid_hip_uv = 0.5 * (pose_2d[LM_LEFT_HIP] + pose_2d[LM_RIGHT_HIP])
  anchor_cam = np.array(
    [
      (mid_hip_uv[0] * intr.width - intr.cx) * z_torso / intr.fx,
      (mid_hip_uv[1] * intr.height - intr.cy) * z_torso / intr.fy,
      z_torso,
    ],
    dtype=np.float64,
  )
  pts = pose_world.astype(np.float64) + anchor_cam[None, :]

  # 2. Lift unoccluded torso keypoints with strict depth-deviation guard (+/-0.22 m).
  def _backproj(idx: int, z_val: float) -> np.ndarray:
    u_px = float(pose_2d[idx, 0]) * intr.width
    v_px = float(pose_2d[idx, 1]) * intr.height
    return np.array(
      [
        (u_px - intr.cx) * z_val / intr.fx,
        (v_px - intr.cy) * z_val / intr.fy,
        z_val,
      ],
      dtype=np.float64,
    )

  lifted_torso: dict[int, tuple[np.ndarray, float]] = {}
  for idx in (LM_NOSE, LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER, LM_LEFT_HIP, LM_RIGHT_HIP):
    if idx in occluded_torso or pose_vis[idx] < 0.45:
      continue
    z = _sample_patch_depth(depth_m, float(pose_2d[idx, 0]), float(pose_2d[idx, 1]))
    if z is None or abs(z - z_torso) > 0.22:
      continue
    lifted_torso[idx] = (_backproj(idx, z), z)

  # Shoulder-pair geometry & one-sided foreground occlusion guard:
  # A real torso turn moves one shoulder forward AND the other back; a hand
  # grazing a shoulder pulls ONLY one shoulder forward and stretches 3D width.
  if LM_LEFT_SHOULDER in lifted_torso and LM_RIGHT_SHOULDER in lifted_torso:
    p_l, z_l = lifted_torso[LM_LEFT_SHOULDER]
    p_r, z_r = lifted_torso[LM_RIGHT_SHOULDER]
    sh_dist = float(np.linalg.norm(p_l - p_r))
    if not (0.24 <= sh_dist <= 0.50):
      # Drop whichever shoulder is suspiciously closer to the camera (occluded).
      if z_l < z_r:
        del lifted_torso[LM_LEFT_SHOULDER]
      else:
        del lifted_torso[LM_RIGHT_SHOULDER]
  elif LM_LEFT_SHOULDER in lifted_torso:
    _, z_l = lifted_torso[LM_LEFT_SHOULDER]
    if z_l < z_torso - 0.14:
      del lifted_torso[LM_LEFT_SHOULDER]
  elif LM_RIGHT_SHOULDER in lifted_torso:
    _, z_r = lifted_torso[LM_RIGHT_SHOULDER]
    if z_r < z_torso - 0.14:
      del lifted_torso[LM_RIGHT_SHOULDER]

  for idx, (p_lifted, _) in lifted_torso.items():
    pts[idx] = p_lifted

  # If exactly one shoulder was occluded, reconstruct it from the clean shoulder
  # + MediaPipe world shoulder vector so chest_yaw stays smooth and continuous.
  if LM_LEFT_SHOULDER in lifted_torso and LM_RIGHT_SHOULDER not in lifted_torso:
    pts[LM_RIGHT_SHOULDER] = pts[LM_LEFT_SHOULDER] + (
      pose_world[LM_RIGHT_SHOULDER] - pose_world[LM_LEFT_SHOULDER]
    )
  elif LM_RIGHT_SHOULDER in lifted_torso and LM_LEFT_SHOULDER not in lifted_torso:
    pts[LM_LEFT_SHOULDER] = pts[LM_RIGHT_SHOULDER] + (
      pose_world[LM_LEFT_SHOULDER] - pose_world[LM_RIGHT_SHOULDER]
    )

  # 3. Lift arm chains (shoulder -> elbow -> wrist) with foreground-biased depth
  # sampling (28th percentile) and continuous confidence blending (zero Z-pops).
  for i_sh, i_el, i_wr in (
    (LM_LEFT_SHOULDER, LM_LEFT_ELBOW, LM_LEFT_WRIST),
    (LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW, LM_RIGHT_WRIST),
  ):
    p_sh = pts[i_sh]
    w_up = (pose_world[i_el] - pose_world[i_sh]).astype(np.float64)
    w_fo = (pose_world[i_wr] - pose_world[i_el]).astype(np.float64)
    p_el_fb = p_sh + w_up

    if pose_vis[i_el] >= 0.45:
      z_el = _sample_patch_depth(
        depth_m, float(pose_2d[i_el, 0]), float(pose_2d[i_el, 1]), percentile=28.0
      )
      if z_el is not None:
        w_z = _smooth_band_weight(z_el - z_torso, -0.90, -0.75, 0.22, 0.36)
        cand_el = _backproj(i_el, z_el)
        d_up = float(np.linalg.norm(cand_el - p_sh))
        w_len = _smooth_band_weight(d_up, 0.14, 0.20, 0.38, 0.46)
        w = w_z * w_len
        pts[i_el] = w * cand_el + (1.0 - w) * p_el_fb
      else:
        pts[i_el] = p_el_fb
    else:
      pts[i_el] = p_el_fb

    p_wr_fb = pts[i_el] + w_fo
    if pose_vis[i_wr] >= 0.45:
      z_wr = _sample_patch_depth(
        depth_m, float(pose_2d[i_wr, 0]), float(pose_2d[i_wr, 1]), percentile=28.0
      )
      if z_wr is not None:
        w_z = _smooth_band_weight(z_wr - z_torso, -1.00, -0.85, 0.22, 0.36)
        cand_wr = _backproj(i_wr, z_wr)
        d_fo = float(np.linalg.norm(cand_wr - pts[i_el]))
        w_len = _smooth_band_weight(d_fo, 0.13, 0.18, 0.36, 0.43)
        w = w_z * w_len
        pts[i_wr] = w * cand_wr + (1.0 - w) * p_wr_fb
      else:
        pts[i_wr] = p_wr_fb
    else:
      pts[i_wr] = p_wr_fb

    # Keep pose-level hand keypoints (pinky/index/thumb) rigidly attached to
    # the depth-lifted wrist so Pose fallback palm orientation stays valid.
    wr_delta = pts[i_wr] - (anchor_cam + pose_world[i_wr].astype(np.float64))
    if i_wr == LM_LEFT_WRIST:
      for i_hand_lm in (LM_LEFT_PINKY, LM_LEFT_INDEX, LM_LEFT_THUMB):
        pts[i_hand_lm] = anchor_cam + pose_world[i_hand_lm].astype(np.float64) + wr_delta
    else:
      for i_hand_lm in (LM_RIGHT_PINKY, LM_RIGHT_INDEX, LM_RIGHT_THUMB):
        pts[i_hand_lm] = anchor_cam + pose_world[i_hand_lm].astype(np.float64) + wr_delta

  return pts, True, z_torso


class MediaPipeUpperBodyEstimator:
  """Real-time upper-body + dual-hand 3D landmark estimator (RGB & RGB-D)."""

  def __init__(
    self,
    enable_hands: bool = True,
    pose_model_path: str | Path | None = None,
    hand_model_path: str | Path | None = None,
    min_pose_conf: float = 0.45,
    min_hand_conf: float = 0.40,
  ) -> None:
    pose_path = (
      Path(pose_model_path)
      if pose_model_path is not None
      else ensure_mediapipe_model("pose_landmarker_full.task", POSE_MODEL_URL)
    )
    pose_opts = vision.PoseLandmarkerOptions(
      base_options=BaseOptions(model_asset_path=str(pose_path)),
      running_mode=vision.RunningMode.VIDEO,
      num_poses=1,
      min_pose_detection_confidence=min_pose_conf,
      min_pose_presence_confidence=min_pose_conf,
      min_tracking_confidence=min_pose_conf,
    )
    self._pose = vision.PoseLandmarker.create_from_options(pose_opts)

    self._enable_hands = enable_hands
    self._hands: vision.HandLandmarker | None = None
    self._pool: ThreadPoolExecutor | None = None
    if enable_hands:
      hand_path = (
        Path(hand_model_path)
        if hand_model_path is not None
        else ensure_mediapipe_model("hand_landmarker.task", HAND_MODEL_URL)
      )
      hand_opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(hand_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=min_hand_conf,
        min_hand_presence_confidence=min_hand_conf,
        min_tracking_confidence=min_hand_conf,
      )
      self._hands = vision.HandLandmarker.create_from_options(hand_opts)
      self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mp-infer")

    self._last_ts_ms = -1
    self._z_torso_ema: float | None = None
    self._prev_hand_uv: dict[str, np.ndarray | None] = {"left": None, "right": None}

    # Per-landmark 3D One-Euro pre-filter (calmer on torso/head, snappier on arms).
    mc = np.full((33, 3), 2.4, dtype=np.float64)
    bt = np.full((33, 3), 1.2, dtype=np.float64)
    for idx in (
      LM_NOSE,
      LM_LEFT_EAR,
      LM_RIGHT_EAR,
      LM_LEFT_SHOULDER,
      LM_RIGHT_SHOULDER,
      LM_LEFT_HIP,
      LM_RIGHT_HIP,
    ):
      mc[idx] = 1.1
      bt[idx] = 0.35
    self._pose_3d_filter = OneEuroFilter(min_cutoff=mc.reshape(-1), beta=bt.reshape(-1))

  def close(self) -> None:
    if self._pool is not None:
      self._pool.shutdown(wait=False)
      self._pool = None
    if self._pose is not None:
      self._pose.close()
    if self._hands is not None:
      self._hands.close()

  def process(self, frame: RGBDFrame) -> HumanUpperBodyFrame:
    ts_ms = int(round(frame.timestamp_s * 1000.0))
    if ts_ms <= self._last_ts_ms:
      ts_ms = self._last_ts_ms + 1
    self._last_ts_ms = ts_ms

    rgb_contig = np.ascontiguousarray(frame.rgb, dtype=np.uint8)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)

    # Run PoseLandmarker and HandLandmarker concurrently (LiteRT releases GIL).
    if self._hands is not None and self._pool is not None:
      fut_pose = self._pool.submit(self._pose.detect_for_video, mp_img, ts_ms)
      fut_hand = self._pool.submit(self._hands.detect_for_video, mp_img, ts_ms)
      pose_res = fut_pose.result()
      hand_res = fut_hand.result()
    else:
      pose_res = self._pose.detect_for_video(mp_img, ts_ms)
      hand_res = None

    if not pose_res.pose_landmarks or not pose_res.pose_world_landmarks:
      return HumanUpperBodyFrame(timestamp_s=frame.timestamp_s, valid=False)

    lms_2d = pose_res.pose_landmarks[0]
    lms_3d = pose_res.pose_world_landmarks[0]

    pose_2d = np.array([[lm.x, lm.y] for lm in lms_2d], dtype=np.float64)
    pose_vis = np.array(
      [float(getattr(lm, "visibility", 1.0)) for lm in lms_2d], dtype=np.float64
    )
    pose_world = np.array([[lm.x, lm.y, lm.z] for lm in lms_3d], dtype=np.float64)

    # Match detected hands first so their 2D bounding boxes can mask occluded shoulders.
    left_hand_3d: np.ndarray | None = None
    right_hand_3d: np.ndarray | None = None
    left_hand_2d: np.ndarray | None = None
    right_hand_2d: np.ndarray | None = None
    hand_bboxes: list[tuple[float, float, float, float]] = []

    if hand_res is not None and hand_res.hand_landmarks and hand_res.hand_world_landmarks:
      lw_uv = pose_2d[LM_LEFT_WRIST]
      rw_uv = pose_2d[LM_RIGHT_WRIST]
      dets: list[tuple[np.ndarray, np.ndarray, float, float]] = []
      for h2d, h3d in zip(
        hand_res.hand_landmarks, hand_res.hand_world_landmarks, strict=False
      ):
        arr_2d = np.array([[lm.x, lm.y] for lm in h2d], dtype=np.float64)
        arr_3d = np.array([[lm.x, lm.y, lm.z] for lm in h3d], dtype=np.float64)
        hand_bboxes.append(
          (
            float(arr_2d[:, 0].min()),
            float(arr_2d[:, 1].min()),
            float(arr_2d[:, 0].max()),
            float(arr_2d[:, 1].max()),
          )
        )
        wrist_uv = arr_2d[0]
        # Combine pose-wrist proximity with temporal continuity to prevent L/R swap.
        dl = float(np.linalg.norm(wrist_uv - lw_uv))
        dr = float(np.linalg.norm(wrist_uv - rw_uv))
        if self._prev_hand_uv["left"] is not None:
          dl = 0.75 * dl + 0.25 * float(np.linalg.norm(wrist_uv - self._prev_hand_uv["left"]))
        if self._prev_hand_uv["right"] is not None:
          dr = 0.75 * dr + 0.25 * float(np.linalg.norm(wrist_uv - self._prev_hand_uv["right"]))
        dets.append((arr_2d, arr_3d, dl, dr))

      max_match_dist = 0.28
      if len(dets) == 1:
        a2, a3, dl, dr = dets[0]
        if dl <= dr and dl < max_match_dist:
          left_hand_2d, left_hand_3d = a2, a3
        elif dr < dl and dr < max_match_dist:
          right_hand_2d, right_hand_3d = a2, a3
      elif len(dets) >= 2:
        # Optimal 2x2 bipartite assignment: never assign both hands to one side.
        d0, d1 = dets[0], dets[1]
        cost_lr = d0[2] + d1[3]
        cost_rl = d0[3] + d1[2]
        if cost_lr <= cost_rl:
          if d0[2] < max_match_dist:
            left_hand_2d, left_hand_3d = d0[0], d0[1]
          if d1[3] < max_match_dist:
            right_hand_2d, right_hand_3d = d1[0], d1[1]
        else:
          if d1[2] < max_match_dist:
            left_hand_2d, left_hand_3d = d1[0], d1[1]
          if d0[3] < max_match_dist:
            right_hand_2d, right_hand_3d = d0[0], d0[1]

    self._prev_hand_uv["left"] = None if left_hand_2d is None else left_hand_2d[0].copy()
    self._prev_hand_uv["right"] = None if right_hand_2d is None else right_hand_2d[0].copy()

    used_depth = False
    if frame.depth_m is not None and frame.intrinsics is not None:
      pose_3d_raw, used_depth, self._z_torso_ema = _fuse_rgbd_pose(
        pose_2d,
        pose_world,
        pose_vis,
        frame.depth_m,
        frame.intrinsics,
        hand_bboxes=hand_bboxes,
        z_torso_prev=self._z_torso_ema,
      )
    else:
      pose_3d_raw = pose_world

    pose_3d_cam = self._pose_3d_filter(
      pose_3d_raw.reshape(-1), frame.timestamp_s
    ).reshape(33, 3)

    # Face/torso center for active head gaze tracking.
    face_center: tuple[float, float] | None = None
    if pose_vis[LM_NOSE] > 0.35:
      face_center = (float(pose_2d[LM_NOSE, 0]), float(pose_2d[LM_NOSE, 1]))
    else:
      mid_sh = 0.5 * (pose_2d[LM_LEFT_SHOULDER] + pose_2d[LM_RIGHT_SHOULDER])
      face_center = (float(mid_sh[0]), float(mid_sh[1]))

    return HumanUpperBodyFrame(
      timestamp_s=frame.timestamp_s,
      valid=True,
      pose_2d=pose_2d,
      pose_3d_cam=pose_3d_cam,
      pose_vis=pose_vis,
      left_hand_3d=left_hand_3d,
      right_hand_3d=right_hand_3d,
      left_hand_2d=left_hand_2d,
      right_hand_2d=right_hand_2d,
      face_center_uv=face_center,
      used_depth=used_depth,
    )


def draw_pose_overlay(
  rgb: np.ndarray,
  human: HumanUpperBodyFrame,
  status_lines: list[str] | None = None,
) -> np.ndarray:
  """Draw crisp 2D upper-body skeleton, hands, and HUD onto an RGB image copy."""
  vis = rgb.copy()
  h, w = vis.shape[:2]

  if human.valid and human.pose_2d is not None and human.pose_vis is not None:
    pts = human.pose_2d
    conf = human.pose_vis
    for a, b in _UPPER_BODY_EDGES:
      if conf[a] > 0.35 and conf[b] > 0.35:
        pa = (int(pts[a, 0] * w), int(pts[a, 1] * h))
        pb = (int(pts[b, 0] * w), int(pts[b, 1] * h))
        cv2.line(vis, pa, pb, (60, 230, 140), 2, cv2.LINE_AA)
    for idx in (
      LM_NOSE,
      LM_LEFT_SHOULDER,
      LM_RIGHT_SHOULDER,
      LM_LEFT_ELBOW,
      LM_RIGHT_ELBOW,
      LM_LEFT_WRIST,
      LM_RIGHT_WRIST,
      LM_LEFT_HIP,
      LM_RIGHT_HIP,
    ):
      if conf[idx] > 0.35:
        p = (int(pts[idx, 0] * w), int(pts[idx, 1] * h))
        color = (255, 180, 50) if idx in (LM_LEFT_WRIST, LM_RIGHT_WRIST) else (50, 200, 255)
        cv2.circle(vis, p, 5, color, -1, cv2.LINE_AA)

    for hand_2d, col in (
      (human.left_hand_2d, (255, 110, 110)),
      (human.right_hand_2d, (110, 160, 255)),
    ):
      if hand_2d is None:
        continue
      for a, b in _HAND_EDGES:
        pa = (int(hand_2d[a, 0] * w), int(hand_2d[a, 1] * h))
        pb = (int(hand_2d[b, 0] * w), int(hand_2d[b, 1] * h))
        cv2.line(vis, pa, pb, col, 2, cv2.LINE_AA)
      for i in range(21):
        p = (int(hand_2d[i, 0] * w), int(hand_2d[i, 1] * h))
        cv2.circle(vis, p, 2, (255, 255, 255), -1, cv2.LINE_AA)

  if status_lines:
    y = 26
    for line in status_lines:
      cv2.putText(
        vis, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA
      )
      cv2.putText(
        vis, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 255, 240), 1, cv2.LINE_AA
      )
      y += 24

  return vis
