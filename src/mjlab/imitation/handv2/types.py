"""Shared data types for the gensong_handv2 visual imitation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(slots=True)
class CameraIntrinsics:
  """Pinhole RGB-D camera intrinsics (pixels)."""

  fx: float
  fy: float
  cx: float
  cy: float
  width: int
  height: int


@dataclass(slots=True)
class RGBDFrame:
  """Unified frame emitted by VideoFileSource, WebcamSource, or RGB-D sources."""

  rgb: np.ndarray  # (H, W, 3) uint8 RGB
  timestamp_s: float
  frame_idx: int = 0
  depth_m: np.ndarray | None = None  # (H, W) float32 depth in meters (aligned to rgb)
  intrinsics: CameraIntrinsics | None = None


@dataclass(slots=True)
class HumanUpperBodyFrame:
  """Unified 3D human upper-body + dexterous-hand observation in camera optical frame.

  Camera optical frame convention (OpenCV / RealSense / MediaPipe):
    +X = image right, +Y = image down, +Z = forward away from camera.
  """

  timestamp_s: float
  valid: bool = False
  # MediaPipe 33-keypoint pose landmarks:
  # pose_2d: (33, 2) normalized [0, 1] (u, v)
  # pose_3d_cam: (33, 3) meters in camera optical frame
  # pose_vis: (33,) visibility confidence in [0, 1]
  pose_2d: np.ndarray | None = None
  pose_3d_cam: np.ndarray | None = None
  pose_vis: np.ndarray | None = None
  # Anatomical left/right hands (matched to pose wrists 15/16 to avoid selfie flip bugs):
  # (21, 3) in camera optical frame (metric if depth fused, else MediaPipe world units)
  left_hand_3d: np.ndarray | None = None
  right_hand_3d: np.ndarray | None = None
  left_hand_2d: np.ndarray | None = None
  right_hand_2d: np.ndarray | None = None
  # Normalized (u, v) center of face/torso for active head gaze tracking
  face_center_uv: tuple[float, float] | None = None
  used_depth: bool = False


@dataclass(slots=True)
class RetargetOutput:
  """31-DoF upper-body + waist/chest + hand + head joint targets for gensong_handv2."""

  timestamp_s: float
  valid: bool
  # Dict mapping all 35 actuated joint names -> target position (rad) or wheel vel (0.0)
  joint_targets: dict[str, float] = field(default_factory=dict)
  # Convenience vector in HANDV2_UPPER_RL_JOINTS order (17,) for Phase 3 RL policy
  upper_rl_target: np.ndarray | None = None
  # Convenience vector in HANDV2_HAND_JOINTS order (12,)
  hand_target: np.ndarray | None = None
  # Convenience vector in HANDV2_HEAD_JOINTS order (2,)
  head_target: np.ndarray | None = None
  # Diagnostics (m) in chest frame
  left_palm_err_m: float = 0.0
  right_palm_err_m: float = 0.0
  min_clearance_m: float = 1.0
