"""31-DoF upper-body + waist/chest + dexterous-hand + head retargeter for gensong_handv2.

Maps unified 3D human upper-body and hand landmarks (from offline video, local
webcam, or real robot head RGB-D camera) to all 31 mapped joints of
``gensong_handv2`` (locking only ``leg_low_joint``, ``leg_up_joint``, and the
two drive wheels):

- Waist & chest (3 DoF): ``waist_low_joint`` (pitch), ``waist_up_joint`` (roll),
  ``chest_joint`` (yaw), extracted from torso spine & shoulder axes with safe
  soft limits.
- Dual 7-DoF arms (14 DoF): scale-invariant upper-arm / forearm direction
  vectors + palm orientation solved via warm-started MuJoCo damped-least-squares
  (DLS) IK on an internal scratch ``MjData`` (exact kinematics, handles the
  90-deg-bent elbow zero pose automatically, <1 ms/frame).
- Dual dexterous 5-finger hands (12 active DoF): finger curl + thumb CMC
  opposition/flexion directly mapped from 21 hand landmarks.
- 2-DoF head (``head_yaw_joint``, ``head_pitch_joint``):
  - ``head_mode="mimic"`` (offline video / external PC webcam): mirrors human
    head yaw and downward pitch.
  - ``head_mode="gaze"`` (real robot head RGB-D camera): actively counter-rotates
    ``-chest_joint`` plus visual-servoing PID on the human's face center so the
    head camera keeps the demonstrator centered even during large torso twists!
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  DEFAULT_Q_HANDV2,
  GENSONG_HANDV2_XML,
  HANDV2_ALL_ACTUATED_JOINTS,
  HANDV2_ARM_JOINTS,
  HANDV2_CHEST_YAW_SAFE_RANGE,
  HANDV2_HAND_JOINTS,
  HANDV2_HEAD_CAMERA_NAME,
  HANDV2_HEAD_JOINTS,
  HANDV2_LEFT_ARM_JOINTS,
  HANDV2_LEFT_HAND_JOINTS,
  HANDV2_MAPPED_JOINTS,
  HANDV2_RIGHT_ARM_JOINTS,
  HANDV2_RIGHT_HAND_JOINTS,
  HANDV2_SELF_COLLISION_PAIRS,
  HANDV2_UPPER_RL_JOINTS,
  HANDV2_UPPER_SAFE_LIMITS,
  HANDV2_WAIST_CHEST_JOINTS,
  HANDV2_WAIST_PITCH_SAFE_RANGE,
  HANDV2_WAIST_ROLL_SAFE_RANGE,
)
from mjlab.imitation.handv2.filters import OneEuroFilter
from mjlab.imitation.handv2.pose_estimator import (
  LM_LEFT_EAR,
  LM_LEFT_ELBOW,
  LM_LEFT_HIP,
  LM_LEFT_INDEX,
  LM_LEFT_PINKY,
  LM_LEFT_SHOULDER,
  LM_LEFT_WRIST,
  LM_NOSE,
  LM_RIGHT_EAR,
  LM_RIGHT_ELBOW,
  LM_RIGHT_HIP,
  LM_RIGHT_INDEX,
  LM_RIGHT_PINKY,
  LM_RIGHT_SHOULDER,
  LM_RIGHT_WRIST,
)
from mjlab.imitation.handv2.types import HumanUpperBodyFrame, RetargetOutput


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
  n = float(np.linalg.norm(v))
  if not math.isfinite(n) or n < 1e-6:
    return fallback.copy()
  return v / n


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
  nu = float(np.linalg.norm(u))
  nv = float(np.linalg.norm(v))
  if nu < 1e-6 or nv < 1e-6:
    return 0.0
  c = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
  return math.acos(c)


def _rot_error_vec(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
  """3D orientation error vector in world frame mapping R_cur -> R_des."""
  r_err = r_des @ r_cur.T
  # Extract axis-angle from rotation matrix via skew-symmetric part.
  return 0.5 * np.array(
    [
      r_err[2, 1] - r_err[1, 2],
      r_err[0, 2] - r_err[2, 0],
      r_err[1, 0] - r_err[0, 1],
    ],
    dtype=np.float64,
  )


def _slerp_rot(r_prev: np.ndarray, r_new: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
  """Exact SO(3) geodesic interpolation from r_prev to r_new by fraction alpha in [0, 1].

  Returns ``(r_interp, geodesic_angle_rad)``.
  """
  r_rel = r_prev.T @ r_new
  tr = float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))
  theta = math.acos(tr)
  if theta < 1e-5:
    return r_new.copy(), theta
  alpha = float(np.clip(alpha, 0.0, 1.0))
  if alpha >= 1.0 - 1e-6:
    return r_new.copy(), theta
  if alpha <= 1e-6:
    return r_prev.copy(), theta
  sin_t = math.sin(theta)
  if abs(sin_t) < 1e-4:
    # Near pi: project linear blend back to SO(3) cleanly.
    m = (1.0 - alpha) * r_prev + alpha * r_new
    u, _, vt = np.linalg.svd(m)
    r_out = u @ vt
    if np.linalg.det(r_out) < 0.0:
      u[:, -1] *= -1.0
      r_out = u @ vt
    return r_out, theta
  axis = np.array(
    [
      r_rel[2, 1] - r_rel[1, 2],
      r_rel[0, 2] - r_rel[2, 0],
      r_rel[1, 0] - r_rel[0, 1],
    ],
    dtype=np.float64,
  ) / (2.0 * sin_t)
  ang = alpha * theta
  kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
  k_mat = np.array(
    [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64
  )
  r_step = np.eye(3, dtype=np.float64) + math.sin(ang) * k_mat + (1.0 - math.cos(ang)) * (k_mat @ k_mat)
  return r_prev @ r_step, theta


@dataclass
class RetargeterConfig:
  """Runtime options for Handv2UpperBodyRetargeter."""

  mirror: bool = True
  # "mimic" (video / external webcam) or "gaze" (real robot head RGB-D camera)
  head_mode: str = "mimic"
  # Set True when frames come from the robot's own moving head camera so FK
  # transforms observations from head_rgb_cam into fixed base_link frame.
  camera_mounted_on_head: bool = False
  enable_waist: bool = True
  enable_hands: bool = True
  # Safe soft bounds on waist/chest (rad)
  waist_pitch_range: tuple[float, float] = HANDV2_WAIST_PITCH_SAFE_RANGE
  waist_roll_range: tuple[float, float] = HANDV2_WAIST_ROLL_SAFE_RANGE
  chest_yaw_range: tuple[float, float] = HANDV2_CHEST_YAW_SAFE_RANGE
  # IK backend: "mink" (constrained GMR-style QP-IK with self-collision avoidance)
  # or "dls" (2-stage damped least squares)
  ik_backend: str = "mink"
  ik_iters: int = 12
  ik_damping: float = 0.06
  ik_elbow_weight: float = 0.55
  ik_palm_pos_weight: float = 1.0
  ik_palm_rot_weight: float = 0.15
  ik_nullspace_weight: float = 0.04
  # Temporal smoothing (One-Euro filter)
  filter_min_cutoff: float = 1.8
  filter_beta: float = 0.7
  # Maximum joint angular velocity clamp (rad/s) for safety
  max_arm_vel_rad_s: float = 4.0
  max_waist_vel_rad_s: float = 2.0
  max_hand_vel_rad_s: float = 8.0
  max_head_vel_rad_s: float = 3.0


class Handv2UpperBodyRetargeter:
  """Maps 3D human upper-body + hand landmarks to all 31 mapped handv2 joints."""

  def __init__(self, cfg: RetargeterConfig | None = None) -> None:
    self.cfg = cfg or RetargeterConfig()
    self._model = mujoco.MjModel.from_xml_path(str(GENSONG_HANDV2_XML))
    self._data = mujoco.MjData(self._model)
    self._fk_data = mujoco.MjData(self._model)
    self._mink_ik = None
    if self.cfg.ik_backend == "mink":
      from mjlab.imitation.handv2.mink_ik import MinkDualArmIK

      self._mink_ik = MinkDualArmIK()

    # Precompute joint qpos/dof indices and physiological safe limits (intersected
    # with hardware XML limits) so arms cannot spin 180/360 deg on any IK backend.
    self._jnt_qadr: dict[str, int] = {}
    self._jnt_dadr: dict[str, int] = {}
    self._jnt_lim: dict[str, tuple[float, float]] = {}
    for jname in HANDV2_ALL_ACTUATED_JOINTS:
      jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, jname)
      assert jid >= 0, f"Joint {jname} not found in {GENSONG_HANDV2_XML}"
      self._jnt_qadr[jname] = int(self._model.jnt_qposadr[jid])
      self._jnt_dadr[jname] = int(self._model.jnt_dofadr[jid])
      if self._model.jnt_limited[jid]:
        lo, hi = float(self._model.jnt_range[jid, 0]), float(self._model.jnt_range[jid, 1])
      else:
        lo, hi = -1e6, 1e6
      if jname in HANDV2_UPPER_SAFE_LIMITS:
        sf_lo, sf_hi = HANDV2_UPPER_SAFE_LIMITS[jname]
        lo = max(lo, float(sf_lo))
        hi = min(hi, float(sf_hi))
      self._jnt_lim[jname] = (lo, hi)

    self._chest_bid = mujoco.mj_name2id(
      self._model, mujoco.mjtObj.mjOBJ_BODY, "chest_link"
    )
    self._head_cam_id = mujoco.mj_name2id(
      self._model, mujoco.mjtObj.mjOBJ_CAMERA, HANDV2_HEAD_CAMERA_NAME
    )

    # Left/right arm kinematic references.
    # Use wrist1_*_link (fixed on arm4 forearm, zero eccentricity under wrist1/2/3 rotations)
    # for forearm positioning so wrist orientation never fights forearm position.
    self._arm_specs = {
      "left": {
        "joints": HANDV2_LEFT_ARM_JOINTS,
        "shoulder_bid": mujoco.mj_name2id(
          self._model, mujoco.mjtObj.mjOBJ_BODY, "arm2_left_link"
        ),
        "elbow_bid": mujoco.mj_name2id(
          self._model, mujoco.mjtObj.mjOBJ_BODY, "arm4_left_link"
        ),
        "wrist_bid": mujoco.mj_name2id(
          self._model, mujoco.mjtObj.mjOBJ_BODY, "wrist1_left_link"
        ),
        "palm_sid": mujoco.mj_name2id(
          self._model, mujoco.mjtObj.mjOBJ_SITE, "hand_base_link"
        ),
      },
      "right": {
        "joints": HANDV2_RIGHT_ARM_JOINTS,
        "shoulder_bid": mujoco.mj_name2id(
          self._model, mujoco.mjtObj.mjOBJ_BODY, "arm2_right_link"
        ),
        "elbow_bid": mujoco.mj_name2id(
          self._model, mujoco.mjtObj.mjOBJ_BODY, "arm4_right_link"
        ),
        "wrist_bid": mujoco.mj_name2id(
          self._model, mujoco.mjtObj.mjOBJ_BODY, "wrist1_right_link"
        ),
        "palm_sid": mujoco.mj_name2id(
          self._model, mujoco.mjtObj.mjOBJ_SITE, "hand_base_right_link"
        ),
      },
    }

    # Measure exact link lengths directly from the robot model at default pose.
    self._reset_scratch_data(DEFAULT_Q_HANDV2)
    self._upper_arm_len: dict[str, float] = {}
    self._forearm_len: dict[str, float] = {}
    for side, sp in self._arm_specs.items():
      p_sh = self._data.xpos[sp["shoulder_bid"]]
      p_el = self._data.xpos[sp["elbow_bid"]]
      p_wr = self._data.xpos[sp["wrist_bid"]]
      self._upper_arm_len[side] = float(np.linalg.norm(p_el - p_sh))
      self._forearm_len[side] = float(np.linalg.norm(p_wr - p_el))

    # Per-joint-group One-Euro filter cutoffs/betas across all 31 mapped joints:
    # calmer on torso/head, responsive on arms/fingers, steady on wrists.
    mc_scale = self.cfg.filter_min_cutoff / 1.8
    bt_scale = self.cfg.filter_beta / 0.7
    mc_vec = []
    bt_vec = []
    for j in HANDV2_MAPPED_JOINTS:
      if j in HANDV2_WAIST_CHEST_JOINTS:
        mc_vec.append(0.85 * mc_scale)
        bt_vec.append(0.30 * bt_scale)
      elif j in HANDV2_HAND_JOINTS:
        mc_vec.append(2.00 * mc_scale)
        bt_vec.append(0.85 * bt_scale)
      elif j in HANDV2_HEAD_JOINTS:
        mc_vec.append(1.00 * mc_scale)
        bt_vec.append(0.35 * bt_scale)
      elif j.startswith("wrist"):
        mc_vec.append(1.30 * mc_scale)
        bt_vec.append(0.60 * bt_scale)
      else:
        mc_vec.append(1.60 * mc_scale)
        bt_vec.append(0.80 * bt_scale)
    self._filter = OneEuroFilter(
      min_cutoff=np.array(mc_vec, dtype=np.float64),
      beta=np.array(bt_vec, dtype=np.float64),
    )
    self._q_prev_mapped = np.array(
      [DEFAULT_Q_HANDV2[j] for j in HANDV2_MAPPED_JOINTS], dtype=np.float64
    )
    self._t_prev: float | None = None
    self._gaze_yaw = 0.0
    self._gaze_pitch = 0.05

    # Neutral torso tare calibration (subtracts camera pitch / seated posture bias).
    self._last_raw_torso: tuple[float, float, float] = (0.0, 0.0, 0.0)
    self._torso_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Short-term palm orientation & finger-curl state to prevent dropout snaps.
    self._palm_r_chest: dict[str, np.ndarray | None] = {"left": None, "right": None}
    self._palm_seen_t: dict[str, float] = {"left": -1e9, "right": -1e9}
    self._last_hand_q: dict[str, dict[str, float] | None] = {"left": None, "right": None}
    self._last_hand_t: dict[str, float] = {"left": -1e9, "right": -1e9}

    # Warm-start state for IK.
    self._ik_q_state = DEFAULT_Q_HANDV2.copy()

    # Velocity limit vector aligned with HANDV2_MAPPED_JOINTS.
    vel_lim = []
    for j in HANDV2_MAPPED_JOINTS:
      if j in HANDV2_WAIST_CHEST_JOINTS:
        vel_lim.append(self.cfg.max_waist_vel_rad_s)
      elif j in HANDV2_HAND_JOINTS:
        vel_lim.append(self.cfg.max_hand_vel_rad_s)
      elif j in HANDV2_HEAD_JOINTS:
        vel_lim.append(self.cfg.max_head_vel_rad_s)
      else:
        vel_lim.append(self.cfg.max_arm_vel_rad_s)
    self._max_vel_mapped = np.array(vel_lim, dtype=np.float64)

    # Pre-lookup all 85 self-collision geom pairs for post-filter safety gating.
    self._self_col_geom_pairs: list[tuple[int, int]] = []
    for ga, gb in HANDV2_SELF_COLLISION_PAIRS:
      ia = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, ga)
      ib = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gb)
      if ia >= 0 and ib >= 0:
        self._self_col_geom_pairs.append((ia, ib))
    self._mapped_idx: dict[str, int] = {
      j: i for i, j in enumerate(HANDV2_MAPPED_JOINTS)
    }

  def reset(self) -> None:
    self._filter.reset()
    self._q_prev_mapped = np.array(
      [DEFAULT_Q_HANDV2[j] for j in HANDV2_MAPPED_JOINTS], dtype=np.float64
    )
    self._ik_q_state = DEFAULT_Q_HANDV2.copy()
    self._t_prev = None
    self._gaze_yaw = 0.0
    self._gaze_pitch = 0.05
    self._last_raw_torso = (0.0, 0.0, 0.0)
    self._torso_offset = (0.0, 0.0, 0.0)
    self._palm_r_chest = {"left": None, "right": None}
    self._palm_seen_t = {"left": -1e9, "right": -1e9}
    self._last_hand_q = {"left": None, "right": None}
    self._last_hand_t = {"left": -1e9, "right": -1e9}

  def calibrate_neutral(self) -> tuple[float, float, float]:
    """Tare current torso (pitch, roll, yaw) as upright neutral (compensates camera tilt)."""
    wl, wu, cy = self._last_raw_torso
    self._torso_offset = (
      float(np.clip(wl, -0.45, 0.45)),
      float(np.clip(wu, -0.25, 0.25)),
      float(np.clip(cy, -0.45, 0.45)),
    )
    return self._torso_offset

  def _reset_scratch_data(self, qmap: dict[str, float]) -> None:
    mujoco.mj_resetData(self._model, self._data)
    self._data.qpos[2] = 0.002
    for jname, val in qmap.items():
      if jname in self._jnt_qadr:
        self._data.qpos[self._jnt_qadr[jname]] = val
    mujoco.mj_forward(self._model, self._data)

  def _compute_min_clearance(self, qmap: dict[str, float]) -> float:
    """Return exact minimum signed distance (m) across all 85 self-collision pairs."""
    self._reset_scratch_data(qmap)
    min_d = 1.0
    fromto = np.zeros(6, dtype=np.float64)
    for ia, ib in self._self_col_geom_pairs:
      d = mujoco.mj_geomDistance(self._model, self._data, ia, ib, 0.5, fromto)
      if d < min_d:
        min_d = float(d)
    return min_d

  def _cam_optical_to_robot_frame(
    self,
    pts_cam: np.ndarray,
    robot_q_live: dict[str, float] | None,
  ) -> np.ndarray:
    """Transform 3D points from camera optical frame (+X right, +Y down, +Z fwd)
    to robot-aligned standing frame (+X fwd, +Y left, +Z up).

    When ``camera_mounted_on_head=True`` and ``robot_q_live`` is provided, uses
    exact MuJoCo FK of ``head_rgb_cam`` so waist/chest/head motion is decoupled
    from the perceived human motion.
    """
    if self.cfg.camera_mounted_on_head and robot_q_live is not None and self._head_cam_id >= 0:
      mujoco.mj_resetData(self._model, self._fk_data)
      self._fk_data.qpos[2] = 0.002
      for jname, val in robot_q_live.items():
        if jname in self._jnt_qadr:
          self._fk_data.qpos[self._jnt_qadr[jname]] = val
      mujoco.mj_forward(self._model, self._fk_data)
      # MuJoCo camera frame: +X right, +Y up, -Z forward.
      # Camera optical frame: +X right, +Y down, +Z forward => flip Y and Z.
      r_base_mjcam = self._fk_data.cam_xmat[self._head_cam_id].reshape(3, 3)
      p_base_mjcam = self._fk_data.cam_xpos[self._head_cam_id]
      pts_mjcam = np.stack(
        [pts_cam[:, 0], -pts_cam[:, 1], -pts_cam[:, 2]], axis=-1
      )
      pts_base = pts_mjcam @ r_base_mjcam.T + p_base_mjcam[None, :]
      # Human faces the robot (-X_base), so mirror or 180-deg-turn to robot heading:
      # Robot +X is forward (away from robot), human facing robot reaches along -X_base.
      if self.cfg.mirror:
        # Mirror across robot Y-Z plane: x_mapped = -x_base, y_mapped = +y_base, z = +z_base
        return np.stack([-pts_base[:, 0], pts_base[:, 1], pts_base[:, 2]], axis=-1)
      else:
        # 180 deg around Z: x_mapped = -x_base, y_mapped = -y_base, z = +z_base
        return np.stack([-pts_base[:, 0], -pts_base[:, 1], pts_base[:, 2]], axis=-1)

    # External camera / offline video facing the demonstrator:
    # Human forward = -Z_cam -> +X_r; human up = -Y_cam -> +Z_r.
    # Mirror mode: human image-left (-X_cam, human's right) -> robot left (+Y_r).
    # Anatomical mode: human image-right (+X_cam, human's left) -> robot left (+Y_r).
    y_sign = -1.0 if self.cfg.mirror else 1.0
    return np.stack(
      [-pts_cam[:, 2], y_sign * pts_cam[:, 0], -pts_cam[:, 1]], axis=-1
    )

  def _extract_waist_chest(
    self, pts_r: np.ndarray, vis: np.ndarray
  ) -> tuple[float, float, float]:
    """Extract (waist_low_pitch, waist_up_roll, chest_yaw) from torso keypoints."""
    if not self.cfg.enable_waist:
      return 0.0, 0.0, 0.0

    # Swap anatomical left/right indices when mirroring.
    if self.cfg.mirror:
      l_sh_i, r_sh_i = LM_RIGHT_SHOULDER, LM_LEFT_SHOULDER
      l_hp_i, r_hp_i = LM_RIGHT_HIP, LM_LEFT_HIP
    else:
      l_sh_i, r_sh_i = LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER
      l_hp_i, r_hp_i = LM_LEFT_HIP, LM_RIGHT_HIP

    sh_ok = vis[l_sh_i] > 0.4 and vis[r_sh_i] > 0.4
    hp_ok = vis[l_hp_i] > 0.35 and vis[r_hp_i] > 0.35

    waist_low = 0.0
    waist_up = 0.0
    chest_yaw = 0.0

    if sh_ok:
      sh_axis = _normalize(pts_r[l_sh_i] - pts_r[r_sh_i], np.array([0.0, 1.0, 0.0]))
      # Verified Phase 1 sign: chest_joint > 0 turns torso LEFT (left shoulder -> -X).
      chest_yaw = math.atan2(-sh_axis[0], max(sh_axis[1], 1e-3))

    if sh_ok and hp_ok:
      sh_mid = 0.5 * (pts_r[l_sh_i] + pts_r[r_sh_i])
      hp_mid = 0.5 * (pts_r[l_hp_i] + pts_r[r_hp_i])
      spine = _normalize(sh_mid - hp_mid, np.array([0.0, 0.0, 1.0]))
      # Verified Phase 1 signs:
      # waist_low < 0 bows forward (spine.x > 0), > 0 leans back.
      # waist_up  > 0 leans right (spine.y < 0).
      waist_low = -math.atan2(spine[0], max(spine[2], 0.2))
      waist_up = -math.atan2(spine[1], max(spine[2], 0.2))
    elif sh_ok:
      # If hips are cropped out of webcam frame, estimate mild roll from shoulder tilt.
      sh_axis = _normalize(pts_r[l_sh_i] - pts_r[r_sh_i], np.array([0.0, 1.0, 0.0]))
      waist_up = float(np.clip(math.atan2(sh_axis[2], max(sh_axis[1], 0.2)) * 0.6, -0.17, 0.17))

    self._last_raw_torso = (waist_low, waist_up, chest_yaw)
    waist_low -= self._torso_offset[0]
    waist_up -= self._torso_offset[1]
    chest_yaw -= self._torso_offset[2]

    waist_low = float(np.clip(waist_low, *self.cfg.waist_pitch_range))
    waist_up = float(np.clip(waist_up, *self.cfg.waist_roll_range))
    chest_yaw = float(np.clip(chest_yaw, *self.cfg.chest_yaw_range))
    return waist_low, waist_up, chest_yaw

  @staticmethod
  def _palm_frame_from_vectors(
    v_fwd_raw: np.ndarray,
    raw_y: np.ndarray,
    u_fore_chest: np.ndarray,
    side: str,
    max_bend_deg: float = 35.0,
  ) -> np.ndarray:
    """Build orthonormal palm orientation in chest frame from forward + across-palm vectors."""
    u_fo = _normalize(u_fore_chest, np.array([1.0, 0.0, 0.0]))
    v_fwd = _normalize(v_fwd_raw, u_fo)
    max_bend = math.radians(max_bend_deg)
    ang = _angle_between(u_fo, v_fwd)
    if ang > max_bend and ang > 1e-6:
      perp = _normalize(
        v_fwd - np.dot(v_fwd, u_fo) * u_fo, np.array([0.0, 0.0, 1.0])
      )
      z_axis = math.cos(max_bend) * u_fo + math.sin(max_bend) * perp
    else:
      z_axis = v_fwd

    # Verified MuJoCo palm site convention at q=0 (forearms +X, thumbs +Z, palms inward):
    # - hand_base_link (left):  +Z = along fingers, +Y = pinky - index (-Z), +X = y x z (-Y, palm normal)
    # - hand_base_right_link:   +Z = along fingers, +Y = index - pinky (+Z), +X = y x z (+Y, palm normal)
    y_proj = raw_y - np.dot(raw_y, z_axis) * z_axis
    y_fallback = np.array([0.0, 0.0, -1.0 if side == "left" else 1.0])
    y_axis = _normalize(y_proj, y_fallback)
    x_axis = _normalize(
      np.cross(y_axis, z_axis),
      np.array([0.0, -1.0 if side == "left" else 1.0, 0.0]),
    )
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack([x_axis, y_axis, z_axis])

  def _build_palm_rot_target(
    self,
    hand_3d_cam: np.ndarray | None,
    u_fore_chest: np.ndarray,
    r_base_chest: np.ndarray,
    robot_q_live: dict[str, float] | None,
    side: str,
    ts: float = 0.0,
    dt: float = 1.0 / 30.0,
    pose_pts_r: np.ndarray | None = None,
    pose_vis: np.ndarray | None = None,
    pose_wr_idx_pnk: tuple[int, int, int] | None = None,
  ) -> np.ndarray | None:
    """Build smoothed desired palm orientation in world frame.

    Uses 21-keypoint ``HandLandmarker`` when detected, falls back to Pose
    wrist/index/pinky landmarks when the hand turns edge-on or moves fast,
    applies geodesic SO(3) SLERP smoothing in chest-local frame, and holds
    brief dropouts (<=0.30 s) so the wrist never snaps back to zero.
    """
    r_cand_c: np.ndarray | None = None
    from_hand_model = False

    if hand_3d_cam is not None and hand_3d_cam.shape == (21, 3):
      pts_r = self._cam_optical_to_robot_frame(hand_3d_cam, robot_q_live)
      pts_c = pts_r @ r_base_chest
      v_fwd_raw = pts_c[9] - pts_c[0]
      raw_y = (pts_c[17] - pts_c[5]) if side == "left" else (pts_c[5] - pts_c[17])
      if float(np.linalg.norm(raw_y)) > 0.015:
        r_cand_c = self._palm_frame_from_vectors(
          v_fwd_raw, raw_y, u_fore_chest, side, max_bend_deg=35.0
        )
        from_hand_model = True

    if (
      r_cand_c is None
      and pose_pts_r is not None
      and pose_vis is not None
      and pose_wr_idx_pnk is not None
    ):
      i_wr, i_idx, i_pnk = pose_wr_idx_pnk
      if pose_vis[i_wr] > 0.40 and pose_vis[i_idx] > 0.45 and pose_vis[i_pnk] > 0.45:
        p_wr_c = r_base_chest.T @ pose_pts_r[i_wr]
        p_idx_c = r_base_chest.T @ pose_pts_r[i_idx]
        p_pnk_c = r_base_chest.T @ pose_pts_r[i_pnk]
        raw_y = (p_pnk_c - p_idx_c) if side == "left" else (p_idx_c - p_pnk_c)
        if float(np.linalg.norm(raw_y)) > 0.02:
          v_fwd_raw = 0.5 * (p_idx_c + p_pnk_c) - p_wr_c
          r_cand_c = self._palm_frame_from_vectors(
            v_fwd_raw, raw_y, u_fore_chest, side, max_bend_deg=28.0
          )

    r_prev_c = self._palm_r_chest[side]
    if r_cand_c is not None:
      if r_prev_c is None:
        r_smooth_c = r_cand_c
      else:
        # Adaptive geodesic smoothing: steady against landmark jitter, responsive on turns.
        _, ang = _slerp_rot(r_prev_c, r_cand_c, 0.0)
        if from_hand_model:
          base_a = float(np.clip(dt / 0.055, 0.20, 0.65))
          boost = float(np.clip((ang - 0.15) / 0.90, 0.0, 0.25))
          alpha = min(0.85, base_a + boost)
        else:
          # Pose-only fallback is noisier than 21-point HandLandmarker; blend gently.
          alpha = float(np.clip(dt / 0.12, 0.10, 0.30))
        r_smooth_c, _ = _slerp_rot(r_prev_c, r_cand_c, alpha)
      self._palm_r_chest[side] = r_smooth_c
      if from_hand_model:
        self._palm_seen_t[side] = ts
      return r_base_chest @ r_smooth_c

    # Neither HandLandmarker nor Pose pinky/index visible: hold briefly before releasing.
    if r_prev_c is not None and (ts - self._palm_seen_t[side]) <= 0.30:
      return r_base_chest @ r_prev_c
    self._palm_r_chest[side] = None
    return None

  def _solve_arm_ik(
    self,
    side: str,
    u_upper_chest: np.ndarray,
    u_fore_chest: np.ndarray,
    r_palm_des_w: np.ndarray | None,
  ) -> tuple[dict[str, float], float]:
    """Two-stage decoupled MuJoCo DLS IK for one 7-DoF arm.

    Stage 1 (4-DoF arm1..4): matches elbow (``arm4``) and wrist center
    (``wrist3``) positions cleanly (<1 cm error) with wrists held neutral.
    Stage 2 (3-DoF wrist1..3): matches forearm-clamped palm orientation without
    pulling the forearm off target.
    """
    sp = self._arm_specs[side]
    jnames: tuple[str, ...] = sp["joints"]
    sh_bid: int = sp["shoulder_bid"]
    el_bid: int = sp["elbow_bid"]
    wr_bid: int = sp["wrist_bid"]
    pa_sid: int = sp["palm_sid"]

    qadrs = [self._jnt_qadr[j] for j in jnames]
    dadrs = [self._jnt_dadr[j] for j in jnames]
    lo = np.array([self._jnt_lim[j][0] for j in jnames], dtype=np.float64)
    hi = np.array([self._jnt_lim[j][1] for j in jnames], dtype=np.float64)
    q_nom = np.array([DEFAULT_Q_HANDV2[j] for j in jnames], dtype=np.float64)

    mujoco.mj_forward(self._model, self._data)
    r_w_chest = self._data.xmat[self._chest_bid].reshape(3, 3)
    p_sh_w = self._data.xpos[sh_bid].copy()

    u_up_w = _normalize(r_w_chest @ u_upper_chest, np.array([0.0, 0.0, -1.0]))
    u_fo_w = _normalize(r_w_chest @ u_fore_chest, u_up_w)
    p_el_des = p_sh_w + self._upper_arm_len[side] * u_up_w
    p_wr_des = p_el_des + self._forearm_len[side] * u_fo_w

    nv = self._model.nv
    jacp_el = np.zeros((3, nv), dtype=np.float64)
    jacp_wr = np.zeros((3, nv), dtype=np.float64)
    jacr_pa = np.zeros((3, nv), dtype=np.float64)

    q_arm = np.array([self._data.qpos[a] for a in qadrs], dtype=np.float64)
    # Keep wrist2/wrist3 at neutral 0 during Stage 1 so wrist3_link center is fixed on forearm.
    q_arm[5] = 0.0
    q_arm[6] = 0.0

    # --- Stage 1: 4-DoF Shoulder + Elbow position IK (arm1..4) ---
    arm4_dadrs = dadrs[:4]
    lam2_arm = (self.cfg.ik_damping * 0.7) ** 2
    w_el = self.cfg.ik_elbow_weight
    w_wr = self.cfg.ik_palm_pos_weight
    w_null = self.cfg.ik_nullspace_weight

    for _ in range(self.cfg.ik_iters):
      for idx, a in enumerate(qadrs):
        self._data.qpos[a] = q_arm[idx]
      mujoco.mj_forward(self._model, self._data)

      e_el = p_el_des - self._data.xpos[el_bid]
      e_wr = p_wr_des - self._data.xpos[wr_bid]
      if np.linalg.norm(e_wr) < 0.002 and np.linalg.norm(e_el) < 0.004:
        break

      mujoco.mj_jacBody(self._model, self._data, jacp_el, None, el_bid)
      mujoco.mj_jacBody(self._model, self._data, jacp_wr, None, wr_bid)

      j_mat = np.vstack(
        [
          w_wr * jacp_wr[:, arm4_dadrs],
          w_el * jacp_el[:, arm4_dadrs],
          w_null * np.eye(4, dtype=np.float64),
        ]
      )
      e_vec = np.concatenate(
        [
          w_wr * e_wr,
          w_el * e_el,
          w_null * (q_nom[:4] - q_arm[:4]),
        ]
      )
      dq4 = np.linalg.solve(
        j_mat.T @ j_mat + lam2_arm * np.eye(4, dtype=np.float64), j_mat.T @ e_vec
      )
      dq4 = np.clip(dq4, -0.5, 0.5)
      q_arm[:4] = np.clip(q_arm[:4] + dq4, lo[:4], hi[:4])

    for idx, a in enumerate(qadrs):
      self._data.qpos[a] = q_arm[idx]
    mujoco.mj_forward(self._model, self._data)
    wrist_err = float(np.linalg.norm(p_wr_des - self._data.xpos[wr_bid]))

    # --- Stage 2: 3-DoF Wrist orientation IK (wrist1..3) ---
    # Soft physiological bounds on wrist2/wrist3 (+/-0.60 rad = +/-34 deg) prevent
    # unnatural 90-deg folds while wrist1 allows full +/-90 deg forearm pronation/supination.
    wr_lo = np.array([max(lo[4], -1.55), max(lo[5], -0.60), max(lo[6], -0.60)])
    wr_hi = np.array([min(hi[4], 1.55), min(hi[5], 0.60), min(hi[6], 0.60)])
    if r_palm_des_w is not None:
      wr_dadrs = dadrs[4:7]
      q_wr = np.clip(np.array([self._ik_q_state[j] for j in jnames[4:7]]), wr_lo, wr_hi)
      lam2_wr = 0.12**2
      for _ in range(6):
        for k in range(3):
          self._data.qpos[qadrs[4 + k]] = q_wr[k]
        mujoco.mj_forward(self._model, self._data)
        r_cur = self._data.site_xmat[pa_sid].reshape(3, 3)
        e_rot = _rot_error_vec(r_cur, r_palm_des_w)
        if np.linalg.norm(e_rot) < 0.02:
          break
        mujoco.mj_jacSite(self._model, self._data, None, jacr_pa, pa_sid)
        j_wr = jacr_pa[:, wr_dadrs]
        # Regularize toward neutral wrist
        j_aug = np.vstack([j_wr, 0.15 * np.eye(3, dtype=np.float64)])
        e_aug = np.concatenate([e_rot, -0.15 * q_wr])
        dq3 = np.linalg.solve(
          j_aug.T @ j_aug + lam2_wr * np.eye(3, dtype=np.float64), j_aug.T @ e_aug
        )
        q_wr = np.clip(q_wr + np.clip(dq3, -0.4, 0.4), wr_lo, wr_hi)
      q_arm[4:7] = q_wr
    else:
      q_arm[4:7] = 0.0

    for idx, a in enumerate(qadrs):
      self._data.qpos[a] = q_arm[idx]
    mujoco.mj_forward(self._model, self._data)

    return {j: float(q_arm[i]) for i, j in enumerate(jnames)}, wrist_err

  def _retarget_hand(
    self, hand_3d: np.ndarray | None, side: str, ts: float = 0.0
  ) -> dict[str, float]:
    """Map 21 hand landmarks -> 6 active dexterous finger joints for one hand."""
    jnames = HANDV2_LEFT_HAND_JOINTS if side == "left" else HANDV2_RIGHT_HAND_JOINTS
    if not self.cfg.enable_hands:
      return {j: DEFAULT_Q_HANDV2[j] for j in jnames}
    if hand_3d is None or hand_3d.shape != (21, 3):
      last_q = self._last_hand_q[side]
      if last_q is not None:
        age = ts - self._last_hand_t[side]
        if age <= 0.25:
          return dict(last_q)
        if age < 0.60:
          # Gently relax fingers back to neutral open over 0.35 s instead of snapping.
          u = float(np.clip((age - 0.25) / 0.35, 0.0, 1.0))
          return {
            j: (1.0 - u) * last_q[j] + u * DEFAULT_Q_HANDV2[j] for j in jnames
          }
      return {j: DEFAULT_Q_HANDV2[j] for j in jnames}

    wrist = hand_3d[0]

    def finger_curl(mcp_i: int, pip_i: int, dip_i: int, tip_i: int) -> float:
      v0 = hand_3d[mcp_i] - wrist
      v1 = hand_3d[pip_i] - hand_3d[mcp_i]
      v2 = hand_3d[dip_i] - hand_3d[pip_i]
      v3 = hand_3d[tip_i] - hand_3d[dip_i]
      # Sum bend at MCP + PIP (0 when straight, ~2.8 rad when fully curled into fist)
      bend = _angle_between(v0, v1) + 0.75 * _angle_between(v1, v2) + 0.35 * _angle_between(v2, v3)
      # Map [0.15, 2.35] -> [0.0, 1.55] rad
      t = float(np.clip((bend - 0.15) / 2.20, 0.0, 1.0))
      return t * 1.55

    idx_q = finger_curl(5, 6, 7, 8)
    mid_q = finger_curl(9, 10, 11, 12)
    rng_q = finger_curl(13, 14, 15, 16)
    pnk_q = finger_curl(17, 18, 19, 20)

    # Thumb: opposition (yaw) from thumb-to-index-MCP direction vs palm width,
    # flexion (pitch) from thumb bend.
    v_palm_w = _normalize(hand_3d[5] - hand_3d[17], np.array([1.0, 0.0, 0.0]))
    v_palm_l = _normalize(hand_3d[9] - wrist, np.array([0.0, 1.0, 0.0]))
    palm_n = _normalize(np.cross(v_palm_w, v_palm_l), np.array([0.0, 0.0, 1.0]))
    v_thumb = _normalize(hand_3d[4] - hand_3d[1], v_palm_w)
    # Out-of-plane opposition component
    opp = abs(float(np.dot(v_thumb, palm_n)))
    thumb_yaw = float(np.clip(opp * 1.65, 0.05, 1.32))

    thumb_bend = _angle_between(hand_3d[2] - hand_3d[1], hand_3d[3] - hand_3d[2]) + _angle_between(
      hand_3d[3] - hand_3d[2], hand_3d[4] - hand_3d[3]
    )
    thumb_pitch = float(np.clip((thumb_bend - 0.15) / 1.45 * 0.56, 0.0, 0.56))

    vals = (thumb_yaw, thumb_pitch, idx_q, mid_q, rng_q, pnk_q)
    out_q = {
      j: float(np.clip(v, *self._jnt_lim[j])) for j, v in zip(jnames, vals, strict=True)
    }
    self._last_hand_q[side] = out_q
    self._last_hand_t[side] = ts
    return out_q

  def _retarget_head(
    self,
    human: HumanUpperBodyFrame,
    pts_r: np.ndarray,
    chest_yaw: float,
    waist_low: float,
    dt: float,
  ) -> tuple[float, float]:
    """Compute (head_yaw_joint, head_pitch_joint) according to head_mode."""
    if self.cfg.head_mode == "gaze":
      # Counter-rotate torso twist + gentle visual-servoing PID on face pixel center.
      yaw_des = -chest_yaw
      pitch_des = max(0.0, -waist_low * 0.4 + 0.05)
      if human.face_center_uv is not None:
        u, v = human.face_center_uv
        # u > 0.5 means person is to image right => robot turns head right (-yaw)
        err_u = u - 0.5
        err_v = v - 0.42
        self._gaze_yaw = float(np.clip(self._gaze_yaw - 0.9 * err_u * dt * 2.0, -0.6, 0.6))
        self._gaze_pitch = float(np.clip(self._gaze_pitch + 0.6 * err_v * dt * 2.0, -0.15, 0.25))
      yaw_cmd = float(np.clip(yaw_des + self._gaze_yaw, *self._jnt_lim["head_yaw_joint"]))
      pitch_cmd = float(
        np.clip(pitch_des + self._gaze_pitch, *self._jnt_lim["head_pitch_joint"])
      )
      return yaw_cmd, pitch_cmd

    # head_mode == "mimic": mirror human head yaw and downward pitch.
    vis = human.pose_vis
    assert vis is not None
    if vis[LM_LEFT_EAR] > 0.35 and vis[LM_RIGHT_EAR] > 0.35 and vis[LM_NOSE] > 0.4:
      l_ear_i, r_ear_i = (
        (LM_RIGHT_EAR, LM_LEFT_EAR) if self.cfg.mirror else (LM_LEFT_EAR, LM_RIGHT_EAR)
      )
      ear_axis = _normalize(pts_r[l_ear_i] - pts_r[r_ear_i], np.array([0.0, 1.0, 0.0]))
      ear_mid = 0.5 * (pts_r[l_ear_i] + pts_r[r_ear_i])
      nose_vec = _normalize(pts_r[LM_NOSE] - ear_mid, np.array([1.0, 0.0, 0.0]))
      head_yaw_world = math.atan2(-ear_axis[0], max(ear_axis[1], 0.2))
      # Relative to chest_joint so head doesn't double-turn with torso
      head_yaw = float(
        np.clip(head_yaw_world - chest_yaw, *self._jnt_lim["head_yaw_joint"])
      )
      # head_pitch_joint in [0, 0.34] tilts head DOWNWARD (nose_vec.z < 0)
      head_pitch = float(
        np.clip(-math.atan2(nose_vec[2], max(nose_vec[0], 0.2)), *self._jnt_lim["head_pitch_joint"])
      )
      return head_yaw, head_pitch
    return 0.0, 0.05

  def step(
    self,
    human: HumanUpperBodyFrame,
    robot_q_live: dict[str, float] | None = None,
  ) -> RetargetOutput:
    """Retarget one HumanUpperBodyFrame into smoothed, safe 31-DoF joint targets."""
    ts = human.timestamp_s
    dt = 1.0 / 30.0 if self._t_prev is None else max(min(ts - self._t_prev, 0.2), 1e-3)
    self._t_prev = ts

    if not human.valid or human.pose_3d_cam is None or human.pose_vis is None:
      # Hold last valid smoothed pose cleanly on dropped frames (zero glitch!).
      targets = DEFAULT_Q_HANDV2.copy()
      for i, j in enumerate(HANDV2_MAPPED_JOINTS):
        targets[j] = float(self._q_prev_mapped[i])
      return self._pack_output(ts, False, targets, 0.0, 0.0)

    pts_r = self._cam_optical_to_robot_frame(human.pose_3d_cam, robot_q_live)
    vis = human.pose_vis

    # 1. Extract waist/chest 3-DoF.
    waist_low, waist_up, chest_yaw = self._extract_waist_chest(pts_r, vis)

    # Set scratch model waist/chest + warm-started arms before IK.
    q_scratch = self._ik_q_state.copy()
    q_scratch["leg_low_joint"] = 0.0
    q_scratch["leg_up_joint"] = 0.0
    q_scratch["waist_low_joint"] = waist_low
    q_scratch["waist_up_joint"] = waist_up
    q_scratch["chest_joint"] = chest_yaw
    self._reset_scratch_data(q_scratch)

    r_base_chest = self._data.xmat[self._chest_bid].reshape(3, 3).copy()

    # 2. Extract human arm direction vectors in chest_link frame & run 7-DoF IK per arm.
    # Mirror mode swaps human's anatomical right -> robot left and vice versa.
    side_map = (
      {
        "left": (
          LM_RIGHT_SHOULDER,
          LM_RIGHT_ELBOW,
          LM_RIGHT_WRIST,
          LM_RIGHT_INDEX,
          LM_RIGHT_PINKY,
          human.right_hand_3d,
        ),
        "right": (
          LM_LEFT_SHOULDER,
          LM_LEFT_ELBOW,
          LM_LEFT_WRIST,
          LM_LEFT_INDEX,
          LM_LEFT_PINKY,
          human.left_hand_3d,
        ),
      }
      if self.cfg.mirror
      else {
        "left": (
          LM_LEFT_SHOULDER,
          LM_LEFT_ELBOW,
          LM_LEFT_WRIST,
          LM_LEFT_INDEX,
          LM_LEFT_PINKY,
          human.left_hand_3d,
        ),
        "right": (
          LM_RIGHT_SHOULDER,
          LM_RIGHT_ELBOW,
          LM_RIGHT_WRIST,
          LM_RIGHT_INDEX,
          LM_RIGHT_PINKY,
          human.right_hand_3d,
        ),
      }
    )

    arm_targets: dict[str, float] = {}
    hand_targets: dict[str, float] = {}
    palm_errs: dict[str, float] = {"left": 0.0, "right": 0.0}
    min_clearance_m = 1.0

    if self._mink_ik is not None:
      mink_targets: dict[str, dict[str, np.ndarray | None] | None] = {
        "left": None,
        "right": None,
      }
      for side, (i_sh, i_el, i_wr, i_idx, i_pnk, hand_3d) in side_map.items():
        if vis[i_sh] > 0.35 and vis[i_el] > 0.35 and vis[i_wr] > 0.30:
          u_up_r = _normalize(pts_r[i_el] - pts_r[i_sh], np.array([0.0, 0.0, -1.0]))
          u_fo_r = _normalize(pts_r[i_wr] - pts_r[i_el], u_up_r)
          u_up_c = r_base_chest.T @ u_up_r
          u_fo_c = r_base_chest.T @ u_fo_r
          r_palm_des_w = self._build_palm_rot_target(
            hand_3d,
            u_fo_c,
            r_base_chest,
            robot_q_live,
            side,
            ts=ts,
            dt=dt,
            pose_pts_r=pts_r,
            pose_vis=vis,
            pose_wr_idx_pnk=(i_wr, i_idx, i_pnk),
          )
          sp = self._arm_specs[side]
          p_sh_w = self._data.xpos[sp["shoulder_bid"]].copy()
          u_up_w = _normalize(r_base_chest @ u_up_c, np.array([0.0, 0.0, -1.0]))
          u_fo_w = _normalize(r_base_chest @ u_fo_c, u_up_w)
          p_el_des = p_sh_w + self._upper_arm_len[side] * u_up_w
          p_wr_des = p_el_des + self._forearm_len[side] * u_fo_w
          mink_targets[side] = {
            "p_elbow": p_el_des,
            "p_wrist": p_wr_des,
            "r_palm": r_palm_des_w,
          }
        hand_targets.update(self._retarget_hand(hand_3d, side, ts=ts))

      arm_targets, palm_errs, min_clearance_m = self._mink_ik.solve(
        q_scratch, mink_targets
      )
    else:
      for side, (i_sh, i_el, i_wr, i_idx, i_pnk, hand_3d) in side_map.items():
        if vis[i_sh] > 0.35 and vis[i_el] > 0.35 and vis[i_wr] > 0.30:
          u_up_r = _normalize(pts_r[i_el] - pts_r[i_sh], np.array([0.0, 0.0, -1.0]))
          u_fo_r = _normalize(pts_r[i_wr] - pts_r[i_el], u_up_r)
          # Express in chest_link local coordinates so arm IK doesn't double-count waist rotation.
          u_up_c = r_base_chest.T @ u_up_r
          u_fo_c = r_base_chest.T @ u_fo_r
          r_palm_des_w = self._build_palm_rot_target(
            hand_3d,
            u_fo_c,
            r_base_chest,
            robot_q_live,
            side,
            ts=ts,
            dt=dt,
            pose_pts_r=pts_r,
            pose_vis=vis,
            pose_wr_idx_pnk=(i_wr, i_idx, i_pnk),
          )
          q_arm, err_m = self._solve_arm_ik(side, u_up_c, u_fo_c, r_palm_des_w)
          arm_targets.update(q_arm)
          palm_errs[side] = err_m
        else:
          # Hold warm-start arm pose if occluded.
          jlist = HANDV2_LEFT_ARM_JOINTS if side == "left" else HANDV2_RIGHT_ARM_JOINTS
          for j in jlist:
            arm_targets[j] = self._ik_q_state[j]

        hand_targets.update(self._retarget_hand(hand_3d, side, ts=ts))

    # 3. Head 2-DoF.
    head_yaw, head_pitch = self._retarget_head(human, pts_r, chest_yaw, waist_low, dt)

    # Assemble raw 31-DoF vector, apply One-Euro filter + velocity clamp + hard joint limits.
    raw_dict = DEFAULT_Q_HANDV2.copy()
    raw_dict["waist_low_joint"] = waist_low
    raw_dict["waist_up_joint"] = waist_up
    raw_dict["chest_joint"] = chest_yaw
    raw_dict.update(arm_targets)
    raw_dict.update(hand_targets)
    raw_dict["head_yaw_joint"] = head_yaw
    raw_dict["head_pitch_joint"] = head_pitch

    q_raw = np.array([raw_dict[j] for j in HANDV2_MAPPED_JOINTS], dtype=np.float64)
    q_filt = self._filter(q_raw, ts)

    # Safety velocity clamp against previous output.
    max_step = self._max_vel_mapped * dt
    q_safe = self._q_prev_mapped + np.clip(
      q_filt - self._q_prev_mapped, -max_step, max_step
    )

    # Final hard limit clip.
    final_targets = DEFAULT_Q_HANDV2.copy()
    final_targets["wheel_drive_left_joint"] = 0.0
    final_targets["wheel_drive_right_joint"] = 0.0
    final_targets["leg_low_joint"] = 0.0
    final_targets["leg_up_joint"] = 0.0
    for i, j in enumerate(HANDV2_MAPPED_JOINTS):
      lo, hi = self._jnt_lim[j]
      val = float(np.clip(q_safe[i], lo, hi))
      q_safe[i] = val
      final_targets[j] = val

    # Post-filter self-collision safety gate: OneEuroFilter / velocity-clamp
    # interpolation (or DLS backend) can dip across a collision boundary even
    # when raw IK endpoints are safe. Project out or back off toward previous
    # safe configuration before emitting targets.
    post_clr = self._compute_min_clearance(final_targets)
    if post_clr < 0.008:
      if self._mink_ik is not None:
        proj_arms, proj_clr = self._mink_ik.project_collision_free(
          final_targets, min_dist_m=0.012
        )
        if proj_clr > post_clr:
          for j, val in proj_arms.items():
            lo, hi = self._jnt_lim[j]
            v = float(np.clip(val, lo, hi))
            final_targets[j] = v
            q_safe[self._mapped_idx[j]] = v
          post_clr = proj_clr
      if post_clr < 0.005:
        q_prev = self._q_prev_mapped
        q_cand = q_safe.copy()
        lo_t, hi_t = 0.0, 1.0
        best_q = q_prev.copy()
        best_clr = self._compute_min_clearance(
          {**final_targets, **{j: float(q_prev[i]) for i, j in enumerate(HANDV2_MAPPED_JOINTS)}}
        )
        for _ in range(5):
          mid_t = 0.5 * (lo_t + hi_t)
          q_try = (1.0 - mid_t) * q_prev + mid_t * q_cand
          d_try = final_targets.copy()
          for i, j in enumerate(HANDV2_MAPPED_JOINTS):
            d_try[j] = float(q_try[i])
          c_try = self._compute_min_clearance(d_try)
          if c_try >= 0.006:
            best_q = q_try
            best_clr = c_try
            lo_t = mid_t
          else:
            hi_t = mid_t
        if best_clr > post_clr:
          q_safe = best_q
          for i, j in enumerate(HANDV2_MAPPED_JOINTS):
            final_targets[j] = float(q_safe[i])
          post_clr = best_clr
    min_clearance_m = post_clr

    self._q_prev_mapped = q_safe
    # Warm-start IK from the collision-free IK solution (not lagged post-filter state).
    for j in HANDV2_MAPPED_JOINTS:
      lo, hi = self._jnt_lim[j]
      self._ik_q_state[j] = float(np.clip(raw_dict[j], lo, hi))

    return self._pack_output(
      ts, True, final_targets, palm_errs["left"], palm_errs["right"], min_clearance_m
    )

  def _pack_output(
    self,
    ts: float,
    valid: bool,
    targets: dict[str, float],
    l_err: float,
    r_err: float,
    min_clearance_m: float = 1.0,
  ) -> RetargetOutput:
    return RetargetOutput(
      timestamp_s=ts,
      valid=valid,
      joint_targets=targets,
      upper_rl_target=np.array(
        [targets[j] for j in HANDV2_UPPER_RL_JOINTS], dtype=np.float32
      ),
      hand_target=np.array(
        [targets[j] for j in HANDV2_HAND_JOINTS], dtype=np.float32
      ),
      head_target=np.array(
        [targets[j] for j in HANDV2_HEAD_JOINTS], dtype=np.float32
      ),
      left_palm_err_m=l_err,
      right_palm_err_m=r_err,
      min_clearance_m=min_clearance_m,
    )
