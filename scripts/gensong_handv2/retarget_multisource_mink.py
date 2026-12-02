#!/usr/bin/env python3
"""Universal 16-core multi-source mink QP-IK retargeter with REAL 3D wrist orientations.

Combines SEVEN diverse public real-human motion-capture datasets into one unified
50 Hz 17-DoF upper-body motion library (``data/multisource/handv2_multisource_mink_upper17.npz``):
  1. BEAT (co-speech conversational gestures, 10 speakers & 8 emotions, exact 5-finger palms)
  2. InterAct (two-person daily interactive activities, exact 5-finger palms)
  3. SnapMoGen (expressive performance, dance, sports & general everyday motions)
  4. CMU Mocap (20 subjects: manipulation, tai chi, dance, salsa, communication, stretching,
     swimming, punching, everyday chores)
  5. Bandai Namco (raising/waving, guiding, bowing, punching, slashing, dancing, stylized walks)
  6. Boston Dynamics / RAI Institute HOLD (bimanual & single-hand loco-manipulation)
  7. Ubisoft LAFAN1 (dance, fight, aiming, locomotion)

Unlike v6 (which passed ``r_palm=None`` and had almost zero wrist rotation diversity),
this retargeter extracts **real 3D human palm/wrist orientation** on every source
(exact 5-finger MCP frame on BEAT/InterAct, verified T-pose hand rotation on
CMU/HOLD/SnapMoGen, and verified local-bone hand frame on LAFAN1/Bandai) and solves
through our upgraded 85-pair strict self-collision ``wrist1`` ``MinkDualArmIK``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  DEFAULT_Q_HANDV2,
  GENSONG_HANDV2_XML,
  HANDV2_ALL_ACTUATED_JOINTS,
  HANDV2_CHEST_YAW_SAFE_RANGE,
  HANDV2_UPPER_RL_JOINTS,
  HANDV2_UPPER_SAFE_HI,
  HANDV2_UPPER_SAFE_LO,
  HANDV2_WAIST_PITCH_SAFE_RANGE,
  HANDV2_WAIST_ROLL_SAFE_RANGE,
)
from mjlab.imitation.handv2.mink_ik import MinkArmIKConfig, MinkDualArmIK

_WS_LO = np.array(HANDV2_UPPER_SAFE_LO, dtype=np.float32)
_WS_HI = np.array(HANDV2_UPPER_SAFE_HI, dtype=np.float32)

_LAFAN_SKIP_PREFIXES = ("ground", "fallAndGetUp", "pushAndFall")
_BANDAI_KEEP_ACTIONS = (
  "raise-up-left-hand",
  "raise-up-right-hand",
  "raise-up-both-hands",
  "wave-left-hand",
  "wave-right-hand",
  "wave-both-hands",
  "guide",
  "byebye",
  "bye",
  "bow",
  "punch",
  "slash",
  "call",
  "respond",
  "dance-short",
  "dance-long",
  "kick",
  "walk",
  "run",
)

# Joint name aliases across BEAT, InterAct, SnapMoGen, CMU, Bandai, HOLD, and LAFAN1.
_JOINT_ALIASES: dict[str, tuple[str, ...]] = {
  "hips": ("Hips", "hips", "Pelvis", "C_pelvis0001_bind_JNT", "ROOT"),
  "l_hip": ("LeftUpLeg", "UpperLeg_L", "LeftThigh", "L_legUpper0001_bind_JNT"),
  "r_hip": ("RightUpLeg", "UpperLeg_R", "RightThigh", "R_legUpper0001_bind_JNT"),
  "l_sh": ("LeftArm", "UpperArm_L", "LeftUpperArm", "L_armUpper0001_bind_JNT"),
  "l_el": ("LeftForeArm", "LowerArm_L", "LeftElbow", "L_armLower0001_bind_JNT"),
  "l_wr": ("LeftHand", "Hand_L", "LeftWrist", "L_hand0001_bind_JNT"),
  "r_sh": ("RightArm", "UpperArm_R", "RightUpperArm", "R_armUpper0001_bind_JNT"),
  "r_el": ("RightForeArm", "LowerArm_R", "RightElbow", "R_armLower0001_bind_JNT"),
  "r_wr": ("RightHand", "Hand_R", "RightWrist", "R_hand0001_bind_JNT"),
}

_FINGER_ALIASES: dict[str, tuple[str, ...]] = {
  "l_idx": ("LeftHandIndex1",),
  "l_mid": ("LeftHandMiddle1",),
  "l_pnk": ("LeftHandPinky1",),
  "r_idx": ("RightHandIndex1",),
  "r_mid": ("RightHandMiddle1",),
  "r_pnk": ("RightHandPinky1",),
}


def _rot_mat_batch(ang: np.ndarray, axis: str) -> np.ndarray:
  c = np.cos(ang)
  s = np.sin(ang)
  r = np.zeros((len(ang), 3, 3), dtype=np.float64)
  if axis == "X":
    r[:, 0, 0] = 1.0
    r[:, 1, 1] = c
    r[:, 1, 2] = -s
    r[:, 2, 1] = s
    r[:, 2, 2] = c
  elif axis == "Y":
    r[:, 0, 0] = c
    r[:, 0, 2] = s
    r[:, 1, 1] = 1.0
    r[:, 2, 0] = -s
    r[:, 2, 2] = c
  else:
    r[:, 0, 0] = c
    r[:, 0, 1] = -s
    r[:, 1, 0] = s
    r[:, 1, 1] = c
    r[:, 2, 2] = 1.0
  return r


def parse_bvh_fk_30hz(
  path: Path, max_seconds: float = 45.0
) -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray, float]:
  """Parse BVH, downsample high-fps streams (~120Hz -> ~30Hz), and return (idx, pos, rot, pos_rest, fps)."""
  with path.open("r", encoding="utf-8", errors="ignore") as f:
    lines = [ln.strip() for ln in f]

  if not lines or lines[0].startswith("version https://git-lfs"):
    raise ValueError(f"Not a valid BVH (possibly Git LFS pointer): {path}")

  names: list[str] = []
  parents: list[int] = []
  offsets: list[list[float]] = []
  channels: list[list[str]] = []
  stack: list[int] = []
  motion_start = 0
  frame_time = 1.0 / 30.0

  i = 0
  while i < len(lines):
    toks = lines[i].split()
    if not toks:
      i += 1
      continue
    if toks[0] in ("ROOT", "JOINT"):
      idx = len(names)
      names.append(toks[1])
      parents.append(stack[-1] if stack else -1)
      offsets.append([0.0, 0.0, 0.0])
      channels.append([])
      stack.append(idx)
    elif toks[0] == "End":
      stack.append(-999)
    elif toks[0] == "OFFSET" and stack and stack[-1] != -999:
      offsets[stack[-1]] = [float(x) for x in toks[1:4]]
    elif toks[0] == "CHANNELS" and stack and stack[-1] != -999:
      n = int(toks[1])
      channels[stack[-1]] = toks[2 : 2 + n]
    elif toks[0] == "}":
      if stack:
        stack.pop()
    elif toks[0] == "MOTION":
      i += 1
      while i < len(lines):
        t2 = lines[i].split()
        if t2 and t2[0].startswith("Frame") and len(t2) >= 3 and t2[1] == "Time:":
          frame_time = float(t2[2])
          motion_start = i + 1
          break
        i += 1
      break
    i += 1

  n_cols = sum(len(c) for c in channels)
  if n_cols <= 0 or motion_start == 0:
    raise ValueError(f"Malformed BVH header: {path}")

  raw_fps = 1.0 / max(frame_time, 1e-5)
  stride = max(1, int(round(raw_fps / 30.0)))
  max_raw_frames = int(round(max_seconds * raw_fps))

  frame_rows: list[str] = []
  raw_count = 0
  for ln in lines[motion_start:]:
    if not ln:
      continue
    if raw_count % stride == 0:
      frame_rows.append(ln)
    raw_count += 1
    if raw_count >= max_raw_frames:
      break

  data = np.fromstring(" ".join(frame_rows), sep=" ", dtype=np.float64)
  t_len = data.size // n_cols
  if t_len < 2:
    raise ValueError(f"Too few frames ({t_len}) in {path}")
  data = data[: t_len * n_cols].reshape(t_len, n_cols)

  n_j = len(names)
  pos = np.zeros((t_len, n_j, 3), dtype=np.float64)
  rot = np.zeros((t_len, n_j, 3, 3), dtype=np.float64)
  pos_rest = np.zeros((n_j, 3), dtype=np.float64)
  for j in range(n_j):
    p = parents[j]
    off = np.array(offsets[j], dtype=np.float64)
    pos_rest[j] = off if p < 0 else pos_rest[p] + off

  col = 0
  for j in range(n_j):
    p = parents[j]
    t_loc = np.broadcast_to(np.array(offsets[j], dtype=np.float64), (t_len, 3)).copy()
    r_loc = np.broadcast_to(np.eye(3, dtype=np.float64), (t_len, 3, 3)).copy()
    for ch in channels[j]:
      v = data[:, col]
      col += 1
      if ch == "Xposition":
        t_loc[:, 0] = v
      elif ch == "Yposition":
        t_loc[:, 1] = v
      elif ch == "Zposition":
        t_loc[:, 2] = v
      elif ch.endswith("rotation"):
        r_loc = r_loc @ _rot_mat_batch(np.deg2rad(v), ch[0])
    if p < 0:
      pos[:, j] = t_loc
      rot[:, j] = r_loc
    else:
      pos[:, j] = pos[:, p] + np.einsum("tij,tj->ti", rot[:, p], t_loc)
      rot[:, j] = rot[:, p] @ r_loc

  eff_fps = raw_fps / stride
  return {n: k for k, n in enumerate(names)}, pos, rot, pos_rest, eff_fps


def _resolve_joints(idx: dict[str, int]) -> dict[str, int] | None:
  resolved: dict[str, int] = {}
  for key, aliases in _JOINT_ALIASES.items():
    found = None
    for a in aliases:
      if a in idx:
        found = idx[a]
        break
    if found is None:
      return None
    resolved[key] = found
  return resolved


def _resolve_fingers(idx: dict[str, int]) -> dict[str, int] | None:
  resolved: dict[str, int] = {}
  for key, aliases in _FINGER_ALIASES.items():
    found = None
    for a in aliases:
      if a in idx:
        found = idx[a]
        break
    if found is None:
      return None
    resolved[key] = found
  return resolved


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
  return math.acos(float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)))


def _palm_frame_from_vectors(
  v_fwd_raw: np.ndarray,
  raw_y: np.ndarray,
  u_fore: np.ndarray,
  side: str,
  max_bend_deg: float = 35.0,
) -> np.ndarray:
  """Build orthonormal palm rotation matching hand_base_link / hand_base_right_link 1:1."""
  u_fo = _normalize(u_fore, np.array([1.0, 0.0, 0.0]))
  v_fwd = _normalize(v_fwd_raw, u_fo)
  max_bend = math.radians(max_bend_deg)
  ang = _angle_between(u_fo, v_fwd)
  if ang > max_bend and ang > 1e-6:
    perp = _normalize(v_fwd - float(np.dot(v_fwd, u_fo)) * u_fo, np.array([0.0, 0.0, 1.0]))
    z_axis = math.cos(max_bend) * u_fo + math.sin(max_bend) * perp
  else:
    z_axis = v_fwd

  y_proj = raw_y - float(np.dot(raw_y, z_axis)) * z_axis
  y_fb = np.array([0.0, 0.0, -1.0 if side == "left" else 1.0])
  y_axis = _normalize(y_proj, y_fb)
  x_axis = _normalize(
    np.cross(y_axis, z_axis),
    np.array([0.0, -1.0 if side == "left" else 1.0, 0.0]),
  )
  y_axis = np.cross(z_axis, x_axis)
  return np.column_stack([x_axis, y_axis, z_axis])


def _compute_tpose_rest_palms(
  pos_rest: np.ndarray, jmap: dict[str, int]
) -> dict[str, np.ndarray] | None:
  """Compute rest-pose palm frames if BVH bind pose is standard world T-pose."""
  u_up_r = _normalize(
    0.5 * (pos_rest[jmap["l_sh"]] + pos_rest[jmap["r_sh"]])
    - 0.5 * (pos_rest[jmap["l_hip"]] + pos_rest[jmap["r_hip"]]),
    np.array([0.0, 1.0, 0.0]),
  )
  v_hip = pos_rest[jmap["l_hip"]] - pos_rest[jmap["r_hip"]]
  v_hip = v_hip - float(np.dot(v_hip, u_up_r)) * u_up_r
  u_left_r = _normalize(v_hip, np.array([1.0, 0.0, 0.0]))
  u_fwd_r = _normalize(np.cross(u_left_r, u_up_r), np.array([0.0, 0.0, 1.0]))

  l_fo_r = _normalize(pos_rest[jmap["l_wr"]] - pos_rest[jmap["l_el"]], u_left_r)
  r_fo_r = _normalize(pos_rest[jmap["r_wr"]] - pos_rest[jmap["r_el"]], -u_left_r)

  # Standard T-pose check: forearms extend outward along +/- u_left_r
  if float(np.dot(l_fo_r, u_left_r)) < 0.70 or float(np.dot(r_fo_r, -u_left_r)) < 0.70:
    return None

  out: dict[str, np.ndarray] = {}
  for side, z_r, y_raw in (
    ("left", l_fo_r, -u_fwd_r),
    ("right", r_fo_r, u_fwd_r),
  ):
    y_r = _normalize(y_raw - float(np.dot(y_raw, z_r)) * z_r, -u_fwd_r)
    x_r = _normalize(np.cross(y_r, z_r), -u_up_r)
    y_r = np.cross(z_r, x_r)
    out[side] = np.column_stack([x_r, y_r, z_r])
  return out


def _retarget_single_bvh(args: tuple[str, str, float, float, int]) -> dict:
  """Worker: retarget one BVH file via 85-pair wrist1 mink QP-IK with real 3D palm orientation."""
  source_tag, bvh_path_str, max_seconds, target_fps, min_seg_frames = args
  bvh_path = Path(bvh_path_str)
  top_src = source_tag.split("_")[0]
  clip_id = f"{source_tag}/{bvh_path.stem}"

  try:
    idx, pos, rot, pos_rest, src_fps = parse_bvh_fk_30hz(bvh_path, max_seconds=max_seconds)
  except Exception:
    return {"name": clip_id, "source": source_tag, "segments": [], "mean_err_cm": 0.0, "min_clr_cm": 0.0}

  jmap = _resolve_joints(idx)
  if jmap is None:
    return {"name": clip_id, "source": source_tag, "segments": [], "mean_err_cm": 0.0, "min_clr_cm": 0.0}

  fmap = _resolve_fingers(idx)
  tpose_palms = None if fmap is not None else _compute_tpose_rest_palms(pos_rest, jmap)

  # Verified local-axis palm rotation matrices for non-T-pose rigs (LAFAN1, Bandai)
  # Columns are [x_palm, y_palm, z_palm] in local Hand bone coordinates.
  _LAFAN_PALM_L = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
  _LAFAN_PALM_R = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
  _BANDAI_PALM_L = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
  _BANDAI_PALM_R = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)

  # Auto-detect world up-axis (+Y or +Z) from median spine vector (shoulders - hips).
  sh_mid_all = 0.5 * (pos[:, jmap["l_sh"]] + pos[:, jmap["r_sh"]])
  hp_mid_all = 0.5 * (pos[:, jmap["l_hip"]] + pos[:, jmap["r_hip"]])
  spine_all = sh_mid_all - hp_mid_all
  med_spine = np.median(spine_all, axis=0)
  up_axis = int(np.argmax(np.abs(med_spine)))
  up_sign = 1.0 if med_spine[up_axis] >= 0.0 else -1.0
  u_up_bvh = np.zeros(3, dtype=np.float64)
  u_up_bvh[up_axis] = up_sign

  spine_norm = np.linalg.norm(spine_all, axis=-1) + 1e-8
  upright_cos = (spine_all @ u_up_bvh) / spine_norm
  upright = upright_cos > 0.50

  # Contiguous upright runs >= min_seg_frames.
  t_len = pos.shape[0]
  runs: list[tuple[int, int]] = []
  s = None
  for k in range(t_len):
    if upright[k] and s is None:
      s = k
    elif not upright[k] and s is not None:
      if k - s >= min_seg_frames:
        runs.append((s, k))
      s = None
  if s is not None and (t_len - s) >= min_seg_frames:
    runs.append((s, t_len))

  if not runs:
    return {"name": clip_id, "source": source_tag, "segments": [], "mean_err_cm": 0.0, "min_clr_cm": 0.0}

  # Per-worker MuJoCo scratch model + 85-pair wrist1 MinkDualArmIK.
  model = mujoco.MjModel.from_xml_path(str(GENSONG_HANDV2_XML))
  data = mujoco.MjData(model)
  jnt_qadr = {
    j: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
    for j in HANDV2_ALL_ACTUATED_JOINTS
  }
  sh_l_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm2_left_link")
  sh_r_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm2_right_link")
  el_l_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm4_left_link")
  el_r_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm4_right_link")
  wr_l_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist1_left_link")
  wr_r_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist1_right_link")

  mujoco.mj_resetData(model, data)
  data.qpos[2] = 0.002
  for j, v in DEFAULT_Q_HANDV2.items():
    if j in jnt_qadr:
      data.qpos[jnt_qadr[j]] = v
  mujoco.mj_forward(model, data)
  up_len = {
    "left": float(np.linalg.norm(data.xpos[el_l_bid] - data.xpos[sh_l_bid])),
    "right": float(np.linalg.norm(data.xpos[el_r_bid] - data.xpos[sh_r_bid])),
  }
  fo_len = {
    "left": float(np.linalg.norm(data.xpos[wr_l_bid] - data.xpos[el_l_bid])),
    "right": float(np.linalg.norm(data.xpos[wr_r_bid] - data.xpos[el_r_bid])),
  }

  mink_ik = MinkDualArmIK(
    MinkArmIKConfig(
      max_iters=6,
      palm_ori_cost=2.0,
      enable_collision_avoidance=True,
    )
  )

  fb_left = np.array([1.0, 0.0, 0.0]) if up_axis != 0 else np.array([0.0, 1.0, 0.0])
  fb_fwd = np.cross(fb_left, u_up_bvh)

  segments_50hz: list[np.ndarray] = []
  err_sum = 0.0
  err_cnt = 0
  min_clr = 1.0

  for seg_start, seg_end in runs:
    q_state = DEFAULT_Q_HANDV2.copy()
    seg_q = np.zeros((seg_end - seg_start, 17), dtype=np.float64)

    for loc_i, f_i in enumerate(range(seg_start, seg_end)):
      p = pos[f_i]
      # Gravity-aligned pelvis frame -> robot world frame (+X fwd, +Y left, +Z up).
      v_hip_l = p[jmap["l_hip"]] - p[jmap["r_hip"]]
      v_hip_l = v_hip_l - float(np.dot(v_hip_l, u_up_bvh)) * u_up_bvh
      u_left = _normalize(v_hip_l, fb_left)
      u_fwd = _normalize(np.cross(u_left, u_up_bvh), fb_fwd)
      r_bvh_to_rob = np.stack([u_fwd, u_left, u_up_bvh], axis=0)

      p_hips = p[jmap["hips"]]
      sh_l_r = r_bvh_to_rob @ (p[jmap["l_sh"]] - p_hips)
      sh_r_r = r_bvh_to_rob @ (p[jmap["r_sh"]] - p_hips)
      hp_l_r = r_bvh_to_rob @ (p[jmap["l_hip"]] - p_hips)
      hp_r_r = r_bvh_to_rob @ (p[jmap["r_hip"]] - p_hips)

      sh_axis = _normalize(sh_l_r - sh_r_r, np.array([0.0, 1.0, 0.0]))
      chest_yaw = math.atan2(-sh_axis[0], max(sh_axis[1], 1e-3))

      spine_r = _normalize(
        0.5 * (sh_l_r + sh_r_r) - 0.5 * (hp_l_r + hp_r_r),
        np.array([0.0, 0.0, 1.0]),
      )
      waist_low = -math.atan2(spine_r[0], max(spine_r[2], 0.2))
      waist_up = -math.atan2(spine_r[1], max(spine_r[2], 0.2))

      waist_low = float(np.clip(waist_low, *HANDV2_WAIST_PITCH_SAFE_RANGE))
      waist_up = float(np.clip(waist_up, *HANDV2_WAIST_ROLL_SAFE_RANGE))
      chest_yaw = float(np.clip(chest_yaw, *HANDV2_CHEST_YAW_SAFE_RANGE))

      q_state["leg_low_joint"] = 0.0
      q_state["leg_up_joint"] = 0.0
      q_state["waist_low_joint"] = waist_low
      q_state["waist_up_joint"] = waist_up
      q_state["chest_joint"] = chest_yaw

      mujoco.mj_resetData(model, data)
      data.qpos[2] = 0.002
      for j, v in q_state.items():
        if j in jnt_qadr:
          data.qpos[jnt_qadr[j]] = v
      mujoco.mj_forward(model, data)

      el_l_r = r_bvh_to_rob @ (p[jmap["l_el"]] - p_hips)
      wr_l_r = r_bvh_to_rob @ (p[jmap["l_wr"]] - p_hips)
      el_r_r = r_bvh_to_rob @ (p[jmap["r_el"]] - p_hips)
      wr_r_r = r_bvh_to_rob @ (p[jmap["r_wr"]] - p_hips)

      u_up_l = _normalize(el_l_r - sh_l_r, np.array([0.0, 0.0, -1.0]))
      u_fo_l = _normalize(wr_l_r - el_l_r, u_up_l)
      u_up_r = _normalize(el_r_r - sh_r_r, np.array([0.0, 0.0, -1.0]))
      u_fo_r = _normalize(wr_r_r - el_r_r, u_up_r)

      p_sh_l = data.xpos[sh_l_bid].copy()
      p_el_l = p_sh_l + up_len["left"] * u_up_l
      p_wr_l = p_el_l + fo_len["left"] * u_fo_l

      p_sh_r = data.xpos[sh_r_bid].copy()
      p_el_r = p_sh_r + up_len["right"] * u_up_r
      p_wr_r = p_el_r + fo_len["right"] * u_fo_r

      # Extract real 3D human palm orientation in robot world frame.
      r_palm_l: np.ndarray | None = None
      r_palm_r: np.ndarray | None = None
      if fmap is not None:
        # Tier 1: Exact 5-finger MCP positions (BEAT, InterAct)
        l_idx_r = r_bvh_to_rob @ (p[fmap["l_idx"]] - p_hips)
        l_mid_r = r_bvh_to_rob @ (p[fmap["l_mid"]] - p_hips)
        l_pnk_r = r_bvh_to_rob @ (p[fmap["l_pnk"]] - p_hips)
        r_idx_r = r_bvh_to_rob @ (p[fmap["r_idx"]] - p_hips)
        r_mid_r = r_bvh_to_rob @ (p[fmap["r_mid"]] - p_hips)
        r_pnk_r = r_bvh_to_rob @ (p[fmap["r_pnk"]] - p_hips)
        r_palm_l = _palm_frame_from_vectors(l_mid_r - wr_l_r, l_pnk_r - l_idx_r, u_fo_l, "left")
        r_palm_r = _palm_frame_from_vectors(r_mid_r - wr_r_r, r_idx_r - r_pnk_r, u_fo_r, "right")
      elif tpose_palms is not None:
        # Tier 2: Verified T-pose rest frame * BVH Hand world rotation (CMU, HOLD, SnapMoGen)
        rl_raw = r_bvh_to_rob @ rot[f_i, jmap["l_wr"]] @ tpose_palms["left"]
        rr_raw = r_bvh_to_rob @ rot[f_i, jmap["r_wr"]] @ tpose_palms["right"]
        r_palm_l = _palm_frame_from_vectors(rl_raw[:, 2], rl_raw[:, 1], u_fo_l, "left")
        r_palm_r = _palm_frame_from_vectors(rr_raw[:, 2], rr_raw[:, 1], u_fo_r, "right")
      elif top_src == "lafan1":
        rl_raw = r_bvh_to_rob @ rot[f_i, jmap["l_wr"]] @ _LAFAN_PALM_L
        rr_raw = r_bvh_to_rob @ rot[f_i, jmap["r_wr"]] @ _LAFAN_PALM_R
        r_palm_l = _palm_frame_from_vectors(rl_raw[:, 2], rl_raw[:, 1], u_fo_l, "left")
        r_palm_r = _palm_frame_from_vectors(rr_raw[:, 2], rr_raw[:, 1], u_fo_r, "right")
      elif top_src == "bandai":
        rl_raw = r_bvh_to_rob @ rot[f_i, jmap["l_wr"]] @ _BANDAI_PALM_L
        rr_raw = r_bvh_to_rob @ rot[f_i, jmap["r_wr"]] @ _BANDAI_PALM_R
        r_palm_l = _palm_frame_from_vectors(rl_raw[:, 2], rl_raw[:, 1], u_fo_l, "left")
        r_palm_r = _palm_frame_from_vectors(rr_raw[:, 2], rr_raw[:, 1], u_fo_r, "right")

      arm_q, errs, clr = mink_ik.solve(
        q_state,
        {
          "left": {"p_elbow": p_el_l, "p_wrist": p_wr_l, "r_palm": r_palm_l},
          "right": {"p_elbow": p_el_r, "p_wrist": p_wr_r, "r_palm": r_palm_r},
        },
      )
      q_state.update(arm_q)
      err_sum += 0.5 * (errs["left"] + errs["right"])
      err_cnt += 1
      if clr < min_clr:
        min_clr = clr

      for j_i, jname in enumerate(HANDV2_UPPER_RL_JOINTS):
        seg_q[loc_i, j_i] = q_state[jname]

    # Resample -> 50 Hz with mild zero-phase Gaussian smoothing and exact safe bounds.
    n_src = seg_q.shape[0]
    dur_s = (n_src - 1) / src_fps
    n_dst = max(2, int(round(dur_s * target_fps)) + 1)
    t_src = np.linspace(0.0, dur_s, n_src)
    t_dst = np.linspace(0.0, dur_s, n_dst)
    q_50 = np.empty((n_dst, 17), dtype=np.float32)
    for j_i in range(17):
      col_50 = np.interp(t_dst, t_src, seg_q[:, j_i])
      col_50 = gaussian_filter1d(col_50, sigma=1.1, mode="nearest")
      q_50[:, j_i] = np.clip(col_50, _WS_LO[j_i], _WS_HI[j_i]).astype(np.float32)

    if q_50.shape[0] >= 100:  # >= 2.0 s @ 50 Hz
      segments_50hz.append(q_50)

  return {
    "name": clip_id,
    "source": source_tag,
    "segments": segments_50hz,
    "mean_err_cm": (err_sum / max(err_cnt, 1)) * 100.0,
    "min_clr_cm": min_clr * 100.0,
  }


def collect_bvh_jobs() -> list[tuple[str, Path]]:
  jobs: list[tuple[str, Path]] = []

  # 1. BEAT (co-speech gestures, 10 speakers & 8 emotions, exact 5-finger palms)
  beat_dir = Path("data/multisource_raw/beat")
  if beat_dir.is_dir():
    for p in sorted(beat_dir.glob("*.bvh")):
      if p.stat().st_size > 100_000:
        jobs.append(("beat", p))

  # 2. InterAct (two-person daily interactive activities, exact 5-finger palms)
  interact_dir = Path("data/multisource_raw/interact")
  if interact_dir.is_dir():
    for p in sorted(interact_dir.glob("*.bvh")):
      if p.stat().st_size > 100_000:
        jobs.append(("interact", p))

  # 3. SnapMoGen (stratified expressive, dance, sport, everyday BVHs)
  snap_dir = Path("data/multisource_raw/snapmogen")
  if snap_dir.is_dir():
    for p in sorted(snap_dir.glob("*.bvh")):
      if p.stat().st_size > 30_000:
        pref = p.stem.split("_")[0]
        jobs.append((f"snapmogen_{pref}", p))

  # 4. Boston Dynamics / RAI Institute HOLD (bimanual loco-manipulation)
  hold_dir = Path("data/manip_raw/hold_bvh")
  if hold_dir.is_dir():
    for p in sorted(hold_dir.glob("*.bvh")):
      if p.stat().st_size > 10_000:
        jobs.append(("hold", p))

  # 5. CMU Mocap (20 diverse upper-body/manipulation/dance/sport/communication subjects)
  cmu_root = Path("data/manip_raw/cmu/data")
  if cmu_root.is_dir():
    for subj_dir in sorted(cmu_root.iterdir()):
      if not subj_dir.is_dir():
        continue
      bvhs = sorted(subj_dir.glob("*.bvh"))
      cap = 14
      if len(bvhs) > cap:
        idxs = np.linspace(0, len(bvhs) - 1, cap, dtype=int)
        bvhs = [bvhs[i] for i in idxs]
      for p in bvhs:
        jobs.append((f"cmu_{subj_dir.name}", p))

  # 6. Bandai Namco (expanded stratified upper-body gestures + styles)
  bandai_root = Path("data/manip_raw/bandai/dataset")
  if bandai_root.is_dir():
    by_act: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(bandai_root.glob("*/data/*.bvh")):
      parts = p.stem.split("_")
      act = parts[1] if len(parts) >= 2 else "other"
      if act in _BANDAI_KEEP_ACTIONS:
        by_act[act].append(p)
    for act, paths in sorted(by_act.items()):
      cap = 18 if ("raise" in act or "wave" in act) else 15
      if len(paths) > cap:
        idxs = np.linspace(0, len(paths) - 1, cap, dtype=int)
        paths = [paths[i] for i in idxs]
      for p in paths:
        jobs.append((f"bandai_{act}", p))

  # 7. Ubisoft LAFAN1 upright clips
  lafan_dir = Path("data/lafan1/bvh")
  if lafan_dir.is_dir():
    for p in sorted(lafan_dir.glob("*.bvh")):
      if any(p.stem.startswith(pref) for pref in _LAFAN_SKIP_PREFIXES):
        continue
      jobs.append(("lafan1", p))

  return jobs


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--out",
    type=Path,
    default=Path("data/multisource/handv2_multisource_mink_upper17.npz"),
  )
  ap.add_argument("--workers", type=int, default=16)
  ap.add_argument("--max-seconds", type=float, default=40.0)
  ap.add_argument("--target-fps", type=float, default=50.0)
  args = ap.parse_args()

  jobs = collect_bvh_jobs()
  assert jobs, "No BVH files found!"
  by_src: dict[str, int] = defaultdict(int)
  for src, _ in jobs:
    by_src[src.split("_")[0]] += 1
  print(
    f"Retargeting {len(jobs)} BVH files across {len(by_src)} sources {dict(sorted(by_src.items()))} "
    f"using {args.workers} workers...",
    flush=True,
  )

  t0 = time.perf_counter()
  task_args = [(src, str(p), args.max_seconds, args.target_fps, 50) for src, p in jobs]
  results: list[dict] = []
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
    futs = [pool.submit(_retarget_single_bvh, a) for a in task_args]
    done = 0
    for fut in as_completed(futs):
      res = fut.result()
      results.append(res)
      done += 1
      if done % 40 == 0 or done == len(futs):
        dt = time.perf_counter() - t0
        segs_so_far = sum(len(r["segments"]) for r in results)
        print(
          f"  [{done:3d}/{len(futs)}] {dt:5.1f}s | segments={segs_so_far} | "
          f"last={res['name']} err={res['mean_err_cm']:.2f}cm clr={res['min_clr_cm']:.2f}cm",
          flush=True,
        )

  results.sort(key=lambda r: r["name"])
  all_q: list[np.ndarray] = []
  all_qd: list[np.ndarray] = []
  clip_starts: list[int] = []
  clip_lengths: list[int] = []
  clip_names: list[str] = []
  clip_sources: list[str] = []
  src_frames: dict[str, int] = defaultdict(int)
  src_clips: dict[str, int] = defaultdict(int)
  errs_cm: list[float] = []
  clrs_cm: list[float] = []

  cursor = 0
  dt_out = 1.0 / args.target_fps
  for res in results:
    if not res["segments"]:
      continue
    errs_cm.append(res["mean_err_cm"])
    clrs_cm.append(res["min_clr_cm"])
    top_src = res["source"].split("_")[0]
    for si, seg_q in enumerate(res["segments"]):
      seg_qd = np.gradient(seg_q, dt_out, axis=0).astype(np.float32)
      seg_qd = np.clip(seg_qd, -6.0, 6.0)
      all_q.append(seg_q)
      all_qd.append(seg_qd)
      clip_starts.append(cursor)
      clip_lengths.append(int(seg_q.shape[0]))
      clip_names.append(f"{res['name']}_seg{si}")
      clip_sources.append(top_src)
      cursor += int(seg_q.shape[0])
      src_frames[top_src] += int(seg_q.shape[0])
      src_clips[top_src] += 1

  q_cat = np.concatenate(all_q, axis=0).astype(np.float32)
  qd_cat = np.concatenate(all_qd, axis=0).astype(np.float32)

  args.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    args.out,
    fps=np.float32(args.target_fps),
    joint_names=np.array(HANDV2_UPPER_RL_JOINTS),
    q_clips=q_cat,
    qd_clips=qd_cat,
    clip_starts=np.array(clip_starts, dtype=np.int32),
    clip_lengths=np.array(clip_lengths, dtype=np.int32),
    clip_names=np.array(clip_names),
    clip_sources=np.array(clip_sources),
  )

  elapsed = time.perf_counter() - t0
  print(
    f"\nDONE in {elapsed:.1f}s -> {args.out}\n"
    f"  Total clips:  {len(clip_lengths)}\n"
    f"  Total frames: {q_cat.shape[0]:,} @ {args.target_fps:.0f} Hz ({q_cat.shape[0]/args.target_fps/60.0:.1f} min)\n"
    f"  Mean wrist err: {np.mean(errs_cm):.2f} cm | Min clearance: {np.min(clrs_cm):.2f} cm\n"
    f"  Source breakdown (clips / min):",
    flush=True,
  )
  for k in sorted(src_clips):
    print(f"    {k:12s}: {src_clips[k]:4d} clips | {src_frames[k]/args.target_fps/60.0:6.1f} min", flush=True)

  print("\n  Joint p02 / p50 / p98 (rad):", flush=True)
  for j_i, jn in enumerate(HANDV2_UPPER_RL_JOINTS):
    p02, p50, p98 = np.percentile(q_cat[:, j_i], [2, 50, 98])
    print(f"    {jn:20s}: [{p02:+.2f}, {p50:+.2f}, {p98:+.2f}]", flush=True)


if __name__ == "__main__":
  main()
