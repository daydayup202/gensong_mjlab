#!/usr/bin/env python3
"""Batch GMR-style mink QP-IK retargeter: Ubisoft LAFAN1 BVH -> gensong_handv2 17-DoF.

Processes upright human motion-capture sequences from LAFAN1 (aiming, dance,
fight, sports, jumps, obstacles, push, run, sprint, walk) using parallel
``MinkDualArmIK`` workers with 25-pair self-collision avoidance and exact
``gensong_handv2`` waist/chest kinematics.

Outputs a compact 50 Hz motion library ``data/lafan1/handv2_lafan1_mink_upper17.npz``
ready for GPU-resident hybrid RL training in ``UpperMimicCommand``.
"""

from __future__ import annotations

import argparse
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
  HANDV2_LEFT_ARM_JOINTS,
  HANDV2_RIGHT_ARM_JOINTS,
  HANDV2_UPPER_RL_JOINTS,
  HANDV2_WAIST_PITCH_SAFE_RANGE,
  HANDV2_WAIST_ROLL_SAFE_RANGE,
)
from mjlab.imitation.handv2.mink_ik import MinkArmIKConfig, MinkDualArmIK

# Skip floor-lying / tumbling categories that are incompatible with a locked-leg wheeled base.
_SKIP_PREFIXES = ("ground", "fallAndGetUp", "pushAndFall")

# Workspace limits aligned with UpperMimicCommand (17-DoF).
_WS_LO = np.array(
  [
    -0.55, -0.16, -1.15,
    -1.80, 0.05, -1.50, -1.40, -1.35, -0.55, -0.55,
    -1.80, -1.95, -1.50, -0.60, -1.35, -0.55, -0.55,
  ],
  dtype=np.float32,
)
_WS_HI = np.array(
  [
    0.25, 0.16, 1.15,
    1.50, 1.95, 1.50, 0.60, 1.35, 0.55, 0.55,
    1.50, -0.05, 1.50, 1.40, 1.35, 0.55, 0.55,
  ],
  dtype=np.float32,
)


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


def parse_bvh_fk(
  path: Path, max_frames: int = 2400
) -> tuple[dict[str, int], np.ndarray, float]:
  """Vectorized BVH parser + exact forward kinematics returning (name->idx, pos[T,J,3], fps)."""
  with path.open("r", encoding="utf-8", errors="ignore") as f:
    lines = [ln.strip() for ln in f]

  names: list[str] = []
  parents: list[int] = []
  offsets: list[list[float]] = []
  channels: list[list[str]] = []
  stack: list[int] = []
  motion_start = 0
  frame_time = 1.0 / 30.0
  n_frames = 0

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
      stack.pop()
    elif toks[0] == "MOTION":
      i += 1
      n_frames = int(lines[i].split()[1])
      i += 1
      frame_time = float(lines[i].split()[2])
      motion_start = i + 1
      break
    i += 1

  # Sample a contiguous central window if clip exceeds max_frames (avoids T-pose intro/outro).
  take = min(n_frames, max_frames)
  start_offset = max(0, (n_frames - take) // 2)
  raw_rows = [
    lines[motion_start + start_offset + k]
    for k in range(take)
    if (motion_start + start_offset + k) < len(lines)
  ]
  data = np.fromstring(" ".join(raw_rows), sep=" ", dtype=np.float64)
  n_cols = sum(len(c) for c in channels)
  t_len = data.size // n_cols
  data = data[: t_len * n_cols].reshape(t_len, n_cols)

  n_j = len(names)
  pos = np.zeros((t_len, n_j, 3), dtype=np.float64)
  rot = np.zeros((t_len, n_j, 3, 3), dtype=np.float64)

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

  fps = 1.0 / max(frame_time, 1e-4)
  return {n: k for k, n in enumerate(names)}, pos, fps


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
  n = float(np.linalg.norm(v))
  if not math.isfinite(n) or n < 1e-6:
    return fallback.copy()
  return v / n


def _retarget_single_bvh(args: tuple[str, int, float, int]) -> dict:
  """Worker process: retarget one BVH file with mink QP-IK -> 50 Hz 17-DoF segments."""
  bvh_path_str, max_frames, target_fps, min_seg_frames_30 = args
  bvh_path = Path(bvh_path_str)

  idx, pos, src_fps = parse_bvh_fk(bvh_path, max_frames=max_frames)
  required = (
    "Hips",
    "Spine2",
    "LeftUpLeg",
    "RightUpLeg",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightArm",
    "RightForeArm",
    "RightHand",
  )
  for k in required:
    if k not in idx:
      return {"name": bvh_path.stem, "segments": [], "mean_err_cm": 0.0, "min_clr_cm": 0.0}

  # Set up per-worker MuJoCo scratch model + MinkDualArmIK.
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

  # Measure exact robot link lengths at default pose.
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
      enable_collision_avoidance=True,
    )
  )

  # Find contiguous upright segments (torso upright: spine_y / |spine| > 0.55).
  t_len = pos.shape[0]
  sh_mid_all = 0.5 * (pos[:, idx["LeftArm"]] + pos[:, idx["RightArm"]])
  hp_mid_all = 0.5 * (pos[:, idx["LeftUpLeg"]] + pos[:, idx["RightUpLeg"]])
  spine_all = sh_mid_all - hp_mid_all
  spine_norm = np.linalg.norm(spine_all, axis=-1) + 1e-8
  upright = (spine_all[:, 1] / spine_norm) > 0.55

  # Extract contiguous True runs >= min_seg_frames_30.
  runs: list[tuple[int, int]] = []
  s = None
  for k in range(t_len):
    if upright[k] and s is None:
      s = k
    elif not upright[k] and s is not None:
      if k - s >= min_seg_frames_30:
        runs.append((s, k))
      s = None
  if s is not None and (t_len - s) >= min_seg_frames_30:
    runs.append((s, t_len))

  u_up_bvh = np.array([0.0, 1.0, 0.0], dtype=np.float64)
  segments_50hz: list[np.ndarray] = []
  err_sum = 0.0
  err_cnt = 0
  min_clr = 1.0

  for seg_start, seg_end in runs:
    q_state = DEFAULT_Q_HANDV2.copy()
    seg_q = np.zeros((seg_end - seg_start, 17), dtype=np.float64)

    for loc_i, f_i in enumerate(range(seg_start, seg_end)):
      p = pos[f_i]
      # Gravity-aligned pelvis frame -> robot frame (+X fwd, +Y left, +Z up).
      v_hip_l = p[idx["LeftUpLeg"]] - p[idx["RightUpLeg"]]
      v_hip_l[1] = 0.0
      u_left = _normalize(v_hip_l, np.array([1.0, 0.0, 0.0]))
      u_fwd = _normalize(np.cross(u_left, u_up_bvh), np.array([0.0, 0.0, 1.0]))
      # Basis rows transform BVH world vector -> robot frame [x_fwd, y_left, z_up].
      r_bvh_to_rob = np.stack([u_fwd, u_left, u_up_bvh], axis=0)

      # Extract waist pitch, waist roll, chest yaw matching Handv2UpperBodyRetargeter.
      sh_l_r = r_bvh_to_rob @ (p[idx["LeftArm"]] - p[idx["Hips"]])
      sh_r_r = r_bvh_to_rob @ (p[idx["RightArm"]] - p[idx["Hips"]])
      hp_l_r = r_bvh_to_rob @ (p[idx["LeftUpLeg"]] - p[idx["Hips"]])
      hp_r_r = r_bvh_to_rob @ (p[idx["RightUpLeg"]] - p[idx["Hips"]])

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

      # Update robot scratch FK to get exact shoulder positions for this waist/chest pose.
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

      # Scale-invariant upper-arm & forearm targets in robot world frame.
      el_l_r = r_bvh_to_rob @ (p[idx["LeftForeArm"]] - p[idx["Hips"]])
      wr_l_r = r_bvh_to_rob @ (p[idx["LeftHand"]] - p[idx["Hips"]])
      el_r_r = r_bvh_to_rob @ (p[idx["RightForeArm"]] - p[idx["Hips"]])
      wr_r_r = r_bvh_to_rob @ (p[idx["RightHand"]] - p[idx["Hips"]])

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

      arm_q, errs, clr = mink_ik.solve(
        q_state,
        {
          "left": {"p_elbow": p_el_l, "p_wrist": p_wr_l, "r_palm": None},
          "right": {"p_elbow": p_el_r, "p_wrist": p_wr_r, "r_palm": None},
        },
      )
      q_state.update(arm_q)
      err_sum += 0.5 * (errs["left"] + errs["right"])
      err_cnt += 1
      if clr < min_clr:
        min_clr = clr

      for j_i, jname in enumerate(HANDV2_UPPER_RL_JOINTS):
        seg_q[loc_i, j_i] = q_state[jname]

    # Resample 30 Hz -> 50 Hz linearly & apply mild zero-phase Gaussian smoothing.
    n_src = seg_q.shape[0]
    dur_s = (n_src - 1) / src_fps
    n_dst = max(2, int(round(dur_s * target_fps)) + 1)
    t_src = np.linspace(0.0, dur_s, n_src)
    t_dst = np.linspace(0.0, dur_s, n_dst)
    q_50 = np.empty((n_dst, 17), dtype=np.float32)
    for j_i in range(17):
      col_50 = np.interp(t_dst, t_src, seg_q[:, j_i])
      col_50 = gaussian_filter1d(col_50, sigma=0.8, mode="nearest")
      q_50[:, j_i] = col_50.astype(np.float32)

    q_50 = np.clip(q_50, _WS_LO, _WS_HI)
    segments_50hz.append(q_50)

  return {
    "name": bvh_path.stem,
    "segments": segments_50hz,
    "mean_err_cm": (err_sum / max(err_cnt, 1)) * 100.0,
    "min_clr_cm": min_clr * 100.0,
  }


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Batch retarget Ubisoft LAFAN1 BVH clips to gensong_handv2 17-DoF via mink QP-IK."
  )
  parser.add_argument("--bvh-dir", type=Path, default=Path("data/lafan1/bvh"))
  parser.add_argument(
    "--out",
    type=Path,
    default=Path("data/lafan1/handv2_lafan1_mink_upper17.npz"),
  )
  parser.add_argument("--max-frames-per-clip", type=int, default=1800)
  parser.add_argument("--target-fps", type=float, default=50.0)
  parser.add_argument("--workers", type=int, default=16)
  args = parser.parse_args()

  bvh_files = sorted(
    p
    for p in args.bvh_dir.glob("*.bvh")
    if not p.name.startswith(_SKIP_PREFIXES)
  )
  if not bvh_files:
    raise FileNotFoundError(f"No upright BVH files found in {args.bvh_dir}")

  print(
    f"Retargeting {len(bvh_files)} upright LAFAN1 BVH clips "
    f"(up to {args.max_frames_per_clip} 30Hz frames/clip) with {args.workers} mink QP-IK workers..."
  )
  t0 = time.perf_counter()

  jobs = [(str(p), args.max_frames_per_clip, args.target_fps, 60) for p in bvh_files]
  all_q: list[np.ndarray] = []
  all_qd: list[np.ndarray] = []
  clip_names: list[str] = []
  clip_starts: list[int] = []
  clip_lengths: list[int] = []
  cursor = 0
  errs_cm: list[float] = []
  clrs_cm: list[float] = []
  dt = 1.0 / args.target_fps

  with ProcessPoolExecutor(max_workers=args.workers) as pool:
    futs = [pool.submit(_retarget_single_bvh, job) for job in jobs]
    done_cnt = 0
    for fut in as_completed(futs):
      res = fut.result()
      done_cnt += 1
      errs_cm.append(res["mean_err_cm"])
      clrs_cm.append(res["min_clr_cm"])
      for seg_i, seg_q in enumerate(res["segments"]):
        n = seg_q.shape[0]
        if n < 100:  # >= 2.0 s at 50 Hz
          continue
        qd = np.zeros_like(seg_q)
        qd[1:] = np.clip((seg_q[1:] - seg_q[:-1]) / dt, -5.5, 5.5)
        qd[0] = qd[1]
        all_q.append(seg_q)
        all_qd.append(qd)
        clip_names.append(f"{res['name']}_seg{seg_i}")
        clip_starts.append(cursor)
        clip_lengths.append(n)
        cursor += n
      if done_cnt % 16 == 0 or done_cnt == len(bvh_files):
        elapsed = time.perf_counter() - t0
        print(
          f"  [{done_cnt:2d}/{len(bvh_files)}] {cursor:,} 50Hz frames "
          f"({len(clip_lengths)} clips, mean wrist err={np.mean(errs_cm):.2f}cm, "
          f"min clr={np.min(clrs_cm):+.2f}cm, elapsed={elapsed:.1f}s)"
        )

  # Also ingest any user-recorded live clips if present!
  live_dir = Path("outputs/live_recordings")
  if live_dir.is_dir():
    for npz_p in sorted(live_dir.glob("*.npz")):
      try:
        d = np.load(npz_p)
        if "upper_rl_target" in d and len(d["upper_rl_target"]) >= 60:
          q_rec = np.clip(d["upper_rl_target"].astype(np.float32), _WS_LO, _WS_HI)
          fps_rec = float(d["fps"]) if "fps" in d else 30.0
          dur = (len(q_rec) - 1) / max(fps_rec, 1.0)
          n_dst = max(2, int(round(dur * args.target_fps)) + 1)
          t_src = np.linspace(0.0, dur, len(q_rec))
          t_dst = np.linspace(0.0, dur, n_dst)
          q_50 = np.stack(
            [np.interp(t_dst, t_src, q_rec[:, j]).astype(np.float32) for j in range(17)],
            axis=-1,
          )
          qd_50 = np.zeros_like(q_50)
          qd_50[1:] = np.clip((q_50[1:] - q_50[:-1]) / dt, -5.5, 5.5)
          all_q.append(q_50)
          all_qd.append(qd_50)
          clip_names.append(f"live_{npz_p.stem}")
          clip_starts.append(cursor)
          clip_lengths.append(n_dst)
          cursor += n_dst
          print(f"  + Included live recording {npz_p.name} ({n_dst} frames @ 50Hz)")
      except Exception as e:
        print(f"  ! Skipped {npz_p.name}: {e}")

  q_cat = np.concatenate(all_q, axis=0)
  qd_cat = np.concatenate(all_qd, axis=0)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    args.out,
    fps=np.array(args.target_fps, dtype=np.float32),
    joint_names=np.array(HANDV2_UPPER_RL_JOINTS),
    q_clips=q_cat,
    qd_clips=qd_cat,
    clip_starts=np.array(clip_starts, dtype=np.int32),
    clip_lengths=np.array(clip_lengths, dtype=np.int32),
    clip_names=np.array(clip_names),
  )
  elapsed = time.perf_counter() - t0
  print(
    f"\nDONE in {elapsed:.1f}s -> {args.out} "
    f"({q_cat.shape[0]:,} frames @ {args.target_fps:.0f}Hz = {q_cat.shape[0]/args.target_fps/60:.1f} min, "
    f"{len(clip_lengths)} clips, mean wrist err={np.mean(errs_cm):.2f}cm, "
    f"min clearance={np.min(clrs_cm):+.2f}cm)"
  )


if __name__ == "__main__":
  main()
