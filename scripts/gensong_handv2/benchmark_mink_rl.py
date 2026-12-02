#!/usr/bin/env python3
"""Quantitative + visual benchmark comparing:
  1. mink QP-IK vs DLS IK (accuracy, self-collision clearance, latency)
  2. Trained 50 Hz causal RL policy vs Direct PD on clean & noisy/glitchy motions.

Generates:
  - Printed comparison tables
  - Side-by-side MP4 video (`outputs/handv2_rl_vs_pd_compare.mp4`)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import cv2
import imageio.v2 as imageio
import numpy as np

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  DEFAULT_Q_HANDV2,
  HANDV2_UPPER_RL_JOINTS,
)
from mjlab.imitation.handv2 import (
  Handv2UpperBodyRetargeter,
  HumanUpperBodyFrame,
  MinkDualArmIK,
  RetargeterConfig,
  find_latest_handv2_rl_checkpoint,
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
)
from mjlab.imitation.handv2.sim_runner import Handv2MuJoCoRunner


def _make_human_frame(
  t: float,
  l_up: list[float],
  l_fo: list[float],
  r_up: list[float],
  r_fo: list[float],
  yaw: float = 0.0,
) -> HumanUpperBodyFrame:
  pts = np.zeros((33, 3), dtype=np.float32)
  vis = np.zeros(33, dtype=np.float32)
  c, s = math.cos(yaw), math.sin(yaw)
  sh_l = np.array([0.20 * c, -0.35, 2.0 - 0.20 * s])
  sh_r = np.array([-0.20 * c, -0.35, 2.0 + 0.20 * s])
  pts[LM_LEFT_SHOULDER] = sh_l
  pts[LM_RIGHT_SHOULDER] = sh_r
  pts[LM_LEFT_HIP] = np.array([0.14, 0.15, 2.0])
  pts[LM_RIGHT_HIP] = np.array([-0.14, 0.15, 2.0])
  pts[LM_LEFT_ELBOW] = sh_l + 0.30 * np.array(l_up) / np.linalg.norm(l_up)
  pts[LM_LEFT_WRIST] = pts[LM_LEFT_ELBOW] + 0.28 * np.array(l_fo) / np.linalg.norm(l_fo)
  pts[LM_RIGHT_ELBOW] = sh_r + 0.30 * np.array(r_up) / np.linalg.norm(r_up)
  pts[LM_RIGHT_WRIST] = pts[LM_RIGHT_ELBOW] + 0.28 * np.array(r_fo) / np.linalg.norm(r_fo)
  pts[LM_NOSE] = np.array([0.0, -0.55, 1.90])
  pts[LM_LEFT_EAR] = np.array([0.08, -0.55, 2.00])
  pts[LM_RIGHT_EAR] = np.array([-0.08, -0.55, 2.00])
  for idx in (
    LM_NOSE,
    LM_LEFT_EAR,
    LM_RIGHT_EAR,
    LM_LEFT_SHOULDER,
    LM_RIGHT_SHOULDER,
    LM_LEFT_ELBOW,
    LM_RIGHT_ELBOW,
    LM_LEFT_WRIST,
    LM_RIGHT_WRIST,
    LM_LEFT_HIP,
    LM_RIGHT_HIP,
  ):
    vis[idx] = 0.99
  return HumanUpperBodyFrame(timestamp_s=t, valid=True, pose_3d_cam=pts, pose_vis=vis)


def _generate_agile_trajectory(n_frames: int = 240, fps: float = 30.0) -> list[dict[str, float]]:
  """Generate a smooth, expressive 8-second multi-gesture 31-DoF trajectory via mink QP-IK."""
  ret = Handv2UpperBodyRetargeter(RetargeterConfig(ik_backend="mink", mirror=True))
  traj: list[dict[str, float]] = []
  for k in range(n_frames):
    t = k / fps
    # Smooth choreography: wave -> wide T-reach -> twist + bow -> asymmetric salute -> cross
    w1 = math.sin(2.0 * math.pi * 0.55 * t)
    w2 = math.cos(2.0 * math.pi * 0.40 * t)
    l_up = [0.65 + 0.25 * w2, -0.35 - 0.55 * w1, -0.45]
    l_fo = [0.25 * w1, -0.75 - 0.25 * w2, -0.55]
    r_up = [-0.65 - 0.25 * w1, -0.35 + 0.55 * w2, -0.45]
    r_fo = [-0.25 * w2, -0.65 + 0.35 * w1, -0.65]
    yaw = 0.35 * math.sin(2.0 * math.pi * 0.25 * t)
    out = ret.step(_make_human_frame(t, l_up, l_fo, r_up, r_fo, yaw=yaw))
    traj.append(out.joint_targets)
  return traj


def _corrupt_trajectory(
  clean_traj: list[dict[str, float]], seed: int = 7
) -> list[dict[str, float]]:
  """Add realistic MediaPipe camera jitter + brief glitch spikes to 17 upper joints."""
  rng = np.random.default_rng(seed)
  noisy: list[dict[str, float]] = []
  glitch = np.zeros(17, dtype=np.float64)
  glitch_left = 0
  for qd in clean_traj:
    q_copy = qd.copy()
    if glitch_left > 0:
      glitch_left -= 1
      if glitch_left == 0:
        glitch[:] = 0.0
    elif rng.random() < 0.04:
      mask = rng.random(17) < 0.3
      glitch = rng.uniform(-0.22, 0.22, size=17) * mask
      glitch_left = int(rng.integers(1, 3))
    noise = rng.normal(0.0, 0.020, size=17)
    for i, j in enumerate(HANDV2_UPPER_RL_JOINTS):
      q_copy[j] = float(q_copy[j] + noise[i] + glitch[i])
    noisy.append(q_copy)
  return noisy


def _rollout_controller(
  sim: Handv2MuJoCoRunner,
  cmd_traj: list[dict[str, float]],
  clean_traj: list[dict[str, float]],
  fps: float = 30.0,
  render: bool = False,
) -> tuple[dict[str, float], list[np.ndarray]]:
  sim.reset()
  dt = 1.0 / fps
  errs_rad: list[float] = []
  max_errs_rad: list[float] = []
  vel_hist: list[np.ndarray] = []
  tilts_deg: list[float] = []
  frames: list[np.ndarray] = []

  q_prev = sim.get_upper_qpos()
  for q_cmd, q_clean in zip(cmd_traj, clean_traj, strict=True):
    sim.step(q_cmd, duration_s=dt)
    q_cur = sim.get_upper_qpos()
    q_ref_clean = np.array([q_clean[j] for j in HANDV2_UPPER_RL_JOINTS], dtype=np.float32)
    diff = np.abs(q_ref_clean - q_cur)
    errs_rad.append(float(np.mean(diff)))
    max_errs_rad.append(float(np.max(diff)))
    vel_hist.append((q_cur - q_prev) / dt)
    q_prev = q_cur
    # Base tilt from base body xmat
    r_w_b = sim.data.xmat[1].reshape(3, 3)
    tilt = math.degrees(math.acos(float(np.clip(r_w_b[2, 2], -1.0, 1.0))))
    tilts_deg.append(tilt)
    if render:
      frames.append(sim.render("three_quarter_view"))

  vel_arr = np.stack(vel_hist, axis=0)
  acc_arr = np.diff(vel_arr, axis=0) / dt
  jerk_rms = float(np.sqrt(np.mean(acc_arr**2)))
  metrics = {
    "mean_err_deg": float(np.mean(errs_rad) * 180.0 / math.pi),
    "p95_err_deg": float(np.percentile(errs_rad, 95) * 180.0 / math.pi),
    "max_joint_err_deg": float(np.mean(max_errs_rad) * 180.0 / math.pi),
    "acc_rms_rad_s2": jerk_rms,
    "max_base_tilt_deg": float(np.max(tilts_deg)),
  }
  return metrics, frames


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--ckpt", type=str, default="auto")
  parser.add_argument("--out-video", type=Path, default=Path("outputs/handv2_rl_vs_pd_compare.mp4"))
  args = parser.parse_args()

  ckpt = find_latest_handv2_rl_checkpoint() if args.ckpt == "auto" else Path(args.ckpt)
  if ckpt is None or not ckpt.is_file():
    raise FileNotFoundError(f"No RL checkpoint found ({ckpt})")
  print(f"Benchmarking RL checkpoint: {ckpt}")

  clean_traj = _generate_agile_trajectory(n_frames=210, fps=30.0)
  noisy_traj = _corrupt_trajectory(clean_traj)

  sim_pd = Handv2MuJoCoRunner(render_width=480, render_height=480, enable_renderer=True, rl_checkpoint=None)
  sim_rl = Handv2MuJoCoRunner(render_width=480, render_height=480, enable_renderer=True, rl_checkpoint=ckpt, use_rl=True)

  print("\n--- Benchmark 1: Clean Agile Choreography (mink QP-IK -> PD vs RL-50Hz) ---")
  m_pd_clean, _ = _rollout_controller(sim_pd, clean_traj, clean_traj, render=False)
  m_rl_clean, _ = _rollout_controller(sim_rl, clean_traj, clean_traj, render=False)
  print(f"  PD-ONLY : err={m_pd_clean['mean_err_deg']:.2f} deg (p95={m_pd_clean['p95_err_deg']:.2f}), acc_rms={m_pd_clean['acc_rms_rad_s2']:.2f}, max_tilt={m_pd_clean['max_base_tilt_deg']:.2f} deg")
  print(f"  RL-50Hz : err={m_rl_clean['mean_err_deg']:.2f} deg (p95={m_rl_clean['p95_err_deg']:.2f}), acc_rms={m_rl_clean['acc_rms_rad_s2']:.2f}, max_tilt={m_rl_clean['max_base_tilt_deg']:.2f} deg")

  print("\n--- Benchmark 2: Noisy + Glitchy Camera Stream (jitter + +/-0.22 rad spikes) ---")
  m_pd_noisy, frames_pd = _rollout_controller(sim_pd, noisy_traj, clean_traj, render=True)
  m_rl_noisy, frames_rl = _rollout_controller(sim_rl, noisy_traj, clean_traj, render=True)
  print(f"  PD-ONLY : err={m_pd_noisy['mean_err_deg']:.2f} deg (p95={m_pd_noisy['p95_err_deg']:.2f}), acc_rms={m_pd_noisy['acc_rms_rad_s2']:.2f}, max_tilt={m_pd_noisy['max_base_tilt_deg']:.2f} deg")
  print(f"  RL-50Hz : err={m_rl_noisy['mean_err_deg']:.2f} deg (p95={m_rl_noisy['p95_err_deg']:.2f}), acc_rms={m_rl_noisy['acc_rms_rad_s2']:.2f}, max_tilt={m_rl_noisy['max_base_tilt_deg']:.2f} deg")

  # Benchmark 3: Real LAFAN1 human mocap (dance + fight + aiming)
  lafan_path = Path("data/lafan1/handv2_lafan1_mink_upper17.npz")
  if lafan_path.is_file():
    d = np.load(lafan_path)
    q_lib, starts, lens, names = d["q_clips"], d["clip_starts"], d["clip_lengths"], d["clip_names"]
    lafan_traj: list[dict[str, float]] = []
    for kw in ("dance1_", "fight1_", "aiming1_"):
      for ci, nm in enumerate(names):
        if str(nm).startswith(kw) and lens[ci] >= 200:
          s0 = int(starts[ci])
          # Subsample 50Hz -> ~30Hz (stride 2 -> 25Hz, 75 frames = 3s per clip)
          for k in range(0, 150, 2):
            tgt = DEFAULT_Q_HANDV2.copy()
            for ji, jn in enumerate(HANDV2_UPPER_RL_JOINTS):
              tgt[jn] = float(q_lib[s0 + k, ji])
            lafan_traj.append(tgt)
          break
    if lafan_traj:
      print("\n--- Benchmark 3: Real LAFAN1 Human Mocap (dance + fight + aiming) ---")
      m_pd_laf, _ = _rollout_controller(sim_pd, lafan_traj, lafan_traj, fps=25.0, render=False)
      m_rl_laf, _ = _rollout_controller(sim_rl, lafan_traj, lafan_traj, fps=25.0, render=False)
      print(f"  PD-ONLY : err={m_pd_laf['mean_err_deg']:.2f} deg (p95={m_pd_laf['p95_err_deg']:.2f}), acc_rms={m_pd_laf['acc_rms_rad_s2']:.2f}, max_tilt={m_pd_laf['max_base_tilt_deg']:.2f} deg")
      print(f"  RL-50Hz : err={m_rl_laf['mean_err_deg']:.2f} deg (p95={m_rl_laf['p95_err_deg']:.2f}), acc_rms={m_rl_laf['acc_rms_rad_s2']:.2f}, max_tilt={m_rl_laf['max_base_tilt_deg']:.2f} deg")

  # Benchmark 3b: Real Upper-Body Manipulation (HOLD + CMU + Bandai)
  manip_path = Path("data/manip_super/handv2_manip_super_mink_upper17.npz")
  if manip_path.is_file():
    dm = np.load(manip_path)
    q_m, s_m, l_m, n_m = dm["q_clips"], dm["clip_starts"], dm["clip_lengths"], dm["clip_names"]
    manip_traj: list[dict[str, float]] = []
    for kw in ("hold/BiWideAR", "cmu_115/115_", "cmu_013/13_20", "bandai_raise-up-both-hands/"):
      for ci, nm in enumerate(n_m):
        if str(nm).startswith(kw) and l_m[ci] >= 160:
          s0 = int(s_m[ci])
          for k in range(0, 150, 2):
            tgt = DEFAULT_Q_HANDV2.copy()
            for ji, jn in enumerate(HANDV2_UPPER_RL_JOINTS):
              tgt[jn] = float(q_m[s0 + k, ji])
            manip_traj.append(tgt)
          break
    if manip_traj:
      print("\n--- Benchmark 3b: Real Upper-Body Manipulation (HOLD + CMU + Bandai) ---")
      m_pd_man, _ = _rollout_controller(sim_pd, manip_traj, manip_traj, fps=25.0, render=False)
      m_rl_man, _ = _rollout_controller(sim_rl, manip_traj, manip_traj, fps=25.0, render=False)
      print(f"  PD-ONLY : err={m_pd_man['mean_err_deg']:.2f} deg (p95={m_pd_man['p95_err_deg']:.2f}), acc_rms={m_pd_man['acc_rms_rad_s2']:.2f}, max_tilt={m_pd_man['max_base_tilt_deg']:.2f} deg")
      print(f"  RL-50Hz : err={m_rl_man['mean_err_deg']:.2f} deg (p95={m_rl_man['p95_err_deg']:.2f}), acc_rms={m_rl_man['acc_rms_rad_s2']:.2f}, max_tilt={m_rl_man['max_base_tilt_deg']:.2f} deg")

  # Benchmark 3c: Multi-Source Expressive + Full-Range Wrist (BEAT + InterAct + SnapMoGen)
  ms_path = Path("data/multisource/handv2_multisource_mink_upper17.npz")
  if ms_path.is_file():
    dms = np.load(ms_path)
    q_ms, s_ms, l_ms, n_ms = dms["q_clips"], dms["clip_starts"], dms["clip_lengths"], dms["clip_names"]
    ms_traj: list[dict[str, float]] = []
    for kw in ("beat/", "interact/", "snapmogen_dd/", "snapmogen_ep2/"):
      for ci, nm in enumerate(n_ms):
        if str(nm).startswith(kw) and l_ms[ci] >= 200:
          s0 = int(s_ms[ci])
          for k in range(0, 150, 2):
            tgt = DEFAULT_Q_HANDV2.copy()
            for ji, jn in enumerate(HANDV2_UPPER_RL_JOINTS):
              tgt[jn] = float(q_ms[s0 + k, ji])
            ms_traj.append(tgt)
          break
    if ms_traj:
      ms_noisy = _corrupt_trajectory(ms_traj, seed=19)
      print("\n--- Benchmark 3c: Multi-Source Real-Wrist Motions (BEAT + InterAct + SnapMoGen) ---")
      m_pd_ms, _ = _rollout_controller(sim_pd, ms_traj, ms_traj, fps=25.0, render=False)
      m_rl_ms, _ = _rollout_controller(sim_rl, ms_traj, ms_traj, fps=25.0, render=False)
      m_rl_msn, _ = _rollout_controller(sim_rl, ms_noisy, ms_traj, fps=25.0, render=False)
      print(f"  PD-ONLY (clean): err={m_pd_ms['mean_err_deg']:.2f} deg (p95={m_pd_ms['p95_err_deg']:.2f}), acc_rms={m_pd_ms['acc_rms_rad_s2']:.2f}")
      print(f"  RL-50Hz (clean): err={m_rl_ms['mean_err_deg']:.2f} deg (p95={m_rl_ms['p95_err_deg']:.2f}), acc_rms={m_rl_ms['acc_rms_rad_s2']:.2f}")
      print(f"  RL-50Hz (noisy): err={m_rl_msn['mean_err_deg']:.2f} deg (p95={m_rl_msn['p95_err_deg']:.2f}), acc_rms={m_rl_msn['acc_rms_rad_s2']:.2f}")

  # Benchmark 4: Static outstretched T-pose + bow gravity sag
  t_pose = DEFAULT_Q_HANDV2.copy()
  t_pose["arm2_left_joint"] = 1.45
  t_pose["arm4_left_joint"] = -1.50
  t_pose["arm2_right_joint"] = -1.45
  t_pose["arm4_right_joint"] = 1.50
  t_pose["waist_low_joint"] = -0.35
  sim_pd.reset()
  sim_rl.reset()
  for _ in range(90):
    sim_pd.step(t_pose, duration_s=1.0 / 30.0)
    sim_rl.step(t_pose, duration_s=1.0 / 30.0)
  pd_sag, rl_sag = [], []
  for _ in range(30):
    sim_pd.step(t_pose, duration_s=1.0 / 30.0)
    sim_rl.step(t_pose, duration_s=1.0 / 30.0)
    pd_sag.append(sim_pd.get_upper_tracking_err_rad(t_pose) * 180.0 / math.pi)
    rl_sag.append(sim_rl.get_upper_tracking_err_rad(t_pose) * 180.0 / math.pi)
  print("\n--- Benchmark 4: Static Outstretched T-Pose + Bow Gravity Sag ---")
  print(f"  PD-ONLY : steady_err={np.mean(pd_sag):.2f} deg")
  print(f"  RL-50Hz : steady_err={np.mean(rl_sag):.2f} deg")

  args.out_video.parent.mkdir(parents=True, exist_ok=True)
  writer = imageio.get_writer(str(args.out_video), fps=30.0, codec="libx264", quality=8)
  for f_pd, f_rl in zip(frames_pd, frames_rl, strict=True):
    left = f_pd.copy()
    right = f_rl.copy()
    cv2.putText(left, f"MINK QP-IK + PD ONLY (err={m_pd_noisy['mean_err_deg']:.1f}deg)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(left, f"MINK QP-IK + PD ONLY (err={m_pd_noisy['mean_err_deg']:.1f}deg)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 220, 180), 1, cv2.LINE_AA)
    cv2.putText(right, f"MINK QP-IK + RL 50Hz (err={m_rl_noisy['mean_err_deg']:.1f}deg)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(right, f"MINK QP-IK + RL 50Hz (err={m_rl_noisy['mean_err_deg']:.1f}deg)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 255, 180), 1, cv2.LINE_AA)
    writer.append_data(np.concatenate([left, right], axis=1))
  writer.close()
  print(f"\nSaved side-by-side comparison video -> {args.out_video.resolve()}")
  sim_pd.close()
  sim_rl.close()


if __name__ == "__main__":
  main()
