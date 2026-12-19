"""Unit00 P6 mobile-base whole-body coordination benchmark contract (shared host/container)."""

from __future__ import annotations

import hashlib

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

DT: float = 0.002
PREFIX: float = 0.25  # zero-pose prefix for clean MPC epoch alignment
DURATION: float = 20.0
WINDOWS: dict[str, tuple[float, float]] = {
  "base_still": (0.0, 4.0),
  "straight_braking": (4.0, 9.0),
  "yaw_turn": (9.0, 14.0),
  "mobile_heldout": (14.0, 20.0),
}
SUB_WINDOWS: dict[str, tuple[float, float]] = {
  "static_hold_1_2p2s": (1.0, 2.2),
  "brake_reversal_6_7p2s": (6.0, 7.2),
}

KP = np.array(
  [2200, 2000, 1600, 1200, 900] + [750, 650, 500, 360, 150, 120, 120] * 2,
  dtype=np.float64,
)
KD = np.array(
  [120, 110, 90, 70, 50] + [25, 20, 15, 10, 8, 6, 6] * 2,
  dtype=np.float64,
)

# Differential-drive wheel constants (exact kuavo-ros2 unit00/robot.yaml & mujoco_node.cc).
WHEEL_RADIUS: float = 0.10
TRACK_WIDTH: float = 0.5834
DRIVE_AXLE_TO_BASE_X: float = 0.225
LEFT_WHEEL_SIGN: float = -1.0
RIGHT_WHEEL_SIGN: float = 1.0
WHEEL_KV: float = 120.0
WHEEL_CTRL_LIMIT: float = 169.0
BASE_VX_LIMIT: float = 0.65
BASE_WZ_LIMIT: float = 0.50

# Exact zero-posture (q=0) bare tool-flange poses in base_link local frame.
ZERO_FLANGE_POS = np.array(
  [
    [0.4666284969720742, 0.21561503216521303, 1.0435219852028265],
    [0.46846362078079585, -0.2125037664021393, 1.0428405514879747],
  ],
  dtype=np.float64,
)
ZERO_FLANGE_ZYX = np.array(
  [
    [0.02338610461094571, -0.06027467474623339, -0.02734878952569573],
    [-0.01156547236404258, -0.029437282183079787, -0.033313972969911775],
  ],
  dtype=np.float64,
)


def plant(path, fixed: bool = False, noslip: int = 1):
  """Compile native MuJoCo mobile-base Unit00 V2.2 model (fixed=False, NoSlip=1)."""
  spec = mj.MjSpec.from_file(str(path))
  if fixed:
    for name in ("base_x", "base_y", "base_yaw"):
      spec.delete(spec.joint(name))
  spec.option.noslip_iterations = noslip
  model = spec.compile()
  assert model.opt.timestep == DT and model.nu == 21
  if not fixed:
    assert model.nq == 26 and model.nv == 26
  return model


def wheel_ctrl(vx: float, wz: float, wheel_qvel: np.ndarray) -> np.ndarray:
  """Exact kuavo-ros2 differential wheel velocity P-controller (container-safe)."""
  vx_c = float(np.clip(vx, -BASE_VX_LIMIT, BASE_VX_LIMIT))
  wz_c = float(np.clip(wz, -BASE_WZ_LIMIT, BASE_WZ_LIMIT))
  half_w = 0.5 * TRACK_WIDTH
  wl_t = LEFT_WHEEL_SIGN * (vx_c - wz_c * half_w) / WHEEL_RADIUS
  wr_t = RIGHT_WHEEL_SIGN * (vx_c + wz_c * half_w) / WHEEL_RADIUS
  raw = WHEEL_KV * np.array([wl_t - wheel_qvel[0], wr_t - wheel_qvel[1]], dtype=np.float64)
  return np.clip(raw, -WHEEL_CTRL_LIMIT, WHEEL_CTRL_LIMIT)


def _ramp(x: np.ndarray) -> np.ndarray:
  """C2 quintic smoothstep in [0, 1]."""
  z = np.clip(x, 0.0, 1.0)
  return z**3 * (10.0 + z * (-15.0 + 6.0 * z))


def _window_env(t: np.ndarray, start: float, end: float, edge_s: float = 0.55) -> np.ndarray:
  """C2 smooth window envelope rising over edge_s and falling over edge_s."""
  return _ramp((t - start) / edge_s) * _ramp((end - t) / edge_s)


def zyx_to_quat_wxyz(zyx: np.ndarray) -> np.ndarray:
  shape = zyx.shape[:-1]
  xyzw = Rotation.from_euler("ZYX", zyx.reshape(-1, 3)).as_quat()
  wxyz = np.column_stack((xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]))
  return wxyz.reshape(*shape, 4)


def zyx_to_rotmat(zyx: np.ndarray) -> np.ndarray:
  shape = zyx.shape[:-1]
  mats = Rotation.from_euler("ZYX", zyx.reshape(-1, 3)).as_matrix()
  return mats.reshape(*shape, 3, 3)


def base_velocity_profile(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Analytical C2-smooth physically feasible mobile base profile ``(vx_cmd, wz_cmd)``.

  Windows (physical time ``t in [0, 20.0]`` s; zero for ``t <= 0``):
    1. ``base_still`` (0–4 s): strictly ``vx = 0, wz = 0``.
    2. ``straight_braking`` (4–9 s): ramp to ``+0.60 m/s``, hard brake/reversal
       ``+0.60 -> -0.60 m/s`` (peak deceleration ``~1.15 m/s^2``), then brake to 0.
    3. ``yaw_turn`` (9–14 s): smooth in-place + low-speed yaw rotation & reversal
       (``+0.20 -> +0.40 -> -0.35 -> 0 rad/s``, covering both unsaturated and
       wheel-torque-limited yaw regimes).
    4. ``mobile_heldout`` (14–20 s): variable-speed S-curve (``vx`` pulsing
       ``0.35 -> 0.55 -> 0.15 -> 0.45 -> 0 m/s``, ``wz`` S-bend ``±0.32 rad/s``).
  """
  t_arr = np.asarray(t, dtype=np.float64)
  vx = np.zeros_like(t_arr)
  wz = np.zeros_like(t_arr)

  # Window 2: straight_braking (4.0 - 9.0 s)
  # 4.05-4.95: 0 -> +0.60; 4.95-5.65: cruise +0.60; 5.65-7.15: hard reversal +0.60 -> -0.60
  # (peak decel = 1.50 m/s^2, matching physical wheel torque limit); 7.15-7.85: cruise -0.60;
  # 7.85-8.80: sharp brake -0.60 -> 0.0 (peak decel = 1.18 m/s^2).
  vx_w2 = (
    0.60 * _ramp((t_arr - 4.05) / 0.90)
    - 1.20 * _ramp((t_arr - 5.65) / 1.50)
    + 0.60 * _ramp((t_arr - 7.85) / 0.95)
  )
  vx += vx_w2 * (t_arr >= 4.0) * (t_arr <= 9.0)

  # Window 3: yaw_turn (9.0 - 14.0 s)
  # 9.10-9.80: 0 -> +0.20 (unsaturated); 10.10-10.70: +0.20 -> +0.40;
  # 11.05-12.20: reversal +0.40 -> -0.35 (peak alpha = 1.22 rad/s^2); 12.90-13.75: -0.35 -> 0.0
  wz_w3 = (
    0.20 * _ramp((t_arr - 9.10) / 0.70)
    + 0.20 * _ramp((t_arr - 10.10) / 0.60)
    - 0.75 * _ramp((t_arr - 11.05) / 1.15)
    + 0.35 * _ramp((t_arr - 12.90) / 0.85)
  )
  # Gentle creep during second half of yaw_turn to exercise curved-turn transition.
  vx_w3 = 0.16 * _window_env(t_arr, 11.0, 13.6, edge_s=0.55)
  mask_w3 = (t_arr > 9.0) & (t_arr <= 14.0)
  wz += wz_w3 * mask_w3
  vx += vx_w3 * mask_w3

  # Window 4: mobile_heldout (14.0 - 20.0 s) — variable-speed S-curve + mid-curve braking
  e4 = _window_env(t_arr, 14.0, 19.8, edge_s=0.65)
  tau4 = np.clip(t_arr - 14.0, 0.0, 6.0)
  vx_w4 = e4 * (0.36 + 0.18 * np.sin(2.0 * np.pi * 0.35 * tau4))
  wz_w4 = e4 * (0.30 * np.sin(2.0 * np.pi * 0.28 * tau4))
  mask_w4 = t_arr > 14.0
  vx += vx_w4 * mask_w4
  wz += wz_w4 * mask_w4

  vx = np.clip(vx, -BASE_VX_LIMIT, BASE_VX_LIMIT)
  wz = np.clip(wz, -BASE_WZ_LIMIT, BASE_WZ_LIMIT)
  return vx, wz


def integrate_base_pose_ref(
  vx: np.ndarray, wz: np.ndarray, dt: float = DT
) -> np.ndarray:
  """Integrate ideal differential-drive ``base_link`` pose ``(x, y, yaw)`` at 500 Hz."""
  n = len(vx)
  pose = np.zeros((n, 3), dtype=np.float64)
  for k in range(n - 1):
    vxm = 0.5 * (vx[k] + vx[k + 1])
    wzm = 0.5 * (wz[k] + wz[k + 1])
    ym = pose[k, 2] + 0.5 * dt * wz[k]
    c, s = np.cos(ym), np.sin(ym)
    pose[k + 1, 0] = pose[k, 0] + dt * (c * vxm - s * DRIVE_AXLE_TO_BASE_X * wzm)
    pose[k + 1, 1] = pose[k, 1] + dt * (s * vxm + c * DRIVE_AXLE_TO_BASE_X * wzm)
    pose[k + 1, 2] = pose[k, 2] + dt * wzm
  return pose


def cartesian_knots() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Generate exact 4 ms wire knots ``(times, left_6d, right_6d, vx_cmd, wz_cmd)``.

  ``left_6d`` and ``right_6d`` are ``[x, y, z, yaw, pitch, roll]`` in ``base_link``
  local frame (OCS2 ``frame=1``), with ``PREFIX = 0.25 s`` zero-pose prefix and
  float32-quantized timestamps matching ``TimedPoint``.
  """
  n_grid = int(round((DURATION + PREFIX) / 0.004))
  times = (np.arange(n_grid) * 0.004).astype("f4").astype("f8")
  times = np.append(times, DURATION + PREFIX)
  t = times - PREFIX  # physical benchmark time in [-0.25, 20.0]

  left = np.broadcast_to(
    np.r_[ZERO_FLANGE_POS[0], ZERO_FLANGE_ZYX[0]], (len(t), 6)
  ).copy()
  right = np.broadcast_to(
    np.r_[ZERO_FLANGE_POS[1], ZERO_FLANGE_ZYX[1]], (len(t), 6)
  ).copy()

  # Window 1: base_still (0.0 - 4.0 s)
  # 0.0-0.9 s: ramp to asymmetric static pose; 1.0-2.2 s: clean static hold;
  # 2.2-4.0 s: left flange 6-DoF arc while right stays steady at bias.
  bias_env = _ramp(t / 0.85) * _ramp((4.5 - t) / 0.55)
  left += bias_env[:, None] * np.array([0.050, 0.045, -0.060, 0.14, 0.10, -0.14])[None, :]
  right += bias_env[:, None] * np.array([0.040, -0.045, 0.050, -0.12, -0.09, 0.12])[None, :]

  e1_arc = _window_env(t, 2.2, 4.0, edge_s=0.45)
  tau1 = np.clip(t - 2.2, 0.0, 1.8)
  left[:, 0] += e1_arc * (0.045 * np.sin(2.0 * np.pi * 0.55 * tau1))
  left[:, 1] += e1_arc * (0.055 * np.sin(2.0 * np.pi * 0.35 * tau1))
  left[:, 2] += e1_arc * (0.050 * np.sin(2.0 * np.pi * 0.55 * tau1 + 0.7))
  left[:, 3] += e1_arc * (0.18 * np.sin(2.0 * np.pi * 0.45 * tau1))
  left[:, 4] += e1_arc * (0.15 * np.sin(2.0 * np.pi * 0.55 * tau1))

  # Window 2: straight_braking (4.0 - 9.0 s)
  # Forward reach + moderate squat + symmetric/anti-symmetric arm motion during
  # strong sagittal acceleration & braking reversal (high leverage inertial load).
  e2 = _window_env(t, 4.0, 9.0, edge_s=0.90)
  tau2 = np.clip(t - 4.0, 0.0, 5.0)
  body_x2 = 0.080 + 0.025 * np.sin(2.0 * np.pi * 0.25 * tau2)
  body_z2 = -0.090 + 0.030 * np.sin(2.0 * np.pi * 0.20 * tau2)
  left[:, 0] += e2 * (body_x2 + 0.030 * np.sin(2.0 * np.pi * 0.40 * tau2))
  right[:, 0] += e2 * (body_x2 - 0.030 * np.sin(2.0 * np.pi * 0.40 * tau2))
  left[:, 1] += e2 * (0.032 * np.sin(2.0 * np.pi * 0.30 * tau2))
  right[:, 1] += e2 * (-0.032 * np.sin(2.0 * np.pi * 0.30 * tau2))
  left[:, 2] += e2 * (body_z2 + 0.035 * np.sin(2.0 * np.pi * 0.40 * tau2))
  right[:, 2] += e2 * (body_z2 - 0.035 * np.sin(2.0 * np.pi * 0.40 * tau2))
  left[:, 3] += e2 * (0.16 * np.sin(2.0 * np.pi * 0.40 * tau2))
  left[:, 4] += e2 * (0.18 * np.sin(2.0 * np.pi * 0.35 * tau2 + 0.4))
  left[:, 5] += e2 * (0.15 * np.sin(2.0 * np.pi * 0.40 * tau2))
  right[:, 3] += e2 * (-0.16 * np.sin(2.0 * np.pi * 0.40 * tau2))
  right[:, 4] += e2 * (0.16 * np.sin(2.0 * np.pi * 0.35 * tau2 + 0.9))
  right[:, 5] += e2 * (-0.15 * np.sin(2.0 * np.pi * 0.40 * tau2))

  # Window 3: yaw_turn (9.0 - 14.0 s)
  # Lateral sway + waist twist + dual-flange 6-DoF tracking under yaw/Coriolis load.
  e3 = _window_env(t, 9.0, 14.0, edge_s=0.60)
  tau3 = np.clip(t - 9.0, 0.0, 5.0)
  sway_y3 = 0.070 * np.sin(2.0 * np.pi * 0.22 * tau3)
  left[:, 0] += e3 * (0.060 + 0.040 * np.sin(2.0 * np.pi * 0.38 * tau3))
  right[:, 0] += e3 * (0.060 - 0.040 * np.sin(2.0 * np.pi * 0.38 * tau3))
  left[:, 1] += e3 * (sway_y3 + 0.040 * np.cos(2.0 * np.pi * 0.30 * tau3))
  right[:, 1] += e3 * (sway_y3 - 0.040 * np.cos(2.0 * np.pi * 0.30 * tau3))
  left[:, 2] += e3 * (-0.065 + 0.050 * np.sin(2.0 * np.pi * 0.32 * tau3))
  right[:, 2] += e3 * (-0.065 - 0.050 * np.sin(2.0 * np.pi * 0.32 * tau3))
  left[:, 3] += e3 * (0.24 * np.sin(2.0 * np.pi * 0.36 * tau3))
  left[:, 4] += e3 * (0.18 * np.sin(2.0 * np.pi * 0.44 * tau3))
  left[:, 5] += e3 * (0.22 * np.sin(2.0 * np.pi * 0.40 * tau3 + 0.5))
  right[:, 3] += e3 * (0.22 * np.sin(2.0 * np.pi * 0.36 * tau3 + 0.6))
  right[:, 4] += e3 * (0.18 * np.sin(2.0 * np.pi * 0.44 * tau3 + 0.3))
  right[:, 5] += e3 * (-0.22 * np.sin(2.0 * np.pi * 0.40 * tau3 + 0.5))

  # Window 4: mobile_heldout (14.0 - 20.0 s)
  # Multi-frequency variable-chirp whole-body + dual-flange 6-DoF held-out trajectory
  # synchronized with variable-speed S-curve chassis motion.
  e4 = _window_env(t, 14.0, 20.0, edge_s=0.65)
  tau4 = np.clip(t - 14.0, 0.0, 6.0)
  p4a = 2.0 * np.pi * (0.24 * tau4 + 0.018 * tau4**2)
  p4b = 2.0 * np.pi * (0.34 * tau4 + 0.014 * tau4**2)
  p4c = 2.0 * np.pi * (0.20 * tau4 + 0.012 * tau4**2)
  left[:, 0] += e4 * (0.055 + 0.040 * np.sin(p4a) + 0.015 * np.sin(p4b))
  left[:, 1] += e4 * (0.050 * np.sin(p4c) + 0.020 * np.cos(p4a))
  left[:, 2] += e4 * (-0.075 + 0.045 * np.cos(p4a) + 0.016 * np.sin(p4b))
  left[:, 3] += e4 * (0.20 * np.sin(p4a + 0.3))
  left[:, 4] += e4 * (0.17 * np.sin(p4b))
  left[:, 5] += e4 * (0.18 * np.sin(p4c + 0.8))

  right[:, 0] += e4 * (0.055 + 0.038 * np.sin(p4a + 1.1) + 0.015 * np.cos(p4b))
  right[:, 1] += e4 * (0.045 * np.sin(p4c + 0.7) - 0.020 * np.sin(p4a))
  right[:, 2] += e4 * (-0.075 + 0.042 * np.sin(p4a + 0.6) - 0.016 * np.cos(p4b))
  right[:, 3] += e4 * (-0.18 * np.sin(p4a + 0.9))
  right[:, 4] += e4 * (0.17 * np.sin(p4b + 0.5))
  right[:, 5] += e4 * (-0.18 * np.sin(p4c + 0.4))

  vx_cmd, wz_cmd = base_velocity_profile(t)
  return times, left, right, vx_cmd, wz_cmd


def sample_wire(
  times: np.ndarray,
  left: np.ndarray,
  right: np.ndarray,
  vx_cmd: np.ndarray,
  wz_cmd: np.ndarray,
  t_query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Piecewise-linear wire interpolation at ``t_query`` (physical seconds in [0, 20])."""
  tq = np.asarray(t_query, dtype=np.float64) + PREFIX
  l_out = np.column_stack([np.interp(tq, times, left[:, j]) for j in range(6)])
  r_out = np.column_stack([np.interp(tq, times, right[:, j]) for j in range(6)])
  vx_out = np.interp(tq, times, vx_cmd)
  wz_out = np.interp(tq, times, wz_cmd)
  return l_out, r_out, vx_out, wz_out


def reference_grid() -> dict[str, np.ndarray]:
  """Exact 500 Hz (10001-frame) Cartesian + base reference arrays from wire knots."""
  times, left_k, right_k, vx_k, wz_k = cartesian_knots()
  n = int(round(DURATION / DT)) + 1  # 10001
  t = np.arange(n, dtype=np.float64) * DT
  l_6d, r_6d, vx_500, wz_500 = sample_wire(times, left_k, right_k, vx_k, wz_k, t)
  base_pose_ref = integrate_base_pose_ref(vx_500, wz_500, dt=DT)
  return {
    "t": t,
    "times_knot": times,
    "left_knot": left_k,
    "right_knot": right_k,
    "vx_knot": vx_k,
    "wz_knot": wz_k,
    "left_pos": l_6d[:, :3],
    "left_zyx": l_6d[:, 3:6],
    "left_quat": zyx_to_quat_wxyz(l_6d[:, 3:6]),
    "right_pos": r_6d[:, :3],
    "right_zyx": r_6d[:, 3:6],
    "right_quat": zyx_to_quat_wxyz(r_6d[:, 3:6]),
    "vx_cmd": vx_500,
    "wz_cmd": wz_500,
    "base_pose_ref": base_pose_ref,
  }


def command_id(
  times: np.ndarray,
  left: np.ndarray,
  right: np.ndarray,
  vx_cmd: np.ndarray,
  wz_cmd: np.ndarray,
) -> str:
  """SHA-256 fingerprint guaranteeing exact P6 wire equality across all 4 controllers."""
  h = hashlib.sha256()
  for arr in (times, left, right, vx_cmd, wz_cmd):
    h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
  return h.hexdigest()


def local_to_world_flange(
  base_pose: np.ndarray, pos_local: np.ndarray, quat_local_wxyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Transform local ``base_link`` flange poses ``(N, 3)`` & ``(N, 4)`` to world frame."""
  yaw = base_pose[:, 2]
  c = np.cos(yaw)
  s = np.sin(yaw)
  # World position: p_base + R_z(yaw) @ p_local
  wx = base_pose[:, 0] + c * pos_local[:, 0] - s * pos_local[:, 1]
  wy = base_pose[:, 1] + s * pos_local[:, 0] + c * pos_local[:, 1]
  wz = pos_local[:, 2]
  pos_w = np.column_stack((wx, wy, wz))
  # World quaternion: q_z(yaw) * q_local
  half = 0.5 * yaw
  cw, sz = np.cos(half), np.sin(half)
  lw, lx, ly, lz = (
    quat_local_wxyz[:, 0],
    quat_local_wxyz[:, 1],
    quat_local_wxyz[:, 2],
    quat_local_wxyz[:, 3],
  )
  quat_w = np.column_stack(
    (
      cw * lw - sz * lz,
      cw * lx - sz * ly,
      cw * ly + sz * lx,
      cw * lz + sz * lw,
    )
  )
  quat_w /= np.linalg.norm(quat_w, axis=-1, keepdims=True)
  return pos_w, quat_w
