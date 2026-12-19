"""Unit00 P5 dual bare-flange Cartesian benchmark contract (shared host/container)."""

from __future__ import annotations

import hashlib

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

DT: float = 0.002
PREFIX: float = 0.25  # clamped at zero-posture flange pose until MPC epoch arrives
DURATION: float = 18.0
WINDOWS: dict[str, tuple[float, float]] = {
  "static_pose": (0.0, 3.0),
  "single_arm": (3.0, 7.0),
  "dual_wholebody": (7.0, 13.0),
  "heldout_dynamic": (13.0, 18.0),
}
KP = np.array(
  [2200, 2000, 1600, 1200, 900] + [750, 650, 500, 360, 150, 120, 120] * 2,
  dtype=np.float64,
)
KD = np.array(
  [120, 110, 90, 70, 50] + [25, 20, 15, 10, 8, 6, 6] * 2,
  dtype=np.float64,
)
WHEEL_COLLISION_GEOMS = (
  "left_wheel_drive_link_collision_0",
  "right_wheel_drive_link_collision_0",
  "left_wheel_driven_link_collision_0",
  "right_wheel_driven_link_collision_0",
)

# Exact zero-posture (q=0) bare tool-flange poses in fixed base_link (= world) frame,
# matching both Unit00 V2.2 MJCF (scene_friction.xml) and URDF (body_abs.urdf) to < 1e-6.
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


def plant(path, fixed: bool = True, noslip: int = 1, wheel_contacts: bool | None = None):
  """Compile fixed-base (or free-base) Unit00 V2.2 MuJoCo model matching P2."""
  spec = mj.MjSpec.from_file(str(path))
  if wheel_contacts is None:
    wheel_contacts = not fixed
  if fixed:
    for name in ("base_x", "base_y", "base_yaw"):
      spec.delete(spec.joint(name))
    if not wheel_contacts:
      for name in WHEEL_COLLISION_GEOMS:
        geom = spec.geom(name)
        geom.contype = 0
        geom.conaffinity = 0
  spec.option.noslip_iterations = noslip
  model = spec.compile()
  assert model.opt.timestep == DT and model.nu == 21
  return model


def _ramp(x: np.ndarray) -> np.ndarray:
  """C2 quintic smoothstep in [0, 1]."""
  z = np.clip(x, 0.0, 1.0)
  return z**3 * (10.0 + z * (-15.0 + 6.0 * z))


def _window_env(t: np.ndarray, start: float, end: float, edge_s: float = 0.6) -> np.ndarray:
  """C2 smooth window envelope rising over edge_s and falling over edge_s."""
  return _ramp((t - start) / edge_s) * _ramp((end - t) / edge_s)


def zyx_to_quat_wxyz(zyx: np.ndarray) -> np.ndarray:
  """Convert intrinsic ZYX Euler angles ``[yaw, pitch, roll]`` (rad) to ``(w, x, y, z)``.

  Matches OCS2's ``getQuaternionFromEulerAnglesZyx(zyx)`` identically.
  """
  shape = zyx.shape[:-1]
  xyzw = Rotation.from_euler("ZYX", zyx.reshape(-1, 3)).as_quat()
  wxyz = np.column_stack((xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]))
  return wxyz.reshape(*shape, 4)


def zyx_to_rotmat(zyx: np.ndarray) -> np.ndarray:
  """Convert intrinsic ZYX Euler angles ``[yaw, pitch, roll]`` (rad) to ``(3, 3)``."""
  shape = zyx.shape[:-1]
  mats = Rotation.from_euler("ZYX", zyx.reshape(-1, 3)).as_matrix()
  return mats.reshape(*shape, 3, 3)


def zero_flange_poses_from_model(model: mj.MjModel) -> tuple[np.ndarray, np.ndarray]:
  """Read exact ``(pos[2,3], zyx[2,3])`` at q=0 directly from compiled model."""
  d = mj.MjData(model)
  mj.mj_forward(model, d)
  pos = np.empty((2, 3), dtype=np.float64)
  zyx = np.empty((2, 3), dtype=np.float64)
  for i, name in enumerate(("left_tool_flange", "right_tool_flange")):
    bid = model.body(name).id
    pos[i] = d.xpos[bid]
    zyx[i] = Rotation.from_matrix(d.xmat[bid].reshape(3, 3)).as_euler("ZYX")
  return pos, zyx


def cartesian_knots() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Generate the exact 4 ms wire Cartesian knots ``(times, left_6d, right_6d)``.

  Format matches OCS2 ``/mobile_manipulator_timed_offline_traj`` (``frame=1``,
  base_link local frame): each 6D vector is ``[x, y, z, yaw, pitch, roll]``
  (meters and intrinsic ZYX Euler radians). Includes a ``PREFIX = 0.25 s``
  zero-pose prefix; timestamps are float32-quantized to match ``TimedPoint``.
  """
  # 18.25 s at 4 ms spacing = 4563 samples + exact 18.25 endpoint = 4564 knots.
  n_grid = int(round((DURATION + PREFIX) / 0.004))
  times = (np.arange(n_grid) * 0.004).astype("f4").astype("f8")
  times = np.append(times, DURATION + PREFIX)
  t = times - PREFIX  # physical benchmark time in [-0.25, 18.0]

  left = np.broadcast_to(
    np.r_[ZERO_FLANGE_POS[0], ZERO_FLANGE_ZYX[0]], (len(t), 6)
  ).copy()
  right = np.broadcast_to(
    np.r_[ZERO_FLANGE_POS[1], ZERO_FLANGE_ZYX[1]], (len(t), 6)
  ).copy()

  # ------------------------------------------------------------------
  # Window 1: static_pose (0.0 - 3.0 s)
  # Smooth C2 ramp (0.0 - 0.9 s) to asymmetric non-zero workspace pose,
  # held steady through 3.0 s (and kept as base bias through single_arm
  # until ramped back cleanly at 7.0 - 7.7 s).
  # ------------------------------------------------------------------
  bias_env = _ramp(t / 0.9) * _ramp((7.7 - t) / 0.7)
  left_bias = np.array([0.055, 0.055, -0.070, 0.16, 0.12, -0.15])
  right_bias = np.array([0.045, -0.050, 0.055, -0.14, -0.10, 0.14])
  left += bias_env[:, None] * left_bias[None, :]
  right += bias_env[:, None] * right_bias[None, :]

  # ------------------------------------------------------------------
  # Window 2: single_arm (3.0 - 7.0 s)
  # Left flange executes 6-DoF figure-8 + 3-axis orientation modulation;
  # Right flange remains strictly fixed at its static_pose offset.
  # ------------------------------------------------------------------
  e2 = _window_env(t, 3.0, 7.0, edge_s=0.55)
  tau2 = np.clip(t - 3.0, 0.0, 4.0)
  left[:, 0] += e2 * (0.055 * np.sin(2.0 * np.pi * 0.50 * tau2))
  left[:, 1] += e2 * (0.075 * np.sin(2.0 * np.pi * 0.25 * tau2))
  left[:, 2] += e2 * (0.065 * np.sin(2.0 * np.pi * 0.50 * tau2 + 0.8))
  left[:, 3] += e2 * (0.22 * np.sin(2.0 * np.pi * 0.25 * tau2))
  left[:, 4] += e2 * (0.18 * np.sin(2.0 * np.pi * 0.50 * tau2))
  left[:, 5] += e2 * (0.20 * np.sin(2.0 * np.pi * 0.375 * tau2))

  # ------------------------------------------------------------------
  # Window 3: dual_wholebody (7.0 - 13.0 s)
  # Wide bilateral 6-DoF motion recruiting ankle/knee/hip_pitch/hip_roll/waist
  # + both 7-DoF arms: coordinated forward reach (+0.15 m), squat (-0.18 m),
  # lateral sway (+/-0.14 m), yaw turn (+/-0.24 rad), and asymmetric pitch/roll.
  # ------------------------------------------------------------------
  e3 = _window_env(t, 7.0, 13.0, edge_s=0.70)
  tau3 = np.clip(t - 7.0, 0.0, 6.0)
  u3 = tau3 / 6.0
  # Common whole-body translation & yaw (forces torso squat + waist rotation)
  wb_x = 0.14 * 0.5 * (1.0 - np.cos(2.0 * np.pi * 1.0 * u3))
  wb_y = 0.10 * np.sin(2.0 * np.pi * 1.0 * u3)
  wb_z = -0.17 * 0.5 * (1.0 - np.cos(2.0 * np.pi * 1.0 * u3))
  wb_yaw = 0.24 * np.sin(2.0 * np.pi * 1.0 * u3)
  wb_pitch = 0.18 * 0.5 * (1.0 - np.cos(2.0 * np.pi * 1.0 * u3))
  # Differential bilateral manipulation overlay
  diff_z = 0.045 * np.sin(2.0 * np.pi * 2.0 * u3)
  diff_y = 0.025 * np.sin(2.0 * np.pi * 1.5 * u3)
  diff_roll = 0.16 * np.sin(2.0 * np.pi * 1.5 * u3)

  left[:, 0] += e3 * (wb_x - 0.04 * np.sin(2.0 * np.pi * 1.0 * u3))
  right[:, 0] += e3 * (wb_x + 0.04 * np.sin(2.0 * np.pi * 1.0 * u3))
  left[:, 1] += e3 * (wb_y + diff_y)
  right[:, 1] += e3 * (wb_y - diff_y)
  left[:, 2] += e3 * (wb_z + diff_z)
  right[:, 2] += e3 * (wb_z - diff_z)
  left[:, 3] += e3 * (wb_yaw + 0.10 * np.sin(2.0 * np.pi * 2.0 * u3))
  right[:, 3] += e3 * (wb_yaw - 0.10 * np.sin(2.0 * np.pi * 2.0 * u3))
  left[:, 4] += e3 * (wb_pitch + 0.12 * np.sin(2.0 * np.pi * 2.0 * u3))
  right[:, 4] += e3 * (wb_pitch - 0.12 * np.sin(2.0 * np.pi * 2.0 * u3))
  left[:, 5] += e3 * diff_roll
  right[:, 5] += e3 * (-diff_roll)

  # ------------------------------------------------------------------
  # Window 4: heldout_dynamic (13.0 - 18.0 s)
  # Higher-dynamic multi-frequency chirped bilateral 6-DoF trajectory
  # returning smoothly to zero posture at t = 18.0 s.
  # ------------------------------------------------------------------
  e4 = _window_env(t, 13.0, 18.0, edge_s=0.55)
  tau4 = np.clip(t - 13.0, 0.0, 5.0)
  u4 = tau4 / 5.0
  # Smooth frequency sweep (chirp, 0.32 - 0.64 Hz) + second harmonic
  ph_a = 2.0 * np.pi * (1.6 * u4 + 0.5 * u4 * u4)
  ph_b = 2.0 * np.pi * (2.2 * u4 + 0.5 * u4 * u4)

  left[:, 0] += e4 * (0.055 * np.sin(ph_a) + 0.018 * np.cos(ph_b))
  left[:, 1] += e4 * (0.060 * np.cos(ph_a) + 0.020 * np.sin(ph_b + 0.7))
  left[:, 2] += e4 * (-0.065 * np.sin(ph_a + 1.1) + 0.020 * np.cos(ph_b))
  left[:, 3] += e4 * (0.18 * np.sin(ph_a + 0.4))
  left[:, 4] += e4 * (0.16 * np.cos(ph_b + 0.2))
  left[:, 5] += e4 * (0.18 * np.sin(ph_b + 0.9))

  right[:, 0] += e4 * (0.055 * np.sin(ph_a + 1.3) - 0.018 * np.sin(ph_b))
  right[:, 1] += e4 * (-0.060 * np.cos(ph_a + 0.5) - 0.020 * np.sin(ph_b + 0.4))
  right[:, 2] += e4 * (-0.065 * np.cos(ph_a + 0.6) - 0.020 * np.sin(ph_b))
  right[:, 3] += e4 * (-0.18 * np.sin(ph_a + 0.9))
  right[:, 4] += e4 * (0.16 * np.sin(ph_b + 0.5))
  right[:, 5] += e4 * (-0.18 * np.cos(ph_b + 0.3))

  return times, left, right


def cartesian_reference() -> dict[str, np.ndarray]:
  """Exact 500 Hz Cartesian target grid matching OCS2 linear knot interpolation."""
  times, left_k, right_k = cartesian_knots()
  n_steps = int(round(DURATION / DT)) + 1
  t = np.arange(n_steps, dtype=np.float64) * DT
  x = t + PREFIX
  i = np.searchsorted(times, x, side="right").clip(1, len(times) - 1) - 1
  w = (x - times[i]) / (times[i + 1] - times[i])
  left = left_k[i] + w[:, None] * (left_k[i + 1] - left_k[i])
  right = right_k[i] + w[:, None] * (right_k[i + 1] - right_k[i])
  left[-1] = left_k[-1]
  right[-1] = right_k[-1]

  pos = np.stack((left[:, :3], right[:, :3]), axis=1)  # (N, 2, 3)
  zyx = np.stack((left[:, 3:6], right[:, 3:6]), axis=1)  # (N, 2, 3)
  quat = zyx_to_quat_wxyz(zyx)  # (N, 2, 4) wxyz
  rot = zyx_to_rotmat(zyx)  # (N, 2, 3, 3)

  edges = [v[1] for v in list(WINDOWS.values())[:-1]]
  ids = np.array(list(WINDOWS))[np.searchsorted(edges, t, side="right")]
  return dict(
    t=t,
    left_pose6=left,
    right_pose6=right,
    pos=pos,
    zyx=zyx,
    quat=quat,
    rot=rot,
    trajectory=ids,
  )


def command_id(
  times: np.ndarray, left_pose6: np.ndarray, right_pose6: np.ndarray
) -> str:
  """SHA-256 fingerprint of the exact wire Cartesian trajectory."""
  return hashlib.sha256(
    np.column_stack([times, left_pose6, right_pose6]).astype("<f8").tobytes()
  ).hexdigest()


def preview_cartesian(
  ref: dict[str, np.ndarray], step: int
) -> tuple[np.ndarray, np.ndarray]:
  """Current sample plus 300 ms (151 samples) Cartesian preview with terminal hold."""
  n = len(ref["t"])
  if not 0 <= step < n:
    raise IndexError(step)
  idx = np.minimum(step + np.arange(151), n - 1)
  return ref["pos"][idx], ref["quat"][idx]
