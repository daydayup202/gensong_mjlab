"""Static Unit-01 bare-flange bimanual wrench allocation, in SI units."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
  FLANGES,
)
from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  SCENE_XML as TWOFINGER_SCENE_XML,
)
from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (
  UNIT01_JOINT_Q_MAX,
  UNIT01_JOINT_Q_MIN,
)

BARE_FLANGE_SCENE_XML = Path(TWOFINGER_SCENE_XML).with_name("scene_bare_flange.xml")
CAP = 0.78 * np.array(BODY_EFFORT_LIMITS_HAL_LEGS)
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
CENTER = (0.48, 0.0, 1.128)
DEFAULT_LEGS = (0.045, -0.09, 0.045, 0.0, 0.0)
SIGNS = (1.0, -1.0)

# Unit-01 zero-pose tool-flange orientations:
#   left_tool_flange  quat(wxyz) = [0.7071, -0.7071, 0, 0] -> Rx(-pi/2)
#   right_tool_flange quat(wxyz) = [0.7071, +0.7071, 0, 0] -> Rx(+pi/2)
# On both sides local +X points forward (+X world) and local +Z points outward
# (+Y world on left, -Y world on right), while wrist_roll stays centered near 0.
R_NOMINAL = (
  Rotation.from_euler("x", -np.pi / 2.0).as_matrix(),
  Rotation.from_euler("x", +np.pi / 2.0).as_matrix(),
)


@dataclass(frozen=True)
class TCP:
  p_tcp_in_flange_L: tuple[float, ...] = (0.0, 0.0, 0.0)
  p_tcp_in_flange_R: tuple[float, ...] = (0.0, 0.0, 0.0)
  R_tcp_in_flange_L: tuple[float, ...] = IDENTITY
  R_tcp_in_flange_R: tuple[float, ...] = IDENTITY

  @classmethod
  def extension(cls, meters: float):
    return cls((meters, 0.0, 0.0), (meters, 0.0, 0.0))

  def frame(self, side: int):
    p = np.array((self.p_tcp_in_flange_L, self.p_tcp_in_flange_R)[side])
    r = np.array((self.R_tcp_in_flange_L, self.R_tcp_in_flange_R)[side]).reshape(3, 3)
    if (
      p.shape != (3,)
      or not np.isfinite(p).all()
      or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
      or np.linalg.det(r) < 0
    ):
      raise ValueError("Expected a finite translation and proper rotation")
    return p, r

  def flange_wrench(self, side: int, wrench: np.ndarray):
    p, r = self.frame(side)
    f = r @ wrench[:3]
    return np.r_[f, r @ wrench[3:] + np.cross(p, f)]

  def tcp_wrench(self, side: int, wrench: np.ndarray):
    """Inverse of flange_wrench: express a measured flange wrench at the TCP."""
    p, r = self.frame(side)
    f = wrench[:3]
    return np.r_[r.T @ f, r.T @ (wrench[3:] - np.cross(p, f))]


BARE = TCP()


@lru_cache(maxsize=1)
def reference_model():
  return mj.MjModel.from_xml_path(str(BARE_FLANGE_SCENE_XML))


@dataclass
class Pose:
  q: np.ndarray
  gravity: np.ndarray
  inward: np.ndarray
  up: np.ndarray
  jac: np.ndarray

  def interval(self, mass: float):
    """Intersect all 19 |gravity + Jz^T mg/2 + Jin^T F| <= cap slabs."""
    return feasible(self.gravity + self.up.sum(0) * mass * 4.905, self.inward.sum(0))


def feasible(bias: np.ndarray, slope: np.ndarray):
  active = np.abs(slope) > 1e-10
  if np.any(np.abs(bias[~active]) > CAP[~active]):
    return np.inf, -np.inf
  a = (-CAP[active] - bias[active]) / slope[active]
  b = (CAP[active] - bias[active]) / slope[active]
  return max(0.0, np.minimum(a, b).max(initial=-np.inf)), np.maximum(a, b).min(
    initial=np.inf
  )


@lru_cache(maxsize=4096)
def solve(
  width: float,
  tcp: TCP = BARE,
  lift: float = 0.0,
  q_legs: tuple[float, ...] = DEFAULT_LEGS,
  center: tuple[float, float, float] = CENTER,
) -> Pose:
  m = reference_model()
  d = mj.MjData(m)
  ids = np.array([m.joint(n).id for n in BODY_JOINTS])
  lo = np.maximum(m.jnt_range[ids, 0], UNIT01_JOINT_Q_MIN) + 0.012
  hi = np.minimum(m.jnt_range[ids, 1], UNIT01_JOINT_Q_MAX) - 0.012
  q = np.zeros(19)
  q[:5] = q_legs
  # Respect Unit-01 flipped shoulder_roll ranges: L in [-1.553, 0], R in [0, 1.553].
  q[[6, 13]] = [-0.14, 0.14]
  J = np.zeros((2, 6, m.nv))
  err = np.inf
  for _ in range(80):
    d.qpos[ids] = q
    mj.mj_forward(m, d)
    err = 0.0
    for i, name in enumerate(FLANGES):
      p, r = tcp.frame(i)
      f = d.body(name)
      R = f.xmat.reshape(3, 3)
      x = f.xpos + R @ p
      target = np.array(center) + [0, SIGNS[i] * width / 2, lift]
      e = np.r_[target - x, Rotation.from_matrix(R_NOMINAL[i] @ (R @ r).T).as_rotvec()]
      mj.mj_jac(m, d, J[i, :3], J[i, 3:], x, m.body(name).id)
      arm = slice(5 + 7 * i, 12 + 7 * i)
      j = J[i][:, ids[arm]]
      step = j.T @ np.linalg.solve(j @ j.T + np.eye(6) * 1e-5, e)
      blocked = ((q[arm] <= lo[arm]) & (step < 0)) | ((q[arm] >= hi[arm]) & (step > 0))
      if blocked.any():
        j[:, blocked] = 0
        step = j.T @ np.linalg.solve(j @ j.T + np.eye(6) * 1e-5, e)
      q[arm] = np.clip(q[arm] + np.clip(step, -0.15, 0.15), lo[arm], hi[arm])
      err = max(err, np.linalg.norm(e))
    if err < 1e-8:
      break
  if err > 1e-5:
    raise ValueError(f"Unreachable grasp, width={width}, lift={lift}, residual={err}")
  jac = J[:, :3, ids]
  return Pose(
    q, d.qfrc_bias[ids], -np.array(SIGNS)[:, None] * jac[:, 1, :], jac[:, 2, :], jac
  )


def solve_squat_posture(
  dz_m: float, dx_m: float, pitch_deg: float, yaw_deg: float = 0.0
) -> tuple[tuple[float, ...], tuple[float, float, float]]:
  """Solve Unit-01 leg IK (ankle, knee<=0, hip_pitch, hip_roll=0, waist) and flange midpoint."""
  m = reference_model()
  d = mj.MjData(m)
  ids = np.array([m.joint(n).id for n in BODY_JOINTS])
  wid = m.body("waist_link").id
  mj.mj_kinematics(m, d)
  p0 = d.xpos[wid].copy()
  r0 = d.xmat[wid].reshape(3, 3).copy()

  if abs(dz_m) < 1e-9 and abs(dx_m) < 1e-9 and abs(pitch_deg) < 1e-9:
    q_legs = list(DEFAULT_LEGS)
    q_legs[4] = float(
      np.clip(
        np.radians(yaw_deg), UNIT01_JOINT_Q_MIN[4] + 1e-3, UNIT01_JOINT_Q_MAX[4] - 1e-3
      )
    )
    if abs(yaw_deg) < 1e-9:
      return tuple(q_legs), CENTER
  else:
    lo = np.maximum(m.jnt_range[ids[:3], 0], UNIT01_JOINT_Q_MIN[:3]) + 1e-4
    hi = np.minimum(m.jnt_range[ids[:3], 1], UNIT01_JOINT_Q_MAX[:3]) - 1e-4
    tx = p0[0] + dx_m
    tz = p0[2] + dz_m
    tp = np.radians(pitch_deg)

    def residual(x: np.ndarray) -> np.ndarray:
      d.qpos[:] = 0.0
      d.qpos[ids[:3]] = x
      mj.mj_kinematics(m, d)
      p = d.xpos[wid]
      rr = r0.T @ d.xmat[wid].reshape(3, 3)
      pitch = float(np.arctan2(rr[0, 2], rr[2, 2]))
      return np.array([p[0] - tx, p[2] - tz, 0.5 * (pitch - tp)])

    x0 = np.clip(np.array([0.45, -1.10, 0.55]), lo + 1e-3, hi - 1e-3)
    sol = least_squares(residual, x0, bounds=(lo, hi), ftol=1e-12, xtol=1e-12)
    q_legs = [
      float(sol.x[0]),
      float(sol.x[1]),
      float(sol.x[2]),
      0.0,
      float(
        np.clip(
          np.radians(yaw_deg),
          UNIT01_JOINT_Q_MIN[4] + 1e-3,
          UNIT01_JOINT_Q_MAX[4] - 1e-3,
        )
      ),
    ]

  d.qpos[:] = 0.0
  d.qpos[ids[:5]] = q_legs
  d.qpos[ids[[6, 13]]] = [-0.14, 0.14]
  mj.mj_kinematics(m, d)
  mid = 0.5 * (d.body(FLANGES[0]).xpos + d.body(FLANGES[1]).xpos)
  return tuple(q_legs), (float(mid[0]), 0.0, float(mid[2]))
