"""Static Unit-00 bimanual wrench allocation, in SI units."""

from dataclasses import dataclass
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (
  UNIT00_JOINT_Q_MAX,
  UNIT00_JOINT_Q_MIN,
)

CAP = 0.78 * np.array(BODY_EFFORT_LIMITS_HAL_LEGS)
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
CENTER = (0.465, 0.0, 1.06)
SIGNS = (1.0, -1.0)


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
  return mj.MjModel.from_xml_path(str(SCENE_XML))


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
def solve(width: float, tcp: TCP = BARE, lift: float = 0.0) -> Pose:
  m = reference_model()
  d = mj.MjData(m)
  ids = np.array([m.joint(n).id for n in BODY_JOINTS])
  lo = np.maximum(m.jnt_range[ids, 0], UNIT00_JOINT_Q_MIN) + 0.012
  hi = np.minimum(m.jnt_range[ids, 1], UNIT00_JOINT_Q_MAX) - 0.012
  q = np.zeros(19)
  q[:5] = [0.045, 0.09, 0.045, 0.026, 0.0]
  q[[6, 13]] = [0.14, -0.14]
  J = np.zeros((2, 6, m.nv))
  err = np.inf
  for _ in range(50):
    d.qpos[ids] = q
    mj.mj_forward(m, d)
    err = 0.0
    for i, name in enumerate(FLANGES):
      p, r = tcp.frame(i)
      f = d.body(name)
      R = f.xmat.reshape(3, 3)
      x = f.xpos + R @ p
      target = np.array(CENTER) + [0, SIGNS[i] * width / 2, lift]
      e = np.r_[target - x, Rotation.from_matrix((R @ r).T).as_rotvec()]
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
