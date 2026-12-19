"""Real-time 19-DoF whole-body inverse kinematics for Unit00 V2.2 dual bare flanges.

Zero-WBC-dependency solver built directly on P1's fixed-base MuJoCo model
(``SCENE_XML`` + ``fix_base_spec``). Simultaneously tracks left and right bare
tool-flange 6-DoF poses ``(p_L*, q_L*, p_R*, q_R*)`` in the fixed ``base_link``
(world) frame using weighted nullspace-projected Gauss-Newton / Levenberg-Marquardt
with exact MuJoCo geometric Jacobians.

Nullspace optimization (strictly orthogonal to the 12-DoF dual-flange task so
EE accuracy is never biased when feasible):
  - Sagittal static-balance manifold (``knee ~= 2 * ankle``,
    ``hip_pitch ~= knee - ankle``) keeping static gravity torques well inside
    motor limits;
  - Comfortable nominal posture regularization (prioritizing arms before torso
    when arms alone suffice, while smoothly recruiting all 19 axes for wide
    whole-body motions);
  - Temporal continuity around ``q_prev`` to prevent branch flips and guarantee
    smooth ``q_ref(t), dq_ref(t)`` trajectories at 500 Hz;
  - Strict 19-axis mechanical joint-limit enforcement via active-set clamping.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco as mj
import numpy as np

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
  fix_base_spec,
)

# Default inverse-motion metric weights: larger weight on lower-body/torso joints
# lets the agile 7-DoF arms absorb small local targets first while recruiting the
# 5-DoF torso smoothly for large whole-body excursions.
DEFAULT_METRIC_WEIGHTS: tuple[float, ...] = (
  # ankle, knee, hip_pitch, hip_roll (50 Nm lateral gravity limit), waist
  5.0,
  3.5,
  3.5,
  20.0,
  3.0,
  # left arm: shoulder_pitch, roll, yaw, elbow, wrist_roll, yaw, pitch
  1.0,
  1.2,
  1.0,
  1.0,
  0.8,
  0.8,
  0.8,
  # right arm
  1.0,
  1.2,
  1.0,
  1.0,
  0.8,
  0.8,
  0.8,
)

DEFAULT_NOMINAL_WEIGHTS: tuple[float, ...] = (
  # ankle, knee, hip_pitch, hip_roll (keep lateral roll upright for gravity), waist
  3.0,
  2.0,
  2.5,
  40.0,
  2.5,
  # left arm
  0.4,
  0.6,
  0.5,
  0.4,
  0.5,
  0.5,
  0.5,
  # right arm
  0.4,
  0.6,
  0.5,
  0.4,
  0.5,
  0.5,
  0.5,
)

DEFAULT_SMOOTH_WEIGHTS: tuple[float, ...] = (
  # ankle, knee, hip_pitch, hip_roll, waist
  6.0,
  6.0,
  6.0,
  25.0,
  5.0,
  # left arm
  2.0,
  2.0,
  2.0,
  2.0,
  1.5,
  1.5,
  1.5,
  # right arm
  2.0,
  2.0,
  2.0,
  2.0,
  1.5,
  1.5,
  1.5,
)


def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
  """Multiply unit quaternions in ``(w, x, y, z)`` convention."""
  w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
  w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
  return np.stack(
    (
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ),
    axis=-1,
  )


def quat_conj_np(q: np.ndarray) -> np.ndarray:
  """Quaternion conjugate in ``(w, x, y, z)`` convention."""
  out = q.copy()
  out[..., 1:] = -out[..., 1:]
  return out


def quat_normalize_np(q: np.ndarray) -> np.ndarray:
  """Normalize quaternion(s) in ``(w, x, y, z)`` convention."""
  norm = np.linalg.norm(q, axis=-1, keepdims=True)
  return q / np.maximum(norm, 1e-12)


def quat_rotvec_error_np(q_actual: np.ndarray, q_target: np.ndarray) -> np.ndarray:
  """Exact geodesic rotation error ``log(R_target @ R_actual^T)`` in world frame.

  Returns a 3D rotation vector whose norm equals the geodesic angle in ``[0, pi]``.
  Matches ``mjlab.tasks.gensong_unit00_tracking.kinematics.quat_rotvec_error``.
  """
  q_err = quat_mul_np(q_target, quat_conj_np(q_actual))
  sign = np.where(q_err[..., :1] < 0.0, -1.0, 1.0)
  q_err = q_err * sign
  w = np.clip(q_err[..., 0], -1.0, 1.0)
  vec = q_err[..., 1:4]
  vec_norm = np.linalg.norm(vec, axis=-1)
  angle = 2.0 * np.arctan2(vec_norm, w)
  scale = np.where(vec_norm > 1e-8, angle / np.maximum(vec_norm, 1e-8), 2.0)
  return vec * scale[..., None]


@dataclass(frozen=True)
class Unit00IKConfig:
  """Hyperparameters for 19-DoF whole-body dual-flange IK."""

  pos_tol_m: float = 1e-6
  rot_tol_rad: float = 1e-6
  step_tol_rad: float = 1e-6
  max_iters: int = 25
  rot_scale: float = 0.25  # m / rad Jacobian row scaling for conditioning
  damping_ee: float = 1e-9  # Floor LM damping on 12x12 task Schur complement
  damping_null: float = 1e-2  # Metric floor on 19x19 nullspace Hessian
  max_ee_step_rad: float = 0.35
  max_null_step_rad: float = 0.20
  limit_margin_rad: float = 0.005  # Soft safety inset from far mechanical limits
  # Sagittal balance manifold weights: knee ~= 2*ankle, hip_pitch ~= knee-ankle
  sagittal_knee_weight: float = 18.0
  sagittal_hip_weight: float = 14.0
  # Arm over-extension guard (shoulder_pitch -> wrist_pitch <= 0.615 m < 0.63 m MPC)
  arm_max_reach_m: float = 0.615
  arm_reach_weight: float = 80.0
  # Per-joint weights (length 19 in BODY_JOINTS order)
  metric_weights: tuple[float, ...] = DEFAULT_METRIC_WEIGHTS
  nominal_weights: tuple[float, ...] = DEFAULT_NOMINAL_WEIGHTS
  smooth_weights: tuple[float, ...] = DEFAULT_SMOOTH_WEIGHTS
  q_nominal: tuple[float, ...] = field(default_factory=lambda: (0.0,) * 19)


@dataclass(frozen=True)
class IKSolution:
  """Result of a single 19-DoF whole-body IK solve."""

  q: np.ndarray  # (19,) float64 joint positions (rad)
  pos_err_m: np.ndarray  # (2,) float64 [left, right] position residual norm (m)
  rot_err_rad: np.ndarray  # (2,) float64 [left, right] geodesic angle error (rad)
  iterations: int
  converged: bool


class Unit00WholeBodyIK:
  """19-DoF whole-body IK solver for Unit00 V2.2 fixed-base dual bare flanges."""

  def __init__(
    self,
    model: mj.MjModel | None = None,
    cfg: Unit00IKConfig | None = None,
  ) -> None:
    if model is None:
      spec = mj.MjSpec.from_file(str(SCENE_XML))
      fix_base_spec(spec)
      model = spec.compile()
    self.model = model
    self.data = mj.MjData(model)
    self.cfg = cfg if cfg is not None else Unit00IKConfig()

    # Resolve exact 19 body joint indices (supporting optional prefix).
    qpos_adr: list[int] = []
    dof_adr: list[int] = []
    q_lo: list[float] = []
    q_hi: list[float] = []
    for name in BODY_JOINTS:
      jid = self._find_obj(mj.mjtObj.mjOBJ_JOINT, name)
      qpos_adr.append(int(model.jnt_qposadr[jid]))
      dof_adr.append(int(model.jnt_dofadr[jid]))
      lo, hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
      q_lo.append(lo)
      q_hi.append(hi)

    self._qpos_adr = np.asarray(qpos_adr, dtype=np.intp)
    self._dof_adr = np.asarray(dof_adr, dtype=np.intp)
    self.q_hard_lo = np.asarray(q_lo, dtype=np.float64)
    self.q_hard_hi = np.asarray(q_hi, dtype=np.float64)

    # Keep 0.0 strictly inside [q_lo, q_hi] (knee & shoulder_roll touch 0.0).
    margin = float(self.cfg.limit_margin_rad)
    self.q_lo = np.minimum(self.q_hard_lo + margin, 0.0)
    self.q_hi = np.maximum(self.q_hard_hi - margin, 0.0)

    self._flange_ids = tuple(
      self._find_obj(mj.mjtObj.mjOBJ_BODY, fname) for fname in FLANGES
    )
    self._shoulder_ids = (
      self._find_obj(mj.mjtObj.mjOBJ_BODY, "left_shoulder_pitch_link"),
      self._find_obj(mj.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link"),
    )
    self._wrist_ids = (
      self._find_obj(mj.mjtObj.mjOBJ_BODY, "left_wrist_pitch_link"),
      self._find_obj(mj.mjtObj.mjOBJ_BODY, "right_wrist_pitch_link"),
    )

    self._w_metric = np.asarray(self.cfg.metric_weights, dtype=np.float64)
    self._w_metric_inv = 1.0 / np.maximum(self._w_metric, 1e-8)
    self._w_nom = np.asarray(self.cfg.nominal_weights, dtype=np.float64)
    self._w_smooth = np.asarray(self.cfg.smooth_weights, dtype=np.float64)
    self._q_nom = np.clip(
      np.asarray(self.cfg.q_nominal, dtype=np.float64), self.q_lo, self.q_hi
    )

    # Pre-build sagittal balance linear operator A_sag (2 x 19):
    #   row 0: knee - 2 * ankle = 0
    #   row 1: hip_pitch - knee + ankle = 0
    self._A_sag = np.zeros((2, 19), dtype=np.float64)
    self._A_sag[0, 0] = -2.0
    self._A_sag[0, 1] = 1.0
    self._A_sag[1, 0] = 1.0
    self._A_sag[1, 1] = -1.0
    self._A_sag[1, 2] = 1.0
    self._W_sag = np.array(
      [self.cfg.sagittal_knee_weight, self.cfg.sagittal_hip_weight], dtype=np.float64
    )
    self._H_sag = (self._A_sag.T * self._W_sag[None, :]) @ self._A_sag

    # Pre-allocated Jacobian scratch buffers for zero-allocation inner loop.
    self._jacp_full = np.zeros((3, model.nv), dtype=np.float64)
    self._jacr_full = np.zeros((3, model.nv), dtype=np.float64)
    self._jacp_aux = np.zeros((3, model.nv), dtype=np.float64)
    self._J = np.zeros((12, 19), dtype=np.float64)
    self._I12 = np.eye(12, dtype=np.float64)
    self._I19 = np.eye(19, dtype=np.float64)

  def _find_obj(self, obj_type: mj.mjtObj, name: str) -> int:
    oid = mj.mj_name2id(self.model, obj_type, name)
    if oid >= 0:
      return int(oid)
    count = (
      self.model.nbody if obj_type == mj.mjtObj.mjOBJ_BODY else self.model.njnt
    )
    getter = self.model.body if obj_type == mj.mjtObj.mjOBJ_BODY else self.model.joint
    matches = [i for i in range(count) if getter(i).name.endswith(f"/{name}")]
    if len(matches) != 1:
      raise ValueError(f"Expected unique {obj_type} matching {name!r}, got {matches}")
    return int(matches[0])

  def forward_kinematics(self, q_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact MuJoCo ``(pos[2, 3], quat_wxyz[2, 4])`` for both flanges."""
    self.data.qpos[:] = 0.0
    self.data.qpos[self._qpos_adr] = q_body
    mj.mj_kinematics(self.model, self.data)
    pos = np.stack([self.data.xpos[bid] for bid in self._flange_ids], axis=0).copy()
    quat = np.stack([self.data.xquat[bid] for bid in self._flange_ids], axis=0).copy()
    return pos, quat_normalize_np(quat)

  def _eval_fk_and_jacobian(
    self, q_body: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate flange poses and exact 12x19 scaled geometric Jacobian."""
    self.data.qpos[:] = 0.0
    self.data.qpos[self._qpos_adr] = q_body
    mj.mj_kinematics(self.model, self.data)
    mj.mj_comPos(self.model, self.data)

    rot_s = self.cfg.rot_scale
    pos = np.empty((2, 3), dtype=np.float64)
    quat = np.empty((2, 4), dtype=np.float64)
    for idx, bid in enumerate(self._flange_ids):
      pos[idx] = self.data.xpos[bid]
      quat[idx] = self.data.xquat[bid]
      mj.mj_jacBody(self.model, self.data, self._jacp_full, self._jacr_full, bid)
      r0 = idx * 6
      self._J[r0 : r0 + 3, :] = self._jacp_full[:, self._dof_adr]
      self._J[r0 + 3 : r0 + 6, :] = rot_s * self._jacr_full[:, self._dof_adr]
    return pos, quat_normalize_np(quat), self._J

  def _nullspace_grad_hess(
    self, q: np.ndarray, q_prev: np.ndarray | None
  ) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Gauss-Newton Hessian of secondary whole-body objective."""
    # 1) Nominal posture + sagittal balance manifold
    g = self._w_nom * (q - self._q_nom) + self._H_sag @ q
    H = np.diag(self._w_nom) + self._H_sag

    # 2) Temporal continuity around q_prev
    if q_prev is not None:
      g = g + self._w_smooth * (q - q_prev)
      H = H + np.diag(self._w_smooth)

    # 3) Arm over-extension guard (only active if reach exceeds arm_max_reach_m)
    max_r = self.cfg.arm_max_reach_m
    w_r = self.cfg.arm_reach_weight
    if w_r > 0.0:
      for sid, wid in zip(self._shoulder_ids, self._wrist_ids, strict=True):
        diff = self.data.xpos[wid] - self.data.xpos[sid]
        dist = float(np.linalg.norm(diff))
        if dist > max_r and dist > 1e-8:
          u = diff / dist
          mj.mj_jacBody(self.model, self.data, self._jacp_full, None, wid)
          mj.mj_jacBody(self.model, self.data, self._jacp_aux, None, sid)
          j_dist = u @ (
            self._jacp_full[:, self._dof_adr] - self._jacp_aux[:, self._dof_adr]
          )
          excess = dist - max_r
          g = g + (w_r * excess) * j_dist
          H = H + w_r * np.outer(j_dist, j_dist)

    return g, H

  def solve(
    self,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    *,
    q_init: np.ndarray | None = None,
    q_prev: np.ndarray | None = None,
    max_iters: int | None = None,
    pos_tol_m: float | None = None,
    rot_tol_rad: float | None = None,
    step_tol_rad: float | None = None,
  ) -> IKSolution:
    """Solve 19-DoF whole-body IK for simultaneous dual-flange 6-DoF targets.

    Args:
      target_pos: ``(2, 3)`` left/right target flange positions in meters.
      target_quat: ``(2, 4)`` left/right target quaternions ``(w, x, y, z)``.
      q_init: Optional ``(19,)`` warm-start guess (defaults to ``q_prev`` or nominal).
      q_prev: Optional ``(19,)`` previous trajectory posture for smooth continuity.
      max_iters: Optional override for maximum Gauss-Newton iterations.
      pos_tol_m: Optional override for position convergence tolerance (m).
      rot_tol_rad: Optional override for orientation convergence tolerance (rad).
      step_tol_rad: Optional override for joint step convergence tolerance (rad).
    """
    t_pos = np.asarray(target_pos, dtype=np.float64)
    t_quat = quat_normalize_np(np.asarray(target_quat, dtype=np.float64))
    if t_pos.shape != (2, 3) or t_quat.shape != (2, 4):
      raise ValueError(
        f"Expected target_pos (2, 3) and target_quat (2, 4), got {t_pos.shape}, {t_quat.shape}"
      )

    q_prev_arr = (
      None if q_prev is None else np.asarray(q_prev, dtype=np.float64).copy()
    )
    if q_init is not None:
      q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.q_lo, self.q_hi)
    elif q_prev_arr is not None:
      q = np.clip(q_prev_arr.copy(), self.q_lo, self.q_hi)
    else:
      q = self._q_nom.copy()

    iters_max = self.cfg.max_iters if max_iters is None else int(max_iters)
    rot_s = self.cfg.rot_scale
    lam = self.cfg.damping_ee
    mu_null = self.cfg.damping_null
    pos_tol = self.cfg.pos_tol_m if pos_tol_m is None else float(pos_tol_m)
    rot_tol = self.cfg.rot_tol_rad if rot_tol_rad is None else float(rot_tol_rad)
    step_tol = self.cfg.step_tol_rad if step_tol_rad is None else float(step_tol_rad)

    pos_err_norm = np.zeros(2, dtype=np.float64)
    rot_err_norm = np.zeros(2, dtype=np.float64)
    converged = False
    it = 0

    for _ in range(iters_max):
      it += 1
      pos, quat, J = self._eval_fk_and_jacobian(q)
      e_p = t_pos - pos  # (2, 3)
      e_r = quat_rotvec_error_np(quat, t_quat)  # (2, 3)
      pos_err_norm = np.linalg.norm(e_p, axis=-1)
      rot_err_norm = np.linalg.norm(e_r, axis=-1)

      r = np.empty(12, dtype=np.float64)
      r[0:3] = e_p[0]
      r[3:6] = rot_s * e_r[0]
      r[6:9] = e_p[1]
      r[9:12] = rot_s * e_r[1]

      g_null, H_null = self._nullspace_grad_hess(q, q_prev_arr)
      # Exact Newton Hessian in the nullspace plus small SPD metric floor so
      # warm-started steps converge quadratically in 2-4 iterations.
      H_full = H_null + mu_null * np.diag(self._w_metric)
      # Gently attenuate nullspace gradient when far from target (cold start),
      # full 1.0 weight once near the EE manifold so nullspace is exact at convergence.
      err_sq = float(np.dot(r, r))
      null_blend = 1.0 / (1.0 + 50.0 * err_sq)
      g_eff = null_blend * g_null
      lam_eff = max(lam, 1e-3 * err_sq)

      # Exact active-set Schur-complement KKT solve (<= 4 passes):
      #   min 0.5 dq^T H dq + g_eff^T dq  s.t.  J dq = r, dq[~free] = 0
      active_free = np.ones(19, dtype=bool)
      dq = np.zeros(19, dtype=np.float64)
      for _ in range(4):
        free = np.flatnonzero(active_free)
        if len(free) == 0:
          dq[:] = 0.0
          break
        Hf = H_full[np.ix_(free, free)]
        gf = g_eff[free]
        Jf = J[:, free]  # (12, nf)

        # Single Cholesky of SPD Hf: compute H^{-1} g and H^{-1} J^T together.
        Lh = np.linalg.cholesky(Hf)
        rhs_h = np.column_stack((-gf, Jf.T))  # (nf, 13)
        sol_h = np.linalg.solve(Lh.T, np.linalg.solve(Lh, rhs_h))
        dq0_f = sol_h[:, 0]  # -H^{-1} g
        Hinv_Jt = sol_h[:, 1:]  # (nf, 12)

        # Limit nullspace drift step before enforcing EE constraint.
        dq0_inf = float(np.max(np.abs(dq0_f)))
        if dq0_inf > self.cfg.max_null_step_rad:
          dq0_f = dq0_f * (self.cfg.max_null_step_rad / dq0_inf)

        # 12x12 SPD Schur complement: (J H^{-1} J^T + lam_eff I) y = r - J dq0
        S = Jf @ Hinv_Jt + lam_eff * self._I12
        Ls = np.linalg.cholesky(S)
        r_tilde = r - Jf @ dq0_f
        y = np.linalg.solve(Ls.T, np.linalg.solve(Ls, r_tilde))

        dq_f = dq0_f + Hinv_Jt @ y
        dq_inf = float(np.max(np.abs(dq_f)))
        if dq_inf > self.cfg.max_ee_step_rad:
          dq_f = dq_f * (self.cfg.max_ee_step_rad / dq_inf)

        dq[:] = 0.0
        dq[free] = dq_f

        at_lo = (q <= self.q_lo + 1e-10) & (dq < 0.0)
        at_hi = (q >= self.q_hi - 1e-10) & (dq > 0.0)
        newly_pinned = (at_lo | at_hi) & active_free
        if not np.any(newly_pinned):
          break
        active_free[newly_pinned] = False

      q_cand = np.clip(q + dq, self.q_lo, self.q_hi)
      step_norm = float(np.max(np.abs(q_cand - q)))

      # Backtracking guard only if far from target and task residual grew.
      if err_sq > 1e-6:
        pos_c, quat_c = self.forward_kinematics(q_cand)
        ep_c = t_pos - pos_c
        er_c = quat_rotvec_error_np(quat_c, t_quat)
        err_cand = float(
          np.sum(ep_c * ep_c) + (rot_s * rot_s) * np.sum(er_c * er_c)
        )
        alpha = 1.0
        while err_cand > err_sq * 1.05 + 1e-12 and alpha > 0.0625:
          alpha *= 0.5
          q_cand = np.clip(q + alpha * dq, self.q_lo, self.q_hi)
          pos_c, quat_c = self.forward_kinematics(q_cand)
          ep_c = t_pos - pos_c
          er_c = quat_rotvec_error_np(quat_c, t_quat)
          err_cand = float(
            np.sum(ep_c * ep_c) + (rot_s * rot_s) * np.sum(er_c * er_c)
          )
        step_norm = float(np.max(np.abs(q_cand - q)))

      q = q_cand
      if (
        float(np.max(pos_err_norm)) <= pos_tol
        and float(np.max(rot_err_norm)) <= rot_tol
        and step_norm <= step_tol
      ):
        converged = True
        break

    # Final exact residual check at returned q.
    pos_f, quat_f = self.forward_kinematics(q)
    pos_err_norm = np.linalg.norm(t_pos - pos_f, axis=-1)
    rot_err_norm = np.linalg.norm(quat_rotvec_error_np(quat_f, t_quat), axis=-1)
    if float(np.max(pos_err_norm)) <= pos_tol and float(np.max(rot_err_norm)) <= rot_tol:
      converged = True

    return IKSolution(
      q=q,
      pos_err_m=pos_err_norm,
      rot_err_rad=rot_err_norm,
      iterations=it,
      converged=converged,
    )

  def solve_trajectory(
    self,
    times: np.ndarray,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    *,
    q0: np.ndarray | None = None,
  ) -> dict[str, np.ndarray]:
    """Solve a time-indexed dual-flange Cartesian trajectory into smooth ``(q, dq)``.

    Args:
      times: ``(T,)`` monotonically increasing timestamps (s).
      target_pos: ``(T, 2, 3)`` flange positions (m).
      target_quat: ``(T, 2, 4)`` flange quaternions ``(w, x, y, z)``.
      q0: Optional ``(19,)`` initial posture (defaults to nominal zero).

    Returns:
      Dictionary with ``q`` ``(T, 19)``, ``dq`` ``(T, 19)``, ``pos_err_m`` ``(T, 2)``,
      ``rot_err_rad`` ``(T, 2)``, ``iters`` ``(T,)``, ``converged`` ``(T,)``.
    """
    t = np.asarray(times, dtype=np.float64)
    p = np.asarray(target_pos, dtype=np.float64)
    r = np.asarray(target_quat, dtype=np.float64)
    n = len(t)
    if p.shape != (n, 2, 3) or r.shape != (n, 2, 4):
      raise ValueError(f"Mismatched trajectory shapes: t={t.shape}, p={p.shape}, r={r.shape}")

    q_traj = np.empty((n, 19), dtype=np.float64)
    pos_err = np.empty((n, 2), dtype=np.float64)
    rot_err = np.empty((n, 2), dtype=np.float64)
    iters = np.empty(n, dtype=np.int32)
    conv = np.empty(n, dtype=bool)

    q_prev = self._q_nom.copy() if q0 is None else np.asarray(q0, dtype=np.float64).copy()
    for k in range(n):
      if k >= 2:
        dt_prev = max(t[k - 1] - t[k - 2], 1e-6)
        dt_curr = t[k] - t[k - 1]
        q_guess = np.clip(
          q_traj[k - 1] + (q_traj[k - 1] - q_traj[k - 2]) * (dt_curr / dt_prev),
          self.q_lo,
          self.q_hi,
        )
      else:
        q_guess = q_prev

      sol = self.solve(
        p[k],
        r[k],
        q_init=q_guess,
        q_prev=q_prev,
      )
      q_traj[k] = sol.q
      pos_err[k] = sol.pos_err_m
      rot_err[k] = sol.rot_err_rad
      iters[k] = sol.iterations
      conv[k] = sol.converged
      q_prev = sol.q

    # Smooth finite-difference joint velocities matching grid timestamps.
    if n >= 2:
      dq_traj = np.gradient(q_traj, t, axis=0, edge_order=2 if n >= 3 else 1)
    else:
      dq_traj = np.zeros_like(q_traj)

    return {
      "q": q_traj,
      "dq": dq_traj,
      "pos_err_m": pos_err,
      "rot_err_rad": rot_err,
      "iters": iters,
      "converged": conv,
    }


class OnlineWholeBodyIKTracker:
  """Causal + short-horizon online IK tracker for 100 Hz RL / 500 Hz PD deployment.

  Consumes only current and short-preview Cartesian flange targets (e.g.
  ``offsets = (0.02, 0.04, 0.08, 0.16) s`` within a 0.3 s horizon), solving
  ``q_ref(t)`` and the preview joints online with zero future leakage beyond
  the preview horizon.
  """

  def __init__(
    self,
    ik: Unit00WholeBodyIK,
    *,
    dt: float = 0.002,
    preview_offsets_s: tuple[float, ...] = (0.02, 0.04, 0.08, 0.16),
  ) -> None:
    self.ik = ik
    self.dt = float(dt)
    self.preview_offsets_s = tuple(float(o) for o in preview_offsets_s)
    self._q_prev = ik._q_nom.copy()
    self._dq_prev = np.zeros(19, dtype=np.float64)
    self._prev_fut_q: np.ndarray | None = None
    self._initialized = False

  def reset(self, q0: np.ndarray | None = None) -> None:
    self._q_prev = (
      self.ik._q_nom.copy()
      if q0 is None
      else np.clip(np.asarray(q0, dtype=np.float64).copy(), self.ik.q_lo, self.ik.q_hi)
    )
    self._dq_prev[:] = 0.0
    self._prev_fut_q = None
    self._initialized = False

  def step(
    self,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    *,
    dt_step: float | None = None,
  ) -> tuple[np.ndarray, np.ndarray, IKSolution]:
    """Solve current 19-DoF joint reference ``(q_ref, dq_ref)`` online."""
    step_dt = self.dt if dt_step is None else float(dt_step)
    if self._initialized:
      q_guess = np.clip(
        self._q_prev + self._dq_prev * step_dt, self.ik.q_lo, self.ik.q_hi
      )
    else:
      q_guess = self._q_prev

    sol = self.ik.solve(target_pos, target_quat, q_init=q_guess, q_prev=self._q_prev)
    if self._initialized and step_dt > 0.0:
      dq_ref = (sol.q - self._q_prev) / step_dt
    else:
      dq_ref = np.zeros(19, dtype=np.float64)
      self._initialized = True
    self._q_prev = sol.q.copy()
    self._dq_prev = dq_ref.copy()
    return sol.q, dq_ref, sol

  def solve_preview(
    self,
    q_now: np.ndarray,
    dq_now: np.ndarray,
    preview_pos: np.ndarray,
    preview_quat: np.ndarray,
    *,
    pos_tol_m: float = 2e-5,
    rot_tol_rad: float = 2e-4,
    step_tol_rad: float = 2e-4,
    max_iters: int = 8,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Solve preview ``(future_q_ref, future_dq_ref)`` at ``preview_offsets_s``.

    Uses receding-horizon warm-starting from the previous step's preview cache
    so all 4 lookahead horizons converge in 1-3 iterations in real time.
    """
    k_num = len(self.preview_offsets_s)
    if preview_pos.shape != (k_num, 2, 3) or preview_quat.shape != (k_num, 2, 4):
      raise ValueError(
        f"Expected preview shapes ({k_num}, 2, 3/4), got {preview_pos.shape}, {preview_quat.shape}"
      )

    fut_q = np.empty((k_num, 19), dtype=np.float64)
    fut_dq = np.empty((k_num, 19), dtype=np.float64)

    t_prev = 0.0
    q_anchor = np.asarray(q_now, dtype=np.float64)
    dq_anchor = np.asarray(dq_now, dtype=np.float64)

    for i, t_off in enumerate(self.preview_offsets_s):
      dt_seg = max(t_off - t_prev, 1e-6)
      if self._prev_fut_q is not None:
        q_guess = self._prev_fut_q[i]
      else:
        q_guess = np.clip(q_anchor + dq_anchor * dt_seg, self.ik.q_lo, self.ik.q_hi)
      sol = self.ik.solve(
        preview_pos[i],
        preview_quat[i],
        q_init=q_guess,
        q_prev=q_anchor,
        pos_tol_m=pos_tol_m,
        rot_tol_rad=rot_tol_rad,
        step_tol_rad=step_tol_rad,
        max_iters=max_iters,
      )
      dq_seg = (sol.q - q_anchor) / dt_seg
      fut_q[i] = sol.q
      fut_dq[i] = dq_seg
      t_prev = t_off
      q_anchor = sol.q
      dq_anchor = dq_seg

    self._prev_fut_q = fut_q.copy()
    return fut_q, fut_dq
