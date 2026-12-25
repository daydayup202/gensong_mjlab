"""Real-time 19-DoF whole-body inverse kinematics for Unit-01 V3 dual tool flanges.

Adapts ``Unit00WholeBodyIK`` strictly to Unit-01's calibrated kinematics:
  - Uses ``gensong_unit01_twofinger_id.SCENE_XML`` and ``wrist3_{left,right}_link``;
  - Enforces Unit-01's flipped sagittal balance manifold (``knee + 2 * ankle = 0``,
    ``hip_pitch + ankle + knee = 0``) because ``knee_joint`` has axis ``[0, -1, 0]``
    and range ``[-2.4871, 0.0]``.
"""

from __future__ import annotations

import mujoco as mj
import numpy as np

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
  fix_base_spec,
)
from mjlab.tasks.gensong_unit00_tracking.ik import (
  IKSolution,
  Unit00IKConfig,
  Unit00WholeBodyIK,
  quat_rotvec_error_np,
)

__all__ = [
  "IKSolution",
  "Unit01IKConfig",
  "Unit01WholeBodyIK",
  "quat_rotvec_error_np",
]

Unit01IKConfig = Unit00IKConfig


class Unit01WholeBodyIK(Unit00WholeBodyIK):
  """19-DoF whole-body IK solver for Unit-01 V3 calibrated dual tool flanges."""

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
      self._find_obj(mj.mjtObj.mjOBJ_BODY, "wrist3_left_link"),
      self._find_obj(mj.mjtObj.mjOBJ_BODY, "wrist3_right_link"),
    )

    self._w_metric = np.asarray(self.cfg.metric_weights, dtype=np.float64)
    self._w_metric_inv = 1.0 / np.maximum(self._w_metric, 1e-8)
    self._w_nom = np.asarray(self.cfg.nominal_weights, dtype=np.float64)
    self._w_smooth = np.asarray(self.cfg.smooth_weights, dtype=np.float64)
    self._q_nom = np.clip(
      np.asarray(self.cfg.q_nominal, dtype=np.float64), self.q_lo, self.q_hi
    )

    # Unit-01 sagittal balance linear operator A_sag (2 x 19):
    #   row 0: knee + 2 * ankle = 0
    #   row 1: hip_pitch + ankle + knee = 0
    self._A_sag = np.zeros((2, 19), dtype=np.float64)
    self._A_sag[0, 0] = 2.0
    self._A_sag[0, 1] = 1.0
    self._A_sag[1, 0] = 1.0
    self._A_sag[1, 1] = 1.0
    self._A_sag[1, 2] = 1.0
    self._W_sag = np.array(
      [self.cfg.sagittal_knee_weight, self.cfg.sagittal_hip_weight], dtype=np.float64
    )
    self._H_sag = (self._A_sag.T * self._W_sag[None, :]) @ self._A_sag

    self._jacp_full = np.zeros((3, model.nv), dtype=np.float64)
    self._jacr_full = np.zeros((3, model.nv), dtype=np.float64)
    self._jacp_aux = np.zeros((3, model.nv), dtype=np.float64)
    self._J = np.zeros((12, 19), dtype=np.float64)
    self._I12 = np.eye(12, dtype=np.float64)
    self._I19 = np.eye(19, dtype=np.float64)
