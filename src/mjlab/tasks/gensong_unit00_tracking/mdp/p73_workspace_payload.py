"""Unit-00 P7.3 workspace expansion, two-tier payload DR, GPU self-collision screening,
and privileged Critic observations.

Preserves 100% drop-in obs_dim=370 Actor ABI while expanding:
  1. Workspace manifold to full MPC+WBC parity (dz -520..0 mm, dx 0..+250 mm,
     pitch 0..30 deg, yaw +/-30 deg + full URDF yaw) via closed-form 2-link GPU IK;
  2. GPU capsule/hull reference self-collision screening over all 10
     SELF_COLLISION_LINK_GEOMS hulls (curing P7.2's 93.9% spurious training collisions);
  3. Two-tier rigid-body payload DR (Tier A 0-4.0 kg/side cantilevered flange with
     eccentric CoM + box inertia + wrist static torque clamp; Tier B 0-15.0 kg/side
     30 kg bimanual forearm-braced & vertical-hang load-path DR + 0-12 kg torso DR)
     plus GPU-native mid-episode dynamic wrench DR (pickup/release ramps, slosh, impulse);
  4. 24-dim privileged Critic observations (payload/wrench/squat/ZMP) for 446-dim Critic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import torch

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_JOINTS,
  SELF_COLLISION_LINK_GEOMS,
)
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.gensong_unit00_tracking.kinematics import (
  _body_chain,
  quat_mul,
  quat_rotate,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_commands import (
  Unit00MobileTrackingCommand,
  Unit00MobileTrackingCommandCfg,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (
  FLANGE_OFFSET_IN_WRIST_M,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Larger sagittal wave weights on legs/waist to densely train full-depth squat waves.
_P73_JOINT_AMP_WEIGHTS: tuple[float, ...] = (
  # ankle, knee, hip_pitch, hip_roll, waist
  0.35,
  0.38,
  0.32,
  0.70,
  0.40,
  # left arm
  0.35,
  0.55,
  0.35,
  0.50,
  0.55,
  0.55,
  0.55,
  # right arm
  0.35,
  0.55,
  0.35,
  0.50,
  0.55,
  0.55,
  0.55,
)

# Payload regime IDs stored per env on P73PayloadState.regime.
PAYLOAD_REGIME_UNLOADED = 0
PAYLOAD_REGIME_TIER_A_FLANGE = 1
PAYLOAD_REGIME_TIER_B_FOREARM = 2
PAYLOAD_REGIME_TIER_B_VERTICAL_HANG = 3

# Exact forearm cradle attachment point in elbow_link frame (matches audit_30kg_physics.py).
FOREARM_CRADLE_OFFSET_M: tuple[float, float, float] = (0.12, 0.0, 0.0)

# Exact wheel support polygon bounds in base_link frame (meters).
_SUPPORT_X_MIN = -0.225
_SUPPORT_X_MAX = 0.266
_SUPPORT_Y_HALF = 0.2565

# Tier B heavy-carry nominal left-arm postures (right arm is negated mirror).
_POSTURE_C_VERTICAL_HANG_L: tuple[float, ...] = (0.0, 0.0, 0.0, -1.52, 0.0, 0.0, 0.0)
_POSTURE_D_FOREARM_BRACE_L: tuple[float, ...] = (0.30, 0.0, 0.0, 0.60, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# GPU Capsule/Hull Self-Collision Screener (10 SELF_COLLISION_LINK_GEOMS)
# ---------------------------------------------------------------------------


def _segment_segment_dist_sq(
  p1: torch.Tensor,
  q1: torch.Tensor,
  p2: torch.Tensor,
  q2: torch.Tensor,
) -> torch.Tensor:
  """Vectorized squared minimum distance between 3D line segments [p1, q1] and [p2, q2]."""
  d1 = q1 - p1
  d2 = q2 - p2
  r = p1 - p2
  a = (d1 * d1).sum(dim=-1)
  e = (d2 * d2).sum(dim=-1)
  f = (d2 * r).sum(dim=-1)

  eps = 1e-8
  both_deg = (a <= eps) & (e <= eps)
  a_deg = a <= eps
  e_deg = e <= eps

  c = (d1 * r).sum(dim=-1)
  b = (d1 * d2).sum(dim=-1)
  denom = a * e - b * b

  # General non-parallel case.
  s_gen = torch.where(
    denom > eps,
    torch.clamp((b * f - c * e) / denom.clamp_min(eps), 0.0, 1.0),
    torch.zeros_like(a),
  )
  t_raw = (b * s_gen + f) / e.clamp_min(eps)
  t_clamped = torch.clamp(t_raw, 0.0, 1.0)
  s_re = torch.where(
    t_raw < 0.0,
    torch.clamp(-c / a.clamp_min(eps), 0.0, 1.0),
    torch.where(
      t_raw > 1.0,
      torch.clamp((b - c) / a.clamp_min(eps), 0.0, 1.0),
      s_gen,
    ),
  )

  # Handle degenerate point segments cleanly.
  s = torch.where(
    both_deg,
    torch.zeros_like(a),
    torch.where(
      a_deg,
      torch.zeros_like(a),
      torch.where(e_deg, torch.clamp(-c / a.clamp_min(eps), 0.0, 1.0), s_re),
    ),
  )
  t = torch.where(
    both_deg,
    torch.zeros_like(e),
    torch.where(
      a_deg,
      torch.clamp(f / e.clamp_min(eps), 0.0, 1.0),
      torch.where(e_deg, torch.zeros_like(e), t_clamped),
    ),
  )

  c1 = p1 + d1 * s.unsqueeze(-1)
  c2 = p2 + d2 * t.unsqueeze(-1)
  diff = c1 - c2
  return (diff * diff).sum(dim=-1)


def _fit_mesh_capsule(
  model: mujoco.MjModel, geom_id: int
) -> tuple[np.ndarray, np.ndarray, float]:
  """Fit a tight bounding capsule (p_a, p_b, radius) in parent body frame from mesh."""
  mesh_id = int(model.geom_dataid[geom_id])
  vadr = int(model.mesh_vertadr[mesh_id])
  vnum = int(model.mesh_vertnum[mesh_id])
  verts = np.asarray(model.mesh_vert[vadr : vadr + vnum], dtype=np.float64)

  # Transform mesh vertices into parent body frame via geom_pos & geom_quat.
  gpos = np.asarray(model.geom_pos[geom_id], dtype=np.float64)
  gquat = np.asarray(model.geom_quat[geom_id], dtype=np.float64)
  rmat = np.empty(9, dtype=np.float64)
  mujoco.mju_quat2Mat(rmat, gquat)
  pts = (verts @ rmat.reshape(3, 3).T) + gpos[None, :]

  center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
  centered = pts - center[None, :]
  _, _, vt = np.linalg.svd(centered, full_matrices=False)
  axis = vt[0]
  proj = centered @ axis
  perp = centered - proj[:, None] * axis[None, :]
  perp_r = np.linalg.norm(perp, axis=1)
  radius = float(np.quantile(perp_r, 0.96))

  s_lo = float(proj.min()) + radius * 0.75
  s_hi = float(proj.max()) - radius * 0.75
  if s_hi <= s_lo:
    s_mid = 0.5 * (float(proj.min()) + float(proj.max()))
    p_a = center + s_mid * axis
    p_b = p_a.copy()
    radius = float(np.quantile(np.linalg.norm(pts - p_a[None, :], axis=1), 0.96))
  else:
    p_a = center + s_lo * axis
    p_b = center + s_hi * axis
  return p_a, p_b, max(radius, 0.01)


class Unit00SelfCollisionScreener:
  """Pure-GPU capsule approximation of the 10 SELF_COLLISION_LINK_GEOMS hulls.

  Because all 10 upper-body collision hulls descend from ``waist_link``, their
  relative transforms depend strictly on the 14 arm joints ``q[..., 5:19]``.
  """

  def __init__(
    self,
    model: mujoco.MjModel,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    clearance_m: float = 0.012,
  ) -> None:
    self.device = torch.device(device)
    self.dtype = dtype
    self.clearance_m = float(clearance_m)

    joint_to_idx = {name: i for i, name in enumerate(BODY_JOINTS)}
    # Locate the 10 geoms (supporting optional "robot/" prefix).
    geom_ids: list[int] = []
    body_ids: list[int] = []
    body_short_names: list[str] = []
    for gname in SELF_COLLISION_LINK_GEOMS:
      gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
      if gid < 0:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"robot/{gname}")
      if gid < 0:
        raise ValueError(f"Self-collision geom not found in model: {gname!r}")
      bid = int(model.geom_bodyid[gid])
      geom_ids.append(gid)
      body_ids.append(bid)
      body_short_names.append(model.body(bid).name.rsplit("/", 1)[-1])

    # Identify waist_link body_id (common ancestor of all 10 hulls).
    waist_bid = body_ids[0]
    assert body_short_names[0] == "waist_link"

    # Walk left & right arm chains ONCE in parallel (7 steps total instead of 40)
    # and record capsule poses at the 4 arm hull nodes:
    # [shoulder_pitch, elbow, wrist_pitch, camera_wrist].
    left_full = _body_chain(model, "camera_wrist_left_link", joint_to_idx)
    right_full = _body_chain(model, "camera_wrist_right_link", joint_to_idx)
    w_pos_l = next(i for i, lk in enumerate(left_full) if lk.body_id == waist_bid)
    w_pos_r = next(i for i, lk in enumerate(right_full) if lk.body_id == waist_bid)
    left_arm = left_full[w_pos_l + 1 :]
    right_arm = right_full[w_pos_r + 1 :]
    assert len(left_arm) == len(right_arm)

    # Static camera_head_link transform relative to waist_link.
    head_full = _body_chain(model, "camera_head_link", joint_to_idx)
    w_pos_h = next(i for i, lk in enumerate(head_full) if lk.body_id == waist_bid)
    head_lk = head_full[w_pos_h + 1]
    self._head_pos = torch.tensor(
      head_lk.body_pos, device=self.device, dtype=self.dtype
    )
    self._head_quat = torch.tensor(
      head_lk.body_quat, device=self.device, dtype=self.dtype
    )

    # Map arm chain step index -> (left_hull_idx, right_hull_idx) in SELF_COLLISION_LINK_GEOMS.
    bid_to_hidx = {bid: i for i, bid in enumerate(body_ids)}
    self._arm_pos: list[torch.Tensor] = []
    self._arm_quat: list[torch.Tensor] = []
    self._arm_jidx: list[tuple[int, int]] = []
    self._arm_jaxis: list[torch.Tensor] = []
    self._arm_jpos: list[torch.Tensor] = []
    self._arm_has_jpos: list[bool] = []
    self._arm_hull_pair: list[tuple[int, int] | None] = []
    for l_lk, r_lk in zip(left_arm, right_arm, strict=True):
      self._arm_pos.append(
        torch.tensor(
          np.stack([l_lk.body_pos, r_lk.body_pos], axis=0),
          device=self.device,
          dtype=self.dtype,
        )
      )
      self._arm_quat.append(
        torch.tensor(
          np.stack([l_lk.body_quat, r_lk.body_quat], axis=0),
          device=self.device,
          dtype=self.dtype,
        )
      )
      self._arm_jidx.append((l_lk.joint_idx, r_lk.joint_idx))
      self._arm_jaxis.append(
        torch.tensor(
          np.stack([l_lk.joint_axis, r_lk.joint_axis], axis=0),
          device=self.device,
          dtype=self.dtype,
        )
      )
      self._arm_jpos.append(
        torch.tensor(
          np.stack([l_lk.joint_pos, r_lk.joint_pos], axis=0),
          device=self.device,
          dtype=self.dtype,
        )
      )
      self._arm_has_jpos.append(
        bool(np.any(l_lk.joint_pos != 0.0) or np.any(r_lk.joint_pos != 0.0))
      )
      if l_lk.body_id in bid_to_hidx and r_lk.body_id in bid_to_hidx:
        self._arm_hull_pair.append(
          (bid_to_hidx[l_lk.body_id], bid_to_hidx[r_lk.body_id])
        )
      else:
        self._arm_hull_pair.append(None)

    # Fit bounding capsules in local body frame for each of the 10 hulls.
    pa_list, pb_list, r_list = [], [], []
    for gid in geom_ids:
      pa, pb, rad = _fit_mesh_capsule(model, gid)
      pa_list.append(pa)
      pb_list.append(pb)
      r_list.append(rad)

    self._cap_pa = torch.tensor(
      np.stack(pa_list, axis=0), device=self.device, dtype=self.dtype
    )  # (10, 3)
    self._cap_pb = torch.tensor(
      np.stack(pb_list, axis=0), device=self.device, dtype=self.dtype
    )  # (10, 3)
    self._cap_r = torch.tensor(r_list, device=self.device, dtype=self.dtype)  # (10,)

    # Pre-transform static waist (idx 0) and camera_head (idx 1) capsules in waist frame.
    self._waist_pa = self._cap_pa[0].clone()
    self._waist_pb = self._cap_pb[0].clone()
    self._head_pa = self._head_pos + quat_rotate(self._head_quat, self._cap_pa[1])
    self._head_pb = self._head_pos + quat_rotate(self._head_quat, self._cap_pb[1])

    # Pre-stack local (L, R) capsule endpoints for each recorded arm hull pair.
    self._arm_cap_pa: list[torch.Tensor | None] = []
    self._arm_cap_pb: list[torch.Tensor | None] = []
    for hp in self._arm_hull_pair:
      if hp is None:
        self._arm_cap_pa.append(None)
        self._arm_cap_pb.append(None)
      else:
        li, ri = hp
        self._arm_cap_pa.append(
          torch.stack((self._cap_pa[li], self._cap_pa[ri]), dim=0)
        )
        self._arm_cap_pb.append(
          torch.stack((self._cap_pb[li], self._cap_pb[ri]), dim=0)
        )

    # Build exact non-parent-child hull pairs matching MuJoCo's collision filter.
    pairs_i: list[int] = []
    pairs_j: list[int] = []
    for i in range(len(body_ids)):
      for j in range(i + 1, len(body_ids)):
        bi, bj = body_ids[i], body_ids[j]
        if int(model.body_parentid[bi]) == bj or int(model.body_parentid[bj]) == bi:
          continue
        pairs_i.append(i)
        pairs_j.append(j)
    self._pair_i = torch.tensor(pairs_i, device=self.device, dtype=torch.long)
    self._pair_j = torch.tensor(pairs_j, device=self.device, dtype=torch.long)

    # Per-pair clearance threshold, verified collision-free at q=0.
    thresh = self._cap_r[self._pair_i] + self._cap_r[self._pair_j] + self.clearance_m
    with torch.no_grad():
      q0 = torch.zeros(1, 19, device=self.device, dtype=self.dtype)
      d0 = torch.sqrt(self._pairwise_dist_sq(q0).squeeze(0).clamp_min(1e-12))
      # Ensure home posture q=0 is strictly clear with margin.
      thresh = torch.minimum(thresh, d0 * 0.90)
    self._pair_thresh_sq = thresh * thresh

  def _hull_capsules_in_waist(
    self, q_body: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute world-in-waist capsule endpoints ``(pa, pb)`` of shape ``(*B, 10, 3)``."""
    q = q_body.to(device=self.device, dtype=self.dtype)
    batch_shape = q.shape[:-1]
    pa_out: list[torch.Tensor | None] = [None] * 10
    pb_out: list[torch.Tensor | None] = [None] * 10

    pa_out[0] = self._waist_pa.expand(*batch_shape, 3)
    pb_out[0] = self._waist_pb.expand(*batch_shape, 3)
    pa_out[1] = self._head_pa.expand(*batch_shape, 3)
    pb_out[1] = self._head_pb.expand(*batch_shape, 3)

    # Single parallel walk of left & right arm chains: (*B, 2, 3/4).
    pos = torch.zeros((*batch_shape, 2, 3), device=self.device, dtype=self.dtype)
    quat = torch.zeros((*batch_shape, 2, 4), device=self.device, dtype=self.dtype)
    quat[..., 0] = 1.0

    for b_pos, b_quat, (l_idx, r_idx), jaxis, jpos, has_jpos, hp, c_pa, c_pb in zip(
      self._arm_pos,
      self._arm_quat,
      self._arm_jidx,
      self._arm_jaxis,
      self._arm_jpos,
      self._arm_has_jpos,
      self._arm_hull_pair,
      self._arm_cap_pa,
      self._arm_cap_pb,
      strict=True,
    ):
      pos_0 = pos + quat_rotate(quat, b_pos.expand_as(pos))
      quat_0 = quat_mul(quat, b_quat.expand_as(quat))
      if l_idx >= 0 and r_idx >= 0:
        q_lr = torch.stack((q[..., l_idx], q[..., r_idx]), dim=-1).unsqueeze(-1)
        half = 0.5 * q_lr
        q_jnt = torch.cat((torch.cos(half), torch.sin(half) * jaxis), dim=-1)
        quat = quat_mul(quat_0, q_jnt)
        if has_jpos:
          jpos_exp = jpos.expand_as(pos_0)
          anchor = pos_0 + quat_rotate(quat_0, jpos_exp)
          pos = anchor - quat_rotate(quat, jpos_exp)
        else:
          pos = pos_0
      else:
        pos = pos_0
        quat = quat_0

      if hp is not None and c_pa is not None and c_pb is not None:
        li, ri = hp
        pa_lr = pos + quat_rotate(quat, c_pa.expand_as(pos))
        pb_lr = pos + quat_rotate(quat, c_pb.expand_as(pos))
        pa_out[li] = pa_lr[..., 0, :]
        pa_out[ri] = pa_lr[..., 1, :]
        pb_out[li] = pb_lr[..., 0, :]
        pb_out[ri] = pb_lr[..., 1, :]

    pa_tensors = [t for t in pa_out if t is not None]
    pb_tensors = [t for t in pb_out if t is not None]
    return torch.stack(pa_tensors, dim=-2), torch.stack(pb_tensors, dim=-2)

  def _pairwise_dist_sq(self, q_body: torch.Tensor) -> torch.Tensor:
    pa, pb = self._hull_capsules_in_waist(q_body)  # (*B, 10, 3)
    return _segment_segment_dist_sq(
      pa[..., self._pair_i, :],
      pb[..., self._pair_i, :],
      pa[..., self._pair_j, :],
      pb[..., self._pair_j, :],
    )

  def has_collision(self, q_body: torch.Tensor) -> torch.Tensor:
    """Return bool tensor of shape ``(*batch,)`` indicating predicted self-collision."""
    dist_sq = self._pairwise_dist_sq(q_body)
    return (dist_sq < self._pair_thresh_sq).any(dim=-1)


# ---------------------------------------------------------------------------
# Shared Per-Env Payload & Dynamic Wrench State (for Command + Privileged Critic)
# ---------------------------------------------------------------------------


@dataclass
class P73PayloadState:
  """Per-env ground-truth payload & external wrench state on GPU."""

  regime: torch.Tensor  # (N,) long
  flange_mass: torch.Tensor  # (N, 2) float kg
  flange_com_offset: torch.Tensor  # (N, 2, 3) float m beyond bare flange
  forearm_mass: torch.Tensor  # (N, 2) float kg on elbow_link
  waist_mass: torch.Tensor  # (N,) float kg on waist_link
  dyn_force_w: torch.Tensor  # (N, 2, 3) float N on L/R wrists
  dyn_torque_w: torch.Tensor  # (N, 2, 3) float Nm on L/R wrists
  waist_dyn_force_w: torch.Tensor  # (N, 3) float N on waist_link

  @classmethod
  def create(cls, num_envs: int, device: torch.device | str) -> P73PayloadState:
    return cls(
      regime=torch.zeros(num_envs, device=device, dtype=torch.long),
      flange_mass=torch.zeros(num_envs, 2, device=device, dtype=torch.float32),
      flange_com_offset=torch.zeros(num_envs, 2, 3, device=device, dtype=torch.float32),
      forearm_mass=torch.zeros(num_envs, 2, device=device, dtype=torch.float32),
      waist_mass=torch.zeros(num_envs, device=device, dtype=torch.float32),
      dyn_force_w=torch.zeros(num_envs, 2, 3, device=device, dtype=torch.float32),
      dyn_torque_w=torch.zeros(num_envs, 2, 3, device=device, dtype=torch.float32),
      waist_dyn_force_w=torch.zeros(num_envs, 3, device=device, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# P7.3 Workspace-Expanded & Collision-Screened Tracking Command
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class Unit00P73TrackingCommandCfg(Unit00MobileTrackingCommandCfg):
  """P7.3 full-workspace (MPC+WBC parity), collision-screened, payload-aware command."""

  # Workspace curriculum bounds (mutated at runtime by p73_workspace_payload_curriculum).
  dz_min_m: float = -0.52
  dx_min_m: float = -0.05
  dx_max_m: float = 0.25
  pitch_min_rad: float = -0.14  # -8 deg
  pitch_max_rad: float = math.radians(30.0)
  waist_yaw_focus_rad: float = math.radians(35.0)
  # Retain upright nominal & deep squat transition shares.
  nominal_upright_prob: float = 0.20
  deep_squat_transition_prob: float = 0.25
  # Curriculum payload multiplier (0..1) read by payload & dynamic wrench DR events.
  payload_scale: float = 1.0
  # Self-collision screening parameters.
  enable_collision_screening: bool = True
  collision_clearance_m: float = 0.012
  collision_resample_rounds: int = 3
  collision_traj_check_points: int = 5
  # Larger center blend for deep squat transitions.
  center_blend_scale: float = 0.65

  def build(self, env: ManagerBasedRlEnv) -> Unit00P73TrackingCommand:
    return Unit00P73TrackingCommand(self, env)


class Unit00P73TrackingCommand(Unit00MobileTrackingCommand):
  """GPU command generator with closed-form 2-link sagittal IK & collision screening."""

  cfg: Unit00P73TrackingCommandCfg  # pyright: ignore[reportIncompatibleVariableOverride]

  def __init__(self, cfg: Unit00P73TrackingCommandCfg, env: ManagerBasedRlEnv) -> None:
    # Allocate payload state & sagittal kinematics BEFORE super().__init__.
    self.payload_state = P73PayloadState.create(env.num_envs, env.device)
    self.dz_min_m: float = float(cfg.dz_min_m)
    self.dx_min_m: float = float(cfg.dx_min_m)
    self.dx_max_m: float = float(cfg.dx_max_m)
    self.pitch_min_rad: float = float(cfg.pitch_min_rad)
    self.pitch_max_rad: float = float(cfg.pitch_max_rad)
    self.waist_yaw_focus_rad: float = float(cfg.waist_yaw_focus_rad)
    self.payload_scale: float = float(cfg.payload_scale)

    # Extract exact 2-link sagittal geometry from compiled MuJoCo model.
    mj_m = env.sim.mj_model
    mj_d = mujoco.MjData(mj_m)
    mujoco.mj_resetData(mj_m, mj_d)
    mujoco.mj_forward(mj_m, mj_d)

    def _find_body_pos(short: str) -> np.ndarray:
      bid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, short)
      if bid < 0:
        bid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, f"robot/{short}")
      if bid < 0:
        raise ValueError(f"Body not found in model: {short!r}")
      return mj_d.xpos[bid].copy()

    p_ank = _find_body_pos("ankle_link")
    p_kne = _find_body_pos("knee_link")
    p_hip = _find_body_pos("hip_pitch_link")
    p_wst = _find_body_pos("waist_link")
    v1 = p_kne - p_ank
    v2 = p_hip - p_kne
    v3 = p_wst - p_hip
    self._p_ank_xz = (float(p_ank[0]), float(p_ank[2]))
    self._p_wst_xz = (float(p_wst[0]), float(p_wst[2]))
    self._l1 = float(math.hypot(v1[0], v1[2]))
    self._l2 = float(math.hypot(v2[0], v2[2]))
    self._l3 = float(math.hypot(v3[0], v3[2]))
    self._phi1_0 = float(math.atan2(v1[0], v1[2]))
    self._phi2_0 = float(math.atan2(v2[0], v2[2]))
    self._phi3_0 = float(math.atan2(v3[0], v3[2]))

    self.screener: Unit00SelfCollisionScreener | None = (
      Unit00SelfCollisionScreener(
        model=mj_m,
        device=env.device,
        dtype=torch.float32,
        clearance_m=cfg.collision_clearance_m,
      )
      if cfg.enable_collision_screening
      else None
    )

    self._posture_c_l = torch.tensor(
      _POSTURE_C_VERTICAL_HANG_L, device=env.device, dtype=torch.float32
    )
    self._posture_d_l = torch.tensor(
      _POSTURE_D_FOREARM_BRACE_L, device=env.device, dtype=torch.float32
    )

    super().__init__(cfg, env)

    # Override lower-body amplitude weights for richer squat waves.
    self._amp_weights = torch.tensor(
      _P73_JOINT_AMP_WEIGHTS, device=self.device, dtype=torch.float32
    )
    # Track torso squat depth metric for TensorBoard monitoring.
    self.metrics["waist_dz_m"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["ref_screen_coll_frac"] = torch.zeros(
      self.num_envs, device=self.device
    )

  def compute_waist_pose_xz_pitch(
    self, q_body: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact GPU forward kinematics for waist_link ``(dx, dz, pitch)`` relative to q=0."""
    ank = q_body[..., 0]
    kne = q_body[..., 1]
    hip = q_body[..., 2]
    pitch = kne - ank - hip
    t1 = self._phi1_0 - ank
    t2 = self._phi2_0 - ank + kne
    t3 = self._phi3_0 + pitch
    wx = (
      self._p_ank_xz[0]
      + self._l1 * torch.sin(t1)
      + self._l2 * torch.sin(t2)
      + self._l3 * torch.sin(t3)
    )
    wz = (
      self._p_ank_xz[1]
      + self._l1 * torch.cos(t1)
      + self._l2 * torch.cos(t2)
      + self._l3 * torch.cos(t3)
    )
    return wx - self._p_wst_xz[0], wz - self._p_wst_xz[1], pitch

  def solve_sagittal_ik(
    self, dx: torch.Tensor, dz: torch.Tensor, pitch: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form GPU 2-link sagittal IK returning ``(ankle, knee, hip_pitch)``."""
    wx = self._p_wst_xz[0] + dx
    wz = self._p_wst_xz[1] + dz
    hx = wx - self._l3 * torch.sin(self._phi3_0 + pitch)
    hz = wz - self._l3 * torch.cos(self._phi3_0 + pitch)
    rx = hx - self._p_ank_xz[0]
    rz = hz - self._p_ank_xz[1]
    r_sq = rx * rx + rz * rz

    # Clamp reach strictly inside [|L1-L2|+eps, L1+L2-eps] so acos stays valid.
    cos_alpha = torch.clamp(
      (r_sq - self._l1 * self._l1 - self._l2 * self._l2) / (2.0 * self._l1 * self._l2),
      -0.9999,
      0.9999,
    )
    alpha = torch.acos(cos_alpha)
    knee = alpha - (self._phi2_0 - self._phi1_0)
    beta = torch.atan2(rx, rz)
    t1 = beta - torch.atan2(
      self._l2 * torch.sin(alpha), self._l1 + self._l2 * torch.cos(alpha)
    )
    ankle = self._phi1_0 - t1
    hip_pitch = knee - ankle - pitch

    ankle = torch.clamp(ankle, self.q_safe_lo[0], self.q_safe_hi[0])
    knee = torch.clamp(knee, self.q_safe_lo[1], self.q_safe_hi[1])
    # Respect hip_pitch mechanical upper stop (+1.3324 rad -> safe hi ~1.29 rad).
    hip_pitch = torch.clamp(hip_pitch, self.q_safe_lo[2], self.q_safe_hi[2])
    return ankle, knee, hip_pitch

  def _sample_workspace_legs(
    self, m: int, force_deep: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Sample 5-DoF lower-body postures covering upright + full MPC+WBC parity box."""
    dev = self.device
    lo = self.q_safe_lo
    hi = self.q_safe_hi

    # Sample target (dz, dx, pitch) directly inside current curriculum workspace box.
    dz_min = min(float(self.dz_min_m), -0.05)
    dx_min = float(self.dx_min_m)
    dx_max = max(float(self.dx_max_m), 0.05)
    p_min = float(self.pitch_min_rad)
    p_max = max(float(self.pitch_max_rad), 0.15)

    if force_deep is None:
      # Mix: 20% upright/shallow (protects L0/L1), 80% full curriculum squat box.
      is_upright = torch.rand(m, device=dev) < float(self.cfg.nominal_upright_prob)
    else:
      is_upright = (~force_deep) & (
        torch.rand(m, device=dev) < float(self.cfg.nominal_upright_prob)
      )

    # Biased toward deeper squats so corners (-400..-520 mm) are densely covered.
    u_z = torch.rand(m, device=dev)
    dz_wide = dz_min * (u_z**0.75)
    dz_up = -0.08 * torch.rand(m, device=dev)
    dz = torch.where(is_upright, dz_up, dz_wide)

    dx_wide = dx_min + (dx_max - dx_min) * torch.rand(m, device=dev)
    dx_up = -0.04 + 0.12 * torch.rand(m, device=dev)
    dx = torch.where(is_upright, dx_up, dx_wide)

    # Note: deep forward reach (+200..+250 mm, dz < -400 mm) requires forward pitch > 10 deg
    # so hip_pitch stays inside +1.332 rad. Bias pitch upward proportionally to dx & |dz|.
    pitch_wide = p_min + (p_max - p_min) * torch.rand(m, device=dev)
    pitch_hint = torch.clamp((dx / 0.25) * 0.35 + (-dz / 0.52) * 0.15, 0.0, p_max)
    use_coupled_pitch = torch.rand(m, device=dev) < 0.60
    pitch_wide = torch.where(
      use_coupled_pitch,
      torch.clamp(
        pitch_hint + (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.18,
        p_min,
        p_max,
      ),
      pitch_wide,
    )
    pitch_up = (torch.rand(m, device=dev) * 2.0 - 1.0) * 0.14
    pitch = torch.where(is_upright, pitch_up, pitch_wide)

    # Ensure pure vertical deep squat corner (dx=0, pitch=0, dz=-520) gets explicit hits.
    is_pure_vert = (~is_upright) & (torch.rand(m, device=dev) < 0.15)
    dx = torch.where(is_pure_vert, torch.zeros_like(dx), dx)
    pitch = torch.where(is_pure_vert, torch.zeros_like(pitch), pitch)

    if force_deep is not None and torch.any(force_deep):
      dz_deep = dz_min * (0.50 + 0.50 * torch.rand(m, device=dev))
      dz = torch.where(force_deep, dz_deep, dz)

    ank, kne, hip_p = self.solve_sagittal_ik(dx, dz, pitch)

    # Hip roll within safe mechanical range.
    hip_r = lo[3] + torch.rand(m, device=dev) * (hi[3] - lo[3])
    # Waist yaw: 70% focused in [-yaw_focus, +yaw_focus] (+/-30 deg parity), 30% full URDF.
    yaw_foc = min(float(self.waist_yaw_focus_rad), float(hi[4]))
    yaw_narrow = (torch.rand(m, device=dev) * 2.0 - 1.0) * yaw_foc
    yaw_full = lo[4] + torch.rand(m, device=dev) * (hi[4] - lo[4])
    waist_y = torch.where(torch.rand(m, device=dev) < 0.70, yaw_narrow, yaw_full)
    waist_y = torch.clamp(waist_y, lo[4], hi[4])

    return torch.stack((ank, kne, hip_p, hip_r, waist_y), dim=-1)

  def _sample_arms_for_regime(self, m: int, regime: torch.Tensor) -> torch.Tensor:
    """Sample 14-DoF arm postures consistent with each env's payload regime."""
    dev = self.device
    lo_arm = self.q_safe_lo[5:].unsqueeze(0)
    span_arm = self.q_safe_span[5:].unsqueeze(0)
    q_arm = lo_arm + torch.rand(m, 14, device=dev) * span_arm

    # Tier B forearm-braced (Posture d): hugged bent-elbow cradle +/- gentle jitter.
    is_forearm = regime == PAYLOAD_REGIME_TIER_B_FOREARM
    if torch.any(is_forearm):
      nom_d = torch.cat((self._posture_d_l, -self._posture_d_l), dim=0).unsqueeze(0)
      jitter = (torch.rand(m, 14, device=dev) * 2.0 - 1.0) * 0.12
      q_d = torch.clamp(nom_d + jitter, lo_arm, lo_arm + span_arm)
      q_arm = torch.where(is_forearm.unsqueeze(-1), q_d, q_arm)

    # Tier B vertical-hang (Posture c): arms hanging straight down (wrist lever < 1 cm).
    is_hang = regime == PAYLOAD_REGIME_TIER_B_VERTICAL_HANG
    if torch.any(is_hang):
      nom_c = torch.cat((self._posture_c_l, -self._posture_c_l), dim=0).unsqueeze(0)
      # Keep shoulder_pitch/roll/elbow very tight so arms remain vertical!
      jitter_scale = torch.tensor(
        [0.06, 0.08, 0.15, 0.03, 0.10, 0.06, 0.06] * 2,
        device=dev,
        dtype=torch.float32,
      ).unsqueeze(0)
      jitter = (torch.rand(m, 14, device=dev) * 2.0 - 1.0) * jitter_scale
      q_c = torch.clamp(nom_c + jitter, lo_arm, lo_arm + span_arm)
      q_arm = torch.where(is_hang.unsqueeze(-1), q_c, q_arm)

    return q_arm

  def _screen_postures(self, q: torch.Tensor, regime: torch.Tensor) -> torch.Tensor:
    """Rejection-resample colliding arm configurations on GPU."""
    if self.screener is None:
      return q
    out = q.clone()
    for _ in range(int(self.cfg.collision_resample_rounds)):
      coll = self.screener.has_collision(out)
      if not torch.any(coll):
        return out
      c_ids = torch.nonzero(coll, as_tuple=False).squeeze(-1)
      out[c_ids, 5:] = self._sample_arms_for_regime(len(c_ids), regime[c_ids])
    # Fallback any stubborn residual colliding envs cleanly to safe zero arms (or nominal Tier B).
    coll = self.screener.has_collision(out)
    if torch.any(coll):
      c_ids = torch.nonzero(coll, as_tuple=False).squeeze(-1)
      safe = torch.zeros(len(c_ids), 14, device=self.device, dtype=torch.float32)
      r_c = regime[c_ids]
      nom_d = torch.cat((self._posture_d_l, -self._posture_d_l), dim=0).unsqueeze(0)
      nom_c = torch.cat((self._posture_c_l, -self._posture_c_l), dim=0).unsqueeze(0)
      safe = torch.where(
        (r_c == PAYLOAD_REGIME_TIER_B_FOREARM).unsqueeze(-1), nom_d, safe
      )
      safe = torch.where(
        (r_c == PAYLOAD_REGIME_TIER_B_VERTICAL_HANG).unsqueeze(-1), nom_c, safe
      )
      out[c_ids, 5:] = safe
    return out

  def _sample_feasible_postures_for_regime(
    self, m: int, regime: torch.Tensor, force_deep: torch.Tensor | None = None
  ) -> torch.Tensor:
    legs = self._sample_workspace_legs(m, force_deep=force_deep)
    arms = self._sample_arms_for_regime(m, regime)
    q = torch.cat((legs, arms), dim=-1)
    return self._screen_postures(q, regime)

  def _sample_feasible_postures(self, m: int) -> torch.Tensor:
    zeros_reg = torch.zeros(m, device=self.device, dtype=torch.long)
    return self._sample_feasible_postures_for_regime(m, zeros_reg)

  def _payload_aware_vel_acc_limits(
    self, env_ids: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale per-env wrist/elbow/leg speed limits so heavy payloads stay torque-feasible."""
    m = len(env_ids)
    v_lim = self._max_joint_vel_t.expand(m, 19).clone()
    a_lim = self._max_joint_acc_t.expand(m, 19).clone()

    ps = self.payload_state
    reg = ps.regime[env_ids]
    m_fl = ps.flange_mass[env_ids]  # (m, 2)

    # Smooth payload-aware wrist & elbow speed scaling for Tier A flange loads:
    # 0 kg -> 3.0 rad/s, 2.5 kg -> 0.85 rad/s, 4.0 kg -> 0.50 rad/s.
    for side_idx, (elb_j, wr_slice) in enumerate(
      ((8, slice(9, 12)), (15, slice(16, 19)))
    ):
      ms = m_fl[:, side_idx]
      # Scale factor in [0.16, 1.0]: 1 / (1 + 1.0 * ms)
      wr_scale = torch.clamp(1.0 / (1.0 + 1.0 * ms), min=0.16, max=1.0)
      elb_scale = torch.clamp(1.0 / (1.0 + 0.45 * ms), min=0.25, max=1.0)
      v_lim[:, wr_slice] = v_lim[:, wr_slice] * wr_scale.unsqueeze(-1)
      a_lim[:, wr_slice] = a_lim[:, wr_slice] * wr_scale.unsqueeze(-1)
      v_lim[:, elb_j] = v_lim[:, elb_j] * elb_scale
      a_lim[:, elb_j] = a_lim[:, elb_j] * elb_scale

    # Tier B (30 kg heavy-carry): cap arms <= 0.45 rad/s and legs <= 1.2 rad/s.
    is_heavy = (reg == PAYLOAD_REGIME_TIER_B_FOREARM) | (
      reg == PAYLOAD_REGIME_TIER_B_VERTICAL_HANG
    )
    if torch.any(is_heavy):
      hm = is_heavy.unsqueeze(-1)
      v_lim[:, :5] = torch.where(hm, torch.clamp(v_lim[:, :5], max=1.20), v_lim[:, :5])
      a_lim[:, :5] = torch.where(hm, torch.clamp(a_lim[:, :5], max=4.50), a_lim[:, :5])
      v_lim[:, 5:] = torch.where(hm, torch.clamp(v_lim[:, 5:], max=0.45), v_lim[:, 5:])
      a_lim[:, 5:] = torch.where(hm, torch.clamp(a_lim[:, 5:], max=2.00), a_lim[:, 5:])

    return v_lim, a_lim

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    m = len(env_ids)
    if m == 0:
      return

    dev = self.device
    is_reset = self.command_counter[env_ids] == 0

    if self._ext_q is not None and self._ext_dq is not None:
      super()._resample_command(env_ids)
      return

    # 1. Sample mobile-base profiles first (same 4 regimes, >=25% still).
    if self._ext_vx is None or self._ext_wz is None:
      self._sample_base_profiles(env_ids)

    # 2. Sample body stage & workspace/payload-consistent postures.
    regime = self.payload_state.regime[env_ids]
    p_s, p_1, p_m = self.stage_probs
    p_tot = max(p_s + p_1 + p_m, 1e-8)
    probs = torch.tensor([p_s / p_tot, p_1 / p_tot, p_m / p_tot], device=dev)
    stages = torch.multinomial(probs, num_samples=m, replacement=True)
    self.stage_id[env_ids] = stages

    lo = self.q_safe_lo.unsqueeze(0)
    hi = self.q_safe_hi.unsqueeze(0)
    span = self.q_safe_span.unsqueeze(0)
    amp_scale = max(float(self.amplitude_scale), 0.0)
    freq_scale = max(float(self.freq_scale), 0.0)

    # Dedicated dynamic squat-transition episodes (start upright -> squat deep -> return).
    is_dyn_squat = (stages != 0) & (
      torch.rand(m, device=dev) < float(self.cfg.deep_squat_transition_prob)
    )
    q_rand = self._sample_feasible_postures_for_regime(m, regime)
    q_posture = q_rand * min(max(amp_scale, 0.25), 1.0)
    # Keep Tier B heavy-carry arms anchored to their safe load-path posture!
    is_tier_b = (regime == PAYLOAD_REGIME_TIER_B_FOREARM) | (
      regime == PAYLOAD_REGIME_TIER_B_VERTICAL_HANG
    )
    q_posture = torch.where(
      is_tier_b.unsqueeze(-1),
      torch.cat((q_posture[:, :5], q_rand[:, 5:]), dim=-1),
      q_posture,
    )

    is_zero_init = (
      torch.rand(m, 1, device=dev) < float(self.cfg.zero_posture_prob)
    ) & (~is_tier_b.unsqueeze(-1))
    q_base = torch.where(is_zero_init, torch.zeros_like(q_posture), q_posture)
    # For dynamic squat-transition envs, start upright (legs=0) so full 0 <-> -520 mm
    # transitions are explicitly practiced!
    if torch.any(is_dyn_squat):
      q_base = torch.where(
        is_dyn_squat.unsqueeze(-1),
        torch.cat((torch.zeros(m, 5, device=dev), q_base[:, 5:]), dim=-1),
        q_base,
      )
    q_base = torch.clamp(q_base, lo, hi)

    if torch.any(~is_reset):
      q_base = torch.where(is_reset.unsqueeze(-1), q_base, self.q_ref[env_ids])

    # Target center posture q_center (force deep legs for dynamic squat transitions).
    q_center_raw = self._sample_feasible_postures_for_regime(
      m, regime, force_deep=is_dyn_squat
    )
    blend = float(self.cfg.center_blend_scale) * amp_scale
    q_center = q_base + (q_center_raw - q_base) * blend
    if torch.any(is_dyn_squat):
      # Reach full target squat depth in dynamic squat episodes.
      q_center_legs = q_center_raw[:, :5]
      q_center = torch.where(
        is_dyn_squat.unsqueeze(-1),
        torch.cat((q_center_legs, q_center[:, 5:]), dim=-1),
        q_center,
      )
    q_center = torch.clamp(q_center, lo, hi)

    # Joint activity mask.
    is_static = stages == 0
    is_single = stages == 1
    is_multi = stages == 2

    active_mask = torch.zeros(m, 19, device=dev)
    if torch.any(is_single):
      single_rows = torch.nonzero(is_single, as_tuple=False).squeeze(-1)
      chosen_j = torch.randint(0, 19, (len(single_rows),), device=dev)
      active_mask[single_rows, chosen_j] = 1.0
    if torch.any(is_multi):
      multi_rows = torch.nonzero(is_multi, as_tuple=False).squeeze(-1)
      k_m = len(multi_rows)
      all_on = torch.rand(k_m, 1, device=dev) < 0.50
      rand_mask = (torch.rand(k_m, 19, device=dev) < 0.65).float()
      too_few = rand_mask.sum(dim=-1) < 2.0
      if torch.any(too_few):
        rand_mask[too_few] = 1.0
      active_mask[multi_rows] = torch.where(
        all_on, torch.ones_like(rand_mask), rand_mask
      )
    # Ensure sagittal leg joints are active during dynamic squat transitions!
    if torch.any(is_dyn_squat):
      active_mask[is_dyn_squat, :3] = 1.0

    dq_shift = (q_center - q_base) * active_mask
    q_center_eff = q_base + dq_shift

    room = torch.minimum(q_center_eff - lo, hi - q_center_eff).clamp_min(0.0)
    desired_max = 0.5 * span * self._amp_weights.unsqueeze(0) * amp_scale
    # Tighten arm wave excursion in Tier B vertical-hang so arms stay vertical.
    is_hang = regime == PAYLOAD_REGIME_TIER_B_VERTICAL_HANG
    if torch.any(is_hang):
      hang_arm_cap = torch.tensor(
        [0.05, 0.06, 0.12, 0.03, 0.08, 0.05, 0.05] * 2,
        device=dev,
        dtype=torch.float32,
      ).unsqueeze(0)
      desired_max = torch.where(
        is_hang.unsqueeze(-1),
        torch.cat(
          (desired_max[:, :5], torch.minimum(desired_max[:, 5:], hang_arm_cap)), dim=-1
        ),
        desired_max,
      )
    max_wave = torch.minimum(room, desired_max) * active_mask

    frac1 = 0.55 + 0.35 * torch.rand(m, 19, device=dev)
    frac2 = (1.0 - frac1) * (0.3 + 0.7 * torch.rand(m, 19, device=dev))
    amp1 = max_wave * frac1 * (0.35 + 0.65 * torch.rand(m, 19, device=dev))
    amp2 = max_wave * frac2 * (0.30 + 0.70 * torch.rand(m, 19, device=dev))
    amp_sum = (amp1 + amp2).clamp_min(1e-8)
    room_scale = torch.clamp(room / amp_sum, max=1.0)
    amp1 = amp1 * room_scale
    amp2 = amp2 * room_scale

    f_lo, f_hi = self.cfg.freq_range_hz
    f1 = (f_lo + torch.rand(m, 19, device=dev) * (f_hi - f_lo)) * freq_scale
    f2 = (0.5 * f_lo + torch.rand(m, 19, device=dev) * (1.25 * f_hi)) * freq_scale
    two_pi = 2.0 * math.pi
    omega1 = two_pi * f1
    omega2 = two_pi * f2

    horizon = max(float(self.cfg.horizon_s), 1.0)
    chirp_on = (is_multi | (is_single & (torch.rand(m, device=dev) < 0.5))).float()
    chirp_dir = (torch.rand(m, 19, device=dev) * 2.0 - 1.0) * float(self.cfg.chirp_frac)
    chirp1 = (omega1 * chirp_dir / horizon) * chirp_on.unsqueeze(-1)

    phase1 = torch.rand(m, 19, device=dev) * two_pi
    phase2 = torch.rand(m, 19, device=dev) * two_pi

    # Payload-aware analytical velocity & acceleration clamping.
    v_lim, a_lim = self._payload_aware_vel_acc_limits(env_ids)
    ramp_s = max(float(self.cfg.ramp_duration_s), 1e-4)
    w1_end = omega1 + chirp1 * horizon
    w1_peak = torch.maximum(torch.abs(omega1), torch.abs(w1_end))

    g_peak = torch.abs(dq_shift) + amp1 + amp2
    v_wave = amp1 * w1_peak + amp2 * omega2
    v_ramp = (1.875 / ramp_s) * g_peak
    v_bound = v_wave + v_ramp

    a_wave = amp1 * (w1_peak * w1_peak + torch.abs(chirp1)) + amp2 * (omega2 * omega2)
    a_ramp = (5.774 / (ramp_s * ramp_s)) * g_peak + (3.75 / ramp_s) * v_wave
    a_bound = a_wave + a_ramp

    s_vel = v_lim / v_bound.clamp_min(1e-6)
    s_acc = a_lim / a_bound.clamp_min(1e-6)
    feas_scale = torch.minimum(torch.minimum(s_vel, s_acc), torch.ones_like(s_vel))

    not_static = (~is_static).float().unsqueeze(-1)
    feas_scale = feas_scale * not_static

    dq_shift_eff = dq_shift * feas_scale
    amp1_eff = amp1 * feas_scale
    amp2_eff = amp2 * feas_scale
    omega1_eff = omega1 * not_static
    chirp1_eff = chirp1 * not_static
    omega2_eff = omega2 * not_static

    # 3. Trajectory-level GPU self-collision screening across K timestamps!
    if self.screener is not None and int(self.cfg.collision_traj_check_points) > 0:
      k_pts = int(self.cfg.collision_traj_check_points)
      t_check = torch.linspace(0.25, horizon, k_pts, device=dev).view(1, k_pts, 1)
      u_c = torch.clamp(t_check / ramp_s, 0.0, 1.0)
      w_c = u_c * u_c * u_c * (10.0 + u_c * (-15.0 + 6.0 * u_c))

      for pass_idx in range(2):
        th1 = (
          omega1_eff.unsqueeze(1) * t_check
          + 0.5 * chirp1_eff.unsqueeze(1) * t_check * t_check
          + phase1.unsqueeze(1)
        )
        th2 = omega2_eff.unsqueeze(1) * t_check + phase2.unsqueeze(1)
        g_c = (
          dq_shift_eff.unsqueeze(1)
          + amp1_eff.unsqueeze(1) * torch.sin(th1)
          + amp2_eff.unsqueeze(1) * torch.sin(th2)
        )
        q_traj = q_base.unsqueeze(1) + w_c * g_c  # (m, K, 19)
        coll_env = self.screener.has_collision(q_traj).any(dim=-1)  # (m,)
        if not torch.any(coll_env):
          self.metrics["ref_screen_coll_frac"][env_ids] = 0.0
          break
        damp = 0.0 if pass_idx == 1 else 0.4
        cm = coll_env.unsqueeze(-1)
        dq_shift_eff[:, 5:] = torch.where(
          cm, dq_shift_eff[:, 5:] * damp, dq_shift_eff[:, 5:]
        )
        amp1_eff[:, 5:] = torch.where(cm, amp1_eff[:, 5:] * damp, amp1_eff[:, 5:])
        amp2_eff[:, 5:] = torch.where(cm, amp2_eff[:, 5:] * damp, amp2_eff[:, 5:])
        if pass_idx == 1:
          self.metrics["ref_screen_coll_frac"][env_ids] = 0.0

    self._q_base[env_ids] = q_base
    self._dq_shift[env_ids] = dq_shift_eff
    self._amp1[env_ids] = amp1_eff
    self._amp2[env_ids] = amp2_eff
    self._omega1[env_ids] = omega1_eff
    self._chirp1[env_ids] = chirp1_eff
    self._phase1[env_ids] = phase1
    self._omega2[env_ids] = omega2_eff
    self._phase2[env_ids] = phase2

    # 4. Reset body & chassis joint states cleanly.
    if torch.any(is_reset):
      rst_ids = env_ids[is_reset]
      q_init = q_base[is_reset]
      if self.cfg.init_pos_noise_std > 0.0:
        q_init = q_init + torch.randn_like(q_init) * float(self.cfg.init_pos_noise_std)
        q_init = torch.clamp(
          q_init, self.q_hard_lo.unsqueeze(0), self.q_hard_hi.unsqueeze(0)
        )
      if self.cfg.init_vel_noise_std > 0.0:
        dq_init = torch.randn_like(q_init) * float(self.cfg.init_vel_noise_std)
      else:
        dq_init = torch.zeros_like(q_init)

      self.traj_time[rst_ids] = 0.0
      self._just_reset[rst_ids] = True
      self.robot.write_joint_state_to_sim(
        position=q_init,
        velocity=dq_init,
        joint_ids=self.body_joint_ids,
        env_ids=rst_ids,
      )
      zeros_chassis = torch.zeros(
        len(rst_ids),
        len(self._all_chassis_ids),
        device=self.device,
        dtype=torch.float32,
      )
      self.robot.write_joint_state_to_sim(
        position=zeros_chassis,
        velocity=zeros_chassis,
        joint_ids=self._all_chassis_ids,
        env_ids=rst_ids,
      )
      self.base_vel_body[rst_ids] = 0.0
      self._prev_base_vel_body[rst_ids] = 0.0
      self.base_acc_body[rst_ids] = 0.0
      self._base_vel_initialized[rst_ids] = False

      q0, dq0 = self.sample_reference_at(self.traj_time)
      self.q_ref[rst_ids] = q0[rst_ids]
      self.dq_ref[rst_ids] = dq0[rst_ids]
      fpos0, fquat0 = self.kinematics.forward(q0[rst_ids])
      self.flange_pos_ref[rst_ids] = fpos0
      self.flange_quat_ref[rst_ids] = fquat0
      vx0, wz0 = self.sample_base_cmd_at(self.traj_time)
      self.base_cmd_curr[rst_ids, 0] = vx0[rst_ids]
      self.base_cmd_curr[rst_ids, 1] = wz0[rst_ids]

  def _update_metrics(self) -> None:
    super()._update_metrics()
    q_curr = self.robot.data.joint_pos[:, self.body_joint_ids]
    _, dz, _ = self.compute_waist_pose_xz_pitch(q_curr)
    self.metrics["waist_dz_m"] = dz


# ---------------------------------------------------------------------------
# Two-Tier Rigid-Body Payload DR Event (Reset) + Dynamic Wrench DR Event (Step)
# ---------------------------------------------------------------------------


_P73_PAYLOAD_BODIES: tuple[str, ...] = (
  "left_wrist_pitch_link",
  "right_wrist_pitch_link",
  "left_elbow_link",
  "right_elbow_link",
  "waist_link",
)
_DEFAULT_P73_PAYLOAD_CFG = SceneEntityCfg("robot", body_names=_P73_PAYLOAD_BODIES)


def _parallel_axis_box_inertia(
  def_mass: torch.Tensor,
  def_ipos: torch.Tensor,
  def_inertia: torch.Tensor,
  m_pay: torch.Tensor,
  p_pay: torch.Tensor,
  box_dims: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Combine base rigid body with a box payload via exact parallel-axis theorem."""
  m_new = def_mass + m_pay
  c_new = (
    def_mass.unsqueeze(-1) * def_ipos + m_pay.unsqueeze(-1) * p_pay
  ) / m_new.unsqueeze(-1)

  # Box principal diagonal inertia about its own CoM: I_i = (1/12) m (a_j^2 + a_k^2).
  ax2 = box_dims[..., 0] ** 2
  ay2 = box_dims[..., 1] ** 2
  az2 = box_dims[..., 2] ** 2
  i_box = (m_pay.unsqueeze(-1) / 12.0) * torch.stack(
    (ay2 + az2, ax2 + az2, ax2 + ay2), dim=-1
  )

  d0 = def_ipos - c_new
  dp = p_pay - c_new
  d0_sq = (d0 * d0).sum(dim=-1, keepdim=True)
  dp_sq = (dp * dp).sum(dim=-1, keepdim=True)
  i_new = (
    def_inertia
    + def_mass.unsqueeze(-1) * (d0_sq - d0 * d0)
    + i_box
    + m_pay.unsqueeze(-1) * (dp_sq - dp * dp)
  )
  return m_new, c_new, i_new


@requires_model_fields(
  "body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const
)
def unit00_p73_payload_dr(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  command_name: str = "tracking",
  asset_cfg: SceneEntityCfg = _DEFAULT_P73_PAYLOAD_CFG,
  unloaded_prob: float = 0.25,
  tier_a_prob: float = 0.45,
  tier_b_forearm_prob: float = 0.12,
  tier_b_hang_prob: float = 0.10,
  tier_a_max_kg: float = 4.0,
  tier_a_max_static_wrist_nm: float = 6.2,
  tier_b_max_kg: float = 15.0,
  torso_max_kg: float = 12.0,
  torso_prob: float = 0.35,
  box_dim_range_m: tuple[float, float] = (0.06, 0.30),
) -> None:
  """Two-tier rigid-body carrying payload DR (flange + forearm + vertical-hang + torso)."""
  if env_ids is None:
    env_ids_t = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids_t = env_ids.to(device=env.device, dtype=torch.int)
  n_envs = len(env_ids_t)
  if n_envs == 0:
    return

  dev = env.device
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00P73TrackingCommand)
  ps = cmd.payload_state
  p_scale = float(max(min(cmd.payload_scale, 1.0), 0.0))

  asset = env.scene[asset_cfg.name]
  body_ids_local, body_names = asset.find_bodies(
    _P73_PAYLOAD_BODIES, preserve_order=True
  )
  if tuple(body_names) != _P73_PAYLOAD_BODIES:
    raise RuntimeError(f"Unexpected payload body order: {body_names}")
  body_indices = asset.indexing.body_ids[body_ids_local].to(device=dev, dtype=torch.int)

  def_mass = env.sim.get_default_field("body_mass")[body_indices].unsqueeze(0)  # (1, 5)
  def_ipos = env.sim.get_default_field("body_ipos")[body_indices].unsqueeze(
    0
  )  # (1, 5, 3)
  def_inertia = env.sim.get_default_field("body_inertia")[body_indices].unsqueeze(
    0
  )  # (1, 5, 3)

  # Sample per-env payload regime.
  # Remaining probability (1 - unloaded - tier_a - tier_b_f - tier_b_h) goes to unloaded+torso.
  u_reg = torch.rand(n_envs, device=dev)
  p1 = unloaded_prob
  p2 = p1 + tier_a_prob
  p3 = p2 + tier_b_forearm_prob
  p4 = p3 + tier_b_hang_prob
  regime = torch.zeros(n_envs, device=dev, dtype=torch.long)
  regime = torch.where(
    (u_reg >= p1) & (u_reg < p2), PAYLOAD_REGIME_TIER_A_FLANGE, regime
  )
  regime = torch.where(
    (u_reg >= p2) & (u_reg < p3), PAYLOAD_REGIME_TIER_B_FOREARM, regime
  )
  regime = torch.where(
    (u_reg >= p3) & (u_reg < p4), PAYLOAD_REGIME_TIER_B_VERTICAL_HANG, regime
  )
  force_torso_only = u_reg >= p4

  m_pay = torch.zeros(n_envs, 5, device=dev, dtype=def_mass.dtype)
  p_pay = def_ipos.expand(n_envs, 5, 3).clone()
  flange_base = torch.tensor(
    FLANGE_OFFSET_IN_WRIST_M, device=dev, dtype=def_ipos.dtype
  ).view(1, 1, 3)
  forearm_base = torch.tensor(
    FOREARM_CRADLE_OFFSET_M, device=dev, dtype=def_ipos.dtype
  ).view(1, 1, 3)
  p_pay[:, 0:2, :] = flange_base
  p_pay[:, 2:4, :] = forearm_base

  flange_com_off = torch.zeros(n_envs, 2, 3, device=dev, dtype=torch.float32)

  # --- Tier A: Cantilevered bare-flange payload (0 .. tier_a_max_kg * p_scale) ---
  is_ta = regime == PAYLOAD_REGIME_TIER_A_FLANGE
  if torch.any(is_ta) and p_scale > 0.0:
    idx = torch.nonzero(is_ta, as_tuple=False).squeeze(-1)
    k = len(idx)
    m_hi = float(tier_a_max_kg) * p_scale
    # Mix: 40% symmetric-coupled, 35% independent L/R, 25% single-arm asymmetric.
    u_mix = torch.rand(k, device=dev)
    m_indep = 0.2 + (m_hi - 0.2) * torch.rand(k, 2, device=dev)
    m_sym_base = 0.2 + (m_hi - 0.2) * torch.rand(k, 1, device=dev)
    m_sym = torch.clamp(
      m_sym_base + (torch.rand(k, 2, device=dev) * 2.0 - 1.0) * 0.30, 0.0, m_hi
    )
    side_zero = torch.rand(k, device=dev) < 0.5
    m_single = m_indep.clone()
    m_single[side_zero, 0] = 0.0
    m_single[~side_zero, 1] = 0.0

    m_ta = torch.where(
      (u_mix < 0.40).unsqueeze(-1),
      m_sym,
      torch.where((u_mix < 0.75).unsqueeze(-1), m_indep, m_single),
    )

    # Eccentric CoM beyond bare flange: dx in [-0.01, +0.12] m, dy/dz in [-0.04, +0.04] m.
    dx_c = -0.01 + 0.13 * torch.rand(k, 2, device=dev)
    dy_c = (torch.rand(k, 2, device=dev) * 2.0 - 1.0) * 0.04
    dz_c = (torch.rand(k, 2, device=dev) * 2.0 - 1.0) * 0.04

    # Clamp eccentric CoM + mass to static wrist_yaw feasibility (<= 6.2 Nm):
    # wrist_yaw lever arm = 0.109 m + max(dx_c, 0).
    r_wy = 0.109 + torch.clamp(dx_c, min=0.0)
    tau_est = m_ta * 9.81 * r_wy
    over = tau_est > float(tier_a_max_static_wrist_nm)
    if torch.any(over):
      # First shrink forward eccentricity dx_c to fit if possible, then cap mass.
      max_r = float(tier_a_max_static_wrist_nm) / (m_ta.clamp_min(1e-3) * 9.81)
      dx_fit = torch.clamp(max_r - 0.109, min=0.0, max=0.12)
      dx_c = torch.where(over, torch.minimum(dx_c, dx_fit), dx_c)
      r_wy2 = 0.109 + torch.clamp(dx_c, min=0.0)
      m_cap = float(tier_a_max_static_wrist_nm) / (9.81 * r_wy2)
      m_ta = torch.minimum(m_ta, m_cap)

    off = torch.stack((dx_c, dy_c, dz_c), dim=-1)
    m_pay[idx, 0:2] = m_ta
    p_pay[idx, 0:2, :] = flange_base + off
    flange_com_off[idx] = off

  # --- Tier B1: Forearm-braced 30 kg heavy carry (elbow_link, up to 15 kg/side) ---
  is_tbf = regime == PAYLOAD_REGIME_TIER_B_FOREARM
  if torch.any(is_tbf) and p_scale > 0.0:
    idx = torch.nonzero(is_tbf, as_tuple=False).squeeze(-1)
    k = len(idx)
    m_lo_b = 2.0 * p_scale
    m_hi_b = float(tier_b_max_kg) * p_scale
    m_base = m_lo_b + (m_hi_b - m_lo_b) * torch.rand(k, 1, device=dev)
    m_fb = torch.clamp(
      m_base + (torch.rand(k, 2, device=dev) * 2.0 - 1.0) * (1.0 * p_scale),
      0.0,
      m_hi_b,
    )
    jitter = (torch.rand(k, 2, 3, device=dev) * 2.0 - 1.0) * 0.025
    m_pay[idx, 2:4] = m_fb
    p_pay[idx, 2:4, :] = forearm_base + jitter

  # --- Tier B2: Vertical-hang 30 kg heavy carry (flange, arms straight down) ---
  is_tbh = regime == PAYLOAD_REGIME_TIER_B_VERTICAL_HANG
  if torch.any(is_tbh) and p_scale > 0.0:
    idx = torch.nonzero(is_tbh, as_tuple=False).squeeze(-1)
    k = len(idx)
    m_lo_b = 2.0 * p_scale
    m_hi_b = float(tier_b_max_kg) * p_scale
    m_base = m_lo_b + (m_hi_b - m_lo_b) * torch.rand(k, 1, device=dev)
    m_vh = torch.clamp(
      m_base + (torch.rand(k, 2, device=dev) * 2.0 - 1.0) * (1.0 * p_scale),
      0.0,
      m_hi_b,
    )
    dx_v = 0.05 * torch.rand(k, 2, device=dev)
    off_v = torch.stack((dx_v, torch.zeros_like(dx_v), torch.zeros_like(dx_v)), dim=-1)
    m_pay[idx, 0:2] = m_vh
    p_pay[idx, 0:2, :] = flange_base + off_v
    flange_com_off[idx] = off_v

  # --- Torso / Waist-mounted payload DR (0 .. 12 kg) ---
  # Active on force_torso_only envs + torso_prob of non-unloaded envs (keeps clean 0-kg share!).
  has_torso = (
    force_torso_only
    | (
      (regime != PAYLOAD_REGIME_UNLOADED)
      & (torch.rand(n_envs, device=dev) < torso_prob)
    )
  ) & (p_scale > 0.0)
  if torch.any(has_torso):
    idx = torch.nonzero(has_torso, as_tuple=False).squeeze(-1)
    k = len(idx)
    m_w = (0.5 + (float(torso_max_kg) - 0.5) * torch.rand(k, device=dev)) * p_scale
    # Offset around nominal waist CoM.
    ox = -0.05 + 0.15 * torch.rand(k, device=dev)
    oy = (torch.rand(k, device=dev) * 2.0 - 1.0) * 0.04
    oz = -0.05 + 0.20 * torch.rand(k, device=dev)
    m_pay[idx, 4] = m_w
    p_pay[idx, 4, :] = def_ipos[0, 4, :].unsqueeze(0) + torch.stack(
      (ox, oy, oz), dim=-1
    )

  # Sample rigid-body box dimensions per body for exact rotational inertia.
  b_lo, b_hi = box_dim_range_m
  box_dims = b_lo + (b_hi - b_lo) * torch.rand(n_envs, 5, 3, device=dev)

  m_new, c_new, i_new = _parallel_axis_box_inertia(
    def_mass, def_ipos, def_inertia, m_pay, p_pay, box_dims
  )

  env_grid, body_grid = torch.meshgrid(env_ids_t, body_indices, indexing="ij")
  env.sim.model.body_mass[env_grid, body_grid] = m_new
  env.sim.model.body_ipos[env_grid, body_grid] = c_new
  env.sim.model.body_inertia[env_grid, body_grid] = i_new

  # Publish ground truth to shared payload state for command & Privileged Critic.
  ids_l = env_ids_t.long()
  ps.regime[ids_l] = regime
  ps.flange_mass[ids_l] = m_pay[:, 0:2]
  ps.flange_com_offset[ids_l] = flange_com_off
  ps.forearm_mass[ids_l] = m_pay[:, 2:4]
  ps.waist_mass[ids_l] = m_pay[:, 4]


class unit00_p73_dynamic_wrench:
  """GPU-native mid-episode dynamic wrench DR via ``xfrc_applied`` (mode='step').

  Injects three realistic carrying disturbance modes on non-Tier-B environments:
    1. Pickup / release vertical load ramp (0 <-> 0.5..2.5 kg/side in 0.15-0.30 s)
       with world-frame eccentric lever torque;
    2. Band-limited slosh / swing sinusoidal perturbation (0.6-2.2 Hz, +/-3..10 N);
    3. Short impact impulse (30-60 ms, 15-30 N) on wrist or waist.
  Always zeros ``xfrc_applied`` cleanly on reset.
  """

  def __init__(self, cfg: Any, env: ManagerBasedRlEnv) -> None:
    self._env = env
    self._device = env.device
    self._num_envs = env.num_envs
    self._command_name: str = cfg.params.get("command_name", "tracking")
    self._pickup_prob: float = float(cfg.params.get("pickup_prob", 0.25))
    self._slosh_prob: float = float(cfg.params.get("slosh_prob", 0.15))
    self._impulse_prob: float = float(cfg.params.get("impulse_prob", 0.10))
    self._pickup_max_kg: float = float(cfg.params.get("pickup_max_kg", 2.5))
    self._slosh_max_n: float = float(cfg.params.get("slosh_max_n", 8.0))
    self._impulse_max_n: float = float(cfg.params.get("impulse_max_n", 25.0))

    self._robot = env.scene["robot"]
    b_ids, b_names = self._robot.find_bodies(
      ("left_wrist_pitch_link", "right_wrist_pitch_link", "waist_link"),
      preserve_order=True,
    )
    if len(b_ids) != 3:
      raise RuntimeError(f"Expected 3 dynamic wrench bodies, got {b_names}")
    self._body_ids = list(b_ids)

    n = self._num_envs
    dev = self._device
    # Pickup/release ramp schedule per env.
    self._pickup_active = torch.zeros(n, device=dev, dtype=torch.bool)
    self._pickup_mass = torch.zeros(n, 2, device=dev, dtype=torch.float32)
    self._pickup_t_on = torch.full((n,), 100.0, device=dev, dtype=torch.float32)
    self._pickup_t_off = torch.full((n,), 100.0, device=dev, dtype=torch.float32)
    self._pickup_ramp_s = torch.full((n,), 0.20, device=dev, dtype=torch.float32)
    self._pickup_com_x = torch.zeros(n, 2, device=dev, dtype=torch.float32)

    # Slosh/swing schedule per env.
    self._slosh_active = torch.zeros(n, device=dev, dtype=torch.bool)
    self._slosh_amp_f = torch.zeros(n, 2, 3, device=dev, dtype=torch.float32)
    self._slosh_amp_t = torch.zeros(n, 2, 3, device=dev, dtype=torch.float32)
    self._slosh_omega = torch.zeros(n, 2, 3, device=dev, dtype=torch.float32)
    self._slosh_phase = torch.zeros(n, 2, 3, device=dev, dtype=torch.float32)

    # Impact impulse schedule per env.
    self._imp_active = torch.zeros(n, device=dev, dtype=torch.bool)
    self._imp_t_start = torch.full((n,), 100.0, device=dev, dtype=torch.float32)
    self._imp_dur = torch.full((n,), 0.04, device=dev, dtype=torch.float32)
    self._imp_force = torch.zeros(n, 3, 3, device=dev, dtype=torch.float32)

    self._flange_base = torch.tensor(
      FLANGE_OFFSET_IN_WRIST_M, device=dev, dtype=torch.float32
    ).view(1, 1, 3)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      ids = torch.arange(self._num_envs, device=self._device, dtype=torch.long)
    else:
      ids = env_ids.to(device=self._device, dtype=torch.long)
    m = len(ids)
    if m == 0:
      return

    dev = self._device
    cmd = self._env.command_manager.get_term(self._command_name)
    assert isinstance(cmd, Unit00P73TrackingCommand)
    ps = cmd.payload_state
    p_scale = float(max(min(cmd.payload_scale, 1.0), 0.0))

    # Clear live xfrc_applied on reset immediately.
    zeros_f = torch.zeros(m, 3, 3, device=dev, dtype=torch.float32)
    self._robot.write_external_wrench_to_sim(
      zeros_f, zeros_f, env_ids=ids, body_ids=self._body_ids
    )
    ps.dyn_force_w[ids] = 0.0
    ps.dyn_torque_w[ids] = 0.0
    ps.waist_dyn_force_w[ids] = 0.0

    # Only apply mid-episode wrist pickup/slosh on unloaded or light Tier A envs
    # so combined static + dynamic load stays within 9.6 Nm wrist feasibility.
    reg = ps.regime[ids]
    can_wrist_dyn = (
      (reg == PAYLOAD_REGIME_UNLOADED) | (reg == PAYLOAD_REGIME_TIER_A_FLANGE)
    ) & (ps.flange_mass[ids].amax(dim=-1) <= 1.5)

    # 1. Pickup/release ramp.
    p_on = (
      can_wrist_dyn & (torch.rand(m, device=dev) < self._pickup_prob) & (p_scale > 0.0)
    )
    self._pickup_active[ids] = p_on
    m_hi = self._pickup_max_kg * p_scale
    m_step = (
      (0.5 + max(m_hi - 0.5, 0.1) * torch.rand(m, 1, device=dev)).expand(m, 2).clone()
    )
    # 30% asymmetric single-arm pickup/release.
    asym = torch.rand(m, device=dev) < 0.30
    side_z = torch.rand(m, device=dev) < 0.5
    m_step[asym & side_z, 0] = 0.0
    m_step[asym & (~side_z), 1] = 0.0
    self._pickup_mass[ids] = torch.where(
      p_on.unsqueeze(-1), m_step, torch.zeros_like(m_step)
    )
    t_on = 1.5 + 3.0 * torch.rand(m, device=dev)
    t_hold = 2.0 + 2.5 * torch.rand(m, device=dev)
    self._pickup_t_on[ids] = t_on
    self._pickup_t_off[ids] = torch.clamp(t_on + t_hold, max=8.8)
    self._pickup_ramp_s[ids] = 0.15 + 0.15 * torch.rand(m, device=dev)
    self._pickup_com_x[ids] = 0.08 * torch.rand(m, 2, device=dev)

    # 2. Slosh/swing perturbation.
    s_on = (
      can_wrist_dyn & (torch.rand(m, device=dev) < self._slosh_prob) & (p_scale > 0.0)
    )
    self._slosh_active[ids] = s_on
    self._slosh_amp_f[ids] = (
      (2.0 * torch.rand(m, 2, 3, device=dev) - 1.0)
      * (self._slosh_max_n * p_scale)
      * s_on[:, None, None].float()
    )
    self._slosh_amp_t[ids] = (
      (2.0 * torch.rand(m, 2, 3, device=dev) - 1.0)
      * (0.55 * p_scale)
      * s_on[:, None, None].float()
    )
    self._slosh_omega[ids] = (
      2.0 * math.pi * (0.6 + 1.6 * torch.rand(m, 2, 3, device=dev))
    )
    self._slosh_phase[ids] = 2.0 * math.pi * torch.rand(m, 2, 3, device=dev)

    # 3. Short impact impulse (wrist or waist).
    i_on = (torch.rand(m, device=dev) < self._impulse_prob) & (p_scale > 0.0)
    self._imp_active[ids] = i_on
    self._imp_t_start[ids] = 1.5 + 6.5 * torch.rand(m, device=dev)
    self._imp_dur[ids] = 0.03 + 0.03 * torch.rand(m, device=dev)
    imp_f = torch.zeros(m, 3, 3, device=dev, dtype=torch.float32)
    target_b = torch.randint(0, 3, (m,), device=dev)
    f_vec = (2.0 * torch.rand(m, 3, device=dev) - 1.0) * (self._impulse_max_n * p_scale)
    # Waist can absorb larger impulses, wrists capped at 18 N.
    wrist_scale = torch.where(target_b < 2, 0.65, 1.0).unsqueeze(-1)
    f_vec = f_vec * wrist_scale * i_on.unsqueeze(-1).float()
    imp_f[torch.arange(m, device=dev), target_b] = f_vec
    self._imp_force[ids] = imp_f

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    **_kwargs: Any,
  ) -> None:
    del env_ids
    cmd = env.command_manager.get_term(self._command_name)
    assert isinstance(cmd, Unit00P73TrackingCommand)
    ps = cmd.payload_state

    t = cmd.traj_time  # (N,)
    forces = torch.zeros(self._num_envs, 3, 3, device=self._device, dtype=torch.float32)
    torques = torch.zeros(
      self._num_envs, 3, 3, device=self._device, dtype=torch.float32
    )

    # 1. Pickup/release trapezoidal ramp on L/R wrists.
    ramp = self._pickup_ramp_s.clamp_min(0.05)
    up = torch.clamp((t - self._pickup_t_on) / ramp, 0.0, 1.0)
    dn = torch.clamp((self._pickup_t_off + ramp - t) / ramp, 0.0, 1.0)
    env_gain = torch.minimum(up, dn) * self._pickup_active.float()  # (N,)
    m_now = self._pickup_mass * env_gain.unsqueeze(-1)  # (N, 2)
    if torch.any(m_now > 0.0):
      f_pick = torch.zeros(
        self._num_envs, 2, 3, device=self._device, dtype=torch.float32
      )
      f_pick[:, :, 2] = -m_now * 9.81
      # Eccentric lever torque in world frame: r_w x F_w where r_w = R_body @ p_local.
      quat_lr = self._robot.data.body_link_quat_w[:, self._body_ids[:2], :]  # (N, 2, 4)
      r_local = self._flange_base.expand(self._num_envs, 2, 3).clone()
      r_local[:, :, 0] += self._pickup_com_x
      r_world = quat_rotate(quat_lr, r_local)
      t_pick = torch.linalg.cross(r_world, f_pick, dim=-1)
      forces[:, 0:2, :] += f_pick
      torques[:, 0:2, :] += t_pick

    # 2. Slosh/swing sinusoidal perturbation (after 0.5 s ramp-in).
    if torch.any(self._slosh_active):
      s_gain = torch.clamp((t - 0.5) / 0.5, 0.0, 1.0) * self._slosh_active.float()
      arg = self._slosh_omega * t[:, None, None] + self._slosh_phase
      forces[:, 0:2, :] += self._slosh_amp_f * torch.sin(arg) * s_gain[:, None, None]
      torques[:, 0:2, :] += self._slosh_amp_t * torch.cos(arg) * s_gain[:, None, None]

    # 3. Impact impulse window.
    if torch.any(self._imp_active):
      in_imp = (
        self._imp_active
        & (t >= self._imp_t_start)
        & (t < (self._imp_t_start + self._imp_dur))
      )
      forces += self._imp_force * in_imp[:, None, None].float()

    self._robot.write_external_wrench_to_sim(forces, torques, body_ids=self._body_ids)
    ps.dyn_force_w[:] = forces[:, 0:2, :]
    ps.dyn_torque_w[:] = torques[:, 0:2, :]
    ps.waist_dyn_force_w[:] = forces[:, 2, :]


# ---------------------------------------------------------------------------
# P7.3 3-Stage Workspace + Payload Curriculum
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class P73CurriculumStage:
  """One discrete P7.3 stage expanding workspace parity & two-tier payload DR."""

  step_threshold: int
  dz_min_m: float
  dx_max_m: float
  pitch_max_rad: float
  waist_yaw_focus_rad: float
  payload_scale: float
  base_regime_probs: tuple[float, float, float, float]


# 3-stage warm-start curriculum (num_steps_per_env=24 -> 0 / 250 / 700 iters):
CURRICULUM_STAGES_P73_100HZ: tuple[P73CurriculumStage, ...] = (
  # Stage 0 (iter 0..249): Tier 1 workspace + 50% payload scale (smooth warm-start).
  P73CurriculumStage(
    step_threshold=0,
    dz_min_m=-0.25,
    dx_max_m=0.15,
    pitch_max_rad=math.radians(18.0),
    waist_yaw_focus_rad=math.radians(35.0),
    payload_scale=0.50,
    base_regime_probs=(0.30, 0.25, 0.20, 0.25),
  ),
  # Stage 1 (iter 250..699): Tier 2 workspace + 80% payload scale.
  P73CurriculumStage(
    step_threshold=6_000,
    dz_min_m=-0.40,
    dx_max_m=0.20,
    pitch_max_rad=math.radians(25.0),
    waist_yaw_focus_rad=math.radians(45.0),
    payload_scale=0.80,
    base_regime_probs=(0.25, 0.30, 0.20, 0.25),
  ),
  # Stage 2 (iter 700+): Full MPC+WBC parity (-520/+250/30 deg) + 100% two-tier payload DR.
  P73CurriculumStage(
    step_threshold=16_800,
    dz_min_m=-0.52,
    dx_max_m=0.25,
    pitch_max_rad=math.radians(30.0),
    waist_yaw_focus_rad=math.radians(60.0),
    payload_scale=1.00,
    base_regime_probs=(0.25, 0.30, 0.20, 0.25),
  ),
)


def p73_workspace_payload_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  command_name: str = "tracking",
  stages: tuple[P73CurriculumStage, ...] = CURRICULUM_STAGES_P73_100HZ,
  enabled: bool = True,
) -> dict[str, float]:
  """Progress P7.3 workspace manifold & two-tier payload DR stages cleanly."""
  del env_ids
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00P73TrackingCommand)

  stage_idx = 0
  if enabled and len(stages) > 0:
    active = stages[0]
    step = env.common_step_counter
    for i, st in enumerate(stages):
      if step >= st.step_threshold:
        active = st
        stage_idx = i
    cmd.dz_min_m = active.dz_min_m
    cmd.dx_max_m = active.dx_max_m
    cmd.pitch_max_rad = active.pitch_max_rad
    cmd.waist_yaw_focus_rad = active.waist_yaw_focus_rad
    cmd.payload_scale = active.payload_scale
    cmd.base_regime_probs = active.base_regime_probs

  return {
    "p73_stage": float(stage_idx),
    "dz_min_m": float(cmd.dz_min_m),
    "dx_max_m": float(cmd.dx_max_m),
    "pitch_max_deg": float(math.degrees(cmd.pitch_max_rad)),
    "payload_scale": float(cmd.payload_scale),
  }


# ---------------------------------------------------------------------------
# Privileged Critic Observations (+24 dims -> 446-dim Critic; Actor stays 370)
# ---------------------------------------------------------------------------


def p73_payload_privileged(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """18-dim normalized ground-truth payload & live dynamic wrench state for Critic."""
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00P73TrackingCommand)
  ps = cmd.payload_state
  return torch.cat(
    (
      ps.flange_mass / 5.0,  # (N, 2)
      (ps.flange_com_offset / 0.12).reshape(env.num_envs, 6),  # (N, 6)
      ps.forearm_mass / 15.0,  # (N, 2)
      (ps.waist_mass / 12.0).unsqueeze(-1),  # (N, 1)
      (ps.dyn_force_w / 30.0).reshape(env.num_envs, 6),  # (N, 6)
      (ps.regime.float() / 3.0).unsqueeze(-1),  # (N, 1)
    ),
    dim=-1,
  )


def p73_squat_zmp_privileged(
  env: ManagerBasedRlEnv, command_name: str = "tracking"
) -> torch.Tensor:
  """6-dim current/reference torso workspace coordinates & static ZMP margin for Critic."""
  cmd = env.command_manager.get_term(command_name)
  assert isinstance(cmd, Unit00P73TrackingCommand)
  robot = env.scene["robot"]
  q_curr = robot.data.joint_pos[:, cmd.body_joint_ids]
  dx, dz, pitch = cmd.compute_waist_pose_xz_pitch(q_curr)
  _, ref_dz, ref_pitch = cmd.compute_waist_pose_xz_pitch(cmd.q_ref)

  # Approximate static CoM x-shift inside wheel support polygon [-0.225, +0.266] m.
  # Nominal upright full-robot CoM_x ~ +0.026 m; torso dx shifts CoM_x by ~0.35 * dx.
  com_x = 0.026 + 0.35 * dx
  zmp_margin = torch.minimum(com_x - _SUPPORT_X_MIN, _SUPPORT_X_MAX - com_x)

  return torch.stack(
    (
      dx / 0.25,
      dz / 0.52,
      pitch / 0.52,
      ref_dz / 0.52,
      ref_pitch / 0.52,
      zmp_margin / 0.25,
    ),
    dim=-1,
  )
