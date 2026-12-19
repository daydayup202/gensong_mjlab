"""Pure-PyTorch batched GPU forward kinematics for Unit00 V2.2 dual bare flanges."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BASE_JOINTS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
  fix_base_spec,
)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
  """Multiply quaternions in (w, x, y, z) convention with arbitrary batch dims."""
  w1, x1, y1, z1 = q1.unbind(dim=-1)
  w2, x2, y2, z2 = q2.unbind(dim=-1)
  return torch.stack(
    (
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ),
    dim=-1,
  )


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
  """Quaternion conjugate in (w, x, y, z) convention."""
  w, x, y, z = q.unbind(dim=-1)
  return torch.stack((w, -x, -y, -z), dim=-1)


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  """Rotate 3D vector ``v`` by unit quaternion ``q`` in (w, x, y, z) convention."""
  w = q[..., 0:1]
  xyz = q[..., 1:4]
  t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
  return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


def quat_rotvec_error(q_actual: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
  """Compute geodesic rotation-vector error ``log(R_target @ R_actual^T)``.

  Returns a 3D axis-angle vector in world/base frame whose Euclidean norm equals
  the exact geodesic rotation angle in ``[0, pi]``. Smooth and finite at zero.
  """
  q_err = quat_mul(q_target, quat_conjugate(q_actual))
  # Canonicalize hemisphere so w >= 0 (shortest arc).
  sign = torch.where(q_err[..., 0:1] < 0.0, -1.0, 1.0)
  q_err = q_err * sign
  w = q_err[..., 0].clamp(-1.0, 1.0)
  vec = q_err[..., 1:4]
  vec_norm = torch.linalg.norm(vec, dim=-1)
  # For small angles sin(theta/2) ~ theta/2 -> 2*atan2(s, w)/s ~ 2/w ~ 2.
  angle = 2.0 * torch.atan2(vec_norm, w)
  safe_scale = torch.where(
    vec_norm > 1e-6,
    angle / vec_norm.clamp_min(1e-6),
    torch.full_like(vec_norm, 2.0),
  )
  return vec * safe_scale.unsqueeze(-1)


def quat_geodesic_angle(q_actual: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
  """Exact geodesic rotation angle in ``[0, pi]`` between two unit quaternions."""
  q_err = quat_mul(q_target, quat_conjugate(q_actual))
  w = torch.abs(q_err[..., 0]).clamp(-1.0, 1.0)
  vec_norm = torch.linalg.norm(q_err[..., 1:4], dim=-1)
  return 2.0 * torch.atan2(vec_norm, w)


@dataclass(frozen=True)
class _LinkTransform:
  """Static body transform + optional single hinge joint relative to parent body."""

  body_id: int
  body_pos: np.ndarray  # (3,)
  body_quat: np.ndarray  # (4,) wxyz
  joint_idx: int  # index in BODY_JOINTS, or -1 if fixed
  joint_axis: np.ndarray  # (3,) unit axis in body frame
  joint_pos: np.ndarray  # (3,) anchor in body frame


def _body_chain(
  model: mujoco.MjModel, target_body: str, joint_to_idx: dict[str, int]
) -> list[_LinkTransform]:
  """Trace body chain from worldbody (exclusive) down to ``target_body``."""
  bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_body)
  if bid < 0:
    # Handle prefixed body names (e.g., "robot/left_tool_flange" in mjlab Scene).
    matches = [
      i
      for i in range(model.nbody)
      if (model.body(i).name == target_body)
      or model.body(i).name.endswith(f"/{target_body}")
    ]
    if len(matches) != 1:
      raise ValueError(
        f"Expected unique body matching {target_body!r}, found {len(matches)}"
      )
    bid = matches[0]

  chain_ids: list[int] = []
  cur = bid
  while cur > 0:
    chain_ids.append(cur)
    cur = int(model.body_parentid[cur])
  chain_ids.reverse()

  links: list[_LinkTransform] = []
  for b in chain_ids:
    jnum = int(model.body_jntnum[b])
    if jnum == 0:
      joint_idx = -1
      jaxis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
      jpos = np.zeros(3, dtype=np.float64)
    elif jnum == 1:
      jid = int(model.body_jntadr[b])
      if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError(
          f"Body {model.body(b).name!r} has non-hinge joint {model.joint(jid).name!r}; "
          "Unit00FlangeKinematics requires fixed_base=True."
        )
      raw_jname = model.joint(jid).name
      short_jname = raw_jname.split("/")[-1]
      if short_jname not in joint_to_idx:
        raise ValueError(f"Unexpected joint {raw_jname!r} on flange chain")
      joint_idx = joint_to_idx[short_jname]
      jaxis = np.asarray(model.jnt_axis[jid], dtype=np.float64)
      jaxis = jaxis / np.linalg.norm(jaxis)
      jpos = np.asarray(model.jnt_pos[jid], dtype=np.float64)
      qpos0 = float(model.qpos0[model.jnt_qposadr[jid]])
      if abs(qpos0) > 1e-12:
        raise ValueError(f"Non-zero qpos0 ({qpos0}) on joint {raw_jname!r}")
    else:
      # Support mobile-base models whose base_link carries the 3 planar base joints
      # (base_x, base_y, base_yaw): treat base_link as the local FK root frame so
      # forward(q_body) returns exact base_link-frame dual-flange poses.
      jadr = int(model.body_jntadr[b])
      body_jnames = tuple(
        model.joint(jadr + k).name.split("/")[-1] for k in range(jnum)
      )
      if set(body_jnames) == set(BASE_JOINTS):
        links.append(
          _LinkTransform(
            body_id=b,
            body_pos=np.zeros(3, dtype=np.float64),
            body_quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            joint_idx=-1,
            joint_axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            joint_pos=np.zeros(3, dtype=np.float64),
          )
        )
        continue
      raise ValueError(
        f"Body {model.body(b).name!r} has {jnum} joints ({body_jnames}); "
        "expected 0, 1 hinge body joint, or the 3 planar BASE_JOINTS."
      )

    bquat = np.asarray(model.body_quat[b], dtype=np.float64)
    bquat = bquat / np.linalg.norm(bquat)
    links.append(
      _LinkTransform(
        body_id=b,
        body_pos=np.asarray(model.body_pos[b], dtype=np.float64),
        body_quat=bquat,
        joint_idx=joint_idx,
        joint_axis=jaxis,
        joint_pos=jpos,
      )
    )
  return links


class Unit00FlangeKinematics:
  """Batched pure-PyTorch forward kinematics for Unit00 left & right tool flanges.

  Extracts exact link transforms and joint axes directly from a compiled fixed-base
  MuJoCo model. Computes the shared torso chain once, then evaluates both arm chains
  in parallel with zero CPU round-trips.
  """

  def __init__(
    self,
    model: mujoco.MjModel,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
  ) -> None:
    self.device = torch.device(device)
    self.dtype = dtype
    joint_to_idx = {name: i for i, name in enumerate(BODY_JOINTS)}
    left_chain = _body_chain(model, FLANGES[0], joint_to_idx)
    right_chain = _body_chain(model, FLANGES[1], joint_to_idx)

    # Split into shared torso prefix and equal-length left/right arm branches.
    prefix_len = 0
    while (
      prefix_len < min(len(left_chain), len(right_chain))
      and left_chain[prefix_len].body_id == right_chain[prefix_len].body_id
    ):
      prefix_len += 1

    torso = left_chain[:prefix_len]
    left_branch = left_chain[prefix_len:]
    right_branch = right_chain[prefix_len:]
    if len(left_branch) != len(right_branch):
      raise ValueError(
        f"Asymmetric arm chain lengths: left={len(left_branch)}, right={len(right_branch)}"
      )

    # Store torso transforms as pre-allocated tensors on target device.
    self._torso_pos = [
      torch.tensor(lk.body_pos, device=self.device, dtype=self.dtype) for lk in torso
    ]
    self._torso_quat = [
      torch.tensor(lk.body_quat, device=self.device, dtype=self.dtype) for lk in torso
    ]
    self._torso_jidx = [lk.joint_idx for lk in torso]
    self._torso_jaxis = [
      torch.tensor(lk.joint_axis, device=self.device, dtype=self.dtype) for lk in torso
    ]
    self._torso_jpos = [
      torch.tensor(lk.joint_pos, device=self.device, dtype=self.dtype) for lk in torso
    ]
    self._torso_has_jpos = [bool(np.any(lk.joint_pos != 0.0)) for lk in torso]

    # Stack left & right arm steps along dim 0 -> shape (2, 3) / (2, 4).
    self._arm_pos: list[torch.Tensor] = []
    self._arm_quat: list[torch.Tensor] = []
    self._arm_jidx: list[tuple[int, int]] = []
    self._arm_jaxis: list[torch.Tensor] = []
    self._arm_jpos: list[torch.Tensor] = []
    self._arm_has_jpos: list[bool] = []
    for l_lk, r_lk in zip(left_branch, right_branch, strict=True):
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

  @classmethod
  def from_unit00_xml(
    cls,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
  ) -> Unit00FlangeKinematics:
    """Compile the fixed-base Unit00 V2.2 XML and build the FK solver."""
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    fix_base_spec(spec)
    model = spec.compile()
    return cls(model=model, device=device, dtype=dtype)

  def forward(self, q_body: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute world/base poses of ``(left_tool_flange, right_tool_flange)``.

    Args:
      q_body: Joint positions in ``BODY_JOINTS`` order, shape ``(*batch, 19)``.

    Returns:
      ``(pos, quat)`` where ``pos`` has shape ``(*batch, 2, 3)`` (meters) and
      ``quat`` has shape ``(*batch, 2, 4)`` in ``(w, x, y, z)`` unit convention.
    """
    if q_body.shape[-1] != 19:
      raise ValueError(f"Expected last dim 19, got {q_body.shape}")
    q = q_body.to(device=self.device, dtype=self.dtype)
    batch_shape = q.shape[:-1]

    pos = torch.zeros((*batch_shape, 3), device=self.device, dtype=self.dtype)
    quat = torch.zeros((*batch_shape, 4), device=self.device, dtype=self.dtype)
    quat[..., 0] = 1.0

    # Shared torso chain.
    for b_pos, b_quat, jidx, jaxis, jpos, has_jpos in zip(
      self._torso_pos,
      self._torso_quat,
      self._torso_jidx,
      self._torso_jaxis,
      self._torso_jpos,
      self._torso_has_jpos,
      strict=True,
    ):
      pos_0 = pos + quat_rotate(quat, b_pos.expand_as(pos))
      quat_0 = quat_mul(quat, b_quat.expand_as(quat))
      if jidx >= 0:
        half = 0.5 * q[..., jidx : jidx + 1]
        c = torch.cos(half)
        s = torch.sin(half)
        q_jnt = torch.cat((c, s * jaxis), dim=-1)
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

    # Branch into both arms simultaneously: (*batch, 2, 3/4).
    pos = pos.unsqueeze(-2).expand(*batch_shape, 2, 3)
    quat = quat.unsqueeze(-2).expand(*batch_shape, 2, 4)

    for b_pos, b_quat, (l_idx, r_idx), jaxis, jpos, has_jpos in zip(
      self._arm_pos,
      self._arm_quat,
      self._arm_jidx,
      self._arm_jaxis,
      self._arm_jpos,
      self._arm_has_jpos,
      strict=True,
    ):
      pos_0 = pos + quat_rotate(quat, b_pos.expand_as(pos))
      quat_0 = quat_mul(quat, b_quat.expand_as(quat))
      if l_idx >= 0 and r_idx >= 0:
        q_lr = torch.stack((q[..., l_idx], q[..., r_idx]), dim=-1).unsqueeze(-1)
        half = 0.5 * q_lr
        c = torch.cos(half)
        s = torch.sin(half)
        q_jnt = torch.cat((c, s * jaxis), dim=-1)
        quat = quat_mul(quat_0, q_jnt)
        if has_jpos:
          jpos_exp = jpos.expand_as(pos_0)
          anchor = pos_0 + quat_rotate(quat_0, jpos_exp)
          pos = anchor - quat_rotate(quat, jpos_exp)
        else:
          pos = pos_0
      elif l_idx < 0 and r_idx < 0:
        pos = pos_0
        quat = quat_0
      else:
        raise RuntimeError(f"Mismatched joint presence on arm pair: {(l_idx, r_idx)}")

    quat = quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp_min(1e-12)
    return pos, quat
