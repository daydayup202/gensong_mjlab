"""Standalone 50 Hz causal RL policy inference wrapper for gensong_handv2.

Loads an ``rsl_rl`` PPO checkpoint trained by ``Mjlab-UpperMimic-Gensong-Handv2``
and runs deterministic pure-NumPy/PyTorch inference (<0.15 ms/step on CPU) with
zero dependency on GPU or ``mjlab`` vec-env wrappers, matching the training
observation vector (91 dims) and residual action formulation 1:1.
"""

from __future__ import annotations

from pathlib import Path
import re

import mujoco
import numpy as np
import torch

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  DEFAULT_Q_HANDV2,
  HANDV2_UPPER_RL_JOINTS,
  HANDV2_UPPER_SAFE_LIMITS,
)
from mjlab.tasks.gensong_handv2_mimic.mdp.actions import _DEFAULT_RESIDUAL_SCALE


def find_latest_handv2_rl_checkpoint(
  logs_root: str | Path = "logs/rsl_rl/gensong_handv2_upper_mimic",
  releases_root: str | Path = "releases",
) -> Path | None:
  """Locate the latest checkpoint under logs_root, falling back to tracked releases/."""

  def _iter_num(p: Path) -> int:
    m = re.search(r"model_(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else -1

  root = Path(logs_root)
  if root.is_dir():
    runs = sorted(
      [p for p in root.iterdir() if p.is_dir()],
      key=lambda p: p.stat().st_mtime,
      reverse=True,
    )
    for run_dir in runs:
      ckpts = list(run_dir.glob("model_*.pt"))
      if not ckpts:
        continue
      ckpts.sort(key=_iter_num, reverse=True)
      return ckpts[0]

  rel_root = Path(releases_root)
  if rel_root.is_dir():
    rel_ckpts = list(rel_root.glob("gensong_handv2_upper_*/model_*.pt"))
    if rel_ckpts:

      def _release_key(p: Path) -> tuple[int, int]:
        vm = re.search(r"_v(\d+)$", p.parent.name)
        return (int(vm.group(1)) if vm else -1, _iter_num(p))

      rel_ckpts.sort(key=_release_key, reverse=True)
      return rel_ckpts[0]
  return None


class Handv2UpperRLController:
  """Deterministic 50 Hz causal 17-DoF residual RL tracker for MuJoCo & real robot."""

  CONTROL_DT: float = 0.02  # 50 Hz (matches timestep=0.005 * decimation=4)
  ACTION_CLIP: float = 1.5

  def __init__(
    self,
    checkpoint_path: str | Path,
    model: mujoco.MjModel,
    residual_scale: tuple[float, ...] = _DEFAULT_RESIDUAL_SCALE,
  ) -> None:
    self.checkpoint_path = Path(checkpoint_path)
    if not self.checkpoint_path.is_file():
      raise FileNotFoundError(f"RL checkpoint not found: {self.checkpoint_path}")

    ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
    actor_sd: dict[str, torch.Tensor] = ckpt["actor_state_dict"]
    self.iteration = int(ckpt.get("iter", -1))

    # Extract EmpiricalNormalization parameters (mean, std, eps)
    self._obs_mean = actor_sd["obs_normalizer._mean"].squeeze(0).numpy().astype(np.float32)
    self._obs_std = actor_sd["obs_normalizer._std"].squeeze(0).numpy().astype(np.float32)
    self._obs_eps = 1e-2

    # Extract MLP Linear layers in exact sequential order (0, 2, 4, 6, ...)
    layer_indices = sorted(
      {
        int(m.group(1))
        for k in actor_sd
        if (m := re.match(r"^mlp\.(\d+)\.weight$", k)) is not None
      }
    )
    self._layers: list[tuple[np.ndarray, np.ndarray]] = []
    for idx in layer_indices:
      w = actor_sd[f"mlp.{idx}.weight"].numpy().astype(np.float32)
      b = actor_sd[f"mlp.{idx}.bias"].numpy().astype(np.float32)
      self._layers.append((w, b))

    # Verify input/output shapes match 91 -> 17
    assert self._layers[0][0].shape[1] == 91, f"Expected 91-dim obs, got {self._layers[0][0].shape}"
    assert self._layers[-1][0].shape[0] == 17, f"Expected 17-dim act, got {self._layers[-1][0].shape}"

    # Precompute MuJoCo qpos/qvel indices & physiological safe limits (intersected with 0.95 hw limits)
    self._qadrs = np.zeros(17, dtype=np.int32)
    self._dadrs = np.zeros(17, dtype=np.int32)
    self._q_lo = np.zeros(17, dtype=np.float32)
    self._q_hi = np.zeros(17, dtype=np.float32)
    for i, jname in enumerate(HANDV2_UPPER_RL_JOINTS):
      jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
      assert jid >= 0, f"Joint {jname} not found in MjModel"
      self._qadrs[i] = int(model.jnt_qposadr[jid])
      self._dadrs[i] = int(model.jnt_dofadr[jid])
      lo, hi = model.jnt_range[jid]
      mid = 0.5 * (lo + hi)
      half = 0.5 * (hi - lo) * 0.95
      q_lo = float(mid - half)
      q_hi = float(mid + half)
      if jname in HANDV2_UPPER_SAFE_LIMITS:
        sf_lo, sf_hi = HANDV2_UPPER_SAFE_LIMITS[jname]
        q_lo = max(q_lo, float(sf_lo))
        q_hi = min(q_hi, float(sf_hi))
      self._q_lo[i] = q_lo
      self._q_hi[i] = q_hi

    self._base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot")
    if self._base_bid < 0:
      self._base_bid = 1

    self._q_default = np.array(
      [DEFAULT_Q_HANDV2[j] for j in HANDV2_UPPER_RL_JOINTS], dtype=np.float32
    )
    self._residual_scale = np.array(residual_scale, dtype=np.float32)

    # Recurrent causal state
    self._q_ref_prev: np.ndarray | None = None
    self._last_action = np.zeros(17, dtype=np.float32)
    self.last_residual_norm = 0.0

  def reset(self) -> None:
    self._q_ref_prev = None
    self._last_action[:] = 0.0
    self.last_residual_norm = 0.0

  def _forward_mlp(self, obs: np.ndarray) -> np.ndarray:
    x = (obs - self._obs_mean) / (self._obs_std + self._obs_eps)
    for i, (w, b) in enumerate(self._layers):
      x = x @ w.T + b
      if i < len(self._layers) - 1:
        # ELU(alpha=1.0)
        x = np.where(x > 0.0, x, np.expm1(np.clip(x, -20.0, 0.0)))
    return x

  def step(
    self,
    data: mujoco.MjData,
    q_ref_upper: np.ndarray,
    dt_ctrl: float = CONTROL_DT,
  ) -> np.ndarray:
    """Compute 17-DoF RL-compensated joint position targets for one 50 Hz control step."""
    q_ref = np.asarray(q_ref_upper, dtype=np.float32)
    q_curr = data.qpos[self._qadrs].astype(np.float32)
    qd_curr = data.qvel[self._dadrs].astype(np.float32)

    if self._q_ref_prev is None:
      qd_ref = np.zeros(17, dtype=np.float32)
    else:
      qd_ref = np.clip((q_ref - self._q_ref_prev) / max(dt_ctrl, 1e-3), -6.0, 6.0)
    self._q_ref_prev = q_ref.copy()

    # Base angular velocity & projected gravity in base body frame (matches mjlab EntityData)
    r_w_b = data.xmat[self._base_bid].reshape(3, 3).astype(np.float32)
    # MuJoCo freejoint qvel[3:6] is angular velocity in body frame already
    base_ang_vel = data.qvel[3:6].astype(np.float32)
    proj_gravity = (r_w_b.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(
      np.float32
    )

    obs = np.concatenate(
      [
        q_ref - q_curr,              # upper_q_err (17)
        qd_ref * 0.2,                # upper_qd_ref (17)
        q_curr - self._q_default,    # upper_q_rel (17)
        qd_curr * 0.2,               # upper_qd (17)
        base_ang_vel,                # base_ang_vel (3)
        proj_gravity,                # projected_gravity (3)
        self._last_action,           # last_action (17)
      ],
      axis=0,
    )

    raw_action = np.clip(self._forward_mlp(obs), -self.ACTION_CLIP, self.ACTION_CLIP)
    self._last_action[:] = raw_action
    residual = raw_action * self._residual_scale
    self.last_residual_norm = float(np.linalg.norm(residual))
    return np.clip(q_ref + residual, self._q_lo, self._q_hi)
