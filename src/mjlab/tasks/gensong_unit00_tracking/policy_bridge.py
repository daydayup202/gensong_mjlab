"""Standalone inference & observation bridge matching Unit00 RL training 1:1."""

from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import BODY_EFFORT_LIMITS
from mjlab.tasks.gensong_unit00_tracking.kinematics import (
  Unit00FlangeKinematics,
  quat_rotvec_error,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
  UNIT00_PD_KD,
  UNIT00_PD_KP,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import DEFAULT_PREVIEW_OFFSETS_S
from mjlab.tasks.gensong_unit00_tracking.mdp.mobile_observations import (
  BASE_ACC_OBS_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.observations import (
  Q_ERR_HISTORY_LEN,
  VEL_OBS_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (
  DEFAULT_WHEEL_SPEC,
  DifferentialWheelSpec,
  compute_wheel_ctrl_np,
)

ACTOR_OBS_DIM: int = (
  19  # joint_pos
  + 19  # joint_vel
  + 19  # q_ref
  + 19  # dq_ref
  + 19 * Q_ERR_HISTORY_LEN  # q_err_history (4 x 19 = 76)
  + 19  # dq_err
  + 19 * len(DEFAULT_PREVIEW_OFFSETS_S)  # future_q_delta (4 x 19 = 76)
  + 19 * len(DEFAULT_PREVIEW_OFFSETS_S)  # future_dq (4 x 19 = 76)
  + 6  # flange_pos_err
  + 6  # flange_rot_err
  + 19  # last_action
)

MOBILE_ACTOR_OBS_DIM: int = (
  ACTOR_OBS_DIM
  + 3  # base_vel_body [vx_b, vy_b, wz_b]
  + 3  # base_acc_body [ax_b, ay_b, alpha_z] * BASE_ACC_OBS_SCALE
  + 2  # base_cmd_curr [vx_cmd, wz_cmd]
  + 2 * len(DEFAULT_PREVIEW_OFFSETS_S)  # future_base_cmd (4 x 2 = 8)
)


class Unit00ActorObsBuilder:
  """Stateful 354-dim actor observation builder matching ManagerBasedRlEnv 1:1."""

  def __init__(
    self,
    model: mujoco.MjModel,
    history_length: int = Q_ERR_HISTORY_LEN,
    num_preview: int = len(DEFAULT_PREVIEW_OFFSETS_S),
  ) -> None:
    self.kinematics = Unit00FlangeKinematics(model, device="cpu", dtype=torch.float32)
    self.history_length = int(history_length)
    self.num_preview = int(num_preview)
    self._q_err_hist = np.zeros((self.history_length, 19), dtype=np.float32)
    self._initialized = False

  def reset(self) -> None:
    self._q_err_hist[:] = 0.0
    self._initialized = False

  def build(
    self,
    q: np.ndarray,
    dq: np.ndarray,
    q_ref: np.ndarray,
    dq_ref: np.ndarray,
    future_q_ref: np.ndarray,
    future_dq_ref: np.ndarray,
    last_action: np.ndarray,
  ) -> np.ndarray:
    """Assemble the exact 354-dim actor observation vector in float32.

    Args:
      q: Current 19-axis joint positions (rad).
      dq: Current 19-axis joint velocities (rad/s).
      q_ref: Current reference joint positions (rad).
      dq_ref: Current reference joint velocities (rad/s).
      future_q_ref: Future reference positions, shape ``(num_preview, 19)``.
      future_dq_ref: Future reference velocities, shape ``(num_preview, 19)``.
      last_action: Previous clipped residual action ``a_{t-1}``, shape ``(19,)``.
    """
    q32 = np.asarray(q, dtype=np.float32)
    dq32 = np.asarray(dq, dtype=np.float32)
    q_ref32 = np.asarray(q_ref, dtype=np.float32)
    dq_ref32 = np.asarray(dq_ref, dtype=np.float32)
    fut_q32 = np.asarray(future_q_ref, dtype=np.float32)
    fut_dq32 = np.asarray(future_dq_ref, dtype=np.float32)
    last_a32 = np.asarray(last_action, dtype=np.float32)

    q_err = q_ref32 - q32
    if not self._initialized:
      # Mirror CircularBuffer backfill on first push after reset.
      self._q_err_hist[:] = q_err[None, :]
      self._initialized = True
    else:
      self._q_err_hist[:-1] = self._q_err_hist[1:]
      self._q_err_hist[-1] = q_err

    dq_err = (dq_ref32 - dq32) * VEL_OBS_SCALE
    future_q_delta = (fut_q32 - q_ref32[None, :]).reshape(-1)
    future_dq = (fut_dq32 * VEL_OBS_SCALE).reshape(-1)

    with torch.no_grad():
      q_batch = torch.from_numpy(np.stack([q32, q_ref32], axis=0))
      fpos, fquat = self.kinematics.forward(q_batch)
      flange_pos_err = (fpos[1] - fpos[0]).reshape(6).numpy()
      flange_rot_err = quat_rotvec_error(fquat[0], fquat[1]).reshape(6).numpy()

    return np.concatenate(
      (
        q32,
        dq32 * VEL_OBS_SCALE,
        q_ref32,
        dq_ref32 * VEL_OBS_SCALE,
        self._q_err_hist.reshape(-1),
        dq_err,
        future_q_delta,
        future_dq,
        flange_pos_err,
        flange_rot_err,
        last_a32,
      ),
      axis=0,
    ).astype(np.float32, copy=False)


class Unit00RslRlPolicy:
  """Deterministic CPU/GPU actor loader for RSL-RL PPO checkpoints."""

  def __init__(
    self,
    checkpoint_path: str | Path,
    activation: str = "elu",
    expected_obs_dim: int = ACTOR_OBS_DIM,
    expected_act_dim: int = 19,
  ) -> None:
    self.checkpoint_path = Path(checkpoint_path)
    if not self.checkpoint_path.is_file():
      raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

    ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
    actor_sd: dict[str, torch.Tensor] = ckpt["actor_state_dict"]
    self.iteration = int(ckpt.get("iter", -1))
    self.activation = activation.lower()

    if "obs_normalizer._mean" in actor_sd and "obs_normalizer._std" in actor_sd:
      self._obs_mean: torch.Tensor | None = (
        actor_sd["obs_normalizer._mean"].squeeze(0).float().contiguous()
      )
      self._obs_std: torch.Tensor | None = (
        actor_sd["obs_normalizer._std"].squeeze(0).float().contiguous()
      )
      self._obs_eps: float = 1e-2
    else:
      self._obs_mean = None
      self._obs_std = None
      self._obs_eps = 1e-2

    layer_indices = sorted(
      {
        int(m.group(1))
        for k in actor_sd
        if (m := re.match(r"^mlp\.(\d+)\.weight$", k)) is not None
      }
    )
    if not layer_indices:
      raise ValueError(f"No mlp.*.weight tensors found in {self.checkpoint_path}")

    self._layers: list[tuple[torch.Tensor, torch.Tensor]] = []
    for idx in layer_indices:
      w = actor_sd[f"mlp.{idx}.weight"].float().contiguous()
      b = actor_sd[f"mlp.{idx}.bias"].float().contiguous()
      self._layers.append((w, b))

    obs_dim = int(self._layers[0][0].shape[1])
    act_dim = int(self._layers[-1][0].shape[0])
    if obs_dim != expected_obs_dim:
      raise ValueError(
        f"Actor input dim mismatch: checkpoint has {obs_dim}, expected {expected_obs_dim}"
      )
    if act_dim != expected_act_dim:
      raise ValueError(
        f"Actor output dim mismatch: checkpoint has {act_dim}, expected {expected_act_dim}"
      )

  @torch.no_grad()
  def act(self, obs: np.ndarray) -> np.ndarray:
    """Run deterministic actor forward pass on a single 1D observation vector."""
    x = torch.as_tensor(obs, dtype=torch.float32)
    if self._obs_mean is not None and self._obs_std is not None:
      x = (x - self._obs_mean) / (self._obs_std + self._obs_eps)
    for i, (w, b) in enumerate(self._layers):
      x = F.linear(x, w, b)
      if i < len(self._layers) - 1:
        if self.activation == "elu":
          x = F.elu(x)
        elif self.activation == "relu":
          x = F.relu(x)
        elif self.activation == "tanh":
          x = torch.tanh(x)
        elif self.activation == "silu":
          x = F.silu(x)
        else:
          raise ValueError(f"Unsupported activation: {self.activation!r}")
    return x.numpy().astype(np.float64, copy=False)


class Unit00NativeController:
  """50/100 Hz residual RL + 500 Hz P2-aligned low-level PD native controller."""

  def __init__(
    self,
    model: mujoco.MjModel,
    policy: Unit00RslRlPolicy | None = None,
    *,
    decimation: int = 10,
    dt: float = 0.002,
    preview_offsets_s: tuple[float, ...] = DEFAULT_PREVIEW_OFFSETS_S,
    kp: tuple[float, ...] = UNIT00_PD_KP,
    kd: tuple[float, ...] = UNIT00_PD_KD,
    residual_scale: tuple[float, ...] = DEFAULT_RESIDUAL_SCALE,
    action_scale_mult: float = 1.0,
    action_clip: float = DEFAULT_ACTION_CLIP,
  ) -> None:
    self.policy = policy
    self.decimation = int(decimation)
    self.dt = float(dt)
    self.preview_steps = tuple(int(round(off / self.dt)) for off in preview_offsets_s)
    self.kp = np.asarray(kp, dtype=np.float64)
    self.kd = np.asarray(kd, dtype=np.float64)
    self.effort_limit = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
    self.residual_scale = np.asarray(residual_scale, dtype=np.float64) * float(
      action_scale_mult
    )
    self.action_clip = float(action_clip)
    self.obs_builder = Unit00ActorObsBuilder(
      model=model,
      history_length=Q_ERR_HISTORY_LEN,
      num_preview=len(preview_offsets_s),
    )
    self._last_action = np.zeros(19, dtype=np.float32)
    self._delta_q = np.zeros(19, dtype=np.float64)

  def reset(self) -> None:
    self.obs_builder.reset()
    self._last_action[:] = 0.0
    self._delta_q[:] = 0.0

  def compute_torque(
    self,
    step_idx: int,
    q: np.ndarray,
    dq: np.ndarray,
    preview_q: np.ndarray,
    preview_dq: np.ndarray,
  ) -> np.ndarray:
    """Compute 500 Hz 19-axis torque, updating RL residual every ``decimation`` steps.

    Args:
      step_idx: Current 500 Hz physics step index (0..8000).
      q: Current 19-axis joint positions (rad).
      dq: Current 19-axis joint velocities (rad/s).
      preview_q: Current + 300 ms reference positions from ``protocol.preview`` (151, 19).
      preview_dq: Current + 300 ms reference velocities from ``protocol.preview`` (151, 19).
    """
    q_ref = preview_q[0]
    dq_ref = preview_dq[0]

    if step_idx % self.decimation == 0:
      max_idx = len(preview_q) - 1
      p_idx = [min(k, max_idx) for k in self.preview_steps]
      obs = self.obs_builder.build(
        q=q,
        dq=dq,
        q_ref=q_ref,
        dq_ref=dq_ref,
        future_q_ref=preview_q[p_idx],
        future_dq_ref=preview_dq[p_idx],
        last_action=self._last_action,
      )
      if self.policy is None:
        raw_act = np.zeros(19, dtype=np.float64)
      else:
        raw_act = self.policy.act(obs)
      clipped = np.clip(raw_act, -self.action_clip, self.action_clip)
      self._last_action = clipped.astype(np.float32)
      self._delta_q = clipped * self.residual_scale

    q_cmd = q_ref + self._delta_q
    tau = self.kp * (q_cmd - q) + self.kd * (dq_ref - dq)
    return np.clip(tau, -self.effort_limit, self.effort_limit)


class Unit00MobileActorObsBuilder:
  """Stateful 370-dim mobile actor obs builder matching ManagerBasedRlEnv 1:1."""

  def __init__(
    self,
    model: mujoco.MjModel,
    history_length: int = Q_ERR_HISTORY_LEN,
    num_preview: int = len(DEFAULT_PREVIEW_OFFSETS_S),
    step_dt: float = 0.01,
  ) -> None:
    self.base_builder = Unit00ActorObsBuilder(
      model=model,
      history_length=history_length,
      num_preview=num_preview,
    )
    self.step_dt = float(step_dt)
    self._prev_base_vel = np.zeros(3, dtype=np.float32)
    self._base_initialized = False

  def reset(self) -> None:
    self.base_builder.reset()
    self._prev_base_vel[:] = 0.0
    self._base_initialized = False

  def build(
    self,
    q: np.ndarray,
    dq: np.ndarray,
    q_ref: np.ndarray,
    dq_ref: np.ndarray,
    future_q_ref: np.ndarray,
    future_dq_ref: np.ndarray,
    last_action: np.ndarray,
    base_vel_body: np.ndarray,
    base_cmd_curr: np.ndarray,
    future_base_cmd: np.ndarray,
    *,
    causal_hold_base_preview: bool = False,
  ) -> np.ndarray:
    """Assemble the exact 370-dim deployable mobile actor observation vector."""
    obs_354 = self.base_builder.build(
      q=q,
      dq=dq,
      q_ref=q_ref,
      dq_ref=dq_ref,
      future_q_ref=future_q_ref,
      future_dq_ref=future_dq_ref,
      last_action=last_action,
    )
    vb32 = np.asarray(base_vel_body, dtype=np.float32).reshape(3)
    if not self._base_initialized:
      acc32 = np.zeros(3, dtype=np.float32)
      self._base_initialized = True
    else:
      acc32 = np.clip((vb32 - self._prev_base_vel) / self.step_dt, -5.0, 5.0)
    self._prev_base_vel[:] = vb32

    cmd32 = np.asarray(base_cmd_curr, dtype=np.float32).reshape(2)
    if causal_hold_base_preview:
      fut_cmd32 = np.broadcast_to(
        cmd32[None, :], (self.base_builder.num_preview, 2)
      ).reshape(-1)
    else:
      fut_cmd32 = np.asarray(future_base_cmd, dtype=np.float32).reshape(-1)

    return np.concatenate(
      (
        obs_354,
        vb32,
        acc32 * BASE_ACC_OBS_SCALE,
        cmd32,
        fut_cmd32,
      ),
      axis=0,
    ).astype(np.float32, copy=False)


class Unit00MobileNativeController:
  """Route 11A native controller: 500 Hz differential wheels + 100 Hz RL 19-axis residual PD."""

  def __init__(
    self,
    model: mujoco.MjModel,
    policy: Unit00RslRlPolicy | None = None,
    *,
    decimation: int = 5,
    dt: float = 0.002,
    preview_offsets_s: tuple[float, ...] = DEFAULT_PREVIEW_OFFSETS_S,
    kp: tuple[float, ...] = UNIT00_PD_KP,
    kd: tuple[float, ...] = UNIT00_PD_KD,
    residual_scale: tuple[float, ...] = DEFAULT_RESIDUAL_SCALE,
    action_scale_mult: float = 1.0,
    action_clip: float = DEFAULT_ACTION_CLIP,
    wheel_spec: DifferentialWheelSpec = DEFAULT_WHEEL_SPEC,
    causal_hold_base_preview: bool = False,
  ) -> None:
    self.policy = policy
    self.decimation = int(decimation)
    self.dt = float(dt)
    self.preview_steps = tuple(int(round(off / self.dt)) for off in preview_offsets_s)
    self.kp = np.asarray(kp, dtype=np.float64)
    self.kd = np.asarray(kd, dtype=np.float64)
    self.effort_limit = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
    self.residual_scale = np.asarray(residual_scale, dtype=np.float64) * float(
      action_scale_mult
    )
    self.action_clip = float(action_clip)
    self.wheel_spec = wheel_spec
    self.causal_hold_base_preview = bool(causal_hold_base_preview)
    self.obs_builder = Unit00MobileActorObsBuilder(
      model=model,
      history_length=Q_ERR_HISTORY_LEN,
      num_preview=len(preview_offsets_s),
      step_dt=self.decimation * self.dt,
    )
    self._last_action = np.zeros(19, dtype=np.float32)
    self._delta_q = np.zeros(19, dtype=np.float64)

  def reset(self) -> None:
    self.obs_builder.reset()
    self._last_action[:] = 0.0
    self._delta_q[:] = 0.0

  def compute_ctrl(
    self,
    step_idx: int,
    q_body: np.ndarray,
    dq_body: np.ndarray,
    wheel_qvel: np.ndarray,
    base_vel_body: np.ndarray,
    preview_q: np.ndarray,
    preview_dq: np.ndarray,
    preview_base_cmd: np.ndarray,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Compute 500 Hz ``(wheel_ctrl[2], body_tau[19])`` under Route 11A.

    Args:
      step_idx: Current 500 Hz physics step index.
      q_body: Current 19-axis joint positions (rad).
      dq_body: Current 19-axis joint velocities (rad/s).
      wheel_qvel: Current 2-axis drive wheel angular velocities (rad/s).
      base_vel_body: Current body-frame planar velocity ``[vx_b, vy_b, wz_b]``.
      preview_q: Current + future 19-axis reference positions, shape ``(H, 19)``.
      preview_dq: Current + future 19-axis reference velocities, shape ``(H, 19)``.
      preview_base_cmd: Current + future ``[vx_cmd, wz_cmd]``, shape ``(H, 2)``.
    """
    q_ref = preview_q[0]
    dq_ref = preview_dq[0]
    base_cmd_now = preview_base_cmd[0]

    if step_idx % self.decimation == 0:
      max_q_idx = len(preview_q) - 1
      max_b_idx = len(preview_base_cmd) - 1
      pq_idx = [min(k, max_q_idx) for k in self.preview_steps]
      pb_idx = [min(k, max_b_idx) for k in self.preview_steps]
      obs = self.obs_builder.build(
        q=q_body,
        dq=dq_body,
        q_ref=q_ref,
        dq_ref=dq_ref,
        future_q_ref=preview_q[pq_idx],
        future_dq_ref=preview_dq[pq_idx],
        last_action=self._last_action,
        base_vel_body=base_vel_body,
        base_cmd_curr=base_cmd_now,
        future_base_cmd=preview_base_cmd[pb_idx],
        causal_hold_base_preview=self.causal_hold_base_preview,
      )
      if self.policy is None:
        raw_act = np.zeros(19, dtype=np.float64)
      else:
        raw_act = self.policy.act(obs)
      clipped = np.clip(raw_act, -self.action_clip, self.action_clip)
      self._last_action = clipped.astype(np.float32)
      self._delta_q = clipped * self.residual_scale

    wheel_ctrl = compute_wheel_ctrl_np(
      vx_cmd=float(base_cmd_now[0]),
      wz_cmd=float(base_cmd_now[1]),
      wheel_qvel=wheel_qvel,
      spec=self.wheel_spec,
    )
    q_cmd = q_ref + self._delta_q
    tau_body = np.clip(
      self.kp * (q_cmd - q_body) + self.kd * (dq_ref - dq_body),
      -self.effort_limit,
      self.effort_limit,
    )
    return wheel_ctrl, tau_body
