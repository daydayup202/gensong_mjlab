"""Export self-contained Unit00 100 Hz Actor ONNX + deployment metadata & ORT verification.

Bundles:
  1. ``EmpiricalNormalization`` (``(obs - mean) / (std + 1e-2)``);
  2. ``(512, 256, 128)`` ELU MLP policy network;
  3. Hard action clipping ``clamp(a, -action_clip, +action_clip)``;
into a single self-contained ``.onnx`` file (no external weights file), then verifies
numerical equivalence against PyTorch on >= 1000 random + real-trajectory samples
(``max_abs_err < 1e-5``) and benchmarks single-thread CPU ``onnxruntime`` latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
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
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (
  REAL_UNIT00_DQ_MAX,
  REAL_UNIT00_HOLD_KD,
  REAL_UNIT00_HOLD_KP,
  REAL_UNIT00_KD_MAX,
  REAL_UNIT00_KP_MAX,
  REAL_UNIT00_PT_TAU_MAX,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
  MOBILE_ACTOR_OBS_DIM,
  Unit00RslRlPolicy,
)
from mjlab.tasks.gensong_unit00_tracking.safety_guard import (
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  UNIT00_JOINT_Q_MAX,
  UNIT00_JOINT_Q_MIN,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (
  DEFAULT_WHEEL_SPEC,
)


def build_mobile_obs_layout() -> list[dict[str, Any]]:
  """Return exact 370-dim deployable observation layout (name, slice, scale, source)."""
  terms = [
    ("joint_pos", 19, 1.0, "19-axis encoder q (rad)"),
    ("joint_vel", 19, VEL_OBS_SCALE, "19-axis encoder dq * 0.2 (rad/s)"),
    ("q_ref", 19, 1.0, "19-axis reference q_ref(t) (rad)"),
    ("dq_ref", 19, VEL_OBS_SCALE, "19-axis reference dq_ref(t) * 0.2 (rad/s)"),
    (
      "q_err_history",
      19 * Q_ERR_HISTORY_LEN,
      1.0,
      "4-step history of (q_ref - q), oldest->newest (rad)",
    ),
    ("dq_err", 19, VEL_OBS_SCALE, "(dq_ref - dq) * 0.2 (rad/s)"),
    (
      "future_q_delta",
      19 * len(DEFAULT_PREVIEW_OFFSETS_S),
      1.0,
      f"q_ref(t+dt_k)-q_ref(t) at {list(DEFAULT_PREVIEW_OFFSETS_S)} s (rad)",
    ),
    (
      "future_dq",
      19 * len(DEFAULT_PREVIEW_OFFSETS_S),
      VEL_OBS_SCALE,
      f"dq_ref(t+dt_k)*0.2 at {list(DEFAULT_PREVIEW_OFFSETS_S)} s (rad/s)",
    ),
    ("flange_pos_err", 6, 1.0, "FK(q_ref)-FK(q) dual bare-flange pos [L_xyz, R_xyz] (m)"),
    ("flange_rot_err", 6, 1.0, "geodesic rotvec error [L_rv, R_rv] (rad)"),
    ("last_action", 19, 1.0, "previous clipped residual action a_{t-1} in [-2, 2]"),
    ("base_vel_body", 3, 1.0, "body-frame planar velocity [vx_b, vy_b, wz_b] (m/s, rad/s)"),
    (
      "base_acc_body",
      3,
      BASE_ACC_OBS_SCALE,
      "body-frame planar acceleration [ax_b, ay_b, alpha_z] * 0.25",
    ),
    ("base_cmd_curr", 2, 1.0, "current chassis command [vx_cmd, wz_cmd]"),
    (
      "future_base_cmd",
      2 * len(DEFAULT_PREVIEW_OFFSETS_S),
      1.0,
      f"future chassis command at {list(DEFAULT_PREVIEW_OFFSETS_S)} s",
    ),
  ]
  layout: list[dict[str, Any]] = []
  idx = 0
  for name, dim, scale, desc in terms:
    layout.append(
      {
        "name": name,
        "start": idx,
        "end": idx + dim,
        "dim": dim,
        "scale": float(scale),
        "description": desc,
      }
    )
    idx += dim
  assert idx == MOBILE_ACTOR_OBS_DIM, f"Layout dim {idx} != {MOBILE_ACTOR_OBS_DIM}"
  return layout


class Unit00DeployActor(nn.Module):
  """Self-contained deployable actor: EmpiricalNormalization -> ELU MLP -> action clip."""

  def __init__(
    self,
    checkpoint_path: str | Path,
    *,
    action_clip: float = DEFAULT_ACTION_CLIP,
    expected_obs_dim: int = MOBILE_ACTOR_OBS_DIM,
    expected_act_dim: int = 19,
  ) -> None:
    super().__init__()
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    actor_sd: dict[str, torch.Tensor] = ckpt["actor_state_dict"]
    self.checkpoint_iter = int(ckpt.get("iter", -1))
    self.action_clip = float(action_clip)

    if "obs_normalizer._mean" in actor_sd and "obs_normalizer._std" in actor_sd:
      obs_mean = actor_sd["obs_normalizer._mean"].squeeze(0).float().clone()
      obs_std = actor_sd["obs_normalizer._std"].squeeze(0).float().clone()
    else:
      obs_mean = torch.zeros(expected_obs_dim, dtype=torch.float32)
      obs_std = torch.ones(expected_obs_dim, dtype=torch.float32)

    self.register_buffer("obs_mean", obs_mean)
    self.register_buffer("obs_denom", obs_std + 1e-2)

    layer_indices = sorted(
      {
        int(m.group(1))
        for k in actor_sd
        if (m := re.match(r"^mlp\.(\d+)\.weight$", k)) is not None
      }
    )
    if not layer_indices:
      raise ValueError(f"No mlp.*.weight tensors found in {checkpoint_path}")

    modules: list[nn.Module] = []
    for i, idx in enumerate(layer_indices):
      w = actor_sd[f"mlp.{idx}.weight"].float()
      b = actor_sd[f"mlp.{idx}.bias"].float()
      lin = nn.Linear(w.shape[1], w.shape[0], bias=True)
      with torch.no_grad():
        lin.weight.copy_(w)
        lin.bias.copy_(b)
      modules.append(lin)
      if i < len(layer_indices) - 1:
        modules.append(nn.ELU(alpha=1.0))

    self.mlp = nn.Sequential(*modules)
    in_dim = int(actor_sd[f"mlp.{layer_indices[0]}.weight"].shape[1])
    out_dim = int(actor_sd[f"mlp.{layer_indices[-1]}.weight"].shape[0])
    if in_dim != expected_obs_dim or out_dim != expected_act_dim:
      raise ValueError(
        f"Actor shape mismatch: got ({in_dim}->{out_dim}), "
        f"expected ({expected_obs_dim}->{expected_act_dim})"
      )

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    obs_norm = (obs - self.obs_mean) / self.obs_denom
    raw = self.mlp(obs_norm)
    return torch.clamp(raw, -self.action_clip, self.action_clip)


def _sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def _sample_real_trajectory_obs(
  num_samples: int,
  p6_dir: Path | None,
) -> np.ndarray:
  """Generate realistic observation samples from archived P6 reference trajectory if available."""
  if p6_dir is None or not (p6_dir / "ik_reference.npz").is_file():
    return np.empty((0, MOBILE_ACTOR_OBS_DIM), dtype=np.float32)

  import mujoco as mj

  from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import SCENE_XML
  from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
    Unit00MobileActorObsBuilder,
  )

  model = mj.MjModel.from_xml_path(str(SCENE_XML))
  ik = np.load(p6_dir / "ik_reference.npz")
  ref = np.load(p6_dir / "reference.npz")
  q_ref = ik["q_ref"]
  dq_ref = ik["dq_ref"]
  vx = ref["vx_cmd"]
  wz = ref["wz_cmd"]
  n = len(q_ref)
  preview_steps = [int(round(off / 0.002)) for off in DEFAULT_PREVIEW_OFFSETS_S]

  builder = Unit00MobileActorObsBuilder(model=model, step_dt=0.01)
  builder.reset()
  rng = np.random.default_rng(12345)
  stride = max(1, (n - 1) // max(1, num_samples))
  samples: list[np.ndarray] = []
  last_a = np.zeros(19, dtype=np.float32)

  for k in range(0, n, stride):
    if len(samples) >= num_samples:
      break
    p_idx = [min(k + s, n - 1) for s in preview_steps]
    q_meas = q_ref[k] + rng.normal(0.0, 0.005, size=19)
    dq_meas = dq_ref[k] + rng.normal(0.0, 0.05, size=19)
    vb = np.array([vx[k], 0.225 * wz[k], wz[k]], dtype=np.float64)
    obs = builder.build(
      q=q_meas,
      dq=dq_meas,
      q_ref=q_ref[k],
      dq_ref=dq_ref[k],
      future_q_ref=q_ref[p_idx],
      future_dq_ref=dq_ref[p_idx],
      last_action=last_a,
      base_vel_body=vb,
      base_cmd_curr=np.array([vx[k], wz[k]]),
      future_base_cmd=np.column_stack((vx[p_idx], wz[p_idx])),
    )
    samples.append(obs)
    last_a = rng.uniform(-0.5, 0.5, size=19).astype(np.float32)
  return np.stack(samples, axis=0)


def export_and_verify_onnx(
  checkpoint_path: str | Path,
  onnx_path: str | Path,
  metadata_path: str | Path | None = None,
  *,
  action_clip: float = DEFAULT_ACTION_CLIP,
  num_verify_samples: int = 1000,
  num_bench_iters: int = 2000,
  p6_ref_dir: Path | None = Path("docs/benchmarks/unit00_p6"),
) -> dict[str, Any]:
  """Export checkpoint to self-contained ONNX, verify ORT parity, and measure CPU latency."""
  ckpt_path = Path(checkpoint_path)
  out_onnx = Path(onnx_path)
  out_onnx.parent.mkdir(parents=True, exist_ok=True)

  model = Unit00DeployActor(ckpt_path, action_clip=action_clip)
  model.eval()
  dummy = torch.zeros(1, MOBILE_ACTOR_OBS_DIM, dtype=torch.float32)

  # Use legacy TorchScript exporter (dynamo=False) for a guaranteed single self-contained file.
  torch.onnx.export(
    model,
    (dummy,),
    str(out_onnx),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["obs"],
    output_names=["action"],
    dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
    dynamo=False,
  )

  # Structural ONNX checker validation.
  onnx_model = onnx.load(str(out_onnx))
  onnx.checker.check_model(onnx_model)

  # Single-thread CPU ORT session (real robot Orin NX deployment target).
  sess_opts = ort.SessionOptions()
  sess_opts.intra_op_num_threads = 1
  sess_opts.inter_op_num_threads = 1
  sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
  sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  session = ort.InferenceSession(
    str(out_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"]
  )

  # Build verification batch: half real-trajectory samples + half in-distribution random samples.
  real_samples = _sample_real_trajectory_obs(num_verify_samples // 2, p6_ref_dir)
  n_rand = max(1, num_verify_samples - len(real_samples))
  rng = np.random.default_rng(20261219)
  obs_mean_np = model.obs_mean.numpy()
  obs_scale_np = np.maximum(model.obs_denom.numpy(), 1e-2)
  rand_samples = (
    obs_mean_np[None, :]
    + rng.normal(0.0, 1.5, size=(n_rand, MOBILE_ACTOR_OBS_DIM)) * obs_scale_np[None, :]
  ).astype(np.float32)
  verify_obs = (
    np.concatenate([real_samples, rand_samples], axis=0)
    if len(real_samples) > 0
    else rand_samples
  )

  # Compare against BOTH Unit00DeployActor AND Unit00RslRlPolicy (bridge ground truth).
  ref_policy = Unit00RslRlPolicy(ckpt_path, expected_obs_dim=MOBILE_ACTOR_OBS_DIM)
  with torch.no_grad():
    pt_out = model(torch.from_numpy(verify_obs)).numpy()
  ort_out = session.run(["action"], {"obs": verify_obs})[0]
  ort_single_out = np.concatenate(
    [session.run(["action"], {"obs": verify_obs[i : i + 1]})[0] for i in range(len(verify_obs))],
    axis=0,
  )

  bridge_out = np.stack(
    [
      np.clip(ref_policy.act(verify_obs[i]), -action_clip, action_clip)
      for i in range(len(verify_obs))
    ],
    axis=0,
  ).astype(np.float32)

  max_abs_err_pt = float(np.max(np.abs(ort_out - pt_out)))
  mean_abs_err_pt = float(np.mean(np.abs(ort_out - pt_out)))
  max_abs_err_bridge = float(np.max(np.abs(ort_single_out - bridge_out)))

  # Single-sample, single-thread CPU latency benchmark (100 Hz real-time loop).
  single_obs = verify_obs[:1].copy()
  for _ in range(100):
    session.run(["action"], {"obs": single_obs})
  lat_ms = np.empty(num_bench_iters, dtype=np.float64)
  for i in range(num_bench_iters):
    t0 = time.perf_counter()
    session.run(["action"], {"obs": single_obs})
    lat_ms[i] = (time.perf_counter() - t0) * 1000.0

  # Also benchmark PyTorch single-thread CPU for direct comparison.
  prev_threads = torch.get_num_threads()
  torch.set_num_threads(1)
  try:
    single_t = torch.from_numpy(single_obs)
    with torch.no_grad():
      for _ in range(100):
        model(single_t)
      pt_lat_ms = np.empty(num_bench_iters, dtype=np.float64)
      for i in range(num_bench_iters):
        t0 = time.perf_counter()
        model(single_t)
        pt_lat_ms[i] = (time.perf_counter() - t0) * 1000.0
  finally:
    torch.set_num_threads(prev_threads)

  sha256 = _sha256_file(out_onnx)
  meta: dict[str, Any] = {
    "schema_version": "unit00_sim2real_deploy_v1",
    "robot": "unit00_v2p2_bare_flange",
    "hal_topology_contract": "bot001_wheel_save_full_allpt.yaml",
    "control_mode": "Ti5_MIT_PT_0x200F_all19",
    "supports_vel_feedforward": True,
    "checkpoint_path": str(ckpt_path),
    "checkpoint_iter": model.checkpoint_iter,
    "onnx_path": str(out_onnx),
    "onnx_size_bytes": int(out_onnx.stat().st_size),
    "onnx_sha256": sha256,
    "obs_dim": MOBILE_ACTOR_OBS_DIM,
    "action_dim": 19,
    "decimation": 5,
    "physics_dt_s": 0.002,
    "policy_dt_s": 0.01,
    "policy_hz": 100.0,
    "hal_ethercat_hz": 1000.0,
    "action_clip": float(action_clip),
    "preview_offsets_s": list(DEFAULT_PREVIEW_OFFSETS_S),
    "joint_names": list(BODY_JOINTS),
    "kp_nominal": list(UNIT00_PD_KP),
    "kd_nominal": list(UNIT00_PD_KD),
    "kp_max_hal": list(REAL_UNIT00_KP_MAX),
    "kd_max_hal": list(REAL_UNIT00_KD_MAX),
    "hold_kp_hal": list(REAL_UNIT00_HOLD_KP),
    "hold_kd_hal": list(REAL_UNIT00_HOLD_KD),
    "effort_limit_nm": list(BODY_EFFORT_LIMITS),
    "pt_tau_max_hal_nm": list(REAL_UNIT00_PT_TAU_MAX),
    "joint_q_min_rad": list(UNIT00_JOINT_Q_MIN),
    "joint_q_max_rad": list(UNIT00_JOINT_Q_MAX),
    "joint_dq_max_rad_s": list(REAL_UNIT00_DQ_MAX),
    "residual_scale_rad": list(DEFAULT_RESIDUAL_SCALE),
    "residual_slew_rate_rad_s": list(DEFAULT_RESIDUAL_SLEW_RATE_RAD_S),
    "wheel_controller": {
      "wheel_radius_m": DEFAULT_WHEEL_SPEC.wheel_radius,
      "track_width_m": DEFAULT_WHEEL_SPEC.track_width,
      "drive_axle_to_base_x_m": DEFAULT_WHEEL_SPEC.drive_axle_to_base_x,
      "left_wheel_sign": DEFAULT_WHEEL_SPEC.left_wheel_sign,
      "right_wheel_sign": DEFAULT_WHEEL_SPEC.right_wheel_sign,
      "vel_kv": DEFAULT_WHEEL_SPEC.vel_kv,
      "vx_limit_m_s": DEFAULT_WHEEL_SPEC.vx_limit,
      "wz_limit_rad_s": DEFAULT_WHEEL_SPEC.wz_limit,
    },
    "obs_layout": build_mobile_obs_layout(),
    "verification": {
      "num_samples": int(len(verify_obs)),
      "num_real_traj_samples": int(len(real_samples)),
      "num_random_samples": int(n_rand),
      "max_abs_err_vs_pytorch": max_abs_err_pt,
      "mean_abs_err_vs_pytorch": mean_abs_err_pt,
      "max_abs_err_vs_bridge": max_abs_err_bridge,
      "passed_1e5_threshold": bool(
        max_abs_err_pt < 1e-5 and max_abs_err_bridge < 1e-5
      ),
      "ort_cpu_1thread_mean_ms": float(np.mean(lat_ms)),
      "ort_cpu_1thread_p95_ms": float(np.percentile(lat_ms, 95)),
      "ort_cpu_1thread_p99_ms": float(np.percentile(lat_ms, 99)),
      "ort_cpu_1thread_max_ms": float(np.max(lat_ms)),
      "pytorch_cpu_1thread_mean_ms": float(np.mean(pt_lat_ms)),
      "pytorch_cpu_1thread_p95_ms": float(np.percentile(pt_lat_ms, 95)),
    },
  }

  if metadata_path is not None:
    meta_out = Path(metadata_path)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

  return meta


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("checkpoint", type=Path, help="Path to RSL-RL PPO .pt checkpoint")
  ap.add_argument(
    "--out-onnx",
    type=Path,
    default=Path("docs/benchmarks/unit00_p7/unit00_sim2real_100hz.onnx"),
  )
  ap.add_argument(
    "--out-meta",
    type=Path,
    default=Path("docs/benchmarks/unit00_p7/unit00_sim2real_100hz_deploy.json"),
  )
  ap.add_argument("--samples", type=int, default=1000)
  ap.add_argument("--bench-iters", type=int, default=2000)
  args = ap.parse_args()

  meta = export_and_verify_onnx(
    args.checkpoint,
    args.out_onnx,
    args.out_meta,
    num_verify_samples=args.samples,
    num_bench_iters=args.bench_iters,
  )
  v = meta["verification"]
  print(
    f"[ONNX] Exported {args.out_onnx} ({meta['onnx_size_bytes']:,} B, "
    f"sha256={meta['onnx_sha256'][:16]}...)"
  )
  print(
    f"[ONNX] Parity ({v['num_samples']} samples): "
    f"max_err_pt={v['max_abs_err_vs_pytorch']:.3e}, "
    f"max_err_bridge={v['max_abs_err_vs_bridge']:.3e}, "
    f"pass(<1e-5)={v['passed_1e5_threshold']}"
  )
  print(
    f"[ONNX] CPU 1-thread latency: ORT mean={v['ort_cpu_1thread_mean_ms']:.4f} ms "
    f"(p95={v['ort_cpu_1thread_p95_ms']:.4f}, p99={v['ort_cpu_1thread_p99_ms']:.4f}) | "
    f"PyTorch mean={v['pytorch_cpu_1thread_mean_ms']:.4f} ms"
  )


if __name__ == "__main__":
  main()
