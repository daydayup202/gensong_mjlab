"""Export self-contained Unit-01 100 Hz Actor ONNX + deployment metadata & ORT verification.

Bundles EmpiricalNormalization -> (512, 256, 128) ELU MLP -> action clip [-2, 2]
into a single self-contained ONNX file, verifies numerical equivalence against
PyTorch & bridge (< 1e-5 over 1000 samples), and benchmarks 1-thread CPU ORT latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  UNIT01_HOME_Q19,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import DEFAULT_PREVIEW_OFFSETS_S
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
  MOBILE_ACTOR_OBS_DIM,
  Unit00RslRlPolicy,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import DEFAULT_WHEEL_SPEC
from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  REAL_UNIT01_DQ_MAX,
  REAL_UNIT01_HOLD_KD,
  REAL_UNIT01_HOLD_KP,
  REAL_UNIT01_KD_MAX,
  REAL_UNIT01_KP_MAX,
  REAL_UNIT01_PT_TAU_MAX,
  UNIT01_JOINT_Q_MAX,
  UNIT01_JOINT_Q_MIN,
  UNIT01_PD_KD,
  UNIT01_PD_KP,
)
from scripts.gensong_unit00_bare_flange.p7_sim2real.export_onnx import (
  Unit00DeployActor,
  build_mobile_obs_layout,
)


def _sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def export_and_verify_unit01_onnx(
  checkpoint_path: str | Path,
  onnx_path: str | Path,
  metadata_path: str | Path | None = None,
  *,
  action_clip: float = DEFAULT_ACTION_CLIP,
  num_verify_samples: int = 1000,
  num_bench_iters: int = 2000,
) -> dict[str, Any]:
  """Export Unit-01 checkpoint to self-contained ONNX, verify ORT parity & CPU latency."""
  ckpt_path = Path(checkpoint_path)
  out_onnx = Path(onnx_path)
  out_onnx.parent.mkdir(parents=True, exist_ok=True)

  model = Unit00DeployActor(ckpt_path, action_clip=action_clip)
  model.eval()
  dummy = torch.zeros(1, MOBILE_ACTOR_OBS_DIM, dtype=torch.float32)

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

  onnx_model = onnx.load(str(out_onnx))
  onnx.checker.check_model(onnx_model)

  sess_opts = ort.SessionOptions()
  sess_opts.intra_op_num_threads = 1
  sess_opts.inter_op_num_threads = 1
  sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
  sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  session = ort.InferenceSession(
    str(out_onnx), sess_options=sess_opts, providers=["CPUExecutionProvider"]
  )

  rng = np.random.default_rng(20261223)
  obs_mean_np = model.obs_mean.numpy()
  obs_scale_np = np.maximum(model.obs_denom.numpy(), 1e-2)
  verify_obs = (
    obs_mean_np[None, :]
    + rng.normal(0.0, 1.5, size=(num_verify_samples, MOBILE_ACTOR_OBS_DIM))
    * obs_scale_np[None, :]
  ).astype(np.float32)

  ref_policy = Unit00RslRlPolicy(ckpt_path, expected_obs_dim=MOBILE_ACTOR_OBS_DIM)
  with torch.no_grad():
    pt_out = model(torch.from_numpy(verify_obs)).numpy()
  ort_out = session.run(["action"], {"obs": verify_obs})[0]
  ort_single_out = np.concatenate(
    [
      session.run(["action"], {"obs": verify_obs[i : i + 1]})[0]
      for i in range(len(verify_obs))
    ],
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

  single_obs = verify_obs[:1].copy()
  for _ in range(100):
    session.run(["action"], {"obs": single_obs})
  lat_ms = np.empty(num_bench_iters, dtype=np.float64)
  for i in range(num_bench_iters):
    t0 = time.perf_counter()
    session.run(["action"], {"obs": single_obs})
    lat_ms[i] = (time.perf_counter() - t0) * 1000.0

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
    "schema_version": "unit01_sim2real_p72_deploy_v1",
    "robot": "unit01_calibrated_twofinger_id",
    "tool_id": "twofinger_id",
    "tool_mass_per_hand_kg": 1.650071,
    "tool_tcp_offset_flange_m": [0.157, 0.0, 0.0],
    "hal_topology_contract": "robots/unit-01/hardware.yaml (All-19 PT, pt_kp_max=2200, pt_kd_max=120)",
    "control_mode": "Ti5_MIT_PT_0x200F_all19",
    "supports_vel_feedforward": True,
    "self_collision_trained": True,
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
    "action_clip": float(action_clip),
    "preview_offsets_s": list(DEFAULT_PREVIEW_OFFSETS_S),
    "joint_names": list(BODY_JOINTS),
    "home_q19_rad": list(UNIT01_HOME_Q19),
    "kp_nominal": list(UNIT01_PD_KP),
    "kd_nominal": list(UNIT01_PD_KD),
    "kp_max_hal": list(REAL_UNIT01_KP_MAX),
    "kd_max_hal": list(REAL_UNIT01_KD_MAX),
    "hold_kp_hal": list(REAL_UNIT01_HOLD_KP),
    "hold_kd_hal": list(REAL_UNIT01_HOLD_KD),
    "effort_limit_nm": list(BODY_EFFORT_LIMITS),
    "pt_tau_max_hal_nm": list(REAL_UNIT01_PT_TAU_MAX),
    "joint_q_min_rad": list(UNIT01_JOINT_Q_MIN),
    "joint_q_max_rad": list(UNIT01_JOINT_Q_MAX),
    "joint_dq_max_rad_s": list(REAL_UNIT01_DQ_MAX),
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
  ap.add_argument("checkpoint", type=Path, help="Path to Unit-01 RSL-RL .pt checkpoint")
  ap.add_argument(
    "--out-onnx",
    type=Path,
    default=Path("docs/benchmarks/unit01_self_collision/unit01_sim2real_p72_100hz.onnx"),
  )
  ap.add_argument(
    "--out-meta",
    type=Path,
    default=Path(
      "docs/benchmarks/unit01_self_collision/unit01_sim2real_p72_100hz_deploy.json"
    ),
  )
  ap.add_argument("--samples", type=int, default=1000)
  ap.add_argument("--bench-iters", type=int, default=2000)
  args = ap.parse_args()

  meta = export_and_verify_unit01_onnx(
    args.checkpoint,
    args.out_onnx,
    args.out_meta,
    num_verify_samples=args.samples,
    num_bench_iters=args.bench_iters,
  )
  v = meta["verification"]
  print(
    f"[Unit-01 ONNX] Exported {args.out_onnx} ({meta['onnx_size_bytes']:,} B, "
    f"sha256={meta['onnx_sha256'][:16]}...)"
  )
  print(
    f"[Unit-01 ONNX] Parity ({v['num_samples']} samples): "
    f"max_err_pt={v['max_abs_err_vs_pytorch']:.3e}, "
    f"max_err_bridge={v['max_abs_err_vs_bridge']:.3e}, "
    f"pass(<1e-5)={v['passed_1e5_threshold']}"
  )
  print(
    f"[Unit-01 ONNX] CPU 1-thread latency: ORT mean={v['ort_cpu_1thread_mean_ms']:.4f} ms "
    f"(p95={v['ort_cpu_1thread_p95_ms']:.4f}, p99={v['ort_cpu_1thread_p99_ms']:.4f}) | "
    f"PyTorch mean={v['pytorch_cpu_1thread_mean_ms']:.4f} ms"
  )


if __name__ == "__main__":
  main()
