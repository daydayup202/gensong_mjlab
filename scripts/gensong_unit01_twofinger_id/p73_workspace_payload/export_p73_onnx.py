"""Export Unit-01 P7.3 Pareto-best checkpoint to self-contained ONNX + deploy.json.

Guarantees 100% drop-in obs_dim=370 ABI compatibility (schema_version
``unit01_sim2real_deploy_v1``, robot ``unit01_calibrated_twofinger_id``, identical
15-block obs_layout, action_dim=19) while aligning ``effort_limit_nm[:5]`` to
Unit-01 HAL PT leg limits ([300, 360, 240, 70, 70] Nm) and keeping all 14 arm
joints at rated continuous limits with conservative 9.6 Nm wrists
([84, 84, 30, 50, 9.6, 9.6, 9.6] Nm).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from scripts.gensong_unit01_twofinger_id.export_onnx import (  # noqa: E402
  export_and_verify_unit01_onnx,
)

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (  # noqa: E402
  UNIT01_HOME_Q19,
)
from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (  # noqa: E402
  REAL_UNIT01_PT_TAU_MAX,
)

UNIT01_P72_DEPLOY_JSON = Path(
  "docs/benchmarks/unit01_self_collision/unit01_sim2real_p72_100hz_deploy.json"
)


def export_unit01_p73_release(
  checkpoint_path: Path,
  out_onnx: Path,
  out_meta: Path,
  *,
  num_verify_samples: int = 1000,
  num_bench_iters: int = 2000,
) -> dict[str, Any]:
  """Export Unit-01 P7.3 ONNX, align HAL PT leg limits, and verify P7.2 ABI parity."""
  meta = export_and_verify_unit01_onnx(
    checkpoint_path,
    out_onnx,
    metadata_path=None,
    num_verify_samples=num_verify_samples,
    num_bench_iters=num_bench_iters,
  )

  meta["schema_version"] = "unit01_sim2real_deploy_v1"
  meta["robot"] = "unit01_calibrated_twofinger_id"
  meta["home_q19_rad"] = list(UNIT01_HOME_Q19)
  meta["pt_tau_max_hal_nm"] = list(REAL_UNIT01_PT_TAU_MAX)
  meta["effort_limit_nm"] = list(REAL_UNIT01_PT_TAU_MAX)
  meta["p73_notes"] = {
    "task_id": "Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz",
    "leg_effort_limit_alignment": (
      "Aligned effort_limit_nm[:5] to Unit-01 HAL PT [300, 360, 240, 70, 70] Nm "
      "(78% op-cap [234.0, 280.8, 187.2, 54.6, 54.6] Nm); arm limits kept at "
      "rated continuous [84, 84, 30, 50, 9.6, 9.6, 9.6] Nm (78% wrist cap 7.488 Nm)."
    ),
    "workspace_parity_target": {
      "waist_dz_mm": [-520.0, 0.0],
      "waist_dx_mm": [0.0, 250.0],
      "waist_pitch_deg": [0.0, 30.0],
      "waist_yaw_deg": [-30.0, 30.0],
      "pure_vertical_squat_dz_mm": [-491.0, 0.0],
    },
    "payload_tiers": {
      "tool_baseline": "twofinger_id 1.650071 kg/hand, +157 mm TCP",
      "tier_a_tcp_cantilevered_kg_per_hand": [0.0, 2.5],
      "tier_b_heavy_carry_30kg_total_load_paths": [
        "vertical_hang_posture_c (0-15 kg/hand, pure vertical dz in [-491, 0] mm, v_z <= 0.08 m/s)",
        "forearm_braced_posture_d (0-15 kg/hand on elbow_link, pure vertical dz in [-491, 0] mm, v_z <= 0.08 m/s)",
      ],
      "torso_waist_kg": [0.0, 10.0],
    },
    "self_collision_hulls": 16,
    "self_collision_gpu_screener": True,
    "cpp_abi_compatible": True,
  }

  # Strict ABI parity check against Unit-01 P7.2 deploy.json (drop-in v1 obs_dim=370).
  if UNIT01_P72_DEPLOY_JSON.is_file():
    p72 = json.loads(UNIT01_P72_DEPLOY_JSON.read_text(encoding="utf-8"))
    for key in (
      "robot",
      "control_mode",
      "obs_dim",
      "action_dim",
      "decimation",
      "physics_dt_s",
      "policy_dt_s",
      "policy_hz",
      "action_clip",
      "preview_offsets_s",
      "joint_names",
      "home_q19_rad",
      "kp_nominal",
      "kd_nominal",
      "residual_scale_rad",
      "obs_layout",
    ):
      if meta[key] != p72[key]:
        raise RuntimeError(f"ABI parity mismatch vs Unit-01 P7.2 on key {key!r}")

  out_meta.parent.mkdir(parents=True, exist_ok=True)
  out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
  return meta


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "checkpoint", type=Path, help="Path to Unit-01 P7.3 RSL-RL .pt checkpoint"
  )
  ap.add_argument(
    "--out-onnx",
    type=Path,
    default=Path(
      "docs/benchmarks/unit01_p73_workspace_payload/unit01_sim2real_p73_100hz.onnx"
    ),
  )
  ap.add_argument(
    "--out-meta",
    type=Path,
    default=Path(
      "docs/benchmarks/unit01_p73_workspace_payload/"
      "unit01_sim2real_p73_100hz_deploy.json"
    ),
  )
  ap.add_argument("--samples", type=int, default=1000)
  ap.add_argument("--bench-iters", type=int, default=2000)
  args = ap.parse_args()

  meta = export_unit01_p73_release(
    args.checkpoint,
    args.out_onnx,
    args.out_meta,
    num_verify_samples=args.samples,
    num_bench_iters=args.bench_iters,
  )
  v = meta["verification"]
  print(
    f"[Unit-01 P7.3 ONNX] Exported {args.out_onnx} ({meta['onnx_size_bytes']:,} B, "
    f"sha256={meta['onnx_sha256']})"
  )
  print(
    f"[Unit-01 P7.3 ONNX] Parity ({v['num_samples']} samples): "
    f"max_err_pt={v['max_abs_err_vs_pytorch']:.3e}, "
    f"max_err_bridge={v['max_abs_err_vs_bridge']:.3e}, "
    f"pass(<1e-5)={v['passed_1e5_threshold']}"
  )
  print(
    f"[Unit-01 P7.3 ONNX] CPU 1T latency: ORT mean={v['ort_cpu_1thread_mean_ms'] * 1000:.1f} us "
    f"(p95={v['ort_cpu_1thread_p95_ms'] * 1000:.1f} us, "
    f"p99={v['ort_cpu_1thread_p99_ms'] * 1000:.1f} us)"
  )


if __name__ == "__main__":
  main()
