"""Apples-to-apples native MuJoCo (NoSlip=1, deploy guard ON) evaluation for Unit-00 P7.3.

Reuses ``scripts/gensong_unit00_bare_flange/p73_probe/eval_p73_probe.py`` verbatim for
W1-W6 workspace sweep and L0-L8 payload stress matrix, and adds closed-loop 30 kg
heavy-carry verification in Posture (c) vertical-hang and Posture (d) forearm-braced
at dz = 0, -350, -520 mm under HAL PT leg torque limits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco as mj
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import (  # noqa: E402
  plant,
)
from scripts.gensong_unit00_bare_flange.p7_sim2real.eval_stress_matrix import (  # noqa: E402
  PolicyRunner,
)
from scripts.gensong_unit00_bare_flange.p7_sim2real.export_onnx import (  # noqa: E402
  Unit00DeployActor,
)
from scripts.gensong_unit00_bare_flange.p73_probe.eval_p73_probe import (  # noqa: E402
  RolloutConfig,
  build_carry_traj,
  build_dynamic_squat_traj,
  build_low_pick_6dof_traj,
  build_mobile_squat_cruise_traj,
  build_torso_sweep_traj,
  load_onnx_normalizer,
  run_l0_official_181s,
  run_probe_rollout,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import SCENE_XML  # noqa: E402
from mjlab.tasks.gensong_unit00_tracking.mdp.p73_workspace_payload import (  # noqa: E402
  FOREARM_CRADLE_OFFSET_M,
)

POSTURE_C_VERTICAL_HANG_L = np.array([0.0, 0.0, 0.0, -1.52, 0.0, 0.0, 0.0])
POSTURE_D_FOREARM_BRACE_L = np.array([0.30, 0.0, 0.0, 0.60, 0.0, 0.0, 0.0])


def _attach_forearm_payload(m: mj.MjModel, left_kg: float, right_kg: float) -> None:
  """Attach symmetric/asymmetric forearm-braced payload on elbow_link (Posture d)."""
  p_pay = np.asarray(FOREARM_CRADLE_OFFSET_M, dtype=np.float64)
  for bname, mass in (("left_elbow_link", left_kg), ("right_elbow_link", right_kg)):
    if mass <= 0.0:
      continue
    bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bname)
    m0 = float(m.body_mass[bid])
    c0 = m.body_ipos[bid].copy()
    i0 = m.body_inertia[bid].copy()
    m_new = m0 + mass
    c_new = (m0 * c0 + mass * p_pay) / m_new
    d0 = c0 - c_new
    dp = p_pay - c_new
    i_new = i0 + m0 * (np.dot(d0, d0) - d0 * d0) + mass * (np.dot(dp, dp) - dp * dp)
    m.body_mass[bid] = m_new
    m.body_ipos[bid] = c_new
    m.body_inertia[bid] = i_new
  mj.mj_setConst(m, mj.MjData(m))


def run_heavy_30kg_rollout(
  onnx_path: Path,
  *,
  name: str,
  posture: str,
  dz: float,
  mass_per_side_kg: float = 15.0,
  use_real_sysid: bool = True,
  op_torque_ratio: float = 0.78,
) -> dict[str, Any]:
  """Closed-loop 30 kg heavy-carry rollout in Posture (c) or (d) under HAL PT leg limits."""
  obs_mean, obs_denom = load_onnx_normalizer(onnx_path)
  policy = PolicyRunner(onnx_path)
  m_nom = plant(SCENE_XML, fixed=True, noslip=1)

  if posture == "c_vertical_hang":
    arm_l = POSTURE_C_VERTICAL_HANG_L
    left_flange = mass_per_side_kg
    right_flange = mass_per_side_kg
    forearm_kg = 0.0
    com_fwd = 0.05
  elif posture == "d_forearm_braced":
    arm_l = POSTURE_D_FOREARM_BRACE_L
    left_flange = 0.0
    right_flange = 0.0
    forearm_kg = mass_per_side_kg
    com_fwd = 0.0
  else:
    raise ValueError(f"Unknown heavy-carry posture: {posture}")

  # Build smooth 8 s trajectory starting already in carry posture at dz=0 -> ramp to dz -> hold.
  q_ref, dq_ref, hold_slice, ik_info = build_torso_sweep_traj(
    m_nom,
    dz=dz,
    dx=0.0,
    pitch_deg=0.0,
    yaw_sweep_deg=0.0,
    ramp_s=3.5 if dz < -0.05 else 2.0,
    hold_s=2.5,
    arm_q_left=arm_l,
  )
  # Start from carried arm posture at t=0 (robot already holding the 30 kg load upright,
  # then squatting smoothly down to dz).
  q0_arms = np.zeros(19, dtype=np.float64)
  q0_arms[5:12] = arm_l
  q0_arms[12:19] = -arm_l
  q_ref[:, 5:] = q0_arms[5:]
  dq_ref[:, 5:] = 0.0

  if forearm_kg > 0.0:
    # Patch make_probe_plant cleanly via a custom rollout with forearm payload attached.
    import scripts.gensong_unit00_bare_flange.p73_probe.eval_p73_probe as probe_mod

    orig_make = probe_mod.make_probe_plant

    def _make_with_forearm(**kwargs: Any) -> mj.MjModel:
      m_mod = orig_make(**kwargs)
      _attach_forearm_payload(m_mod, forearm_kg, forearm_kg)
      return m_mod

    probe_mod.make_probe_plant = _make_with_forearm  # type: ignore[assignment]
    try:
      rcfg = RolloutConfig(
        name=name,
        fixed=True,
        use_real_sysid=use_real_sysid,
        left_kg=0.0,
        right_kg=0.0,
        com_forward_m=0.0,
        op_torque_ratio=op_torque_ratio,
        use_hal_leg_limits=True,
      )
      res = run_probe_rollout(
        rcfg, q_ref, dq_ref, policy, obs_mean, obs_denom, hold_slice=hold_slice
      )
    finally:
      probe_mod.make_probe_plant = orig_make
  else:
    rcfg = RolloutConfig(
      name=name,
      fixed=True,
      use_real_sysid=use_real_sysid,
      left_kg=left_flange,
      right_kg=right_flange,
      com_forward_m=com_fwd,
      op_torque_ratio=op_torque_ratio,
      use_hal_leg_limits=True,
    )
    res = run_probe_rollout(
      rcfg, q_ref, dq_ref, policy, obs_mean, obs_denom, hold_slice=hold_slice
    )
  res["posture"] = posture
  res["dz_mm"] = round(dz * 1000.0, 1)
  res["total_mass_kg"] = 2.0 * mass_per_side_kg
  res["ik_info"] = ik_info
  return res


def _run_job(job: dict[str, Any]) -> tuple[str, dict[str, Any]]:
  onnx_path = Path(job["onnx_path"])
  obs_mean, obs_denom = load_onnx_normalizer(onnx_path)
  kind = job["kind"]
  m_nom = plant(SCENE_XML, fixed=True, noslip=1)

  if kind == "L0":
    res = run_l0_official_181s(onnx_path, job["use_real_sysid"], obs_mean, obs_denom)
    return job["key"], res
  if kind == "heavy_30kg":
    res = run_heavy_30kg_rollout(
      onnx_path,
      name=job["name"],
      posture=job["posture"],
      dz=job["dz"],
      mass_per_side_kg=job.get("mass_per_side_kg", 15.0),
      use_real_sysid=job.get("use_real_sysid", True),
      op_torque_ratio=job.get("op_torque_ratio", 0.78),
    )
    return job["key"], res

  policy = PolicyRunner(onnx_path)
  ik_info: dict[str, float] | None = None
  vx_arr = None
  wz_arr = None
  hold_slice = None

  if kind == "workspace_pose":
    q_ref, dq_ref, hold_slice, ik_info = build_torso_sweep_traj(
      m_nom,
      dz=job["dz"],
      dx=job["dx"],
      pitch_deg=job["pitch_deg"],
      yaw_sweep_deg=job.get("yaw_sweep_deg", 0.0),
      arm_lift_rad=job.get("arm_lift_rad", 0.0),
    )
  elif kind == "dyn_squat":
    q_ref, dq_ref, hold_slice, ik_info = build_dynamic_squat_traj(m_nom, dz=-0.40)
  elif kind == "low_pick":
    q_ref, dq_ref, hold_slice, ik_info = build_low_pick_6dof_traj(m_nom)
  elif kind == "mobile_squat_cruise":
    q_ref, dq_ref, vx_arr, wz_arr, hold_slice, ik_info = build_mobile_squat_cruise_traj(
      m_nom, dz=-0.25, vx_peak=0.35
    )
  elif kind == "mobile_20s":
    ref = dict(np.load("docs/benchmarks/unit00_p6/reference.npz"))
    ik_ref = dict(np.load("docs/benchmarks/unit00_p6/ik_reference.npz"))
    q_ref = ik_ref["q_ref"]
    dq_ref = ik_ref["dq_ref"]
    vx_arr = ref["vx_cmd"]
    wz_arr = ref["wz_cmd"]
    if job.get("fixed", False):
      vx_arr = np.zeros_like(vx_arr)
      wz_arr = np.zeros_like(wz_arr)
  elif kind == "carry":
    arm_q = np.asarray(job.get("arm_q_left", [0.0] * 7), dtype=np.float64)
    q_ref, dq_ref, hold_slice = build_carry_traj(
      m_nom, arm_q_left=arm_q, max_vel_rad_s=job.get("max_vel_rad_s", 0.70)
    )
  elif kind == "dyn_pickup":
    arm_q = np.zeros(7, dtype=np.float64)
    q_ref, dq_ref, hold_slice = build_carry_traj(
      m_nom, arm_q_left=arm_q, max_vel_rad_s=0.45, total_s=10.0
    )
  else:
    raise ValueError(f"Unknown job kind: {kind}")

  rcfg = RolloutConfig(
    name=job["name"],
    fixed=job["fixed"],
    use_real_sysid=job["use_real_sysid"],
    left_kg=job.get("left_kg", 0.0),
    right_kg=job.get("right_kg", 0.0),
    com_forward_m=job.get("com_forward_m", 0.0),
    torso_kg=job.get("torso_kg", 0.0),
    op_torque_ratio=job.get("op_torque_ratio", 0.78),
    use_hal_leg_limits=job.get("use_hal_leg_limits", True),
    dyn_pickup_kg=job.get("dyn_pickup_kg", 0.0),
  )
  res = run_probe_rollout(
    rcfg,
    q_ref,
    dq_ref,
    policy,
    obs_mean,
    obs_denom,
    vx_arr=vx_arr,
    wz_arr=wz_arr,
    hold_slice=hold_slice,
  )
  if ik_info is not None:
    res["ik_info"] = ik_info
  return job["key"], res


def build_p73_eval_jobs(
  onnx_path: Path, *, quick: bool = False
) -> list[dict[str, Any]]:
  """Build full W1-W6, L0-L8, and 30 kg heavy-carry evaluation suite."""
  base = {"onnx_path": str(onnx_path)}
  jobs: list[dict[str, Any]] = []

  # 1. Core precision guardrails: L0 (181.5s) & L1 (mobile 20s) under S1 & SYSID.
  jobs.append(
    {
      **base,
      "key": "pay::L0_official_181s_S1",
      "name": "L0_official_181s",
      "kind": "L0",
      "use_real_sysid": False,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L0_official_181s_SYSID",
      "name": "L0_official_181s",
      "kind": "L0",
      "use_real_sysid": True,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L1_mobile_20s_S1",
      "name": "L1_mobile_20s",
      "kind": "mobile_20s",
      "fixed": False,
      "use_real_sysid": False,
      "use_hal_leg_limits": True,
    }
  )
  jobs.append(
    {
      **base,
      "key": "pay::L1_mobile_20s_SYSID",
      "name": "L1_mobile_20s",
      "kind": "mobile_20s",
      "fixed": False,
      "use_real_sysid": True,
      "use_hal_leg_limits": True,
    }
  )

  # 2. Workspace sweep W1-W6 (HAL PT leg limits on S_REAL_SYSID + S1 nominal).
  ws_specs = [
    (
      "W1_tier1_yaw30",
      "workspace_pose",
      {
        "dz": -0.25,
        "dx": 0.15,
        "pitch_deg": 15.0,
        "yaw_sweep_deg": 30.0,
        "fixed": True,
      },
    ),
    (
      "W2_tier2_yaw30",
      "workspace_pose",
      {
        "dz": -0.40,
        "dx": 0.20,
        "pitch_deg": 25.0,
        "yaw_sweep_deg": 30.0,
        "fixed": True,
      },
    ),
    (
      "W3a_tier3_full_yaw0",
      "workspace_pose",
      {"dz": -0.52, "dx": 0.25, "pitch_deg": 30.0, "yaw_sweep_deg": 0.0, "fixed": True},
    ),
    (
      "W3a_tier3_full_yaw30",
      "workspace_pose",
      {
        "dz": -0.52,
        "dx": 0.25,
        "pitch_deg": 30.0,
        "yaw_sweep_deg": 30.0,
        "fixed": True,
      },
    ),
    (
      "W3b_tier3_pure_squat",
      "workspace_pose",
      {"dz": -0.52, "dx": 0.0, "pitch_deg": 0.0, "yaw_sweep_deg": 0.0, "fixed": True},
    ),
    (
      "W4_dyn_squat_fixed_HAL",
      "dyn_squat",
      {"fixed": True, "use_hal_leg_limits": True},
    ),
    (
      "W4_dyn_squat_fixed_SIM260",
      "dyn_squat",
      {"fixed": True, "use_hal_leg_limits": False},
    ),
    (
      "W4_dyn_squat_mobile_HAL",
      "dyn_squat",
      {"fixed": False, "use_hal_leg_limits": True},
    ),
    ("W5_low_pick_6dof", "low_pick", {"fixed": True}),
    ("W6_mobile_squat_cruise", "mobile_squat_cruise", {"fixed": False}),
  ]
  scenarios = (
    (("S_REAL_SYSID", True),)
    if quick
    else (("S1_nominal", False), ("S_REAL_SYSID", True))
  )
  for sc_tag, sysid in scenarios:
    for name, kind, params in ws_specs:
      if name.endswith("SIM260") and not sysid:
        continue
      jobs.append(
        {
          **base,
          "key": f"ws::{sc_tag}::{name}",
          "name": name,
          "kind": kind,
          "use_real_sysid": sysid,
          "use_hal_leg_limits": params.get("use_hal_leg_limits", True),
          **params,
        }
      )

  # 3. Payload stress matrix L2-L8 (S_REAL_SYSID, HAL PT leg limits, 0.78 op-cap).
  pay_specs = [
    (
      "L2_1p5kg_carry",
      "carry",
      {
        "fixed": True,
        "left_kg": 1.5,
        "right_kg": 1.5,
        "com_forward_m": 0.05,
        "max_vel_rad_s": 0.70,
      },
    ),
    (
      "L2_1p5kg_fixed_20s",
      "mobile_20s",
      {"fixed": True, "left_kg": 1.5, "right_kg": 1.5, "com_forward_m": 0.05},
    ),
    (
      "L2_1p5kg_mobile_20s",
      "mobile_20s",
      {"fixed": False, "left_kg": 1.5, "right_kg": 1.5, "com_forward_m": 0.05},
    ),
    (
      "L3_3p0kg_carry",
      "carry",
      {
        "fixed": True,
        "left_kg": 3.0,
        "right_kg": 3.0,
        "com_forward_m": 0.05,
        "max_vel_rad_s": 0.70,
      },
    ),
    (
      "L4_asym_0L_2p5R_carry",
      "carry",
      {
        "fixed": True,
        "left_kg": 0.0,
        "right_kg": 2.5,
        "com_forward_m": 0.05,
        "max_vel_rad_s": 0.70,
      },
    ),
    (
      "L5_ecc_1p5kg_12cm_carry",
      "carry",
      {
        "fixed": True,
        "left_kg": 1.5,
        "right_kg": 1.5,
        "com_forward_m": 0.12,
        "max_vel_rad_s": 0.70,
      },
    ),
    (
      "L6_dyn_pickup_2p0kg",
      "dyn_pickup",
      {"fixed": True, "dyn_pickup_kg": 2.0, "com_forward_m": 0.05},
    ),
    (
      "L7_deep_squat_2p0kg",
      "workspace_pose",
      {
        "fixed": True,
        "dz": -0.35,
        "dx": 0.15,
        "pitch_deg": 20.0,
        "arm_lift_rad": 0.15,
        "left_kg": 2.0,
        "right_kg": 2.0,
        "com_forward_m": 0.05,
      },
    ),
    ("L8_torso_8kg_braking", "mobile_20s", {"fixed": False, "torso_kg": 8.0}),
  ]
  for name, kind, params in pay_specs:
    jobs.append(
      {
        **base,
        "key": f"pay::{name}",
        "name": name,
        "kind": kind,
        "use_real_sysid": True,
        "use_hal_leg_limits": True,
        **params,
      }
    )

  # 4. 30 kg Heavy-Carry Verification (15 kg/side = 30 kg total, Posture c & d, dz=0/-350/-520).
  for posture, ptag in (
    ("c_vertical_hang", "C_hang"),
    ("d_forearm_braced", "D_forearm"),
  ):
    for dz, ztag in ((0.0, "dz0"), (-0.35, "dz350"), (-0.52, "dz520")):
      jobs.append(
        {
          **base,
          "key": f"heavy30::{ptag}_{ztag}",
          "name": f"H30_{ptag}_{ztag}",
          "kind": "heavy_30kg",
          "posture": posture,
          "dz": dz,
          "mass_per_side_kg": 15.0,
          "use_real_sysid": True,
        }
      )

  return jobs


def _ensure_onnx(model_path: Path, tmp_dir: Path) -> Path:
  if model_path.suffix == ".onnx":
    return model_path
  out_onnx = tmp_dir / f"{model_path.stem}.onnx"
  actor = Unit00DeployActor(model_path)
  actor.eval()
  dummy = torch.zeros(1, 370, dtype=torch.float32)
  torch.onnx.export(
    actor,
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
  return out_onnx


def evaluate_policy(
  model_path: Path, *, workers: int = 6, quick: bool = False
) -> dict[str, Any]:
  t0 = time.perf_counter()
  with tempfile.TemporaryDirectory(prefix="p73_eval_") as td:
    onnx_path = _ensure_onnx(model_path, Path(td))
    jobs = build_p73_eval_jobs(onnx_path, quick=quick)
    results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
      futs = {ex.submit(_run_job, j): j["key"] for j in jobs}
      for fut in as_completed(futs):
        k, res = fut.result()
        results[k] = res
  elapsed = time.perf_counter() - t0
  return {
    "model_path": str(model_path),
    "quick": quick,
    "num_jobs": len(results),
    "elapsed_s": round(elapsed, 1),
    "results": dict(sorted(results.items())),
  }


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "models", nargs="+", type=Path, help=".pt or .onnx model paths to evaluate"
  )
  ap.add_argument("--out", type=Path, required=True, help="Output JSON summary path")
  ap.add_argument("--workers", type=int, default=6)
  ap.add_argument(
    "--quick",
    action="store_true",
    help="Skip S1 duplicate workspace runs for fast checkpoint sweep",
  )
  args = ap.parse_args()

  all_out: dict[str, Any] = {"models": {}}
  for mp in args.models:
    print(
      f"[P7.3 Eval] Evaluating {mp} (quick={args.quick}, workers={args.workers})...",
      flush=True,
    )
    res = evaluate_policy(mp, workers=args.workers, quick=args.quick)
    all_out["models"][str(mp)] = res
    r = res["results"]
    l0_s1 = r["pay::L0_official_181s_S1"]["combo_mean_3d_rmse_mm"]
    l0_sy = r["pay::L0_official_181s_SYSID"]["combo_mean_3d_rmse_mm"]
    l1_s1 = r["pay::L1_mobile_20s_S1"]["flange_pos_rmse_mm"]
    l1_sy = r["pay::L1_mobile_20s_SYSID"]["flange_pos_rmse_mm"]
    w3 = r["ws::S_REAL_SYSID::W3a_tier3_full_yaw30"]["flange_pos_rmse_mm"]
    w4_hal = r["ws::S_REAL_SYSID::W4_dyn_squat_fixed_HAL"]["flange_pos_rmse_mm"]
    w5 = r["ws::S_REAL_SYSID::W5_low_pick_6dof"]["flange_pos_rmse_mm"]
    l3 = r["pay::L3_3p0kg_carry"]["flange_pos_rmse_mm"]
    l6 = r["pay::L6_dyn_pickup_2p0kg"]["flange_pos_rmse_mm"]
    h30c = r["heavy30::C_hang_dz520"]["flange_pos_rmse_mm"]
    h30d = r["heavy30::D_forearm_dz520"]["flange_pos_rmse_mm"]
    max_sc = max(v.get("self_collision_pct", 0.0) for v in r.values())
    print(
      f"  -> done in {res['elapsed_s']}s | L0={l0_s1:.2f}/{l0_sy:.2f} L1={l1_s1:.2f}/{l1_sy:.2f} "
      f"| W3a={w3:.2f} W4(HAL)={w4_hal:.2f} W5={w5:.2f} | L3={l3:.2f} L6={l6:.2f} "
      f"| 30kg(-520): C={h30c:.2f} D={h30d:.2f} | maxSC={max_sc:.2f}%",
      flush=True,
    )

  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
  print(f"[P7.3 Eval] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
  main()
