"""Run P6 mobile-base whole-body simulations in native MuJoCo (fixed=False, NoSlip=1).

Produces deterministic 10,001-frame (20.0 s @ 500 Hz) rollouts on the exact P6 wire
benchmark (``command_id`` verified) for:
  1. Wheel speed controller + Pure PD (``mobile_pd.npz``);
  2. Wheel speed controller + P4 Fixed-Base 100 Hz RL zero-shot (``mobile_p4_zeroshot.npz``);
  3. Wheel speed controller + P6 Mobile-Aware 100 Hz RL (``mobile_p6_rl.npz``, online IK
     100 Hz preview + 19-axis joint benchmark);
  4. Wheel speed controller + P6 Mobile-Aware 100 Hz RL causal constant-hold base preview
     ablation (``mobile_p6_rl_causal.npz``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

# Allow running both as module and standalone script.
_P6_DIR = Path(__file__).resolve().parent
if str(_P6_DIR) not in sys.path:
  sys.path.insert(0, str(_P6_DIR))

from protocol import (  # noqa: E402
  DT,
  DURATION,
  KD,
  KP,
  WINDOWS,
  command_id,
  plant,
  reference_grid,
  wheel_ctrl,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (  # noqa: E402
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.ik import (  # noqa: E402
  OnlineWholeBodyIKTracker,
  Unit00WholeBodyIK,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import (  # noqa: E402
  DEFAULT_PREVIEW_OFFSETS_S,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (  # noqa: E402
  MOBILE_ACTOR_OBS_DIM,
  Unit00ActorObsBuilder,
  Unit00MobileActorObsBuilder,
  Unit00RslRlPolicy,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (  # noqa: E402
  world_to_body_planar_vel_np,
)


def solve_causal_ik_500hz(
  model_fixed: mj.MjModel,
  ref: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
  """Solve 500 Hz causal 19-DoF whole-body IK reference frame-by-frame."""
  ik = Unit00WholeBodyIK(model_fixed)
  tracker = OnlineWholeBodyIKTracker(ik, dt=DT)
  tracker.reset()

  n = len(ref["t"])
  q_ref = np.empty((n, 19), dtype=np.float64)
  dq_ref = np.empty((n, 19), dtype=np.float64)
  pos_err_m = np.empty((n, 2), dtype=np.float64)
  rot_err_rad = np.empty((n, 2), dtype=np.float64)
  iters = np.empty(n, dtype=np.int32)
  converged = np.empty(n, dtype=bool)
  step_ms = np.empty(n, dtype=np.float64)

  for k in range(n):
    pos_t = np.stack((ref["left_pos"][k], ref["right_pos"][k]), axis=0)
    quat_t = np.stack((ref["left_quat"][k], ref["right_quat"][k]), axis=0)
    t0 = time.perf_counter()
    q_k, dq_k, res = tracker.step(pos_t, quat_t)
    step_ms[k] = (time.perf_counter() - t0) * 1000.0
    q_ref[k] = q_k
    dq_ref[k] = dq_k
    pos_err_m[k] = res.pos_err_m
    rot_err_rad[k] = res.rot_err_rad
    iters[k] = res.iterations
    converged[k] = res.converged

  # Also benchmark 100 Hz online single-step + 4-step preview IK latency.
  tracker_100 = OnlineWholeBodyIKTracker(
    ik, dt=0.01, preview_offsets_s=DEFAULT_PREVIEW_OFFSETS_S
  )
  tracker_100.reset()
  preview_steps = [int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S]
  ik_100_step_ms = []
  ik_100_prev_ms = []
  for k in range(0, n, 5):
    pos_t = np.stack((ref["left_pos"][k], ref["right_pos"][k]), axis=0)
    quat_t = np.stack((ref["left_quat"][k], ref["right_quat"][k]), axis=0)
    t0 = time.perf_counter()
    q_now, dq_now, _ = tracker_100.step(pos_t, quat_t)
    t1 = time.perf_counter()
    p_idx = [min(k + s, n - 1) for s in preview_steps]
    pos_fut = np.stack((ref["left_pos"][p_idx], ref["right_pos"][p_idx]), axis=1)
    quat_fut = np.stack((ref["left_quat"][p_idx], ref["right_quat"][p_idx]), axis=1)
    tracker_100.solve_preview(q_now, dq_now, pos_fut, quat_fut)
    t2 = time.perf_counter()
    ik_100_step_ms.append((t1 - t0) * 1000.0)
    ik_100_prev_ms.append((t2 - t1) * 1000.0)

  timing = {
    "ik_500hz_mean_ms": float(np.mean(step_ms)),
    "ik_500hz_p95_ms": float(np.percentile(step_ms, 95)),
    "ik_500hz_max_ms": float(np.max(step_ms)),
    "ik_100hz_step_mean_ms": float(np.mean(ik_100_step_ms)),
    "ik_100hz_step_p95_ms": float(np.percentile(ik_100_step_ms, 95)),
    "ik_100hz_step_max_ms": float(np.max(ik_100_step_ms)),
    "ik_100hz_preview_mean_ms": float(np.mean(ik_100_prev_ms)),
    "ik_100hz_preview_p95_ms": float(np.percentile(ik_100_prev_ms, 95)),
    "ik_100hz_preview_max_ms": float(np.max(ik_100_prev_ms)),
    "ik_converged_count": int(np.sum(converged)),
    "ik_total_frames": int(n),
    "ik_mean_iters": float(np.mean(iters)),
    "ik_max_iters": int(np.max(iters)),
    "ik_pos_rmse_mm": float(np.sqrt(np.mean(pos_err_m**2)) * 1000.0),
    "ik_pos_max_mm": float(np.max(pos_err_m) * 1000.0),
    "ik_rot_rmse_deg": float(np.degrees(np.sqrt(np.mean(rot_err_rad**2)))),
    "ik_rot_max_deg": float(np.degrees(np.max(rot_err_rad))),
  }
  ik_data = {
    "t": ref["t"],
    "q_ref": q_ref,
    "dq_ref": dq_ref,
    "pos_err_m": pos_err_m,
    "rot_err_rad": rot_err_rad,
    "iters": iters,
    "converged": converged,
  }
  return ik_data, timing


def verify_replay(
  model: mj.MjModel,
  states: np.ndarray,
  vels: np.ndarray,
  ctrls: np.ndarray,
) -> float:
  """Deterministic native MuJoCo replay verification (must satisfy <= 1e-8)."""
  d = mj.MjData(model)
  d.qpos[:] = states[0]
  d.qvel[:] = vels[0]
  mj.mj_forward(model, d)
  max_err = 0.0
  for k in range(len(states) - 1):
    d.ctrl[:] = ctrls[k]
    mj.mj_step(model, d)
    err = max(
      float(np.max(np.abs(d.qpos - states[k + 1]))),
      float(np.max(np.abs(d.qvel - vels[k + 1]))),
    )
    if err > max_err:
      max_err = err
  return max_err


def run_mobile_rollout(
  model: mj.MjModel,
  ref: dict[str, np.ndarray],
  q_ref: np.ndarray,
  dq_ref: np.ndarray,
  mode: str,
  policy: Unit00RslRlPolicy | None = None,
  *,
  decimation: int = 5,
  causal_hold_base_preview: bool = False,
) -> tuple[dict[str, Any], dict[str, float]]:
  """Simulate one closed-loop 500 Hz rollout on native MuJoCo (fixed=False, NoSlip=1).

  ``mode`` in {"pd", "p4_zeroshot", "p6_mobile"}.
  """
  from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (
    DEFAULT_ACTION_CLIP,
    DEFAULT_RESIDUAL_SCALE,
  )

  n = len(ref["t"])
  d = mj.MjData(model)
  mj.mj_resetData(model, d)
  mj.mj_forward(model, d)

  effort_lim = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  res_scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float64)
  preview_steps = [int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S]

  obs_builder_p4: Unit00ActorObsBuilder | None = None
  obs_builder_p6: Unit00MobileActorObsBuilder | None = None
  if mode == "p4_zeroshot":
    obs_builder_p4 = Unit00ActorObsBuilder(model=model)
    obs_builder_p4.reset()
  elif mode == "p6_mobile":
    obs_builder_p6 = Unit00MobileActorObsBuilder(model=model, step_dt=decimation * DT)
    obs_builder_p6.reset()

  states = np.empty((n, model.nq), dtype=np.float64)
  vels = np.empty((n, model.nv), dtype=np.float64)
  ctrls = np.empty((n, model.nu), dtype=np.float64)
  wheel_torques = np.empty((n, 2), dtype=np.float64)
  subtree_com = np.empty((n, 3), dtype=np.float64)
  times = np.empty(n, dtype=np.float64)

  last_act = np.zeros(19, dtype=np.float32)
  delta_q = np.zeros(19, dtype=np.float64)
  obs_ms: list[float] = []
  inf_ms: list[float] = []

  vx_arr = ref["vx_cmd"]
  wz_arr = ref["wz_cmd"]
  base_id = model.body("base_link").id

  for k in range(n):
    q_body = d.qpos[-19:]
    dq_body = d.qvel[-19:]
    vb = world_to_body_planar_vel_np(d.qpos[2], d.qvel[0], d.qvel[1], d.qvel[2])

    if mode != "pd" and k % decimation == 0:
      p_idx = [min(k + s, n - 1) for s in preview_steps]
      t0 = time.perf_counter()
      if mode == "p4_zeroshot":
        assert obs_builder_p4 is not None and policy is not None
        obs = obs_builder_p4.build(
          q=q_body,
          dq=dq_body,
          q_ref=q_ref[k],
          dq_ref=dq_ref[k],
          future_q_ref=q_ref[p_idx],
          future_dq_ref=dq_ref[p_idx],
          last_action=last_act,
        )
      else:
        assert obs_builder_p6 is not None and policy is not None
        obs = obs_builder_p6.build(
          q=q_body,
          dq=dq_body,
          q_ref=q_ref[k],
          dq_ref=dq_ref[k],
          future_q_ref=q_ref[p_idx],
          future_dq_ref=dq_ref[p_idx],
          last_action=last_act,
          base_vel_body=vb,
          base_cmd_curr=np.array([vx_arr[k], wz_arr[k]]),
          future_base_cmd=np.column_stack((vx_arr[p_idx], wz_arr[p_idx])),
          causal_hold_base_preview=causal_hold_base_preview,
        )
      t1 = time.perf_counter()
      raw_act = policy.act(obs)
      t2 = time.perf_counter()
      obs_ms.append((t1 - t0) * 1000.0)
      inf_ms.append((t2 - t1) * 1000.0)
      clipped = np.clip(raw_act, -DEFAULT_ACTION_CLIP, DEFAULT_ACTION_CLIP)
      last_act = clipped.astype(np.float32)
      delta_q = clipped * res_scale

    w_c = wheel_ctrl(float(vx_arr[k]), float(wz_arr[k]), d.qvel[3:5])
    q_cmd = q_ref[k] + delta_q
    tau_b = np.clip(
      KP * (q_cmd - q_body) + KD * (dq_ref[k] - dq_body),
      -effort_lim,
      effort_lim,
    )
    d.ctrl[:2] = w_c
    d.ctrl[2:] = tau_b

    times[k] = float(d.time)
    states[k] = d.qpos
    vels[k] = d.qvel
    ctrls[k] = d.ctrl
    # Actual wheel joint torque after gear=5 and actuatorfrcrange=[-10, 10].
    wheel_torques[k] = np.clip(w_c * 5.0, -10.0, 10.0)
    # Body-frame CoM relative to base_link for dynamic stability / tipping audit.
    rb = d.xmat[base_id].reshape(3, 3)
    subtree_com[k] = rb.T @ (d.subtree_com[base_id] - d.xpos[base_id])

    if k < n - 1:
      mj.mj_step(model, d)

  replay_max = verify_replay(model, states, vels, ctrls)
  assert replay_max <= 1e-8, f"{mode} replay_max={replay_max:.3e} > 1e-8"

  timing = {
    "obs_mean_ms": float(np.mean(obs_ms)) if obs_ms else 0.0,
    "obs_p95_ms": float(np.percentile(obs_ms, 95)) if obs_ms else 0.0,
    "inf_mean_ms": float(np.mean(inf_ms)) if inf_ms else 0.0,
    "inf_p95_ms": float(np.percentile(inf_ms, 95)) if inf_ms else 0.0,
    "inf_max_ms": float(np.max(inf_ms)) if inf_ms else 0.0,
    "replay_max": float(replay_max),
  }
  payload = {
    "t": times,
    "state": states,
    "vel": vels,
    "ctrl": ctrls,
    "tau": ctrls[:, 2:],
    "wheel_ctrl": ctrls[:, :2],
    "wheel_torque": wheel_torques,
    "com_local": subtree_com,
    "replay_max": replay_max,
    "version": version("mujoco"),
    "names": list(BODY_JOINTS),
  }
  return payload, timing


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("out_dir", type=Path, help="Output directory (e.g. docs/benchmarks/unit00_p6)")
  ap.add_argument(
    "--p4-checkpoint",
    type=Path,
    default=Path(
      "logs/rsl_rl/gensong_unit00_tracking_100hz/2026-12-18_18-59-13_p4_round2_100hz/model_4750.pt"
    ),
  )
  ap.add_argument("--p6-checkpoint", type=Path, default=None)
  ap.add_argument("--skip-p6", action="store_true")
  args = ap.parse_args()

  out = args.out_dir
  out.mkdir(parents=True, exist_ok=True)

  ref = reference_grid()
  wire = command_id(
    ref["times_knot"],
    ref["left_knot"],
    ref["right_knot"],
    ref["vx_knot"],
    ref["wz_knot"],
  )
  np.savez_compressed(
    out / "command.npz",
    times=ref["times_knot"],
    left=ref["left_knot"],
    right=ref["right_knot"],
    vx_cmd=ref["vx_knot"],
    wz_cmd=ref["wz_knot"],
    command_id=wire,
  )
  np.savez_compressed(
    out / "reference.npz",
    t=ref["t"],
    left_pos=ref["left_pos"],
    left_zyx=ref["left_zyx"],
    left_quat=ref["left_quat"],
    right_pos=ref["right_pos"],
    right_zyx=ref["right_zyx"],
    right_quat=ref["right_quat"],
    vx_cmd=ref["vx_cmd"],
    wz_cmd=ref["wz_cmd"],
    base_pose_ref=ref["base_pose_ref"],
    command_id=wire,
  )

  m_fixed = plant(SCENE_XML, fixed=True, noslip=1)
  m_mobile = plant(SCENE_XML, fixed=False, noslip=1)

  print("Solving 10,001-frame causal 19-DoF whole-body IK...", flush=True)
  ik_data, ik_timing = solve_causal_ik_500hz(m_fixed, ref)
  np.savez_compressed(out / "ik_reference.npz", **ik_data, command_id=wire)
  print(
    f"IK done: converged={ik_timing['ik_converged_count']}/{ik_timing['ik_total_frames']}, "
    f"pos_max={ik_timing['ik_pos_max_mm']:.6f} mm, rot_max={ik_timing['ik_rot_max_deg']:.6f} deg, "
    f"100Hz step+prev={ik_timing['ik_100hz_step_mean_ms']:.2f}+{ik_timing['ik_100hz_preview_mean_ms']:.2f} ms",
    flush=True,
  )

  timing_all: dict[str, Any] = {"command_id": wire, "ik": ik_timing}

  print("Running Wheel + Pure PD...", flush=True)
  pd_data, pd_timing = run_mobile_rollout(
    m_mobile, ref, ik_data["q_ref"], ik_data["dq_ref"], mode="pd"
  )
  np.savez_compressed(out / "mobile_pd.npz", **pd_data, command_id=wire)
  timing_all["mobile_pd"] = pd_timing
  print(f"Pure PD done: replay_max={pd_timing['replay_max']:.2e}", flush=True)

  print(f"Running Wheel + P4 Fixed-Base RL zero-shot ({args.p4_checkpoint})...", flush=True)
  p4_policy = Unit00RslRlPolicy(args.p4_checkpoint)
  p4_data, p4_timing = run_mobile_rollout(
    m_mobile, ref, ik_data["q_ref"], ik_data["dq_ref"], mode="p4_zeroshot", policy=p4_policy
  )
  np.savez_compressed(out / "mobile_p4_zeroshot.npz", **p4_data, command_id=wire)
  timing_all["mobile_p4_zeroshot"] = p4_timing
  print(
    f"P4 zero-shot done: replay_max={p4_timing['replay_max']:.2e}, "
    f"obs={p4_timing['obs_mean_ms']:.2f} ms, inf={p4_timing['inf_mean_ms']:.3f} ms",
    flush=True,
  )

  if not args.skip_p6 and args.p6_checkpoint is not None:
    print(f"Running Wheel + P6 Mobile RL ({args.p6_checkpoint})...", flush=True)
    p6_policy = Unit00RslRlPolicy(
      args.p6_checkpoint, expected_obs_dim=MOBILE_ACTOR_OBS_DIM
    )
    p6_data, p6_timing = run_mobile_rollout(
      m_mobile,
      ref,
      ik_data["q_ref"],
      ik_data["dq_ref"],
      mode="p6_mobile",
      policy=p6_policy,
      causal_hold_base_preview=False,
    )
    np.savez_compressed(out / "mobile_p6_rl.npz", **p6_data, command_id=wire)
    timing_all["mobile_p6_rl"] = p6_timing

    print("Running Wheel + P6 Mobile RL (causal constant-hold base preview)...", flush=True)
    p6c_data, p6c_timing = run_mobile_rollout(
      m_mobile,
      ref,
      ik_data["q_ref"],
      ik_data["dq_ref"],
      mode="p6_mobile",
      policy=p6_policy,
      causal_hold_base_preview=True,
    )
    np.savez_compressed(out / "mobile_p6_rl_causal.npz", **p6c_data, command_id=wire)
    timing_all["mobile_p6_rl_causal"] = p6c_timing
    total_100hz_mean = (
      ik_timing["ik_100hz_step_mean_ms"]
      + ik_timing["ik_100hz_preview_mean_ms"]
      + p6_timing["obs_mean_ms"]
      + p6_timing["inf_mean_ms"]
    )
    timing_all["online_100hz_total_mean_ms"] = float(total_100hz_mean)
    print(
      f"P6 Mobile RL done: replay_max={p6_timing['replay_max']:.2e}, "
      f"online 100Hz total mean={total_100hz_mean:.2f} ms (budget 10.0 ms)",
      flush=True,
    )

  (out / "timing.json").write_text(
    json.dumps(timing_all, indent=2) + "\n", encoding="utf-8"
  )
  (out / "config.json").write_text(
    json.dumps(
      {
        "duration_s": DURATION,
        "dt_s": DT,
        "windows": WINDOWS,
        "command_id": wire,
        "p4_checkpoint": str(args.p4_checkpoint),
        "p6_checkpoint": str(args.p6_checkpoint) if args.p6_checkpoint else None,
      },
      indent=2,
    )
    + "\n",
    encoding="utf-8",
  )


if __name__ == "__main__":
  main()
