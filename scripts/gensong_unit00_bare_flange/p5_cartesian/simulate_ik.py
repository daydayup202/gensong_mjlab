"""Run online 19-DoF whole-body IK + Pure PD and IK + 100 Hz RL on the P5 suite."""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  DT,
  KD,
  KP,
  WINDOWS,
  cartesian_knots,
  cartesian_reference,
  command_id,
  plant,
  preview_cartesian,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.ik import (
  OnlineWholeBodyIKTracker,
  Unit00WholeBodyIK,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import DEFAULT_PREVIEW_OFFSETS_S
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
  Unit00ActorObsBuilder,
  Unit00RslRlPolicy,
)


def solve_causal_ik_500hz(
  model: mj.MjModel,
  ref: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
  """Solve 500 Hz causal 19-DoF IK reference strictly frame-by-frame (zero lookahead)."""
  ik = Unit00WholeBodyIK(model)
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
    t0 = time.perf_counter()
    qk, dqk, sol = tracker.step(ref["pos"][k], ref["quat"][k], dt_step=DT)
    step_ms[k] = (time.perf_counter() - t0) * 1000.0
    q_ref[k] = qk
    dq_ref[k] = dqk
    pos_err_m[k] = sol.pos_err_m
    rot_err_rad[k] = sol.rot_err_rad
    iters[k] = sol.iterations
    converged[k] = sol.converged

  # Skip initial 20 frames for warm timing stats
  warm = step_ms[20:]
  timing = {
    "ik_500hz_mean_ms": float(np.mean(warm)),
    "ik_500hz_p95_ms": float(np.percentile(warm, 95)),
    "ik_500hz_max_ms": float(np.max(warm)),
    "ik_500hz_mean_iters": float(np.mean(iters)),
    "ik_500hz_max_iters": int(np.max(iters)),
    "ik_500hz_converged_all": bool(np.all(converged)),
  }
  ik_ref = dict(
    t=ref["t"],
    q=q_ref,
    dq=dq_ref,
    pos_err_m=pos_err_m,
    rot_err_rad=rot_err_rad,
    iters=iters,
    converged=converged,
  )
  return ik_ref, timing


def rollout_ik_pd(
  model: mj.MjModel,
  ref: dict[str, np.ndarray],
  ik_ref: dict[str, np.ndarray],
  cmd_hash: str,
) -> dict[str, Any]:
  """Closed-loop native MuJoCo rollout for IK + pure 500 Hz PD."""
  limit = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  d = mj.MjData(model)
  n = len(ref["t"])
  rows = np.empty((n, 1 + model.nq + model.nv + 19), dtype=np.float64)

  for k in range(n):
    q = d.qpos.copy()
    v = d.qvel.copy()
    tau = np.clip(
      KP * (ik_ref["q"][k] - q[-19:]) + KD * (ik_ref["dq"][k] - v[-19:]),
      -limit,
      limit,
    )
    rows[k, 0] = float(d.time)
    rows[k, 1 : 1 + model.nq] = q
    rows[k, 1 + model.nq : 1 + model.nq + model.nv] = v
    rows[k, -19:] = tau
    d.ctrl[:2] = 0.0
    d.ctrl[2:] = tau
    mj.mj_step(model, d)

  assert np.isfinite(rows).all()
  np.testing.assert_allclose(rows[:, 0], ref["t"], rtol=0, atol=1e-10)
  return dict(
    t=rows[:, 0],
    state=rows[:, 1 : 1 + model.nq],
    vel=rows[:, 1 + model.nq : -19],
    tau=rows[:, -19:],
    q_ref=ik_ref["q"],
    dq_ref=ik_ref["dq"],
    command=cmd_hash,
    names=np.asarray(BODY_JOINTS),
    version=mj.__version__,
    preview_s=0.0,
  )


def rollout_ik_rl_online(
  model: mj.MjModel,
  ref: dict[str, np.ndarray],
  ik_ref: dict[str, np.ndarray],
  policy: Unit00RslRlPolicy,
  cmd_hash: str,
  *,
  decimation: int = 5,
  action_scale_mult: float = 1.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
  """Closed-loop native MuJoCo rollout for online IK + 100 Hz RL + 500 Hz PD.

  At each 100 Hz policy step (every ``decimation=5`` physics steps), preview
  joint targets at ``(20, 40, 80, 160 ms)`` are solved strictly online from
  ``preview_cartesian(ref, k)`` (within the 0.30 s MPC-equivalent preview
  horizon) with zero future leakage.
  """
  from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (
    DEFAULT_ACTION_CLIP,
    DEFAULT_RESIDUAL_SCALE,
  )

  limit = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  res_scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float64) * float(
    action_scale_mult
  )
  preview_steps = tuple(int(round(off / DT)) for off in DEFAULT_PREVIEW_OFFSETS_S)

  ik = Unit00WholeBodyIK(model)
  preview_tracker = OnlineWholeBodyIKTracker(
    ik, dt=DT * decimation, preview_offsets_s=DEFAULT_PREVIEW_OFFSETS_S
  )
  preview_tracker.reset()
  obs_builder = Unit00ActorObsBuilder(model=model)
  obs_builder.reset()

  d = mj.MjData(model)
  n = len(ref["t"])
  rows = np.empty((n, 1 + model.nq + model.nv + 19), dtype=np.float64)
  last_action = np.zeros(19, dtype=np.float32)
  delta_q = np.zeros(19, dtype=np.float64)

  t_ik_step_100hz: list[float] = []
  t_ik_prev_100hz: list[float] = []
  t_obs_100hz: list[float] = []
  t_act_100hz: list[float] = []

  # Separate online 100 Hz tracker solely for benchmarking true single-step
  # 100 Hz IK latency on the exact same trajectory.
  bench_tracker = OnlineWholeBodyIKTracker(
    Unit00WholeBodyIK(model), dt=DT * decimation, preview_offsets_s=DEFAULT_PREVIEW_OFFSETS_S
  )
  bench_tracker.reset()

  for k in range(n):
    q = d.qpos.copy()
    v = d.qvel.copy()
    q_ref_k = ik_ref["q"][k]
    dq_ref_k = ik_ref["dq"][k]

    if k % decimation == 0:
      # Measure 100 Hz single-step IK timing on the exact same Cartesian target
      ts0 = time.perf_counter()
      _, _, _ = bench_tracker.step(ref["pos"][k], ref["quat"][k], dt_step=DT * decimation)
      ts1 = time.perf_counter()

      # Solve 4-point lookahead preview strictly from the 0.30 s Cartesian window
      prev_pos, prev_quat = preview_cartesian(ref, k)
      max_idx = len(prev_pos) - 1
      p_idx = [min(s, max_idx) for s in preview_steps]
      fut_q, fut_dq = preview_tracker.solve_preview(
        q_ref_k, dq_ref_k, prev_pos[p_idx], prev_quat[p_idx]
      )
      ts2 = time.perf_counter()

      obs = obs_builder.build(
        q=q[-19:],
        dq=v[-19:],
        q_ref=q_ref_k,
        dq_ref=dq_ref_k,
        future_q_ref=fut_q,
        future_dq_ref=fut_dq,
        last_action=last_action,
      )
      ts3 = time.perf_counter()

      raw_act = policy.act(obs)
      ts4 = time.perf_counter()

      clipped = np.clip(raw_act, -DEFAULT_ACTION_CLIP, DEFAULT_ACTION_CLIP)
      last_action = clipped.astype(np.float32)
      delta_q = clipped * res_scale

      if k >= 50:  # exclude initial JIT/cache warmup
        t_ik_step_100hz.append((ts1 - ts0) * 1000.0)
        t_ik_prev_100hz.append((ts2 - ts1) * 1000.0)
        t_obs_100hz.append((ts3 - ts2) * 1000.0)
        t_act_100hz.append((ts4 - ts3) * 1000.0)

    q_cmd = q_ref_k + delta_q
    tau = np.clip(
      KP * (q_cmd - q[-19:]) + KD * (dq_ref_k - v[-19:]),
      -limit,
      limit,
    )
    rows[k, 0] = float(d.time)
    rows[k, 1 : 1 + model.nq] = q
    rows[k, 1 + model.nq : 1 + model.nq + model.nv] = v
    rows[k, -19:] = tau
    d.ctrl[:2] = 0.0
    d.ctrl[2:] = tau
    mj.mj_step(model, d)

  assert np.isfinite(rows).all()
  np.testing.assert_allclose(rows[:, 0], ref["t"], rtol=0, atol=1e-10)

  # Optional GPU policy timing benchmark if CUDA is available.
  gpu_policy_ms: dict[str, float] | None = None
  if torch.cuda.is_available():
    dev = torch.device("cuda")
    layers_gpu = [(w.to(dev), b.to(dev)) for w, b in policy._layers]
    mean_g = None if policy._obs_mean is None else policy._obs_mean.to(dev)
    std_g = None if policy._obs_std is None else policy._obs_std.to(dev)
    x_dummy = torch.zeros(354, device=dev, dtype=torch.float32)
    with torch.no_grad():
      for _ in range(50):
        x = (
          (x_dummy - mean_g) / (std_g + policy._obs_eps)
          if mean_g is not None and std_g is not None
          else x_dummy
        )
        for i, (w, b) in enumerate(layers_gpu):
          x = torch.nn.functional.linear(x, w, b)
          if i < len(layers_gpu) - 1:
            x = torch.nn.functional.elu(x)
      torch.cuda.synchronize()
      gt = []
      for _ in range(500):
        g0 = time.perf_counter()
        x = (
          (x_dummy - mean_g) / (std_g + policy._obs_eps)
          if mean_g is not None and std_g is not None
          else x_dummy
        )
        for i, (w, b) in enumerate(layers_gpu):
          x = torch.nn.functional.linear(x, w, b)
          if i < len(layers_gpu) - 1:
            x = torch.nn.functional.elu(x)
        torch.cuda.synchronize()
        gt.append((time.perf_counter() - g0) * 1000.0)
      gpu_policy_ms = {
        "mean_ms": float(np.mean(gt)),
        "p95_ms": float(np.percentile(gt, 95)),
      }

  tot = (
    np.asarray(t_ik_step_100hz)
    + np.asarray(t_ik_prev_100hz)
    + np.asarray(t_obs_100hz)
    + np.asarray(t_act_100hz)
  )
  timing = {
    "policy_hz": round(1.0 / (DT * decimation), 2),
    "budget_ms": 1000.0 * DT * decimation,
    "ik_100hz_step_mean_ms": float(np.mean(t_ik_step_100hz)),
    "ik_100hz_step_p95_ms": float(np.percentile(t_ik_step_100hz, 95)),
    "ik_100hz_step_max_ms": float(np.max(t_ik_step_100hz)),
    "ik_4prev_mean_ms": float(np.mean(t_ik_prev_100hz)),
    "ik_4prev_p95_ms": float(np.percentile(t_ik_prev_100hz, 95)),
    "rl_obs_cpu_mean_ms": float(np.mean(t_obs_100hz)),
    "rl_obs_cpu_p95_ms": float(np.percentile(t_obs_100hz, 95)),
    "rl_policy_cpu_mean_ms": float(np.mean(t_act_100hz)),
    "rl_policy_cpu_p95_ms": float(np.percentile(t_act_100hz, 95)),
    "total_online_cpu_mean_ms": float(np.mean(tot)),
    "total_online_cpu_p95_ms": float(np.percentile(tot, 95)),
    "total_online_cpu_max_ms": float(np.max(tot)),
    "rl_policy_gpu": gpu_policy_ms,
  }
  trace = dict(
    t=rows[:, 0],
    state=rows[:, 1 : 1 + model.nq],
    vel=rows[:, 1 + model.nq : -19],
    tau=rows[:, -19:],
    q_ref=ik_ref["q"],
    dq_ref=ik_ref["dq"],
    command=cmd_hash,
    names=np.asarray(BODY_JOINTS),
    version=mj.__version__,
    preview_s=0.3,
    decimation=decimation,
    checkpoint=str(policy.checkpoint_path),
  )
  return trace, timing


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Run P5 Cartesian benchmark for IK+PD and zero-shot IK+100Hz RL."
  )
  parser.add_argument("out", type=Path)
  parser.add_argument(
    "--checkpoint",
    type=Path,
    default=Path(
      "logs/rsl_rl/gensong_unit00_tracking_100hz/"
      "2026-12-18_18-59-13_p4_round2_100hz/model_4750.pt"
    ),
  )
  parser.add_argument("--decimation", type=int, default=5)
  parser.add_argument("--overwrite", action="store_true")
  args = parser.parse_args()

  torch.set_num_threads(1)
  out = args.out
  out.mkdir(parents=True, exist_ok=True)
  if (out / "command.npz").exists() and not args.overwrite:
    parser.error("Use a fresh output directory or pass --overwrite")

  times, left_k, right_k = cartesian_knots()
  cmd_hash = command_id(times, left_k, right_k)
  ref = cartesian_reference()
  np.savez(out / "command.npz", times=times, left=left_k, right=right_k)
  np.savez_compressed(
    out / "reference.npz",
    t=ref["t"],
    left_pose6=ref["left_pose6"],
    right_pose6=ref["right_pose6"],
    pos=ref["pos"],
    zyx=ref["zyx"],
    quat=ref["quat"],
    rot=ref["rot"],
    trajectory=ref["trajectory"],
  )

  model = plant(SCENE_XML, fixed=True, noslip=1)
  ik_ref, ik_timing = solve_causal_ik_500hz(model, ref)
  low, high = model.jnt_range[-19:].T
  assert np.all((low <= ik_ref["q"]) & (ik_ref["q"] <= high)), "IK exceeded joint limits"
  np.savez_compressed(
    out / "ik_reference.npz",
    t=ik_ref["t"],
    q=ik_ref["q"],
    dq=ik_ref["dq"],
    pos_err_m=ik_ref["pos_err_m"],
    rot_err_rad=ik_ref["rot_err_rad"],
    iters=ik_ref["iters"],
    converged=ik_ref["converged"],
  )
  print(
    f"IK 500Hz: converged={ik_timing['ik_500hz_converged_all']} "
    f"mean_iters={ik_timing['ik_500hz_mean_iters']:.2f} "
    f"pos_max={ik_ref['pos_err_m'].max() * 1e3:.6f} mm "
    f"rot_max={np.degrees(ik_ref['rot_err_rad'].max()):.6f} deg",
    flush=True,
  )

  pd_trace = rollout_ik_pd(model, ref, ik_ref, cmd_hash)
  np.savez_compressed(out / "ik_pd.npz", **pd_trace)
  print(
    f"IK+PD: max_tau_pct={np.max(np.abs(pd_trace['tau']) / BODY_EFFORT_LIMITS) * 100:.1f}%",
    flush=True,
  )

  policy = Unit00RslRlPolicy(args.checkpoint)
  rl_trace, rl_timing = rollout_ik_rl_online(
    model, ref, ik_ref, policy, cmd_hash, decimation=args.decimation
  )
  np.savez_compressed(out / "ik_rl.npz", **rl_trace)
  print(
    f"IK+RL: max_tau_pct={np.max(np.abs(rl_trace['tau']) / BODY_EFFORT_LIMITS) * 100:.1f}% | "
    f"online 100Hz CPU total={rl_timing['total_online_cpu_mean_ms']:.3f} ms "
    f"(p95={rl_timing['total_online_cpu_p95_ms']:.3f} ms / budget={rl_timing['budget_ms']:.1f} ms)",
    flush=True,
  )

  timing = {**ik_timing, **rl_timing}
  (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")

  config = dict(
    command=cmd_hash,
    dt=DT,
    duration_s=float(ref["t"][-1]),
    windows=WINDOWS,
    kp=KP.tolist(),
    kd=KD.tolist(),
    limits=list(BODY_EFFORT_LIMITS),
    order=list(BODY_JOINTS),
    initial="zero",
    fixed="remove planar joints and wheel contacts",
    preview_s=0.3,
    decimation=args.decimation,
    checkpoint=str(args.checkpoint),
    version={pkg: version(pkg) for pkg in ["numpy", "mujoco", "torch"]},
  )
  (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
  main()
