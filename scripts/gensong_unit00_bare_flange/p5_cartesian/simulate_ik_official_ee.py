"""Run strictly-causal IK + Pure PD and zero-shot IK + 100 Hz RL on the official 4-stage EE test.

Receives the EXACT same 20 Hz zero-lookahead (``lead=0.0``) command stream as
``kuavo-ros2/src/humanoid_controllers/scripts/gensong_handv2_acceptance_test.py``
(181.5 s, 23 segments, ``amp=0.04 m``, ``freq=0.75 Hz``, fixed ``quat_xyzw=[0,0,0,1]``),
passes ONLY the current 20 Hz command through a unified strictly-causal online
2nd-order Cartesian shaper (zero future preview, zero stage-label hints), solves
19-DoF whole-body IK, and runs closed-loop 500 Hz native MuJoCo (``NoSlip=1``).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
from scripts.gensong_unit00_bare_flange.p5_cartesian.official_ee_protocol import (
  CMD_SUBSTEPS,
  QUAT_WXYZ,
  build_official_stream,
  score_official_metrics,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  DT,
  KD,
  KP,
  ZERO_FLANGE_POS,
  ZERO_FLANGE_ZYX,
  plant,
  zyx_to_quat_wxyz,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.ik import (
  OnlineWholeBodyIKTracker,
  Unit00WholeBodyIK,
  quat_mul_np,
  quat_rotvec_error_np,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import (
  DEFAULT_ACTION_CLIP,
  DEFAULT_RESIDUAL_SCALE,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.commands import DEFAULT_PREVIEW_OFFSETS_S
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
  Unit00ActorObsBuilder,
  Unit00RslRlPolicy,
)


def _rotvec_to_quat_wxyz(rotvec: np.ndarray) -> np.ndarray:
  ang = np.linalg.norm(rotvec, axis=-1, keepdims=True)
  half = 0.5 * ang
  sinc = np.where(
    ang > 1e-8, np.sin(half) / np.maximum(ang, 1e-12), 0.5 - ang * ang / 48.0
  )
  return np.concatenate((np.cos(half), rotvec * sinc), axis=-1)


class CausalCartesianShaper:
  """Strictly-causal 500 Hz online Cartesian smoother for 20 Hz step/sine streams.

  Consumes ONLY the latest already-received 20 Hz command (zero lookahead).
  Uses critically damped 2nd-order dynamics with velocity/acceleration bounds
  so 30-57 mm P2P steps transition smoothly with zero overshoot while 0.75 Hz
  +-40 mm sine/combo commands pass without velocity/acceleration clipping.
  """

  def __init__(
    self,
    *,
    wn: float = 45.0,
    v_max: float = 0.45,
    a_max: float = 6.0,
    w_rot_max: float = 2.0,
  ) -> None:
    self.wn = float(wn)
    self.v_max = float(v_max)
    self.a_max = float(a_max)
    self.w_rot_max = float(w_rot_max)
    self.pos = ZERO_FLANGE_POS.copy()
    self.vel = np.zeros((2, 3), dtype=np.float64)
    self.quat = zyx_to_quat_wxyz(ZERO_FLANGE_ZYX).copy()

  def step(
    self, target_pos: np.ndarray, target_quat: np.ndarray, dt: float = DT
  ) -> tuple[np.ndarray, np.ndarray]:
    acc = self.wn * self.wn * (target_pos - self.pos) - 2.0 * self.wn * self.vel
    acc_norm = np.linalg.norm(acc, axis=-1, keepdims=True)
    acc = np.where(acc_norm > self.a_max, acc * (self.a_max / np.maximum(acc_norm, 1e-12)), acc)
    self.vel = self.vel + acc * dt
    vel_norm = np.linalg.norm(self.vel, axis=-1, keepdims=True)
    self.vel = np.where(
      vel_norm > self.v_max, self.vel * (self.v_max / np.maximum(vel_norm, 1e-12)), self.vel
    )
    self.pos = self.pos + self.vel * dt

    # Strictly-causal bounded angular-velocity slerp toward target_quat
    rot_err = quat_rotvec_error_np(self.quat, target_quat)  # (2, 3)
    ang = np.linalg.norm(rot_err, axis=-1, keepdims=True)
    max_step = self.w_rot_max * dt
    scale = np.minimum(1.0, max_step / np.maximum(ang, 1e-12))
    dq = _rotvec_to_quat_wxyz(rot_err * scale)
    self.quat = quat_mul_np(dq, self.quat)
    self.quat /= np.linalg.norm(self.quat, axis=-1, keepdims=True)
    return self.pos.copy(), self.quat.copy()

  def causal_constant_target_rollout(
    self,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    offsets_s: tuple[float, ...],
  ) -> tuple[np.ndarray, np.ndarray]:
    """Predict future shaper poses assuming ONLY the current target holds constant."""
    pos = self.pos.copy()
    vel = self.vel.copy()
    quat = self.quat.copy()
    steps = [int(round(off / DT)) for off in offsets_s]
    max_s = max(steps)
    out_pos = np.empty((len(steps), 2, 3), dtype=np.float64)
    out_quat = np.empty((len(steps), 2, 4), dtype=np.float64)
    step_to_idx = {s: i for i, s in enumerate(steps)}
    for s in range(1, max_s + 1):
      acc = self.wn * self.wn * (target_pos - pos) - 2.0 * self.wn * vel
      acc_norm = np.linalg.norm(acc, axis=-1, keepdims=True)
      acc = np.where(acc_norm > self.a_max, acc * (self.a_max / np.maximum(acc_norm, 1e-12)), acc)
      vel = vel + acc * DT
      vel_norm = np.linalg.norm(vel, axis=-1, keepdims=True)
      vel = np.where(vel_norm > self.v_max, vel * (self.v_max / np.maximum(vel_norm, 1e-12)), vel)
      pos = pos + vel * DT
      rot_err = quat_rotvec_error_np(quat, target_quat)
      ang = np.linalg.norm(rot_err, axis=-1, keepdims=True)
      dq = _rotvec_to_quat_wxyz(rot_err * np.minimum(1.0, (self.w_rot_max * DT) / np.maximum(ang, 1e-12)))
      quat = quat_mul_np(dq, quat)
      quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
      if s in step_to_idx:
        idx = step_to_idx[s]
        out_pos[idx] = pos
        out_quat[idx] = quat
    return out_pos, out_quat


def solve_causal_stream_ik(
  model: mj.MjModel, stream: dict[str, Any]
) -> dict[str, np.ndarray]:
  """Shape the 20 Hz stream strictly causally and solve 500 Hz 19-DoF IK."""
  cmd_l = stream["cmd_l"]
  cmd_r = stream["cmd_r"]
  n_cmd = len(cmd_l)
  n_phy = n_cmd * CMD_SUBSTEPS
  target_quat = np.stack((QUAT_WXYZ, QUAT_WXYZ), axis=0)

  shaper = CausalCartesianShaper()
  ik = Unit00WholeBodyIK(model)
  tracker = OnlineWholeBodyIKTracker(ik, dt=DT)
  tracker.reset()

  shaped_pos = np.empty((n_phy, 2, 3), dtype=np.float64)
  shaped_quat = np.empty((n_phy, 2, 4), dtype=np.float64)
  q_ref = np.empty((n_phy, 19), dtype=np.float64)
  dq_ref = np.empty((n_phy, 19), dtype=np.float64)
  pos_err_m = np.empty((n_phy, 2), dtype=np.float64)
  rot_err_rad = np.empty((n_phy, 2), dtype=np.float64)
  converged = np.empty(n_phy, dtype=bool)
  # Pre-store causal constant-target 4-step preview at 100 Hz (every 5 steps)
  n_pol = (n_phy + 4) // 5
  fut_q_100hz = np.empty((n_pol, 4, 19), dtype=np.float64)
  fut_dq_100hz = np.empty((n_pol, 4, 19), dtype=np.float64)
  prev_tracker = OnlineWholeBodyIKTracker(
    ik, dt=DT * 5, preview_offsets_s=DEFAULT_PREVIEW_OFFSETS_S
  )

  last_pos = np.full((2, 3), np.nan)
  last_quat = np.full((2, 4), np.nan)
  last_q = np.zeros(19, dtype=np.float64)
  last_pe = np.zeros(2, dtype=np.float64)
  last_re = np.zeros(2, dtype=np.float64)

  for k in range(n_phy):
    cidx = k // CMD_SUBSTEPS
    t_pos = np.stack((cmd_l[cidx], cmd_r[cidx]), axis=0)
    sp, sq = shaper.step(t_pos, target_quat, dt=DT)
    shaped_pos[k] = sp
    shaped_quat[k] = sq

    # Skip redundant IK solve during pure steady-state hold (delta < 1e-10)
    if (
      np.max(np.abs(sp - last_pos)) < 1e-10
      and np.max(np.abs(sq - last_quat)) < 1e-10
    ):
      q_ref[k] = last_q
      dq_ref[k] = 0.0
      pos_err_m[k] = last_pe
      rot_err_rad[k] = last_re
      converged[k] = True
    else:
      qk, dqk, sol = tracker.step(sp, sq, dt_step=DT)
      q_ref[k] = qk
      dq_ref[k] = dqk
      pos_err_m[k] = sol.pos_err_m
      rot_err_rad[k] = sol.rot_err_rad
      converged[k] = sol.converged
      last_pos = sp
      last_quat = sq
      last_q = qk
      last_pe = sol.pos_err_m
      last_re = sol.rot_err_rad

    if k % 15000 == 0 and k > 0:
      print(f"  causal IK progress {k}/{n_phy}...", flush=True)
    if k % 5 == 0:
      pidx = k // 5
      if float(np.max(np.abs(shaper.vel))) < 1e-7 and float(np.max(np.abs(t_pos - sp))) < 1e-7:
        fut_q_100hz[pidx] = q_ref[k]
        fut_dq_100hz[pidx] = 0.0
      else:
        fp, fq = shaper.causal_constant_target_rollout(
          t_pos, target_quat, DEFAULT_PREVIEW_OFFSETS_S
        )
        fq_ref, fdq_ref = prev_tracker.solve_preview(q_ref[k], dq_ref[k], fp, fq)
        fut_q_100hz[pidx] = fq_ref
        fut_dq_100hz[pidx] = fdq_ref

  return {
    "shaped_pos": shaped_pos,
    "shaped_quat": shaped_quat,
    "q": q_ref,
    "dq": dq_ref,
    "pos_err_m": pos_err_m,
    "rot_err_rad": rot_err_rad,
    "converged": converged,
    "fut_q_100hz": fut_q_100hz,
    "fut_dq_100hz": fut_dq_100hz,
  }


def rollout_controller(
  model: mj.MjModel,
  stream: dict[str, Any],
  ik_ref: dict[str, np.ndarray],
  policy: Unit00RslRlPolicy | None,
  *,
  decimation: int = 5,
) -> dict[str, Any]:
  limit = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
  res_scale = np.asarray(DEFAULT_RESIDUAL_SCALE, dtype=np.float64)
  n_phy = len(stream["ref_t"])
  d = mj.MjData(model)

  obs_builder = Unit00ActorObsBuilder(model=model) if policy is not None else None
  if obs_builder is not None:
    obs_builder.reset()
  last_action = np.zeros(19, dtype=np.float32)
  delta_q = np.zeros(19, dtype=np.float64)

  times = np.empty(n_phy, dtype=np.float64)
  states = np.empty((n_phy, model.nq), dtype=np.float64)
  vels = np.empty((n_phy, model.nv), dtype=np.float64)
  taus = np.empty((n_phy, 19), dtype=np.float64)

  q_ref = ik_ref["q"]
  dq_ref = ik_ref["dq"]
  fut_q_100hz = ik_ref["fut_q_100hz"]
  fut_dq_100hz = ik_ref["fut_dq_100hz"]

  for k in range(n_phy):
    q = d.qpos.copy()
    v = d.qvel.copy()
    if policy is not None and obs_builder is not None and k % decimation == 0:
      pidx = k // decimation
      obs = obs_builder.build(
        q=q[-19:],
        dq=v[-19:],
        q_ref=q_ref[k],
        dq_ref=dq_ref[k],
        future_q_ref=fut_q_100hz[pidx],
        future_dq_ref=fut_dq_100hz[pidx],
        last_action=last_action,
      )
      clipped = np.clip(policy.act(obs), -DEFAULT_ACTION_CLIP, DEFAULT_ACTION_CLIP)
      last_action = clipped.astype(np.float32)
      delta_q = clipped * res_scale

    q_cmd = q_ref[k] + delta_q
    tau = np.clip(KP * (q_cmd - q[-19:]) + KD * (dq_ref[k] - v[-19:]), -limit, limit)
    times[k] = float(d.time)
    states[k] = q
    vels[k] = v
    taus[k] = tau
    d.ctrl[:2] = 0.0
    d.ctrl[2:] = tau
    mj.mj_step(model, d)

  return {
    "t": times,
    "state": states,
    "vel": vels,
    "tau": taus,
    "command": stream["command_id"],
    "names": np.asarray(BODY_JOINTS),
    "version": mj.__version__,
  }


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Run IK+PD and zero-shot IK+100Hz RL on the exact kuavo-ros2 official 4-stage EE test."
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
  args = parser.parse_args()
  torch.set_num_threads(1)
  args.out.mkdir(parents=True, exist_ok=True)

  stream = build_official_stream()
  model = plant(SCENE_XML, fixed=True, noslip=1)

  t0 = time.perf_counter()
  ik_ref = solve_causal_stream_ik(model, stream)
  print(
    f"Causal IK 181.5s solved in {time.perf_counter() - t0:.1f}s | "
    f"converged={bool(np.all(ik_ref['converged']))} "
    f"pos_max={ik_ref['pos_err_m'].max() * 1e3:.6f} mm "
    f"rot_max={np.degrees(ik_ref['rot_err_rad'].max()):.6f} deg "
    f"max_dq={np.max(np.abs(ik_ref['dq'])):.3f} rad/s",
    flush=True,
  )
  np.savez_compressed(
    args.out / "ik_official_ref.npz",
    shaped_pos=ik_ref["shaped_pos"],
    shaped_quat=ik_ref["shaped_quat"],
    q=ik_ref["q"],
    dq=ik_ref["dq"],
    pos_err_m=ik_ref["pos_err_m"],
    rot_err_rad=ik_ref["rot_err_rad"],
    converged=ik_ref["converged"],
  )

  d = mj.MjData(model)
  fids = [model.body(name).id for name in FLANGES]
  limits = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)

  for name, pol in (
    ("ik_pd_official", None),
    ("ik_rl_official", Unit00RslRlPolicy(args.checkpoint)),
  ):
    t1 = time.perf_counter()
    trace = rollout_controller(model, stream, ik_ref, pol)
    np.savez_compressed(args.out / f"{name}.npz", **trace)
    sat = int(np.sum(np.abs(trace["tau"]) >= limits - 1e-9))
    max_tau = float(np.max(np.abs(trace["tau"]) / limits) * 100.0)

    # Quick 20 Hz official score printout
    st_20 = trace["state"][::CMD_SUBSTEPS]
    ee_l = np.empty((len(st_20), 3), dtype=np.float64)
    ee_r = np.empty((len(st_20), 3), dtype=np.float64)
    for i, st in enumerate(st_20):
      d.qpos[:] = st
      mj.mj_kinematics(model, d)
      ee_l[i] = d.xpos[fids[0]]
      ee_r[i] = d.xpos[fids[1]]
    m_off = score_official_metrics(stream, ee_l, ee_r)
    print(
      f"[{name}] {time.perf_counter() - t1:.1f}s | sat={sat} max_tau={max_tau:.1f}% | "
      f"PASS={m_off['overall_pass']} | "
      f"HOLD_RMS={m_off['hold']['steady_abs_rms_l_mm']:.3f}/{m_off['hold']['steady_abs_rms_r_mm']:.3f} mm | "
      f"P2P_max_end={m_off['p2p']['max_end_err_mm']:.3f} mm over={m_off['p2p']['max_overshoot_mm']:.3f} mm settle={m_off['p2p']['max_settle_s']:.2f}s | "
      f"COMBO_3D_fit={m_off['combo']['arms']['L']['rmse_3d_mm']:.3f}/{m_off['combo']['arms']['R']['rmse_3d_mm']:.3f} mm "
      f"(raw_3D={m_off['combo']['arms']['L']['raw_3d_mm']:.3f}/{m_off['combo']['arms']['R']['raw_3d_mm']:.3f} mm)",
      flush=True,
    )


if __name__ == "__main__":
  main()
