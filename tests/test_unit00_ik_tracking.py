"""Automated tests for Unit00 V2.2 P5 19-DoF whole-body IK and IK+RL tracking."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  FLANGES,
  SCENE_XML,
  fix_base_spec,
)
from mjlab.tasks.gensong_unit00_tracking.ik import (
  OnlineWholeBodyIKTracker,
  Unit00WholeBodyIK,
  quat_rotvec_error_np,
)
from mjlab.tasks.gensong_unit00_tracking.kinematics import Unit00FlangeKinematics
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
  Unit00NativeController,
  Unit00RslRlPolicy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
IK_MODULE_PATH = (
  REPO_ROOT / "src/mjlab/tasks/gensong_unit00_tracking/ik.py"
)
P4_BEST_CKPT = (
  REPO_ROOT
  / "logs/rsl_rl/gensong_unit00_tracking_100hz"
  / "2026-12-18_18-59-13_p4_round2_100hz/model_4750.pt"
)
P5_ARCHIVE_DIR = REPO_ROOT / "docs/benchmarks/unit00_p5"


def _fixed_model() -> mj.MjModel:
  spec = mj.MjSpec.from_file(str(SCENE_XML))
  fix_base_spec(spec)
  spec.option.noslip_iterations = 1
  return spec.compile()


def test_ik_module_has_zero_wbc_or_ros_dependency() -> None:
  """IK module must be completely standalone with zero ROS / WBC imports."""
  tree = ast.parse(IK_MODULE_PATH.read_text())
  forbidden = ("rclpy", "rospy", "kuavo_msgs", "ocs2", "pinocchio")
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      for alias in node.names:
        assert not any(alias.name.startswith(f) for f in forbidden), alias.name
    elif isinstance(node, ast.ImportFrom) and node.module:
      assert not any(node.module.startswith(f) for f in forbidden), node.module


def test_ik_fk_matches_mujoco_and_pytorch_kinematics() -> None:
  """IK forward_kinematics must match both MuJoCo and Unit00FlangeKinematics."""
  model = _fixed_model()
  ik = Unit00WholeBodyIK(model)
  fk_pt = Unit00FlangeKinematics(model, device="cpu", dtype=torch.float64)
  d = mj.MjData(model)
  fids = [model.body(name).id for name in FLANGES]

  rng = np.random.default_rng(2026)
  for _ in range(15):
    q = rng.uniform(ik.q_lo * 0.35, ik.q_hi * 0.35)
    pos_ik, quat_ik = ik.forward_kinematics(q)

    d.qpos[:] = 0.0
    d.qpos[-19:] = q
    mj.mj_kinematics(model, d)
    pos_mj = np.stack([d.xpos[fid] for fid in fids], axis=0)
    quat_mj = np.stack([d.xquat[fid] for fid in fids], axis=0)

    pos_pt, quat_pt = fk_pt.forward(torch.from_numpy(q))
    np.testing.assert_allclose(pos_ik, pos_mj, atol=1e-12, rtol=0)
    np.testing.assert_allclose(pos_ik, pos_pt.numpy(), atol=1e-12, rtol=0)
    rot_err_mj = np.linalg.norm(quat_rotvec_error_np(quat_ik, quat_mj), axis=-1)
    rot_err_pt = np.linalg.norm(quat_rotvec_error_np(quat_ik, quat_pt.numpy()), axis=-1)
    assert float(rot_err_mj.max()) < 1e-12
    assert float(rot_err_pt.max()) < 1e-6


def test_ik_cold_start_accuracy_limits_and_sagittal_balance() -> None:
  """Cold-start IK hits <0.05 mm & <0.01 deg within limits and sagittal balance."""
  model = _fixed_model()
  ik = Unit00WholeBodyIK(model)
  rng = np.random.default_rng(42)

  for _ in range(10):
    q_true = np.zeros(19, dtype=np.float64)
    q_true[0] = rng.uniform(0.0, 0.25)
    q_true[1] = np.clip(2.0 * q_true[0] + rng.uniform(-0.05, 0.05), 0.0, 0.60)
    q_true[2] = q_true[1] - q_true[0] + rng.uniform(-0.10, 0.10)
    q_true[3] = rng.uniform(-0.04, 0.04)
    q_true[4] = rng.uniform(-0.30, 0.30)
    q_true[5:] = rng.uniform(ik.q_lo[5:] * 0.35, ik.q_hi[5:] * 0.35)

    t_pos, t_quat = ik.forward_kinematics(q_true)
    sol = ik.solve(t_pos, t_quat, q_init=np.zeros(19))
    assert sol.converged
    assert float(sol.pos_err_m.max()) < 5e-5  # < 0.05 mm
    assert float(np.degrees(sol.rot_err_rad.max())) < 0.01  # < 0.01 deg
    assert np.all(sol.q >= ik.q_hard_lo - 1e-12)
    assert np.all(sol.q <= ik.q_hard_hi + 1e-12)


def test_ik_trajectory_smoothness_and_online_preview() -> None:
  """Online IK tracker produces smooth C1 500 Hz paths and valid 4-point previews."""
  model = _fixed_model()
  ik = Unit00WholeBodyIK(model)
  p0, q0 = ik.forward_kinematics(np.zeros(19))
  r0 = [Rotation.from_quat([q0[i, 1], q0[i, 2], q0[i, 3], q0[i, 0]]) for i in range(2)]

  dt = 0.002
  t = np.arange(501) * dt  # 1.0 s
  u = np.clip(t / 0.4, 0.0, 1.0)
  ramp = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
  s = np.sin(2.0 * np.pi * 0.5 * t)

  pos = np.broadcast_to(p0, (len(t), 2, 3)).copy()
  quat = np.broadcast_to(q0, (len(t), 2, 4)).copy()
  pos[:, 0, 0] += ramp * 0.06 * s
  pos[:, 0, 2] -= ramp * 0.08 * (1.0 - np.cos(2.0 * np.pi * 0.5 * t)) * 0.5
  pos[:, 1, 2] -= ramp * 0.08 * (1.0 - np.cos(2.0 * np.pi * 0.5 * t)) * 0.5
  for k in range(len(t)):
    for side in range(2):
      drot = Rotation.from_euler("ZYX", [0.0, ramp[k] * 0.12 * s[k], 0.0])
      xyzw = (drot * r0[side]).as_quat()
      quat[k, side] = [xyzw[3], xyzw[0], xyzw[1], xyzw[2]]

  tracker = OnlineWholeBodyIKTracker(ik, dt=dt)
  tracker.reset()
  q_seq = np.empty((len(t), 19))
  dq_seq = np.empty((len(t), 19))
  for k in range(len(t)):
    qk, dqk, sol = tracker.step(pos[k], quat[k], dt_step=dt)
    assert sol.converged
    assert float(sol.pos_err_m.max()) < 5e-5
    assert float(np.degrees(sol.rot_err_rad.max())) < 0.01
    q_seq[k] = qk
    dq_seq[k] = dqk

  # Smoothness: no branch jumps between adjacent 2 ms frames
  max_step = float(np.max(np.abs(np.diff(q_seq, axis=0))))
  assert max_step < 0.01  # < 5 rad/s at 500 Hz
  assert float(np.max(np.abs(dq_seq))) < 5.0

  # Preview solver sanity check
  p_idxs = [min(100 + int(round(off / dt)), len(t) - 1) for off in tracker.preview_offsets_s]
  fut_q, fut_dq = tracker.solve_preview(q_seq[100], dq_seq[100], pos[p_idxs], quat[p_idxs])
  assert fut_q.shape == (4, 19) and fut_dq.shape == (4, 19)
  assert np.isfinite(fut_q).all() and np.isfinite(fut_dq).all()
  for i, pidx in enumerate(p_idxs):
    pf, _ = ik.forward_kinematics(fut_q[i])
    assert float(np.linalg.norm(pf - pos[pidx], axis=-1).max()) < 1e-4


def test_ik_rl_closed_loop_smoke_beats_pd() -> None:
  """End-to-end IK + 100 Hz RL smoke rollout beats IK + pure PD with zero saturation."""
  if not P4_BEST_CKPT.is_file():
    pytest.skip("P4 checkpoint not present")

  torch.set_num_threads(1)
  model = _fixed_model()
  ik = Unit00WholeBodyIK(model)
  p0, q0 = ik.forward_kinematics(np.zeros(19))
  dt = 0.002
  t = np.arange(501) * dt  # 1.0 s smooth static offset + small reach
  u = np.clip(t / 0.5, 0.0, 1.0)
  ramp = u**3 * (10.0 + u * (-15.0 + 6.0 * u))

  pos = np.broadcast_to(p0, (len(t), 2, 3)).copy()
  quat = np.broadcast_to(q0, (len(t), 2, 4)).copy()
  pos[:, 0] += ramp[:, None] * np.array([0.05, 0.04, -0.06])
  pos[:, 1] += ramp[:, None] * np.array([0.04, -0.04, 0.04])

  sol = ik.solve_trajectory(t, pos, quat)
  assert bool(np.all(sol["converged"]))
  assert float(sol["pos_err_m"].max()) < 5e-5

  policy = Unit00RslRlPolicy(P4_BEST_CKPT)
  fids = [model.body(name).id for name in FLANGES]
  limits = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)

  def _rollout(pol: Unit00RslRlPolicy | None) -> tuple[float, int]:
    ctrl = Unit00NativeController(model=model, policy=pol, decimation=5, dt=dt)
    ctrl.reset()
    d = mj.MjData(model)
    errs = []
    sat = 0
    for k in range(len(t)):
      idx = np.minimum(k + np.arange(151), len(t) - 1)
      tau = ctrl.compute_torque(k, d.qpos[-19:], d.qvel[-19:], sol["q"][idx], sol["dq"][idx])
      sat += int(np.sum(np.abs(tau) >= limits - 1e-9))
      mj.mj_kinematics(model, d)
      errs.append(np.linalg.norm(d.xpos[fids] - pos[k], axis=-1) * 1000.0)
      d.ctrl[:2] = 0.0
      d.ctrl[2:] = tau
      mj.mj_step(model, d)
    return float(np.sqrt(np.mean(np.square(errs)))), sat

  pd_rmse_mm, pd_sat = _rollout(None)
  rl_rmse_mm, rl_sat = _rollout(policy)
  assert pd_sat == 0 and rl_sat == 0
  assert rl_rmse_mm < 1.0  # sub-mm tracking
  assert rl_rmse_mm < pd_rmse_mm * 0.25  # >4x better than pure PD


def test_p5_archived_benchmark_integrity() -> None:
  """Verify archived P5 summary metrics, WBC lockstep audit, and zero-shot victory."""
  summary_path = P5_ARCHIVE_DIR / "summary.json"
  if not summary_path.is_file():
    pytest.skip("P5 benchmark archive not present")

  s = json.loads(summary_path.read_text())
  assert s["ik_solver"]["converged_all"] is True
  for name in ("ik_pd", "wbc", "ik_rl"):
    c = s["controllers"][name]
    assert c["replay_max"] <= 1e-8
    assert c["saturated_samples"] == 0
    assert c["base_xy_m"] == 0.0 and c["base_yaw_rad"] == 0.0

  wbc_audit = s["controllers"]["wbc"]["wbc_integrity"]
  assert wbc_audit["control_mode"] == 5
  assert wbc_audit["clock_offset_max_s"] < 1e-8
  assert wbc_audit["constraint_usage_unique"] == [[0, 0, 1, 0, 0, 1]]

  # Zero-shot IK+100Hz RL beats real MPC+WBC across all 4 windows & overall.
  for w in ("all", "static_pose", "single_arm", "dual_wholebody", "heldout_dynamic"):
    rl_w = s["controllers"]["ik_rl"]["windows"][w]
    wbc_w = s["controllers"]["wbc"]["windows"][w]
    for side in ("left", "right"):
      assert rl_w[f"{side}_pos_mm"]["rmse"] < wbc_w[f"{side}_pos_mm"]["rmse"]
      assert rl_w[f"{side}_rot_deg"]["rmse"] < wbc_w[f"{side}_rot_deg"]["rmse"]


def test_p5_official_ee_audit_archive_integrity() -> None:
  """Verify archived kuavo-ros2 official 4-stage EE comparison & tuned P5 audit."""
  summary_path = P5_ARCHIVE_DIR / "official_ee/summary_official_ee.json"
  if not summary_path.is_file():
    pytest.skip("Official EE comparison archive not present")

  s = json.loads(summary_path.read_text())
  for name in ("wbc", "ik_pd", "ik_rl"):
    c = s["controllers"][name]
    assert c["replay_max"] <= 1e-8
    assert c["suite_a_official"]["overall_pass"] is True

  wbc_a = s["controllers"]["wbc"]["suite_a_official"]
  rl_a = s["controllers"]["ik_rl"]["suite_a_official"]
  assert rl_a["hold"]["steady_abs_rms_l_mm"] < wbc_a["hold"]["steady_abs_rms_l_mm"]
  assert rl_a["hold"]["steady_abs_rms_r_mm"] < wbc_a["hold"]["steady_abs_rms_r_mm"]
  assert rl_a["p2p"]["max_end_err_mm"] < wbc_a["p2p"]["max_end_err_mm"]
  assert rl_a["combo"]["arms"]["L"]["rmse_3d_mm"] < wbc_a["combo"]["arms"]["L"]["rmse_3d_mm"]
  assert rl_a["combo"]["arms"]["R"]["rmse_3d_mm"] < wbc_a["combo"]["arms"]["R"]["rmse_3d_mm"]

  wbc_b = s["controllers"]["wbc"]["suite_b_raw_500hz"]["dynamic_all"]
  rl_b = s["controllers"]["ik_rl"]["suite_b_raw_500hz"]["dynamic_all"]
  assert rl_b["left_pos_mm"]["rmse"] < wbc_b["left_pos_mm"]["rmse"]
  assert rl_b["right_pos_mm"]["rmse"] < wbc_b["right_pos_mm"]["rmse"]
  assert rl_b["left_rot_deg"]["rmse"] < wbc_b["left_rot_deg"]["rmse"]
  assert rl_b["right_rot_deg"]["rmse"] < wbc_b["right_rot_deg"]["rmse"]

  # Tuned task.info improves P5 18s WBC over stock, yet zero-shot IK+RL still wins.
  p5c = s["p5_18s_before_after"]
  assert (
    p5c["ik_rl"]["all"]["left_pos_mm"]["rmse"]
    < p5c["wbc_tuned"]["all"]["left_pos_mm"]["rmse"]
    < p5c["wbc_stock"]["all"]["left_pos_mm"]["rmse"]
  )
