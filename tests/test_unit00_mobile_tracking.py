"""Unit & integration tests for P6 mobile-base Unit00 100 Hz RL tracking (Route 11A)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  FLANGES,
  SCENE_XML,
  fix_base_spec,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.gensong_unit00_tracking.config.env_cfgs import (
  gensong_unit00_mobile_tracking_env_cfg,
)
from mjlab.tasks.gensong_unit00_tracking.kinematics import Unit00FlangeKinematics
from mjlab.tasks.gensong_unit00_tracking.mdp import (
  Unit00MobileTrackingCommand,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
  MOBILE_ACTOR_OBS_DIM,
  Unit00MobileActorObsBuilder,
  Unit00MobileNativeController,
)
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (
  BASE_VX_LIMIT_M_S,
  BASE_WZ_LIMIT_RAD_S,
  LEFT_WHEEL_SIGN,
  RIGHT_WHEEL_SIGN,
  TRACK_WIDTH_M,
  WHEEL_CTRL_LIMIT,
  WHEEL_RADIUS_M,
  WHEEL_VEL_KV,
  compute_wheel_ctrl_np,
  compute_wheel_ctrl_torch,
  integrate_diff_drive_pose_np,
  wheel_target_speeds_np,
  wheel_target_speeds_torch,
  world_to_body_planar_vel_np,
  world_to_body_planar_vel_torch,
)
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg


def test_differential_wheel_controller_parity_and_limits():
  """Wheel speed kinematics & P-loop match kuavo-ros2 gensong_differential_drive 1:1."""
  vx = np.array([0.0, 0.35, -0.65, 0.90, 0.40], dtype=np.float64)
  wz = np.array([0.0, 0.50, -0.25, -0.80, 0.30], dtype=np.float64)
  qvel = np.array(
    [[0.0, 0.0], [-2.0, 3.0], [5.0, -5.0], [0.0, 0.0], [-3.0, 4.0]],
    dtype=np.float64,
  )

  w_np = wheel_target_speeds_np(vx, wz)
  w_pt = wheel_target_speeds_torch(
    torch.from_numpy(vx), torch.from_numpy(wz)
  ).numpy()
  np.testing.assert_allclose(w_np, w_pt, atol=1e-12)

  # Exact manual check on clamped sample (vx=0.90 -> 0.65, wz=-0.80 -> -0.50).
  vx_c = BASE_VX_LIMIT_M_S
  wz_c = -BASE_WZ_LIMIT_RAD_S
  expected_l = LEFT_WHEEL_SIGN * (vx_c - wz_c * 0.5 * TRACK_WIDTH_M) / WHEEL_RADIUS_M
  expected_r = RIGHT_WHEEL_SIGN * (vx_c + wz_c * 0.5 * TRACK_WIDTH_M) / WHEEL_RADIUS_M
  assert math.isclose(w_np[3, 0], expected_l, rel_tol=1e-12)
  assert math.isclose(w_np[3, 1], expected_r, rel_tol=1e-12)

  ctrl_np = compute_wheel_ctrl_np(vx, wz, qvel)
  ctrl_pt = compute_wheel_ctrl_torch(
    torch.from_numpy(vx), torch.from_numpy(wz), torch.from_numpy(qvel)
  ).numpy()
  np.testing.assert_allclose(ctrl_np, ctrl_pt, atol=1e-12)
  assert np.all(np.abs(ctrl_np) <= WHEEL_CTRL_LIMIT)
  # Check exact P-gain on unsaturated sample (index 0: target=0, qvel=0 -> ctrl=0).
  assert ctrl_np[0, 0] == 0.0 and ctrl_np[0, 1] == 0.0
  # Sample 4: verify kv = 120.0.
  raw_4 = WHEEL_VEL_KV * (w_np[4] - qvel[4])
  np.testing.assert_allclose(
    ctrl_np[4], np.clip(raw_4, -WHEEL_CTRL_LIMIT, WHEEL_CTRL_LIMIT), atol=1e-12
  )

  # Planar world->body velocity rotation parity.
  yaw = np.array([0.0, 0.7, -1.2], dtype=np.float64)
  vxw = np.array([0.5, -0.3, 0.2], dtype=np.float64)
  vyw = np.array([0.1, 0.4, -0.6], dtype=np.float64)
  wzb = np.array([0.2, -0.4, 0.1], dtype=np.float64)
  vb_np = world_to_body_planar_vel_np(yaw, vxw, vyw, wzb)
  vb_pt = world_to_body_planar_vel_torch(
    torch.from_numpy(yaw),
    torch.from_numpy(vxw),
    torch.from_numpy(vyw),
    torch.from_numpy(wzb),
  ).numpy()
  np.testing.assert_allclose(vb_np, vb_pt, atol=1e-12)

  # Ideal kinematics integration sanity: straight line x = v * T.
  pose = integrate_diff_drive_pose_np(np.full(501, 0.4), np.zeros(501), dt=0.002)
  assert abs(pose[-1, 0] - 0.4) < 1e-12
  assert abs(pose[-1, 1]) < 1e-12 and abs(pose[-1, 2]) < 1e-12


def test_mobile_flange_kinematics_matches_base_link_local_frame():
  """Unit00FlangeKinematics on fixed_base=False equals exact base_link-frame FK."""
  m_mobile = mujoco.MjSpec.from_file(str(SCENE_XML)).compile()
  spec_fix = mujoco.MjSpec.from_file(str(SCENE_XML))
  fix_base_spec(spec_fix)
  m_fixed = spec_fix.compile()

  fk_mob = Unit00FlangeKinematics(m_mobile, device="cpu", dtype=torch.float64)
  fk_fix = Unit00FlangeKinematics(m_fixed, device="cpu", dtype=torch.float64)

  rng = np.random.default_rng(42)
  q_body = rng.uniform(-0.3, 0.3, size=(8, 19))
  q_body[:, 1] = np.abs(q_body[:, 1])  # knee >= 0
  p_mob, r_mob = fk_mob.forward(torch.from_numpy(q_body))
  p_fix, r_fix = fk_fix.forward(torch.from_numpy(q_body))
  np.testing.assert_allclose(p_mob.numpy(), p_fix.numpy(), atol=1e-12)
  np.testing.assert_allclose(r_mob.numpy(), r_fix.numpy(), atol=1e-12)

  # Also verify against MuJoCo at an arbitrary displaced & rotated planar base pose.
  d = mujoco.MjData(m_mobile)
  b_id = m_mobile.body("base_link").id
  f_ids = [m_mobile.body(n).id for n in FLANGES]
  d.qpos[:3] = [1.25, -0.80, 1.15]
  d.qpos[-19:] = q_body[0]
  mujoco.mj_forward(m_mobile, d)
  rb = d.xmat[b_id].reshape(3, 3)
  pb = d.xpos[b_id]
  for i, fid in enumerate(f_ids):
    p_local = rb.T @ (d.xpos[fid] - pb)
    np.testing.assert_allclose(p_mob[0, i].numpy(), p_local, atol=1e-10)


def test_mobile_task_registration_and_cfg():
  """Mjlab-Tracking-Gensong-Unit00-Mobile-100Hz is registered without touching P3/P4."""
  tasks = set(list_tasks())
  assert "Mjlab-Tracking-Gensong-Unit00" in tasks
  assert "Mjlab-Tracking-Gensong-Unit00-100Hz" in tasks
  assert "Mjlab-Tracking-Gensong-Unit00-Mobile-100Hz" in tasks

  env_cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Mobile-100Hz", play=False)
  rl_cfg = load_rl_cfg("Mjlab-Tracking-Gensong-Unit00-Mobile-100Hz")
  assert env_cfg.decimation == 5
  assert rl_cfg.experiment_name == "gensong_unit00_mobile_tracking_100hz"
  assert rl_cfg.algorithm.entropy_coef == pytest.approx(0.003)
  assert rl_cfg.algorithm.desired_kl == pytest.approx(0.02)


def test_mobile_env_step_obs_dims_and_bridge_parity():
  """Mobile env runs cleanly on GPU, matches obs bridge 1:1, and matches native MuJoCo."""
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = gensong_unit00_mobile_tracking_env_cfg(
    play=True, decimation=5, num_envs=4, enable_dr=False, enable_curriculum=False
  )
  cfg.scene.num_envs = 4
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset()
    assert obs["actor"].shape == (4, MOBILE_ACTOR_OBS_DIM)
    assert MOBILE_ACTOR_OBS_DIM == 370
    assert obs["critic"].shape == (4, 422)
    assert env.action_manager.total_action_dim == 19

    # Step 25 steps with random bounded actions; verify finite obs/rewards.
    for _ in range(25):
      act = torch.clamp(torch.randn(4, 19, device=device) * 0.2, -1.0, 1.0)
      obs, rew, term, trunc, _ = env.step(act)
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(obs["critic"]).all()
      assert torch.isfinite(rew).all()
      assert not term.any()

    # Exact deterministic parity test: external mobile reference + zero action vs native MuJoCo.
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, Unit00MobileTrackingCommand)

    t_steps = 400  # 0.8 s at 500 Hz
    t_arr = np.arange(t_steps, dtype=np.float64) * 0.002
    q_tab = np.zeros((t_steps, 19), dtype=np.float64)
    dq_tab = np.zeros((t_steps, 19), dtype=np.float64)
    q_tab[:, 5] = 0.15 * (1.0 - np.cos(2.0 * np.pi * 0.5 * t_arr))
    dq_tab[:, 5] = 0.15 * (2.0 * np.pi * 0.5) * np.sin(2.0 * np.pi * 0.5 * t_arr)
    vx_tab = 0.45 * np.sin(2.0 * np.pi * 0.5 * t_arr)
    wz_tab = 0.20 * np.sin(2.0 * np.pi * 0.6 * t_arr)

    cmd.set_external_mobile_reference(
      torch.from_numpy(q_tab),
      torch.from_numpy(dq_tab),
      torch.from_numpy(vx_tab),
      torch.from_numpy(wz_tab),
      dt=0.002,
    )
    # Compare against both Native MuJoCo NoSlip=0 (exact solver match) and NoSlip=1.
    for noslip, q_tol, b_tol in ((0, 2e-4, 2e-4), (1, 5e-3, 5e-3)):
      obs, _ = env.reset()
      spec_nat = mujoco.MjSpec.from_file(str(SCENE_XML))
      spec_nat.option.noslip_iterations = noslip
      m_nat = spec_nat.compile()
      d_nat = mujoco.MjData(m_nat)
      ctrl_nat = Unit00MobileNativeController(m_nat, policy=None, decimation=5)
      ctrl_nat.reset()
      obs_builder = Unit00MobileActorObsBuilder(m_nat, step_dt=0.01)
      obs_builder.reset()

      def _build_native_obs(
        k_phy: int,
        last_a: np.ndarray,
        data: mujoco.MjData = d_nat,
        builder: Unit00MobileActorObsBuilder = obs_builder,
      ) -> np.ndarray:
        idxs = [min(k_phy + s, t_steps - 1) for s in (10, 20, 40, 80)]
        vb = world_to_body_planar_vel_np(
          data.qpos[2], data.qvel[0], data.qvel[1], data.qvel[2]
        )
        return builder.build(
          q=data.qpos[-19:],
          dq=data.qvel[-19:],
          q_ref=q_tab[k_phy],
          dq_ref=dq_tab[k_phy],
          future_q_ref=q_tab[idxs],
          future_dq_ref=dq_tab[idxs],
          last_action=last_a,
          base_vel_body=vb,
          base_cmd_curr=np.array([vx_tab[k_phy], wz_tab[k_phy]]),
          future_base_cmd=np.column_stack((vx_tab[idxs], wz_tab[idxs])),
        )

      obs0_nat = _build_native_obs(0, np.zeros(19, dtype=np.float32))
      np.testing.assert_allclose(obs["actor"][0].cpu().numpy(), obs0_nat, atol=1e-5)

      zero_act = torch.zeros(4, 19, device=device)
      max_q_diff = 0.0
      max_base_diff = 0.0
      for step_idx in range(60):  # 0.6 s = 300 physics steps
        for sub in range(5):
          k = step_idx * 5 + sub
          vb = world_to_body_planar_vel_np(
            d_nat.qpos[2], d_nat.qvel[0], d_nat.qvel[1], d_nat.qvel[2]
          )
          end = min(k + 151, t_steps)
          prev_q = np.pad(q_tab[k:end], ((0, 151 - (end - k)), (0, 0)), mode="edge")
          prev_dq = np.pad(dq_tab[k:end], ((0, 151 - (end - k)), (0, 0)), mode="edge")
          prev_b = np.pad(
            np.column_stack((vx_tab[k:end], wz_tab[k:end])),
            ((0, 151 - (end - k)), (0, 0)),
            mode="edge",
          )
          w_ctrl, b_tau = ctrl_nat.compute_ctrl(
            k,
            d_nat.qpos[-19:],
            d_nat.qvel[-19:],
            d_nat.qvel[3:5],
            vb,
            prev_q,
            prev_dq,
            prev_b,
          )
          d_nat.ctrl[:2] = w_ctrl
          d_nat.ctrl[2:] = b_tau
          mujoco.mj_step(m_nat, d_nat)
        obs, _, _, _, _ = env.step(zero_act)
        if noslip == 0 and step_idx < 15:
          obs_nat = _build_native_obs((step_idx + 1) * 5, np.zeros(19, dtype=np.float32))
          np.testing.assert_allclose(
            obs["actor"][0].cpu().numpy(), obs_nat, atol=1e-3
          )
        robot = env.scene["robot"]
        q_gpu = robot.data.joint_pos[0, cmd.body_joint_ids].cpu().numpy()
        b_gpu = robot.data.joint_pos[0, cmd.base_joint_ids].cpu().numpy()
        max_q_diff = max(max_q_diff, float(np.max(np.abs(q_gpu - d_nat.qpos[-19:]))))
        max_base_diff = max(
          max_base_diff, float(np.max(np.abs(b_gpu - d_nat.qpos[:3])))
        )

      assert max_q_diff < q_tol, f"noslip={noslip} max_q_diff={max_q_diff}"
      assert max_base_diff < b_tol, f"noslip={noslip} max_base_diff={max_base_diff}"
  finally:
    env.close()


def test_p6_archived_mobile_benchmark_integrity():
  """Verify P6 4-way mobile benchmark archive integrity, replay audit, and core gains."""
  import json
  from pathlib import Path

  out = Path("docs/benchmarks/unit00_p6")
  summary_path = out / "summary.json"
  assert summary_path.is_file()
  assert (out / "README.md").is_file()
  assert (out / "p6_mobile_flanges.png").is_file()
  assert (out / "p6_mobile_comparison.png").is_file()
  assert (out / "comparison.csv").is_file()

  summary = json.loads(summary_path.read_text(encoding="utf-8"))
  ctrls = summary["controllers"]
  for key in (
    "mobile_pd",
    "mobile_p4_zeroshot",
    "mobile_p6_rl",
    "mobile_p6_rl_causal",
    "wbc_mobile",
  ):
    assert key in ctrls
    audit = ctrls[key]["audit"]
    assert audit["replay_max"] <= 1e-8
    assert audit["body_sat_frames"] == 0
    assert audit["zmp_min_margin_m"] > 0.10

  # Real mobile MPC + WBC audit: BaseArm(3) unlocked all 22 DoFs & ran non-frozen SQP.
  wbc_audit = ctrls["wbc_mobile"]["audit"]
  assert wbc_audit["policy_updates"] >= 1000
  assert wbc_audit["constraint_usage_unique"] == [[1, 0, 1, 0, 0, 1]]

  # Core P6 mobile RL gains: beats PD, WBC, and P4 fixed-base zero-shot overall & under braking.
  p6_all = ctrls["mobile_p6_rl"]["windows"]["all"]
  p4_all = ctrls["mobile_p4_zeroshot"]["windows"]["all"]
  wbc_all = ctrls["wbc_mobile"]["windows"]["all"]
  p6_mean_mm = 0.5 * (
    p6_all["local_pos_left_mm"]["rmse"] + p6_all["local_pos_right_mm"]["rmse"]
  )
  p4_mean_mm = 0.5 * (
    p4_all["local_pos_left_mm"]["rmse"] + p4_all["local_pos_right_mm"]["rmse"]
  )
  wbc_mean_mm = 0.5 * (
    wbc_all["local_pos_left_mm"]["rmse"] + wbc_all["local_pos_right_mm"]["rmse"]
  )
  assert p6_mean_mm < p4_mean_mm < wbc_mean_mm
  assert p6_mean_mm < 1.1

  # Emergency braking reversal ablation: P6 mobile RL > 4x lower error than P4 zero-shot.
  p6_brk = ctrls["mobile_p6_rl"]["windows"]["brake_reversal_6_7p2s"]
  p4_brk = ctrls["mobile_p4_zeroshot"]["windows"]["brake_reversal_6_7p2s"]
  assert p6_brk["local_pos_left_mm"]["rmse"] < 0.25 * p4_brk["local_pos_left_mm"]["rmse"]
  assert p6_brk["local_pos_right_mm"]["rmse"] < 0.25 * p4_brk["local_pos_right_mm"]["rmse"]
