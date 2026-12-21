"""Unit & integration tests for P7 Unit00 Sim2Real task, ONNX export, and safety guard."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  SCENE_XML,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.gensong_unit00_tracking.config.env_cfgs import (
  gensong_unit00_sim2real_p71_tracking_env_cfg,
  gensong_unit00_sim2real_tracking_env_cfg,
)
from mjlab.tasks.gensong_unit00_tracking.mdp import (
  DEFAULT_RESIDUAL_SCALE,
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  REAL_UNIT00_DQ_MAX,
  REAL_UNIT00_HOLD_KD,
  REAL_UNIT00_HOLD_KP,
  REAL_UNIT00_KD_MAX,
  REAL_UNIT00_KP_MAX,
  REAL_UNIT00_PT_TAU_MAX,
  UNIT00_P71_DAMPING_SCALE_RANGES,
  UNIT00_P71_FRICTION_SCALE_RANGES,
  UNIT00_PD_KD,
  UNIT00_PD_KP,
  UNIT00_REAL_SYSID_DAMPING_RATIOS,
  UNIT00_REAL_SYSID_FRICTION_RATIOS,
  Unit00Sim2RealResidualPDAction,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
  MOBILE_ACTOR_OBS_DIM,
)
from mjlab.tasks.gensong_unit00_tracking.safety_guard import (
  GuardMode,
  Unit00SafetyGuard,
  Unit00SafetyGuardCfg,
)
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

P6_CKPT = Path(
  "logs/rsl_rl/gensong_unit00_mobile_tracking_100hz/"
  "2026-12-19_00-37-57_p6_mobile_100hz/model_3999.pt"
)


def _sim_device() -> str:
  return "cuda:0" if torch.cuda.is_available() else "cpu"


def test_p7_task_registration_and_real_hardware_alignment():
  """P7 task is registered alongside untouched P3/P4/P6 and aligned with real Unit00 All-19 PT."""
  tasks = set(list_tasks())
  assert "Mjlab-Tracking-Gensong-Unit00" in tasks
  assert "Mjlab-Tracking-Gensong-Unit00-100Hz" in tasks
  assert "Mjlab-Tracking-Gensong-Unit00-Mobile-100Hz" in tasks
  assert "Mjlab-Tracking-Gensong-Unit00-Sim2Real-100Hz" in tasks

  rl_cfg = load_rl_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-100Hz")
  assert rl_cfg.experiment_name == "gensong_unit00_sim2real_100hz"

  # Verify nominal gains strictly match kuavo-ros2 bot001_wheel_save_full_allpt.yaml
  # and sit strictly within HAL kp_max / kd_max and pt_tau_max bounds.
  assert UNIT00_PD_KP == (
    2200.0,
    2000.0,
    1600.0,
    1200.0,
    900.0,
    *(750.0, 650.0, 500.0, 360.0, 150.0, 120.0, 120.0) * 2,
  )
  assert UNIT00_PD_KD == (
    120.0,
    110.0,
    90.0,
    70.0,
    50.0,
    *(25.0, 20.0, 15.0, 10.0, 8.0, 6.0, 6.0) * 2,
  )
  assert len(BODY_JOINTS) == 19
  for i in range(19):
    assert 0.0 < UNIT00_PD_KP[i] <= REAL_UNIT00_KP_MAX[i]
    assert 0.0 < UNIT00_PD_KD[i] <= REAL_UNIT00_KD_MAX[i]
    assert 0.0 < BODY_EFFORT_LIMITS[i] <= REAL_UNIT00_PT_TAU_MAX[i]
    assert REAL_UNIT00_DQ_MAX[i] == 3.0
  # Leg hold gains prevent collapse under E-Stop / standby.
  assert REAL_UNIT00_HOLD_KP[:5] == (2200.0, 2000.0, 1600.0, 1200.0, 900.0)
  assert REAL_UNIT00_HOLD_KD[:5] == (120.0, 110.0, 90.0, 70.0, 50.0)


def test_p7_sim2real_env_asymmetric_dr_delay_noise_and_play_parity():
  """P7 env applies full DR/latency/noise to Actor while keeping Critic clean & play exact."""
  device = _sim_device()
  cfg = gensong_unit00_sim2real_tracking_env_cfg(
    play=False, decimation=5, num_envs=32, enable_dr=True
  )
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset()
    assert obs["actor"].shape == (32, MOBILE_ACTOR_OBS_DIM)
    assert obs["critic"].shape == (32, 422)

    act = env.action_manager.get_term("body_residual")
    assert isinstance(act, Unit00Sim2RealResidualPDAction)

    # Servo & wheel DR bounds.
    assert float(act.kp_scale.min()) >= 0.85 - 1e-6
    assert float(act.kp_scale.max()) <= 1.15 + 1e-6
    assert float(act.kp_scale.std()) > 0.02
    assert float(act.kd_scale.min()) >= 0.85 - 1e-6
    assert float(act.kd_scale.max()) <= 1.15 + 1e-6
    assert float(act.wheel_kv_scale.min()) >= 0.80 - 1e-6
    assert float(act.wheel_kv_scale.max()) <= 1.20 + 1e-6

    # Substep action & observation latency sampling.
    assert int(act.action_delay_substeps.min()) >= 0
    assert int(act.action_delay_substeps.max()) <= 5
    assert len(act.action_delay_substeps.unique()) >= 2
    assert int(act.obs_delay_substeps.min()) >= 0
    assert int(act.obs_delay_substeps.max()) <= 3
    assert len(act.obs_delay_substeps.unique()) >= 2

    # Asymmetric actor vs critic: sensor channels corrupted on actor, clean references identical.
    diff_q = (obs["actor"][:, 0:19] - obs["critic"][:, 0:19]).abs().max().item()
    diff_qref = (obs["actor"][:, 38:57] - obs["critic"][:, 38:57]).abs().max().item()
    assert diff_q > 1e-4
    assert diff_qref == 0.0

    # Dual bare-flange payload DR updates mass & positive-definite inertia.
    robot = env.scene["robot"]
    for bname in ("left_wrist_pitch_link", "right_wrist_pitch_link"):
      bid_local = robot.find_bodies((bname,))[0][0]
      bid_global = robot.indexing.body_ids[bid_local]
      masses = env.sim.model.body_mass[:, bid_global]
      inertias = env.sim.model.body_inertia[:, bid_global]
      assert float(masses.min()) >= 0.09
      assert float(masses.max()) > 0.30
      assert torch.all(inertias > 0.0)

    # Floor friction DR varies priority=1 floor friction across envs.
    floor_id = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    floor_fric = env.sim.model.geom_friction[:, floor_id, 0]
    assert float(floor_fric.std()) > 0.05

    # Stepping produces finite obs & rewards.
    zero_a = torch.zeros(32, 19, device=device)
    for _ in range(12):
      obs, rew, _, _, _ = env.step(zero_a)
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(obs["critic"]).all()
      assert torch.isfinite(rew).all()
  finally:
    env.close()

  # Play mode disables DR/noise/delay -> Actor == Critic[:370] identically.
  play_cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-100Hz", play=True)
  play_cfg.scene.num_envs = 4
  penv = ManagerBasedRlEnv(cfg=play_cfg, device=device)
  try:
    pobs, _ = penv.reset()
    assert (pobs["actor"] - pobs["critic"][:, :370]).abs().max().item() < 1e-6
    for _ in range(5):
      pobs, _, _, _, _ = penv.step(torch.zeros(4, 19, device=device))
      assert (pobs["actor"] - pobs["critic"][:, :370]).abs().max().item() < 1e-6
  finally:
    penv.close()


def test_onnx_export_and_ort_equivalence(tmp_path: Path):
  """Self-contained ONNX export matches PyTorch & PolicyBridge within < 1e-5 on 1000 samples."""
  import sys

  repo_root = str(Path(__file__).resolve().parents[1])
  if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
  from scripts.gensong_unit00_bare_flange.p7_sim2real.export_onnx import (
    export_and_verify_onnx,
  )

  ckpt = P6_CKPT
  if not ckpt.is_file():
    pytest.skip(f"Reference checkpoint missing: {ckpt}")

  out_onnx = tmp_path / "unit00_test.onnx"
  out_meta = tmp_path / "unit00_test_deploy.json"
  meta = export_and_verify_onnx(
    ckpt,
    out_onnx,
    out_meta,
    num_verify_samples=1000,
    num_bench_iters=200,
  )
  assert out_onnx.is_file()
  assert out_meta.is_file()
  assert len(meta["onnx_sha256"]) == 64
  assert meta["obs_dim"] == MOBILE_ACTOR_OBS_DIM
  assert meta["action_dim"] == 19
  assert meta["decimation"] == 5
  assert sum(t["dim"] for t in meta["obs_layout"]) == MOBILE_ACTOR_OBS_DIM

  v = meta["verification"]
  assert v["passed_1e5_threshold"] is True
  assert v["max_abs_err_vs_pytorch"] < 1e-5
  assert v["max_abs_err_vs_bridge"] < 1e-5
  assert v["ort_cpu_1thread_mean_ms"] < 2.0


def test_safety_guard_watchdog_slew_clamp_and_fault_modes():
  """SafetyGuard catches NaN/timeout/range faults, enforces slew clamp, and ramps smoothly."""
  guard = Unit00SafetyGuard(Unit00SafetyGuardCfg(ramp_down_sec=0.20, policy_dt_s=0.01))
  q0 = np.zeros(19, dtype=np.float64)
  dq0 = np.zeros(19, dtype=np.float64)
  obs0 = np.zeros(MOBILE_ACTOR_OBS_DIM, dtype=np.float32)
  vb0 = np.zeros(3, dtype=np.float64)
  guard.reset(q_init=q0)

  # 1. Nominal step with full-scale step action triggers slew-rate clamp.
  big_act = np.full(19, 2.0, dtype=np.float64)
  res = guard.step(
    now_s=0.01,
    obs=obs0,
    raw_action=big_act,
    q_meas=q0,
    dq_meas=dq0,
    q_ref=q0,
    dq_ref=np.full(19, 5.0),  # exceeds 3.0 rad/s -> clamped
    base_vel_body=vb0,
    sensor_stamp_s=0.01,
  )
  assert res.mode == GuardMode.NOMINAL
  assert res.alpha == 1.0
  assert res.slew_clamped is True
  assert float(np.max(np.abs(res.dq_ref_safe))) <= 3.0 + 1e-9

  # Advance a few nominal steps to build non-zero residual.
  for step in range(2, 10):
    res = guard.step(
      now_s=step * 0.01,
      obs=obs0,
      raw_action=np.full(19, 1.0),
      q_meas=q0,
      dq_meas=dq0,
      q_ref=q0,
      dq_ref=dq0,
      base_vel_body=vb0,
      sensor_stamp_s=step * 0.01,
    )
  norm_before = float(np.linalg.norm(res.delta_q_safe))
  assert norm_before > 0.05

  # 2. Inject NaN observation -> immediate RAMPING_DOWN with monotonic alpha -> 0 -> PD_FALLBACK.
  bad_obs = obs0.copy()
  bad_obs[42] = np.nan
  res_fault = guard.step(
    now_s=0.10,
    obs=bad_obs,
    raw_action=np.full(19, 1.0),
    q_meas=q0,
    dq_meas=dq0,
    q_ref=q0,
    dq_ref=dq0,
    base_vel_body=vb0,
    sensor_stamp_s=0.10,
  )
  assert res_fault.fault_triggered is True
  assert res_fault.mode == GuardMode.RAMPING_DOWN
  assert "obs_nan_or_inf" in res_fault.fault_reason

  prev_alpha = res_fault.alpha
  for step in range(11, 40):
    res_r = guard.step(
      now_s=step * 0.01,
      obs=obs0,
      raw_action=np.full(19, 1.0),
      q_meas=q0,
      dq_meas=dq0,
      q_ref=q0,
      dq_ref=dq0,
      base_vel_body=vb0,
      sensor_stamp_s=step * 0.01,
    )
    assert res_r.alpha <= prev_alpha + 1e-9
    prev_alpha = res_r.alpha
  assert res_r.mode == GuardMode.PD_FALLBACK
  assert res_r.alpha == 0.0
  assert float(np.max(np.abs(res_r.delta_q_safe))) == 0.0

  # 3. Sensor timeout (>80 ms) & out-of-range check.
  guard.reset(q_init=q0)
  ok, reason = guard.check_observation(
    now_s=1.0,
    obs=obs0,
    q_meas=q0,
    dq_meas=dq0,
    q_ref=q0,
    dq_ref=dq0,
    base_vel_body=vb0,
    sensor_stamp_s=0.85,
  )
  assert ok is False and "sensor_timeout" in reason

  ok2, reason2 = guard.check_observation(
    now_s=1.0,
    obs=obs0,
    q_meas=q0,
    dq_meas=np.full(19, 12.0),
    q_ref=q0,
    dq_ref=dq0,
    base_vel_body=vb0,
    sensor_stamp_s=1.0,
  )
  assert ok2 is False and "dq_meas_overspeed" in reason2

  # 4. E-Stop latches posture & outputs real Unit00 leg hold gains (2200..900).
  q_pose = np.linspace(0.05, 0.2, 19)
  guard.trigger_estop("test_estop", now_s=2.0, q_meas=q_pose)
  res_e = guard.step(
    now_s=2.01,
    obs=obs0,
    raw_action=np.zeros(19),
    q_meas=q_pose,
    dq_meas=dq0,
    q_ref=q0,
    dq_ref=dq0,
    base_vel_body=vb0,
    sensor_stamp_s=2.01,
  )
  assert res_e.mode == GuardMode.ESTOP_HOLD
  assert res_e.alpha == 0.0
  np.testing.assert_allclose(res_e.kp_safe[:5], REAL_UNIT00_HOLD_KP[:5])
  np.testing.assert_allclose(res_e.kd_safe[:5], REAL_UNIT00_HOLD_KD[:5])


def test_safety_guard_closed_loop_bumpless_fallback_in_native_mujoco():
  """Closed-loop native MuJoCo fault injection: bumpless ramp-down cuts torque jump sharply."""
  spec = mujoco.MjSpec.from_file(str(SCENE_XML))
  spec.option.noslip_iterations = 1
  m = spec.compile()
  effort_lim = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)

  def _run(ramp_down_sec: float) -> tuple[float, bool]:
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    guard = Unit00SafetyGuard(Unit00SafetyGuardCfg(ramp_down_sec=ramp_down_sec))
    guard.reset(q_init=d.qpos[-19:])

    taus = np.empty((300, 19), dtype=np.float64)
    # Apply steady non-zero synthetic residual for 0.2 s, then inject NaN obs at step 100 (t=0.20 s).
    syn_act = np.array([0.8] * 5 + [1.0] * 14, dtype=np.float64)
    delta_q_cur = np.zeros(19, dtype=np.float64)
    q_ref = np.zeros(19, dtype=np.float64)
    dq_ref = np.zeros(19, dtype=np.float64)
    obs_ok = np.zeros(MOBILE_ACTOR_OBS_DIM, dtype=np.float32)

    for k in range(300):
      now_s = k * 0.002
      q_b = d.qpos[-19:]
      dq_b = d.qvel[-19:]
      if k % 5 == 0:
        obs_in = obs_ok.copy()
        if k == 100:
          obs_in[0] = np.nan
        res = guard.step(
          now_s=now_s,
          obs=obs_in,
          raw_action=syn_act,
          q_meas=q_b,
          dq_meas=dq_b,
          q_ref=q_ref,
          dq_ref=dq_ref,
          sensor_stamp_s=now_s,
        )
        delta_q_cur = res.delta_q_safe
      tau = guard.compute_safe_torque(
        q_cmd_safe=q_ref + delta_q_cur,
        dq_ref_safe=dq_ref,
        q_meas=q_b,
        dq_meas=dq_b,
      )
      d.ctrl[:2] = 0.0
      d.ctrl[2:] = tau
      taus[k] = tau
      mujoco.mj_step(m, d)

    # Max single-step normalized torque discontinuity around fault injection [98..250].
    dtau_pct = float(
      np.max(np.abs(np.diff(taus[98:250], axis=0)) / effort_lim[None, :]) * 100.0
    )
    return dtau_pct, bool(np.all(np.isfinite(d.qpos)))

  jump_bumpless, fin_b = _run(0.25)
  jump_hardcut, fin_h = _run(0.0)
  assert fin_b and fin_h
  # Bumpless 0.25 s ramp-down must dramatically suppress the torque step discontinuity!
  assert jump_bumpless < jump_hardcut * 0.35


def test_p7_deploy_guarded_task_and_action_matches_deployment_semantics():
  """Guarded P7 task mirrors deployed 100 Hz slew + 500 Hz soft-limit/98% torque projection."""
  tasks = set(list_tasks())
  assert "Mjlab-Tracking-Gensong-Unit00-Sim2Real-Guarded-100Hz" in tasks
  assert (
    load_rl_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-Guarded-100Hz").experiment_name
    == "gensong_unit00_sim2real_guarded_100hz"
  )
  assert (
    load_env_cfg(
      "Mjlab-Tracking-Gensong-Unit00-Sim2Real-Guarded-100Hz", play=False
    ).actions["body_residual"].enable_deploy_guard
    is True
  )
  assert (
    load_env_cfg(
      "Mjlab-Tracking-Gensong-Unit00-Sim2Real-Guarded-100Hz", play=True
    ).actions["body_residual"].enable_deploy_guard
    is True
  )
  assert (
    load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-100Hz", play=True)
    .actions["body_residual"]
    .enable_deploy_guard
    is False
  )

  device = _sim_device()
  cfg = gensong_unit00_sim2real_tracking_env_cfg(
    play=False, decimation=5, num_envs=2, enable_dr=False, enable_deploy_guard=True
  )
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    env.reset()
    act = env.action_manager.get_term("body_residual")
    assert isinstance(act, Unit00Sim2RealResidualPDAction)
    assert act.cfg.enable_deploy_guard is True

    # 100 Hz guard slew clamp from zero residual state.
    a_big = torch.full((2, 19), 2.0, device=device)
    expected_step = (
      torch.tensor(DEFAULT_RESIDUAL_SLEW_RATE_RAD_S, device=device) * 0.01
    )
    act.process_actions(a_big)
    torch.testing.assert_close(
      act.raw_action, torch.full((2, 19), 2.0, device=device)
    )
    torch.testing.assert_close(
      act.delta_q, expected_step.unsqueeze(0).expand(2, 19)
    )
    # Slew converges to the residual authority target (2 * residual_scale).
    target = 2.0 * torch.tensor(DEFAULT_RESIDUAL_SCALE, device=device)
    for _ in range(40):
      act.process_actions(a_big)
    torch.testing.assert_close(act.delta_q, target.unsqueeze(0).expand(2, 19))
    # Reset clears guard slew state.
    act.reset()
    act.process_actions(a_big)
    torch.testing.assert_close(
      act.delta_q, expected_step.unsqueeze(0).expand(2, 19)
    )

    # 500 Hz soft-limit clamp keeps q_cmd legal (ankle -0.001, knee -0.003) and
    # spills the clipped PD setpoint excess into tau_ff feedforward.
    z = torch.zeros(2, 19, device=device)
    delta_neg = z.clone()
    delta_neg[:, 0] = -0.05
    delta_neg[:, 1] = -0.05
    tau_lim = act._guarded_body_torque(
      q_ref=z, dq_ref=z, delta_q=delta_neg, q_curr=z, dq_curr=z
    )
    kp = torch.tensor(UNIT00_PD_KP, device=device)
    torch.testing.assert_close(
      tau_lim[0, 0], kp[0] * (-0.05), atol=1e-2, rtol=0
    )
    torch.testing.assert_close(
      tau_lim[0, 1], kp[1] * (-0.05), atol=1e-2, rtol=0
    )
    torch.testing.assert_close(tau_lim[0, 2:], torch.zeros(17, device=device))

    tau_dq = act._guarded_body_torque(
      q_ref=z,
      dq_ref=torch.full_like(z, 5.0),
      delta_q=z,
      q_curr=z,
      dq_curr=z,
    )
    kd = torch.tensor(UNIT00_PD_KD, device=device)
    soft = 0.98 * torch.tensor(BODY_EFFORT_LIMITS, device=device)
    torch.testing.assert_close(
      tau_dq[0], torch.minimum(kd * 3.0, soft), atol=1e-2, rtol=0
    )
    torch.testing.assert_close(tau_dq[0, 5], kd[5] * 3.0, atol=1e-2, rtol=0)
    torch.testing.assert_close(tau_dq[0, 0], soft[0], atol=1e-2, rtol=0)

    # 98% nominal-gain torque projection back onto q_cmd, then randomized drive gains.
    delta_pos = z.clone()
    delta_pos[:, 0] = 0.2  # nominal ankle torque 440 Nm > 0.98 * 169 Nm
    tau_proj = act._guarded_body_torque(
      q_ref=z, dq_ref=z, delta_q=delta_pos, q_curr=z, dq_curr=z
    )
    torch.testing.assert_close(tau_proj[0, 0], soft[0], atol=1e-2, rtol=0)
    torch.testing.assert_close(tau_proj[0, 1:], torch.zeros(18, device=device))

    act._kp_scale[:, 0] = 0.9
    tau_proj_dr = act._guarded_body_torque(
      q_ref=z, dq_ref=z, delta_q=delta_pos, q_curr=z, dq_curr=z
    )
    torch.testing.assert_close(
      tau_proj_dr[0, 0], soft[0] * 0.9, atol=1e-2, rtol=0
    )
    act._kp_scale[:, 0] = 1.0

    # Closed-loop stepping stays finite and play actor matches clean critic.
    for _ in range(5):
      obs, rew, _, _, _ = env.step(torch.zeros(2, 19, device=device))
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(obs["critic"]).all()
      assert torch.isfinite(rew).all()
      assert (obs["actor"] - obs["critic"][:, :370]).abs().max().item() < 1e-6
  finally:
    env.close()


def test_p71_real2sim_task_registration_and_per_joint_dynamics_dr():
  """P7.1 task registers independently, covers real sysid friction/damping, and preserves contract."""
  tasks = set(list_tasks())
  assert "Mjlab-Tracking-Gensong-Unit00-Sim2Real-100Hz" in tasks
  assert "Mjlab-Tracking-Gensong-Unit00-Sim2Real-P71-100Hz" in tasks

  rl_cfg = load_rl_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P71-100Hz")
  assert rl_cfg.experiment_name == "gensong_unit00_sim2real_p71_100hz"

  train_cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P71-100Hz", play=False)
  assert train_cfg.actions["body_residual"].enable_deploy_guard is True
  assert train_cfg.actions["body_residual"].obs_delay_substeps_range == (0, 4)
  assert train_cfg.actions["body_residual"].action_delay_substeps_range == (0, 5)
  assert "real2sim_joint_dynamics_dr" in train_cfg.events
  assert "torque_envelope_78" in train_cfg.rewards

  # Verify per-joint DR bounds strictly cover nominal (1.0x) and real sysid ratios.
  assert len(UNIT00_P71_FRICTION_SCALE_RANGES) == 19
  assert len(UNIT00_P71_DAMPING_SCALE_RANGES) == 19
  for j in range(19):
    f_lo, f_hi = UNIT00_P71_FRICTION_SCALE_RANGES[j]
    b_lo, b_hi = UNIT00_P71_DAMPING_SCALE_RANGES[j]
    assert f_lo <= 0.75 + 1e-9 and f_hi >= UNIT00_REAL_SYSID_FRICTION_RATIOS[j] * 1.15
    assert b_lo <= min(0.80, UNIT00_REAL_SYSID_DAMPING_RATIOS[j]) + 1e-9
    assert b_hi >= UNIT00_REAL_SYSID_DAMPING_RATIOS[j] * 1.15

  device = _sim_device()
  cfg = gensong_unit00_sim2real_p71_tracking_env_cfg(
    play=False, decimation=5, num_envs=128, enable_dr=True, enable_deploy_guard=True
  )
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset()
    assert obs["actor"].shape == (128, MOBILE_ACTOR_OBS_DIM)
    assert obs["critic"].shape == (128, 422)

    robot = env.scene["robot"]
    jids, _ = robot.find_joints(BODY_JOINTS, preserve_order=True)
    dofs = robot.indexing.joint_v_adr[jids]
    def_f = env.sim.get_default_field("dof_frictionloss")[dofs]
    def_b = env.sim.get_default_field("dof_damping")[dofs]
    cur_f = env.sim.model.dof_frictionloss[:, dofs]
    cur_b = env.sim.model.dof_damping[:, dofs]
    f_ratios = cur_f / def_f.unsqueeze(0)
    b_ratios = cur_b / def_b.unsqueeze(0)

    # All samples stay strictly within per-joint bounds and span both nominal & high real values.
    for j in range(19):
      f_lo, f_hi = UNIT00_P71_FRICTION_SCALE_RANGES[j]
      b_lo, b_hi = UNIT00_P71_DAMPING_SCALE_RANGES[j]
      assert float(f_ratios[:, j].min()) >= f_lo - 1e-5
      assert float(f_ratios[:, j].max()) <= f_hi + 1e-5
      assert float(b_ratios[:, j].min()) >= b_lo - 1e-5
      assert float(b_ratios[:, j].max()) <= b_hi + 1e-5

    # Ankle friction & knee damping must cover high real values (>3.0x and >5.0x).
    assert float(f_ratios[:, 0].max()) > 3.2
    assert float(f_ratios[:, 0].min()) < 1.3
    assert float(b_ratios[:, 1].max()) > 5.2
    assert float(b_ratios[:, 1].min()) < 1.25

    act = env.action_manager.get_term("body_residual")
    assert isinstance(act, Unit00Sim2RealResidualPDAction)
    assert int(act.obs_delay_substeps.max()) == 4

    for _ in range(8):
      obs, rew, _, _, _ = env.step(torch.zeros(128, 19, device=device))
      assert torch.isfinite(obs["actor"]).all()
      assert torch.isfinite(obs["critic"]).all()
      assert torch.isfinite(rew).all()
  finally:
    env.close()

  play_cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P71-100Hz", play=True)
  play_cfg.scene.num_envs = 4
  penv = ManagerBasedRlEnv(cfg=play_cfg, device=device)
  try:
    pobs, _ = penv.reset()
    assert (pobs["actor"] - pobs["critic"][:, :370]).abs().max().item() < 1e-6
    for _ in range(5):
      pobs, _, _, _, _ = penv.step(torch.zeros(4, 19, device=device))
      assert (pobs["actor"] - pobs["critic"][:, :370]).abs().max().item() < 1e-6
  finally:
    penv.close()
