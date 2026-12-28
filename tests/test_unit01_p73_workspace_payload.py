"""Unit tests for Unit-01 P7.3 full-workspace RL, 16-hull GPU SC screener,
two-tier 30 kg payload DR, HAL leg limits, warm-start loader, and deploy guard.
"""

from __future__ import annotations

import math
from dataclasses import asdict

import mujoco
import numpy as np
import torch
from scripts.gensong_unit01_twofinger_id.p73_workspace_payload.train_p73 import (
  DEFAULT_UNIT01_P72_CKPT,
  load_unit01_p72_warm_start_into_p73,
)

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  BODY_EFFORT_LIMITS,
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
  SELF_COLLISION_LINK_GEOMS,
  UNIT01_HOME_Q19,
  get_unit01_scene_cfg,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scene import Scene
from mjlab.tasks.gensong_unit01_tracking import mdp
from mjlab.tasks.gensong_unit01_tracking.mdp.p73_workspace_payload import (
  PAYLOAD_REGIME_TIER_A_FLANGE,
  PAYLOAD_REGIME_TIER_B_FOREARM,
  PAYLOAD_REGIME_TIER_B_VERTICAL_HANG,
  UNIT01_PURE_VERT_DZ_MIN_M,
  Unit01P73TrackingCommand,
)
from mjlab.tasks.gensong_unit01_tracking.safety_guard import (
  Unit01SafetyGuard,
  Unit01SafetyGuardCfg,
)
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg


def test_unit01_p73_registration_abi_and_p72_untouched():
  tasks = set(list_tasks())
  assert "Mjlab-Tracking-Gensong-Unit01-Sim2Real-P72-100Hz" in tasks
  assert "Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz" in tasks

  rl_cfg = load_rl_cfg("Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz")
  assert rl_cfg.experiment_name == "gensong_unit01_sim2real_p73_100hz"

  p72 = load_env_cfg("Mjlab-Tracking-Gensong-Unit01-Sim2Real-P72-100Hz", play=False)
  p73 = load_env_cfg("Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz", play=False)

  # Actor ABI is 100% identical to Unit-01 P7.2 (drop-in 370-dim v1).
  assert list(p73.observations["actor"].terms.keys()) == list(
    p72.observations["actor"].terms.keys()
  )
  act_p72 = p72.actions["body_residual"]
  act_p73 = p73.actions["body_residual"]
  assert isinstance(act_p72, mdp.Unit01Sim2RealResidualPDActionCfg)
  assert isinstance(act_p73, mdp.Unit01Sim2RealResidualPDActionCfg)
  assert act_p72.effort_limit == BODY_EFFORT_LIMITS
  assert act_p73.effort_limit == mdp.REAL_UNIT01_PT_TAU_MAX
  assert tuple(act_p73.effort_limit[:5]) == (300.0, 360.0, 240.0, 70.0, 70.0)
  assert tuple(act_p73.effort_limit[5:12]) == (84.0, 84.0, 30.0, 50.0, 9.6, 9.6, 9.6)
  assert tuple(act_p73.effort_limit[12:19]) == (84.0, 84.0, 30.0, 50.0, 9.6, 9.6, 9.6)

  # Verify MuJoCo spec leg ctrlrange updated ONLY when hal_leg_limits=True.
  m_p72 = Scene(get_unit01_scene_cfg(self_collision=True), device="cpu").compile()
  m_p73 = Scene(
    get_unit01_scene_cfg(self_collision=True, hal_leg_limits=True), device="cpu"
  ).compile()
  for jname, lim_sim, lim_hal in zip(
    BODY_JOINTS[:5],
    BODY_EFFORT_LIMITS[:5],
    BODY_EFFORT_LIMITS_HAL_LEGS[:5],
    strict=True,
  ):
    aid_72 = m_p72.actuator(f"robot/{jname}_motor").id
    aid_73 = m_p73.actuator(f"robot/{jname}_motor").id
    np.testing.assert_allclose(m_p72.actuator_ctrlrange[aid_72], [-lim_sim, lim_sim])
    np.testing.assert_allclose(m_p73.actuator_ctrlrange[aid_73], [-lim_hal, lim_hal])


def test_unit01_p73_flipped_leg_ik_16hull_screener_and_two_tier_payload():
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz", play=False)
  cfg.scene.num_envs = 256
  cfg.curriculum["p73_workspace_payload"].params["enabled"] = False
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, Unit01P73TrackingCommand)
    cmd.dz_min_m = -0.52
    cmd.dx_max_m = 0.25
    cmd.pitch_max_rad = math.radians(30.0)
    cmd.payload_scale = 1.0

    # 1. Flipped GPU 2-link sagittal leg IK vs native MuJoCo FK parity.
    m_cpu = Scene(
      get_unit01_scene_cfg(self_collision=True, hal_leg_limits=True), device="cpu"
    ).compile()
    d_cpu = mujoco.MjData(m_cpu)
    mujoco.mj_resetData(m_cpu, d_cpu)
    mujoco.mj_forward(m_cpu, d_cpu)
    wst_bid = m_cpu.body("robot/waist_link").id
    wst_pos0 = d_cpu.xpos[wst_bid].copy()
    qpos_adr = [m_cpu.jnt_qposadr[m_cpu.joint(f"robot/{j}").id] for j in BODY_JOINTS]

    dx_t = torch.tensor([0.0, 0.18, 0.20, 0.25, 0.0], device=device)
    dz_t = torch.tensor(
      [0.0, -0.30, -0.40, -0.52, UNIT01_PURE_VERT_DZ_MIN_M], device=device
    )
    p_t = torch.tensor(
      [0.0, math.radians(20.0), math.radians(25.0), math.radians(30.0), 0.0],
      device=device,
    )
    ank, kne, hip = cmd.solve_sagittal_ik(dx_t, dz_t, p_t)
    # Unit-01 flipped knee <= 0, hip_pitch <= +1.3324 rad.
    assert float(kne.max()) <= 1e-6
    assert float(kne[3]) < -2.0
    assert float(hip.max()) <= 1.3324

    q_test = torch.zeros(5, 19, device=device)
    q_test[:, 0], q_test[:, 1], q_test[:, 2] = ank, kne, hip
    dx_fk, dz_fk, p_fk = cmd.compute_waist_pose_xz_pitch(q_test)
    # First 4 corners are interior & match target to < 2 mm.
    assert float((dx_fk[:4] - dx_t[:4]).abs().max()) < 0.002
    assert float((dz_fk[:4] - dz_t[:4]).abs().max()) < 0.002
    assert float((p_fk[:4] - p_t[:4]).abs().max()) < 0.02
    # Pure vertical -491 mm reaches deep squat respecting hip_pitch soft limit.
    assert float(dz_fk[4]) < -0.48

    # Compare analytical GPU FK against MuJoCo FK directly.
    for i in range(5):
      d_cpu.qpos[:] = 0.0
      d_cpu.qpos[qpos_adr] = q_test[i].cpu().numpy()
      mujoco.mj_kinematics(m_cpu, d_cpu)
      dx_mj = float(d_cpu.xpos[wst_bid][0] - wst_pos0[0])
      dz_mj = float(d_cpu.xpos[wst_bid][2] - wst_pos0[2])
      assert abs(float(dx_fk[i]) - dx_mj) < 0.001
      assert abs(float(dz_fk[i]) - dz_mj) < 0.001

    # 2. 16-hull screener respects all 20 <contact><exclude> pairs & q=0 / HOME are clear.
    assert cmd.screener is not None
    assert cmd.screener.num_hulls == 16
    # 16*15/2 = 120 total pairs - 3 waist/parent pairs - 20 intra-hand excludes = 97 pairs.
    assert cmd.screener.num_checked_pairs <= 100
    q_clean = torch.tensor(
      [list(np.zeros(19, dtype=np.float32)), list(UNIT01_HOME_Q19)], device=device
    )
    assert not bool(cmd.screener.has_collision(q_clean).any())

    # 3. Reset & verify 370 Actor / 446 Critic dims, finite tensors, and screened SC rate.
    obs, _ = env.reset()
    actor_obs = obs["actor"]
    critic_obs = obs["critic"]
    assert isinstance(actor_obs, torch.Tensor)
    assert isinstance(critic_obs, torch.Tensor)
    assert actor_obs.shape == (256, 370)
    assert critic_obs.shape == (256, 446)
    assert torch.isfinite(actor_obs).all()
    assert torch.isfinite(critic_obs).all()

    self_ids = {m_cpu.geom(f"robot/{g}").id for g in SELF_COLLISION_LINK_GEOMS}
    assert len(self_ids) == 16

    def _mj_coll_rate(q_arr: np.ndarray) -> float:
      hits = 0
      for q_row in q_arr:
        d_cpu.qpos[:] = 0.0
        d_cpu.qpos[qpos_adr] = q_row
        mujoco.mj_kinematics(m_cpu, d_cpu)
        mujoco.mj_comPos(m_cpu, d_cpu)
        mujoco.mj_collision(m_cpu, d_cpu)
        if any(
          d_cpu.contact[i].geom1 in self_ids and d_cpu.contact[i].geom2 in self_ids
          for i in range(d_cpu.ncon)
        ):
          hits += 1
      return hits / len(q_arr)

    rng = np.random.default_rng(73)
    lo_np = cmd.q_safe_lo.cpu().numpy()
    hi_np = cmd.q_safe_hi.cpu().numpy()
    q_unscreened = rng.uniform(lo_np, hi_np, size=(256, 19))
    q_screened = cmd._q_base.cpu().numpy()
    rate_unscreened = _mj_coll_rate(q_unscreened)
    rate_screened = _mj_coll_rate(q_screened)
    assert rate_screened < rate_unscreened
    assert rate_screened < 0.03

    # 4. Verify two-tier payload DR bounds & Tier B strict upright/pure-vertical rule.
    ps = cmd.payload_state
    is_ta = ps.regime == PAYLOAD_REGIME_TIER_A_FLANGE
    is_tb = (ps.regime == PAYLOAD_REGIME_TIER_B_FOREARM) | (
      ps.regime == PAYLOAD_REGIME_TIER_B_VERTICAL_HANG
    )
    assert torch.any(is_ta)
    assert torch.any(is_tb)
    assert float(ps.tcp_mass[is_ta].max()) <= 2.501
    assert float(ps.tcp_mass[is_ta].max()) > 1.0
    assert float(ps.forearm_mass.max()) > 2.0
    assert float(ps.waist_mass.max()) <= 10.001
    assert float(ps.waist_mass.max()) > 0.5

    # Tier B base & target postures must stay strictly pure-vertical (dx ~ 0, pitch ~ 0).
    dx_tb, dz_tb, p_tb = cmd.compute_waist_pose_xz_pitch(cmd._q_base[is_tb])
    assert float(dx_tb.abs().max()) < 0.025
    assert float(p_tb.abs().max()) < 0.08
    assert float(dz_tb.min()) >= -0.50

    # 5. Dynamic xfrc_applied zeros cleanly on reset & steps without NaN.
    xfrc0 = env.scene["robot"].data.body_external_wrench
    assert float(xfrc0.abs().max()) == 0.0
    for _ in range(5):
      obs, rew, *_ = env.step(torch.zeros(256, 19, device=device))
      a_obs = obs["actor"]
      c_obs = obs["critic"]
      assert isinstance(a_obs, torch.Tensor)
      assert isinstance(c_obs, torch.Tensor)
      assert torch.isfinite(a_obs).all()
      assert torch.isfinite(c_obs).all()
      assert torch.isfinite(rew).all()
  finally:
    env.close()


def test_unit01_p72_to_p73_warm_start_and_deploy_guard_contract():
  # 1. Deploy guard contract with HAL PT leg limits & 9.6 Nm conservative wrists.
  guard = Unit01SafetyGuard(
    Unit01SafetyGuardCfg(effort_limit=BODY_EFFORT_LIMITS_HAL_LEGS)
  )
  assert tuple(guard.cfg.effort_limit[:5]) == (300.0, 360.0, 240.0, 70.0, 70.0)
  assert tuple(guard.cfg.effort_limit[5:12]) == (84.0, 84.0, 30.0, 50.0, 9.6, 9.6, 9.6)
  q0 = np.zeros(19, dtype=np.float64)
  obs0 = np.zeros(370, dtype=np.float32)
  step_out = guard.step(
    now_s=0.01,
    obs=obs0,
    raw_action=np.full(19, 2.0, dtype=np.float64),
    q_meas=q0,
    dq_meas=q0,
    q_ref=q0,
    dq_ref=q0,
  )
  # Check 98% hardware cap & finite command output.
  assert np.all(np.isfinite(step_out.q_cmd_safe))
  tau_est = step_out.kp_safe * (step_out.q_cmd_safe - q0) + step_out.kd_safe * (
    step_out.dq_ref_safe - q0
  )
  assert np.all(np.abs(tau_est) <= np.asarray(BODY_EFFORT_LIMITS_HAL_LEGS) + 1e-6)
  # Wrists stay strictly within 9.6 Nm continuous.
  assert float(np.max(np.abs(tau_est[9:12]))) <= 9.6 + 1e-6
  assert float(np.max(np.abs(tau_est[16:19]))) <= 9.6 + 1e-6

  # 2. Warm-start transfer from Unit-01 P7.2 model_2499.pt (370 actor, 422->446 critic).
  if not DEFAULT_UNIT01_P72_CKPT.is_file():
    return
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env_cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz", play=True)
  env_cfg.scene.num_envs = 4
  rl_cfg = load_rl_cfg("Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz")
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  try:
    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(
      vec_env, asdict(rl_cfg), "/tmp/unit01_p73_test_ws", device=device
    )
    ckpt = torch.load(DEFAULT_UNIT01_P72_CKPT, map_location=device, weights_only=False)
    info = load_unit01_p72_warm_start_into_p73(
      runner.alg.actor,
      runner.alg.critic,
      ckpt,
      min_init_std=0.07,
      max_actor_norm_count=2_000_000,
      max_critic_norm_count=1_000_000,
    )
    assert info["src_iter"] == 2499
    assert info["critic_expanded_cols"] == 24
    assert info["actor_norm_count_after"] == 2_000_000
    assert info["critic_norm_count_after"] == 1_000_000

    w0_critic = runner.alg.critic.state_dict()["mlp.0.weight"]
    assert w0_critic.shape == (512, 446)
    assert float(w0_critic[:, 422:].detach().abs().max()) == 0.0
    assert torch.allclose(
      w0_critic[:, :422], ckpt["critic_state_dict"]["mlp.0.weight"].to(device)
    )
    w0_actor = runner.alg.actor.state_dict()["mlp.0.weight"]
    assert torch.allclose(w0_actor, ckpt["actor_state_dict"]["mlp.0.weight"].to(device))
    dist = getattr(runner.alg.actor, "distribution", None)
    std_p = getattr(dist, "std_param", None)
    assert isinstance(std_p, torch.Tensor)
    assert float(std_p.detach().min()) >= 0.07 - 1e-6
  finally:
    env.close()
