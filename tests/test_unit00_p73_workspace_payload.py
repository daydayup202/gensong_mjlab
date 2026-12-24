"""Unit tests for Unit-00 P7.3 workspace expansion, two-tier payload DR,
GPU self-collision reference screening, HAL leg limits, obs_dim=370 ABI,
and P7.2->P7.3 privileged Critic warm-start transfer.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch
from scripts.gensong_unit00_bare_flange.p73_workspace_payload.train_p73 import (
  load_p72_warm_start_into_p73,
)

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
  SELF_COLLISION_LINK_GEOMS,
  get_unit00_scene_cfg,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scene import Scene
from mjlab.tasks.gensong_unit00_tracking import mdp
from mjlab.tasks.gensong_unit00_tracking.mdp.p73_workspace_payload import (
  Unit00P73TrackingCommand,
  _parallel_axis_box_inertia,
)
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

P72_CKPT = Path(
  "logs/rsl_rl/gensong_unit00_sim2real_p72_100hz/"
  "2026-12-23_14-57-07_p72_self_collision_100hz/model_1000.pt"
)


def test_p73_registration_abi_and_p72_untouched():
  tasks = set(list_tasks())
  assert "Mjlab-Tracking-Gensong-Unit00-Sim2Real-P72-100Hz" in tasks
  assert "Mjlab-Tracking-Gensong-Unit00-Sim2Real-P73-100Hz" in tasks

  rl_cfg = load_rl_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P73-100Hz")
  assert rl_cfg.experiment_name == "gensong_unit00_sim2real_p73_100hz"

  p72 = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P72-100Hz", play=False)
  p73 = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P73-100Hz", play=False)

  # Exact Actor term names & order match (100% drop-in obs_dim=370 ABI).
  assert list(p73.observations["actor"].terms.keys()) == list(
    p72.observations["actor"].terms.keys()
  )
  # P7.2 effort limits remain untouched while P7.3 uses HAL PT leg limits.
  act_p72 = p72.actions["body_residual"]
  act_p73 = p73.actions["body_residual"]
  assert isinstance(act_p72, mdp.Unit00Sim2RealResidualPDActionCfg)
  assert isinstance(act_p73, mdp.Unit00Sim2RealResidualPDActionCfg)
  assert act_p72.effort_limit == BODY_EFFORT_LIMITS
  assert act_p73.effort_limit == mdp.REAL_UNIT00_PT_TAU_MAX
  assert tuple(act_p73.effort_limit[:5]) == (
    300.0,
    360.0,
    240.0,
    70.0,
    70.0,
  )
  assert tuple(act_p73.effort_limit[5:12]) == (
    84.0,
    84.0,
    30.0,
    50.0,
    9.6,
    9.6,
    9.6,
  )

  # Verify MuJoCo spec leg ctrlrange updated only when hal_leg_limits=True.
  m_p72 = Scene(get_unit00_scene_cfg(self_collision=True), device="cpu").compile()
  m_p73 = Scene(
    get_unit00_scene_cfg(self_collision=True, hal_leg_limits=True), device="cpu"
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


def test_parallel_axis_box_inertia_exact():
  # Base body: 1 kg at origin with diag inertia [0.1, 0.2, 0.3].
  m0 = torch.tensor([[1.0]])
  c0 = torch.tensor([[[0.0, 0.0, 0.0]]])
  i0 = torch.tensor([[[0.1, 0.2, 0.3]]])
  # Add 3 kg box (0.2 x 0.3 x 0.1 m) at [0.16, 0.0, 0.0].
  mp = torch.tensor([[3.0]])
  pp = torch.tensor([[[0.16, 0.0, 0.0]]])
  dims = torch.tensor([[[0.2, 0.3, 0.1]]])

  m_new, c_new, i_new = _parallel_axis_box_inertia(m0, c0, i0, mp, pp, dims)
  assert torch.allclose(m_new, torch.tensor([[4.0]]))
  # Combined CoM x = (0 + 3*0.16)/4 = 0.12
  assert torch.allclose(c_new, torch.tensor([[[0.12, 0.0, 0.0]]]), atol=1e-6)
  # Analytical parallel axis:
  # d0 = [-0.12, 0, 0], dp = [0.04, 0, 0]
  # I_box = (3/12)*[0.09+0.01, 0.04+0.01, 0.04+0.09] = [0.025, 0.0125, 0.0325]
  # shift_x = 0, shift_y = shift_z = 1*(0.12^2) + 3*(0.04^2) = 0.0144 + 0.0048 = 0.0192
  expected_i = torch.tensor(
    [[[0.1 + 0.025, 0.2 + 0.0125 + 0.0192, 0.3 + 0.0325 + 0.0192]]]
  )
  assert torch.allclose(i_new, expected_i, atol=1e-6)


def test_p73_workspace_manifold_hip_stop_and_collision_screening():
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P73-100Hz", play=False)
  cfg.scene.num_envs = 256
  cfg.curriculum["p73_workspace_payload"].params["enabled"] = False
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, Unit00P73TrackingCommand)
    # Set full Stage 2 parity workspace.
    cmd.dz_min_m = -0.52
    cmd.dx_max_m = 0.25
    cmd.pitch_max_rad = math.radians(30.0)
    cmd.payload_scale = 1.0

    # 1. Closed-form IK hits all MPC+WBC corners & respects hip_pitch stop (+1.3324 rad).
    dx_t = torch.tensor([0.0, 0.15, 0.20, 0.25, 0.0], device=device)
    dz_t = torch.tensor([0.0, -0.25, -0.40, -0.52, -0.52], device=device)
    p_t = torch.tensor(
      [0.0, math.radians(15.0), math.radians(25.0), math.radians(30.0), 0.0],
      device=device,
    )
    ank, kne, hip = cmd.solve_sagittal_ik(dx_t, dz_t, p_t)
    assert float(hip.max()) <= 1.3324
    q_test = torch.zeros(5, 19, device=device)
    q_test[:, 0], q_test[:, 1], q_test[:, 2] = ank, kne, hip
    dx_fk, dz_fk, p_fk = cmd.compute_waist_pose_xz_pitch(q_test)
    # First 4 corners are interior & exact to < 2 mm; 5th hits hip_pitch stop cleanly.
    assert float((dx_fk[:4] - dx_t[:4]).abs().max()) < 0.002
    assert float((dz_fk[:4] - dz_t[:4]).abs().max()) < 0.002
    assert float((p_fk[:4] - p_t[:4]).abs().max()) < 0.02
    assert float(dz_fk[4]) < -0.50

    # 2. Screened command postures have dramatically lower MuJoCo self-collision rate
    #    than unscreened random postures.
    obs, _ = env.reset()
    actor_obs = obs["actor"]
    critic_obs = obs["critic"]
    assert isinstance(actor_obs, torch.Tensor)
    assert isinstance(critic_obs, torch.Tensor)
    assert actor_obs.shape == (256, 370)
    assert critic_obs.shape == (256, 446)
    assert torch.isfinite(actor_obs).all()
    assert torch.isfinite(critic_obs).all()

    # Check sampled waist dz spans deep squats (< -0.45 m) AND retains upright (~0 m).
    _, dz_base, _ = cmd.compute_waist_pose_xz_pitch(cmd._q_base)
    assert float(dz_base.min()) < -0.40
    assert float((dz_base > -0.05).float().mean()) > 0.15

    # Compare MuJoCo self-collision rate: unscreened random vs screened cmd._q_base.
    m_cpu = Scene(get_unit00_scene_cfg(self_collision=True), device="cpu").compile()
    d_cpu = mujoco.MjData(m_cpu)
    self_ids = {m_cpu.geom(f"robot/{g}").id for g in SELF_COLLISION_LINK_GEOMS}
    qpos_adr = [m_cpu.jnt_qposadr[m_cpu.joint(f"robot/{j}").id] for j in BODY_JOINTS]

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

    rng = np.random.default_rng(7)
    lo_np = cmd.q_safe_lo.cpu().numpy()
    hi_np = cmd.q_safe_hi.cpu().numpy()
    q_unscreened = rng.uniform(lo_np, hi_np, size=(256, 19))
    q_screened = cmd._q_base.cpu().numpy()
    rate_unscreened = _mj_coll_rate(q_unscreened)
    rate_screened = _mj_coll_rate(q_screened)
    assert rate_screened < rate_unscreened
    assert rate_screened < 0.02

    # 3. Dynamic xfrc_applied resets cleanly to zero & steps without NaN.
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

    # Check Tier B payloads were populated within expected bounds.
    ps = cmd.payload_state
    assert float(ps.flange_mass.max()) > 1.0
    assert float(ps.forearm_mass.max()) > 2.0
    assert float(ps.waist_mass.max()) > 1.0
  finally:
    env.close()


def test_p72_to_p73_warm_start_weight_transfer():
  if not P72_CKPT.is_file():
    return
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env_cfg = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P73-100Hz", play=True)
  env_cfg.scene.num_envs = 4
  rl_cfg = load_rl_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P73-100Hz")
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  try:
    vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(
      vec_env, asdict(rl_cfg), "/tmp/p73_test_ws", device=device
    )
    ckpt = torch.load(P72_CKPT, map_location=device, weights_only=False)
    info = load_p72_warm_start_into_p73(
      runner.alg.actor,
      runner.alg.critic,
      ckpt,
      min_init_std=0.07,
      max_actor_norm_count=2_000_000,
      max_critic_norm_count=1_000_000,
    )
    assert info["critic_expanded_cols"] == 24
    actor_cnt = runner.alg.actor.obs_normalizer.count
    critic_cnt = runner.alg.critic.obs_normalizer.count
    assert isinstance(actor_cnt, torch.Tensor)
    assert isinstance(critic_cnt, torch.Tensor)
    assert int(actor_cnt.item()) == 2_000_000
    assert int(critic_cnt.item()) == 1_000_000
    # Verify Critic new 24 input columns are strictly zero-initialized.
    w0 = runner.alg.critic.state_dict()["mlp.0.weight"]
    assert w0.shape == (512, 446)
    assert float(w0[:, 422:].detach().abs().max()) == 0.0
    assert torch.allclose(
      w0[:, :422], ckpt["critic_state_dict"]["mlp.0.weight"].to(device)
    )
    # Verify Actor weights match P7.2-1000 exactly.
    w0_actor = runner.alg.actor.state_dict()["mlp.0.weight"]
    assert torch.allclose(
      w0_actor,
      ckpt["actor_state_dict"]["mlp.0.weight"].to(device),
    )
  finally:
    env.close()
