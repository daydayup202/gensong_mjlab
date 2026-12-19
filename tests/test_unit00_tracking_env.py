"""Automated unit & parity tests for Unit00 V2.2 19-axis whole-body tracking RL."""

from __future__ import annotations

import os

import mujoco as mj
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from scripts.gensong_unit00_bare_flange.benchmark.evaluate import replay, validate
from scripts.gensong_unit00_bare_flange.benchmark.protocol import (
  DT,
  plant,
  preview,
  reference,
)
from scripts.gensong_unit00_bare_flange.benchmark.simulate import rollout as pd_rollout
from scripts.gensong_unit00_bare_flange.eval_tracking import rollout_native_p2

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_JOINTS,
  FLANGES,
  SCENE_XML,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.gensong_unit00_tracking import mdp
from mjlab.tasks.gensong_unit00_tracking.kinematics import (
  Unit00FlangeKinematics,
  quat_geodesic_angle,
  quat_rotvec_error,
)
from mjlab.tasks.gensong_unit00_tracking.policy_bridge import (
  ACTOR_OBS_DIM,
  Unit00ActorObsBuilder,
  Unit00NativeController,
)
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

TASK_50HZ = "Mjlab-Tracking-Gensong-Unit00"
TASK_100HZ = "Mjlab-Tracking-Gensong-Unit00-100Hz"


def _device() -> str:
  if torch.cuda.is_available() and os.getenv("FORCE_CPU") != "1":
    return "cuda:0"
  return "cpu"


def _as_tensor(val: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
  assert isinstance(val, torch.Tensor)
  return val


def test_task_registration_and_cfg() -> None:
  tasks = list_tasks()
  assert TASK_50HZ in tasks
  assert TASK_100HZ in tasks
  # Strictly preserve original handv2 mimic task.
  assert "Mjlab-UpperMimic-Gensong-Handv2" in tasks

  cfg_50 = load_env_cfg(TASK_50HZ)
  cfg_100 = load_env_cfg(TASK_100HZ)
  assert cfg_50.sim.mujoco.timestep == pytest.approx(0.002)
  assert cfg_50.decimation == 10
  assert cfg_100.decimation == 5

  rl_cfg = load_rl_cfg(TASK_50HZ)
  assert isinstance(rl_cfg, RslRlOnPolicyRunnerCfg)
  assert tuple(rl_cfg.actor.hidden_dims) == (512, 256, 128)
  assert tuple(rl_cfg.critic.hidden_dims) == (512, 256, 128)
  assert rl_cfg.actor.activation == "elu"
  assert rl_cfg.critic.activation == "elu"
  assert rl_cfg.algorithm.learning_rate == pytest.approx(3.0e-4)
  assert rl_cfg.algorithm.clip_param == pytest.approx(0.2)
  assert rl_cfg.algorithm.gamma == pytest.approx(0.99)
  assert rl_cfg.algorithm.lam == pytest.approx(0.95)


def test_gpu_batched_fk_matches_mujoco() -> None:
  device = _device()
  model = plant(SCENE_XML, fixed=True, noslip=1)
  data = mj.MjData(model)
  fk = Unit00FlangeKinematics(model=model, device=device, dtype=torch.float32)

  rng = np.random.default_rng(12345)
  lo = model.jnt_range[-19:, 0]
  hi = model.jnt_range[-19:, 1]
  n_samples = 128
  q_samples = rng.uniform(lo, hi, size=(n_samples, 19))
  q_samples[0] = 0.0
  q_samples[1] = lo
  q_samples[2] = hi

  flange_ids = [model.body(name).id for name in FLANGES]
  mj_pos = np.zeros((n_samples, 2, 3), dtype=np.float64)
  mj_quat = np.zeros((n_samples, 2, 4), dtype=np.float64)
  for i in range(n_samples):
    data.qpos[:] = 0.0
    data.qpos[-19:] = q_samples[i]
    mj.mj_kinematics(model, data)
    mj_pos[i] = data.xpos[flange_ids]
    mj_quat[i] = data.xquat[flange_ids]

  q_t = torch.as_tensor(q_samples, device=device, dtype=torch.float32)
  fk_pos_t, fk_quat_t = fk.forward(q_t)
  fk_pos = fk_pos_t.cpu().numpy()
  fk_quat = fk_quat_t.cpu().numpy()

  pos_err = np.linalg.norm(fk_pos - mj_pos, axis=-1)
  rot_err = quat_geodesic_angle(
    torch.as_tensor(fk_quat, dtype=torch.float64),
    torch.as_tensor(mj_quat, dtype=torch.float64),
  ).numpy()

  assert float(pos_err.max()) < 1e-5, f"Max FK pos err {pos_err.max():.3e} m"
  assert float(rot_err.max()) < 1e-5, f"Max FK rot err {rot_err.max():.3e} rad"

  # Check quat_rotvec_error norm matches SciPy Rotation magnitude and zero behavior.
  rv_zero = quat_rotvec_error(fk_quat_t, fk_quat_t)
  assert torch.isfinite(rv_zero).all()
  assert float(rv_zero.abs().max()) < 1e-6

  q_pert = torch.as_tensor(q_samples[::-1].copy(), device=device, dtype=torch.float32)
  _, fk_quat_b = fk.forward(q_pert)
  rv = quat_rotvec_error(fk_quat_t, fk_quat_b).cpu().numpy()
  rv_norm = np.linalg.norm(rv, axis=-1)
  geo = quat_geodesic_angle(fk_quat_t, fk_quat_b).cpu().numpy()
  np.testing.assert_allclose(rv_norm, geo, rtol=0, atol=1e-5)

  # Compare against SciPy rotation magnitude (converting wxyz -> xyzw).
  r_a = Rotation.from_quat(np.roll(fk_quat.reshape(-1, 4), -1, axis=-1))
  r_b = Rotation.from_quat(np.roll(fk_quat_b.cpu().numpy().reshape(-1, 4), -1, axis=-1))
  scipy_ang = (r_a.inv() * r_b).magnitude().reshape(n_samples, 2)
  np.testing.assert_allclose(geo, scipy_ang, rtol=0, atol=2e-5)


def test_trajectory_generator_stages_and_feasibility() -> None:
  device = _device()
  cfg = load_env_cfg(TASK_50HZ, play=True)
  cfg.scene.num_envs = 48
  cmd_cfg = cfg.commands["tracking"]
  assert isinstance(cmd_cfg, mdp.Unit00TrackingCommandCfg)
  cmd_cfg.stage_probs = (0.34, 0.33, 0.33)
  cmd_cfg.amplitude_scale = 1.0
  cmd_cfg.freq_scale = 1.0

  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    env.reset(seed=7)
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, mdp.Unit00TrackingCommand)

    # Evaluate across dense timestamps [0, 8.0] s.
    ts = torch.linspace(0.0, 8.0, 401, device=device)
    t_grid = ts.unsqueeze(0).expand(env.num_envs, -1)
    q_grid, dq_grid = cmd.sample_reference_at(t_grid)

    # Mechanical limits respected strictly without clipping artifacts.
    lo = cmd.q_hard_lo.view(1, 1, 19)
    hi = cmd.q_hard_hi.view(1, 1, 19)
    assert bool(((q_grid >= lo - 1e-6) & (q_grid <= hi + 1e-6)).all())

    # Analytical velocity and acceleration bounds respected.
    assert float(dq_grid.abs().max()) <= cmd_cfg.max_joint_vel + 1e-3
    dt_g = float(ts[1] - ts[0])
    ddq_num = (dq_grid[:, 2:] - dq_grid[:, :-2]) / (2.0 * dt_g)
    assert float(ddq_num.abs().max()) <= cmd_cfg.max_joint_acc + 0.15

    # Analytical derivative matches central finite difference of q_ref(t).
    h = 1e-3
    t_mid = torch.full((env.num_envs,), 2.35, device=device)
    q_p, _ = cmd.sample_reference_at(t_mid + h)
    q_m, _ = cmd.sample_reference_at(t_mid - h)
    _, dq_c = cmd.sample_reference_at(t_mid)
    dq_fd = (q_p - q_m) / (2.0 * h)
    assert float((dq_c - dq_fd).abs().max()) < 2e-3

    # Stage semantics:
    static_mask = cmd.stage_id == 0
    single_mask = cmd.stage_id == 1
    multi_mask = cmd.stage_id == 2
    assert (
      bool(static_mask.any()) and bool(single_mask.any()) and bool(multi_mask.any())
    )

    # Static envs have zero velocity and zero position excursion.
    assert float(dq_grid[static_mask].abs().max()) == 0.0
    static_ptp = q_grid[static_mask].amax(dim=1) - q_grid[static_mask].amin(dim=1)
    assert float(static_ptp.max()) == 0.0

    # Single-axis envs move at most 1 joint.
    single_ptp = q_grid[single_mask].amax(dim=1) - q_grid[single_mask].amin(dim=1)
    moved_single = (single_ptp > 1e-6).sum(dim=-1)
    assert bool((moved_single <= 1).all())

    # Multi-joint envs move multiple joints.
    multi_ptp = q_grid[multi_mask].amax(dim=1) - q_grid[multi_mask].amin(dim=1)
    moved_multi = (multi_ptp > 1e-5).sum(dim=-1)
    assert bool((moved_multi >= 2).all())
  finally:
    env.close()


def test_obs_dims_reset_history_and_bridge_parity() -> None:
  device = _device()
  cfg = load_env_cfg(TASK_50HZ, play=True)
  cfg.scene.num_envs = 4
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset(seed=11)
    actor_obs = _as_tensor(obs["actor"])
    critic_obs = _as_tensor(obs["critic"])
    assert actor_obs.shape == (4, ACTOR_OBS_DIM)
    assert ACTOR_OBS_DIM == 354
    assert critic_obs.shape == (4, 398)
    assert env.action_manager.total_action_dim == 19
    assert torch.isfinite(actor_obs).all()
    assert torch.isfinite(critic_obs).all()

    # Step 5 times so history buffer fills with distinct tracking errors.
    for k in range(5):
      act = torch.full((4, 19), 0.05 * (k + 1), device=device)
      obs, rew, _, _, _ = env.step(act)
      actor_obs = _as_tensor(obs["actor"])
      assert torch.isfinite(actor_obs).all()
      assert torch.isfinite(rew).all()

    # Selectively reset env 1 and verify its history backfills while env 0 shifts cleanly.
    env_0_hist_before = _as_tensor(obs["actor"])[0, 76 : 76 + 76].clone()
    reset_ids = torch.tensor([1], device=device, dtype=torch.long)
    env._reset_idx(reset_ids)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.command_manager.compute(dt=env.step_dt)
    obs_after = env.observation_manager.compute(update_history=True)
    actor_after = _as_tensor(obs_after["actor"])

    # Env 1 (reset) has all 4 history slots equal to its fresh t=0 error.
    h1 = actor_after[1, 76 : 76 + 76].view(4, 19)
    torch.testing.assert_close(h1[0], h1[1], atol=1e-6, rtol=0)
    torch.testing.assert_close(h1[0], h1[3], atol=1e-6, rtol=0)
    # Env 1's last_action was reset to 0; Env 0's last_action stayed non-zero.
    assert float(actor_after[1, -19:].abs().max()) == 0.0
    assert float(actor_after[0, -19:].abs().max()) > 0.1
    # Env 0's history shifted by 1 frame (slot 0..2 match previous slot 1..3).
    h0_prev = env_0_hist_before.view(4, 19)
    h0_now = actor_after[0, 76 : 76 + 76].view(4, 19)
    torch.testing.assert_close(h0_now[:3], h0_prev[1:], atol=1e-6, rtol=0)

    # Verify 1:1 observation parity with standalone Unit00ActorObsBuilder.
    ref = reference()
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, mdp.Unit00TrackingCommand)
    cmd.set_external_reference(
      torch.as_tensor(ref["q"][:300], dtype=torch.float32),
      torch.as_tensor(ref["dq"][:300], dtype=torch.float32),
      dt=DT,
    )
    obs_e, _ = env.reset()
    model = plant(SCENE_XML, fixed=True, noslip=1)
    builder = Unit00ActorObsBuilder(model=model)
    p_steps = [10, 20, 40, 80]

    last_a = np.zeros(19, dtype=np.float32)
    for k in range(6):
      step_idx = k * 10
      q_curr = env.scene["robot"].data.joint_pos[0, cmd.body_joint_ids].cpu().numpy()
      dq_curr = env.scene["robot"].data.joint_vel[0, cmd.body_joint_ids].cpu().numpy()
      pq, pdq = preview(ref, step_idx)
      obs_bridge = builder.build(
        q=q_curr,
        dq=dq_curr,
        q_ref=pq[0],
        dq_ref=pdq[0],
        future_q_ref=pq[p_steps],
        future_dq_ref=pdq[p_steps],
        last_action=last_a,
      )
      np.testing.assert_allclose(
        _as_tensor(obs_e["actor"])[0].cpu().numpy(), obs_bridge, rtol=0, atol=2e-5
      )
      a_next = np.full(19, 0.02 * (k + 1), dtype=np.float32)
      obs_e, *_ = env.step(
        torch.as_tensor(a_next, device=device).unsqueeze(0).expand(4, -1)
      )
      last_a = a_next
  finally:
    env.close()


def test_multiscale_rewards_monotonicity_and_reset_stability() -> None:
  device = _device()
  cfg = load_env_cfg(TASK_50HZ, play=True)
  cfg.scene.num_envs = 5
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    env.reset(seed=3)
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, mdp.Unit00TrackingCommand)

    # Set increasing tracking errors across the 5 envs spanning fine-to-coarse scales.
    offsets = torch.tensor([0.0, 0.0005, 0.0015, 0.004, 0.02], device=device)
    q_ref = torch.zeros(5, 19, device=device)
    dq_ref = torch.zeros(5, 19, device=device)
    cmd.q_ref_post[:] = q_ref
    cmd.dq_ref_post[:] = dq_ref
    fpos_ref, fquat_ref = cmd.kinematics.forward(q_ref)
    cmd.flange_pos_ref_post[:] = fpos_ref
    cmd.flange_quat_ref_post[:] = fquat_ref

    q_test = q_ref + offsets.unsqueeze(-1)
    dq_test = dq_ref + offsets.unsqueeze(-1)
    env.scene["robot"].write_joint_state_to_sim(
      position=q_test, velocity=dq_test, joint_ids=cmd.body_joint_ids
    )
    cmd._reward_fk_step = -1  # invalidate cache after manual state write

    for std in mdp.JOINT_POS_SCALES_RAD:
      r = mdp.track_joint_pos_exp(env, std=std)
      assert torch.isfinite(r).all()
      assert float(r[0]) == pytest.approx(1.0, abs=1e-6)
      assert bool((r[:-1] >= r[1:]).all())
      assert bool((r[:3] > r[1:4]).all())

    for std in mdp.FLANGE_POS_SCALES_M:
      r = mdp.track_flange_pos_exp(env, std=std)
      assert torch.isfinite(r).all()
      assert float(r[0]) == pytest.approx(1.0, abs=1e-6)
      assert bool((r[:-1] >= r[1:]).all())
      assert bool((r[:3] > r[1:4]).all())

    for std in mdp.FLANGE_ROT_SCALES_RAD:
      r = mdp.track_flange_rot_exp(env, std=std)
      assert torch.isfinite(r).all()
      assert float(r[0]) == pytest.approx(1.0, abs=1e-6)
      assert bool((r[:-1] >= r[1:]).all())
      assert bool((r[:3] > r[1:4]).all())

    r_vel = mdp.track_joint_vel_exp(env, std=0.15)
    assert float(r_vel[0]) == pytest.approx(1.0, abs=1e-6)
    assert bool((r_vel[:-1] > r_vel[1:]).all())

    # Zero joint-limit penalty at q = 0.
    lim_pen = mdp.unit00_joint_pos_limits(env)
    assert float(lim_pen[0]) == 0.0

    # Action rate/acc penalties are masked to 0 right after reset (no step-1 spike).
    env.reset(seed=3)
    env.step(torch.full((5, 19), 0.5, device=device))
    assert float(mdp.residual_action_rate_l2(env).max()) == 0.0
    assert float(mdp.residual_action_acc_l2(env).max()) == 0.0
  finally:
    env.close()


def test_zero_action_p2_native_and_env_equivalence() -> None:
  # 1) Full 16 s / 8001-frame native MuJoCo (NoSlip=1) zero-action vs P2 pure PD.
  ref = reference()
  model = plant(SCENE_XML, fixed=True, noslip=1)
  ctrl = Unit00NativeController(model=model, policy=None, decimation=10, dt=DT)
  tr_rl_zero = rollout_native_p2(controller=ctrl, model=model, ref=ref)
  tr_pd = pd_rollout(ref=ref, model=model, warp=False)

  validate(tr_rl_zero, ref, fixed=True, warp=False)
  assert replay(tr_rl_zero, model) <= 1e-8
  assert float(np.abs(tr_rl_zero["state"] - tr_pd["state"]).max()) == 0.0
  assert float(np.abs(tr_rl_zero["vel"] - tr_pd["vel"]).max()) == 0.0
  assert float(np.abs(tr_rl_zero["tau"] - tr_pd["tau"]).max()) == 0.0

  # 2) ManagerBasedRlEnv (50 Hz decimation=10, substep_ref_update=True, zero action)
  #    vs native MuJoCo (NoSlip=0) pure PD over 0..2.6 s (static + left-elbow onset).
  device = _device()
  n_rl_steps = 130 if device.startswith("cuda") else 30
  n_phys = n_rl_steps * 10 + 1
  ref_sub = {k: v[:n_phys] for k, v in ref.items()}

  native_off = plant(SCENE_XML, fixed=True, noslip=0)
  tr_off = pd_rollout(ref=ref_sub, model=native_off, warp=False)

  cfg = load_env_cfg(TASK_50HZ, play=True)
  cfg.scene.num_envs = 1
  cfg.episode_length_s = 20.0
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, mdp.Unit00TrackingCommand)
    cmd.set_external_reference(
      torch.as_tensor(ref_sub["q"], dtype=torch.float32),
      torch.as_tensor(ref_sub["dq"], dtype=torch.float32),
      dt=DT,
    )
    env.reset()
    zeros = torch.zeros((1, 19), device=device)
    env_q = [
      env.scene["robot"].data.joint_pos[0, cmd.body_joint_ids].cpu().numpy().copy()
    ]
    env_dq = [
      env.scene["robot"].data.joint_vel[0, cmd.body_joint_ids].cpu().numpy().copy()
    ]
    for _ in range(n_rl_steps):
      env.step(zeros)
      env_q.append(
        env.scene["robot"].data.joint_pos[0, cmd.body_joint_ids].cpu().numpy().copy()
      )
      env_dq.append(
        env.scene["robot"].data.joint_vel[0, cmd.body_joint_ids].cpu().numpy().copy()
      )

    env_q_arr = np.asarray(env_q)
    env_dq_arr = np.asarray(env_dq)
    nat_q_arr = tr_off["state"][::10, -19:]
    nat_dq_arr = tr_off["vel"][::10, -19:]

    q_diff = float(np.abs(env_q_arr - nat_q_arr).max())
    dq_diff = float(np.abs(env_dq_arr - nat_dq_arr).max())
    assert q_diff < 1e-4, f"Zero-action env vs native NoSlip=0 q_diff={q_diff:.3e}"
    assert dq_diff < 1e-3, f"Zero-action env vs native NoSlip=0 dq_diff={dq_diff:.3e}"
  finally:
    env.close()


def test_short_gpu_rollout_no_nan() -> None:
  device = _device()
  cfg = load_env_cfg(TASK_50HZ)
  cfg.scene.num_envs = 64
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    obs, _ = env.reset(seed=42)
    assert torch.isfinite(_as_tensor(obs["actor"])).all()
    assert torch.isfinite(_as_tensor(obs["critic"])).all()
    for step in range(40):
      act = torch.randn((64, 19), device=device) * 0.25
      obs, rew, term, trunc, _ = env.step(act)
      assert torch.isfinite(_as_tensor(obs["actor"])).all(), (
        f"Non-finite actor obs at step {step}"
      )
      assert torch.isfinite(_as_tensor(obs["critic"])).all(), (
        f"Non-finite critic obs at step {step}"
      )
      assert torch.isfinite(rew).all(), f"Non-finite reward at step {step}"
      assert not bool(term.any()), f"Unexpected divergence at step {step}"
      assert not bool(trunc.any())
    # Verify 19 body joints match BODY_JOINTS order.
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, mdp.Unit00TrackingCommand)
    assert len(cmd.body_joint_ids) == len(BODY_JOINTS) == 19
  finally:
    env.close()


def test_round2_100hz_rewards_idle_mask_and_dr() -> None:
  device = _device()
  cfg_train = load_env_cfg(TASK_100HZ, play=False)
  cfg_play = load_env_cfg(TASK_100HZ, play=True)

  # Training config enables lightweight DR and Round 2 rewards; play disables DR.
  assert cfg_train.decimation == 5
  assert "joint_friction_dr" in cfg_train.events
  assert "joint_damping_dr" in cfg_train.events
  assert "joint_friction_dr" not in cfg_play.events
  assert "joint_damping_dr" not in cfg_play.events
  assert "track_q_max_0p15deg" in cfg_train.rewards
  assert "idle_q_fine" in cfg_train.rewards
  assert (
    cfg_train.curriculum["tracking_difficulty"].params["stage_preset"] == "100hz"
  )

  # 1) Verify per-env DR scales body DOFs within [0.75, 1.35] / [0.85, 1.15] cleanly.
  cfg_train.scene.num_envs = 32
  env_dr = ManagerBasedRlEnv(cfg=cfg_train, device=device)
  try:
    obs, _ = env_dr.reset(seed=101)
    assert torch.isfinite(_as_tensor(obs["actor"])).all()
    cmd_dr = env_dr.command_manager.get_term("tracking")
    assert isinstance(cmd_dr, mdp.Unit00TrackingCommand)
    robot = env_dr.scene["robot"]
    _, body_names = robot.find_joints(BODY_JOINTS, preserve_order=True)
    assert tuple(body_names) == BODY_JOINTS
    dof_ids = robot.indexing.joint_v_adr[cmd_dr.body_joint_ids]

    f_val = env_dr.sim.model.dof_frictionloss[:, dof_ids]
    d_val = env_dr.sim.model.dof_damping[:, dof_ids]
    f_def = env_dr.sim.get_default_field("dof_frictionloss")[dof_ids].unsqueeze(0)
    d_def = env_dr.sim.get_default_field("dof_damping")[dof_ids].unsqueeze(0)
    f_ratio = f_val / f_def
    d_ratio = d_val / d_def
    assert float(f_ratio.min()) >= 0.85 - 1e-5
    assert float(f_ratio.max()) <= 1.20 + 1e-5
    assert float(d_ratio.min()) >= 0.90 - 1e-5
    assert float(d_ratio.max()) <= 1.10 + 1e-5
    assert float((f_val[0] - f_val[1]).abs().max()) > 1e-4
    assert float((d_val[0] - d_val[1]).abs().max()) > 1e-4

    # Short 100 Hz rollout with DR and Round 2 rewards stays strictly finite.
    for _ in range(25):
      act = torch.randn((32, 19), device=device) * 0.2
      obs, rew, term, _, _ = env_dr.step(act)
      assert torch.isfinite(_as_tensor(obs["actor"])).all()
      assert torch.isfinite(rew).all()
      assert not bool(term.any())
  finally:
    env_dr.close()

  # 2) Verify worst-axis rewards, preview-aware idle mask, and gravity-safe idle terms.
  cfg_play.scene.num_envs = 3
  env = ManagerBasedRlEnv(cfg=cfg_play, device=device)
  try:
    env.reset(seed=7)
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, mdp.Unit00TrackingCommand)

    # Set up 3 envs:
    # - env 0: all 19 joints truly stationary
    # - env 1: joint 4 (waist) has upcoming preview motion only (dq_ref=0, future_q_delta=0.02)
    # - env 2: all 19 joints actively moving (dq_ref = 0.2)
    cmd.q_ref.zero_()
    cmd.dq_ref.zero_()
    cmd.q_ref_post.zero_()
    cmd.dq_ref_post.zero_()
    cmd.future_q_ref.zero_()
    cmd.future_dq_ref.zero_()

    cmd.future_q_ref[1, -1, 4] = 0.02
    cmd.dq_ref[2, :] = 0.2
    cmd.dq_ref_post[2, :] = 0.2
    cmd.future_dq_ref[2, :, :] = 0.2

    mask = mdp.compute_idle_joint_mask(cmd)
    assert bool((mask[0] == 1.0).all())
    assert float(mask[1, 4]) == 0.0  # preview motion protects predictive feedforward
    assert float(mask[1].sum()) == 18.0
    assert bool((mask[2] == 0.0).all())

    # Inject single-axis worst error on joint 4 in env 0 vs zero error in env 1.
    q_test = torch.zeros(3, 19, device=device)
    dq_test = torch.zeros(3, 19, device=device)
    q_test[0, 4] = 0.003
    dq_test[0, 4] = 0.025
    dq_test[2, :] = 0.2
    env.scene["robot"].write_joint_state_to_sim(
      position=q_test, velocity=dq_test, joint_ids=cmd.body_joint_ids
    )

    r_q_max = mdp.track_joint_pos_max_exp(env, std=mdp.JOINT_POS_MAX_SCALE_RAD)
    r_q_pa = mdp.track_joint_pos_per_axis_exp(env, std=mdp.JOINT_POS_ULTRA_FINE_RAD)
    r_dq_max = mdp.track_joint_vel_max_exp(env, std=mdp.JOINT_VEL_MAX_SCALE_RAD_S)
    assert float(r_q_max[0]) < 0.35 and float(r_q_max[1]) == pytest.approx(1.0, abs=1e-6)
    assert float(r_q_pa[0]) < float(r_q_pa[1])
    assert float(r_dq_max[0]) == pytest.approx(float(np.exp(-1.0)), abs=1e-5)

    # Idle penalties affect env 0 (idle with error), stay 0 on env 2 (all moving).
    p_idle_q = mdp.idle_joint_pos_fine_penalty(env, std=5.0e-4)
    p_idle_dq_l2 = mdp.idle_joint_vel_l2_penalty(env)
    p_idle_dq_fine = mdp.idle_joint_vel_fine_penalty(env, std=2.5e-3)
    assert float(p_idle_q[0]) > 0.04 and float(p_idle_q[2]) == 0.0
    assert float(p_idle_dq_l2[0]) == pytest.approx(0.025**2, abs=1e-7)
    assert float(p_idle_dq_l2[2]) == 0.0
    assert float(p_idle_dq_fine[0]) > 0.04 and float(p_idle_dq_fine[2]) == 0.0

    # Constant non-zero static gravity-compensation action must incur ZERO idle action-rate penalty!
    const_act = torch.full((3, 19), 0.6, device=device)
    env.step(const_act)
    env.step(const_act)
    cmd.q_ref.zero_()
    cmd.dq_ref.zero_()
    cmd.q_ref_post.zero_()
    cmd.dq_ref_post.zero_()
    cmd.future_q_ref.zero_()
    cmd.future_dq_ref.zero_()
    assert float(mdp.idle_action_rate_l2_penalty(env).max()) == 0.0
    assert float(mdp.idle_action_rate_fine_penalty(env).max()) == 0.0
  finally:
    env.close()


def test_100hz_bridge_obs_and_zero_action_parity() -> None:
  # 1) Full 16 s / 8001-frame native MuJoCo (NoSlip=1) zero-action at decimation=5 vs P2 PD.
  ref = reference()
  model = plant(SCENE_XML, fixed=True, noslip=1)
  ctrl = Unit00NativeController(model=model, policy=None, decimation=5, dt=DT)
  tr_rl_zero = rollout_native_p2(controller=ctrl, model=model, ref=ref)
  tr_pd = pd_rollout(ref=ref, model=model, warp=False)

  validate(tr_rl_zero, ref, fixed=True, warp=False)
  assert replay(tr_rl_zero, model) <= 1e-8
  assert float(np.abs(tr_rl_zero["state"] - tr_pd["state"]).max()) == 0.0
  assert float(np.abs(tr_rl_zero["vel"] - tr_pd["vel"]).max()) == 0.0
  assert float(np.abs(tr_rl_zero["tau"] - tr_pd["tau"]).max()) == 0.0

  # 2) 1:1 obs parity between ManagerBasedRlEnv(TASK_100HZ) and Unit00ActorObsBuilder.
  device = _device()
  cfg = load_env_cfg(TASK_100HZ, play=True)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  try:
    cmd = env.command_manager.get_term("tracking")
    assert isinstance(cmd, mdp.Unit00TrackingCommand)
    cmd.set_external_reference(
      torch.as_tensor(ref["q"][:300], dtype=torch.float32),
      torch.as_tensor(ref["dq"][:300], dtype=torch.float32),
      dt=DT,
    )
    obs_e, _ = env.reset()
    builder = Unit00ActorObsBuilder(model=model)
    p_steps = [10, 20, 40, 80]

    last_a = np.zeros(19, dtype=np.float32)
    for k in range(8):
      step_idx = k * 5
      q_curr = env.scene["robot"].data.joint_pos[0, cmd.body_joint_ids].cpu().numpy()
      dq_curr = env.scene["robot"].data.joint_vel[0, cmd.body_joint_ids].cpu().numpy()
      pq, pdq = preview(ref, step_idx)
      obs_bridge = builder.build(
        q=q_curr,
        dq=dq_curr,
        q_ref=pq[0],
        dq_ref=pdq[0],
        future_q_ref=pq[p_steps],
        future_dq_ref=pdq[p_steps],
        last_action=last_a,
      )
      np.testing.assert_allclose(
        _as_tensor(obs_e["actor"])[0].cpu().numpy(), obs_bridge, rtol=0, atol=2e-5
      )
      a_next = np.full(19, 0.015 * (k + 1), dtype=np.float32)
      obs_e, *_ = env.step(
        torch.as_tensor(a_next, device=device).unsqueeze(0).expand(2, -1)
      )
      last_a = a_next
  finally:
    env.close()
