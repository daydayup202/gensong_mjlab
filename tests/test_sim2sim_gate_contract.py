"""End-to-end tests for atomic export, standalone CPU Sim2Sim gate & Real2Sim replay."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
import yaml

_SIM2REAL_DIR = Path(__file__).resolve().parents[1] / "scripts" / "sim2real"


def _load(name: str):
  path = _SIM2REAL_DIR / f"{name}.py"
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def test_gate_and_replay_have_zero_mjlab_or_torch_imports() -> None:
  for fname in ("gate_sim2sim.py", "replay_real2sim.py"):
    tree = ast.parse((_SIM2REAL_DIR / fname).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        for alias in node.names:
          assert not alias.name.startswith(("mjlab", "torch")), (
            f"{fname} must not import {alias.name}"
          )
      elif isinstance(node, ast.ImportFrom) and node.module:
        assert not node.module.startswith(("mjlab", "torch")), (
          f"{fname} must not import from {node.module}"
        )


def test_atomic_export_cpu_gate_m1_m3_and_real2sim_replay(tmp_path: Path) -> None:
  exp_mod = _load("export_deployment")
  gate_mod = _load("gate_sim2sim")
  replay_mod = _load("replay_real2sim")

  bundle_dir = tmp_path / "bundle_4w"
  exp_res = exp_mod.export_sim2real_bundle(
    out_dir=bundle_dir, phase="4w", allow_untrained_smoke=True
  )
  assert exp_res["onnx_parity_max_abs_err"] < 1e-5
  assert (bundle_dir / "compiled_scene.xml").exists()
  assert (bundle_dir / "policy.onnx").exists()
  assert (bundle_dir / "deploy.yaml").exists()
  assert (bundle_dir / "ros2_policy.yaml").exists()

  # Verify auto-generated ros2_policy.yaml has locked ordering & oldest_to_newest history
  ros2_cfg = yaml.safe_load(
    (bundle_dir / "ros2_policy.yaml").read_text(encoding="utf-8")
  )
  node_p = ros2_cfg["gsrobot_deploy_node"]["ros__parameters"]
  pol_p = node_p["policy"]
  shared_p = ros2_cfg["/**"]["ros__parameters"]
  assert node_p["policy_plugin"] == "gsrobot/GSPolicy"
  assert shared_p["initial_fsm_state"] == "Idle"
  assert pol_p["history_order"] == "oldest_to_newest"
  assert pol_p["history_length"] == 8
  assert pol_p["obs_exclude_wheel_pos"] is True
  assert len(shared_p["joint_names"]) == 24
  assert len(shared_p["joints_low"]) == 24
  assert len(shared_p["joints_high"]) == 24
  assert len(shared_p["joints_kp"]) == 24
  assert len(shared_p["joints_kd"]) == 24
  assert len(shared_p["default_q"]) == 24
  # Confirm leg_5 index gets Kp=60.0 (not 2000!)
  l5_idx = shared_p["joint_names"].index("joint_left_leg_5")
  assert shared_p["joints_kp"][l5_idx] == 60.0

  # Run standalone pure-CPU MuJoCo gate M1-M6 (fast smoke episode counts)
  runner = gate_mod.StandaloneSim2SimRunner(bundle_dir)
  report = runner.run_gate(episodes=2, steps_per_ep=40, target_delay_ms=50.0)
  assert report["gates"]["M1_contract_onnx"]["pass"]
  assert report["gates"]["M2_joint_order_sign"]["pass"]
  assert report["gates"]["M3_gain_limit_parity"]["pass"]

  # Synthesize telemetry log and verify Real-to-Sim Track 1 & Track 2 replay
  rng = np.random.default_rng(0)
  obs_samples = rng.standard_normal((10, 648)).astype(np.float32)
  act_logged = np.asarray(
    runner.sess.run(None, {"obs": obs_samples})[0], dtype=np.float32
  )
  jn24 = runner.contract["joint_names_24"]
  q0 = np.array([runner.contract["default_q"][j] for j in jn24], dtype=np.float64)
  t_frames = 30
  telem_path = tmp_path / "telem.npz"
  np.savez(
    telem_path,
    obs_vector=obs_samples,
    action_raw=act_logged,
    t_s=np.arange(t_frames, dtype=np.float64) * 0.002,
    q=np.tile(q0, (t_frames, 1)),
    dq=np.zeros((t_frames, 24), dtype=np.float64),
    cmd_ctrl=np.tile(
      np.array(
        [0.0 if "wheel" in j else runner.contract["default_q"][j] for j in jn24],
        dtype=np.float64,
      ),
      (t_frames, 1),
    ),
    imu_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (t_frames, 1)),
  )
  rep = replay_mod.run_real2sim_replay(bundle_dir, telem_path, delay_ms=0.0)
  assert rep["track1_observation_replay"]["software_parity_pass"]
  assert rep["track2_open_loop_replay"]["non_wheel_q_rmse_rad"] < 0.05


def test_observation_parity_between_mjlab_env_and_standalone_cpu_gate(
  tmp_path: Path,
) -> None:
  """Guarantee bit-level <1e-5 obs parity between mjlab env and CPU Sim2Sim gate."""
  import collections

  import torch

  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.gensong_sim2real.config.env_cfgs import gensong_sim2real_4w_env_cfg

  exp_mod = _load("export_deployment")
  gate_mod = _load("gate_sim2sim")

  bundle_dir = tmp_path / "parity_bundle"
  exp_mod.export_sim2real_bundle(
    out_dir=bundle_dir, phase="4w", allow_untrained_smoke=True
  )

  env_cfg = gensong_sim2real_4w_env_cfg(play=True)
  env_cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
  runner = gate_mod.StandaloneSim2SimRunner(bundle_dir)

  try:
    obs_dict, _ = env.reset()
    cmd_term = env.command_manager.get_term("sim2real_cmd")
    assert cmd_term is not None
    cmd5 = cmd_term.command[0].detach().cpu().numpy().astype(np.float32)
    actor_obs_0 = obs_dict["actor"]
    assert isinstance(actor_obs_0, torch.Tensor)
    mjlab_obs_0 = actor_obs_0[0].detach().cpu().numpy()

    # Sync standalone runner to the exact same qpos/qvel as mjlab env
    runner.reset_robot()
    runner.data.qpos[:] = env.sim.data.qpos[0].detach().cpu().numpy()
    runner.data.qvel[:] = env.sim.data.qvel[0].detach().cpu().numpy()
    import mujoco

    mujoco.mj_forward(runner.model, runner.data)
    init_terms = runner.read_single_obs(cmd5, np.zeros(12, dtype=np.float32))
    hist_deques = [
      collections.deque([t.copy() for _ in range(runner.H)], maxlen=runner.H)
      for t in init_terms
    ]
    cpu_obs_0 = runner.pack_history_term_major(hist_deques)[0]
    err_0 = float(np.max(np.abs(mjlab_obs_0 - cpu_obs_0)))
    assert err_0 < 1e-5, f"Reset 648D obs parity mismatch: max_err={err_0:.3e}"

    # Step once with non-zero action to test Term-Major history push & last_action slot
    act_np = np.linspace(-0.2, 0.2, 12, dtype=np.float32)
    obs_dict_1, _, _, _, _ = env.step(torch.from_numpy(act_np[None, :]))
    cmd5_1 = cmd_term.command[0].detach().cpu().numpy().astype(np.float32)
    actor_obs_1 = obs_dict_1["actor"]
    assert isinstance(actor_obs_1, torch.Tensor)
    mjlab_obs_1 = actor_obs_1[0].detach().cpu().numpy()

    runner.data.qpos[:] = env.sim.data.qpos[0].detach().cpu().numpy()
    runner.data.qvel[:] = env.sim.data.qvel[0].detach().cpu().numpy()
    mujoco.mj_forward(runner.model, runner.data)
    terms_1 = runner.read_single_obs(cmd5_1, act_np)
    for dq_buf, t_val in zip(hist_deques, terms_1, strict=True):
      dq_buf.append(t_val)
    cpu_obs_1 = runner.pack_history_term_major(hist_deques)[0]
    err_1 = float(np.max(np.abs(mjlab_obs_1 - cpu_obs_1)))
    assert err_1 < 1e-5, f"Step-1 648D obs parity mismatch: max_err={err_1:.3e}"
  finally:
    env.close()
