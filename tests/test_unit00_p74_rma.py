"""P7.4 task isolation, teacher access and sensor-only history contract."""

import hashlib
import json

import numpy as np
import torch
from scripts.gensong_unit00_bare_flange.p74_rma.evaluate import Privileged, session
from scripts.gensong_unit00_bare_flange.p74_rma.policy import (
  ART,
  CHANNELS,
  HISTORY,
  HORIZON,
  PRIV,
  ROOT,
  V1,
  Adapter,
  History,
  frame,
)

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.gensong_unit00_tracking.config.p74_rma import (
  EXPERIMENT,
  TASK,
  FastCommandCfg,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def test_independent_distribution_and_contract():
  old = load_env_cfg("Mjlab-Tracking-Gensong-Unit00-Sim2Real-P73-100Hz")
  new = load_env_cfg(TASK)
  rl = load_rl_cfg(TASK)
  assert rl.experiment_name == EXPERIMENT and rl.save_interval == 200
  assert list(old.observations["actor"].terms) == list(new.observations["actor"].terms)
  assert len(new.observations["actor"].terms) == 15
  assert "dynamics" not in old.observations["critic"].terms
  assert "dynamics" in new.observations["critic"].terms
  p73 = old.events["p73_payload_dr"]
  p74 = new.events["p73_payload_dr"]
  assert p73 is not None and p74 is not None
  assert p73.params["unloaded_prob"] == 0.25 and p74.params["unloaded_prob"] == 0.40
  cmd = new.commands["tracking"]
  assert isinstance(cmd, FastCommandCfg) and cmd.enable_collision_screening
  assert (cmd.dz_min_m, cmd.dx_max_m) == (-0.52, 0.25)
  assert cmd.base_regime_probs[1] == 0.40


def test_privileged_channels_and_sensor_dimensions():
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 64
  cfg.seed = 74
  env = ManagerBasedRlEnv(
    cfg=cfg, device="cuda:0" if torch.cuda.is_available() else "cpu"
  )
  try:
    state, _ = env.reset()
    actor, critic = state["actor"], state["critic"]
    assert isinstance(actor, torch.Tensor) and isinstance(critic, torch.Tensor)
    assert actor.shape == (64, 370) and critic.shape == (64, 422 + PRIV)
    p = critic[:, -PRIV:]
    assert torch.isfinite(p).all()
    assert p[:, 24:62].std(dim=0).min() > 0
    assert p[:, :2].max() > 0 and p[:, 8:10].max() > 0
    assert frame(actor).shape == (64, CHANNELS)
  finally:
    env.close()


def test_teacher_starts_at_frozen_base_and_uses_real_regimes():
  base = Adapter()
  base.warm_start()
  obs = torch.randn(8, 370) * base.obs_denom + base.obs_mean
  expected = base.mlp((obs - base.obs_mean) / base.obs_denom).clamp(-2, 2)
  assert torch.equal(base(obs, torch.randn(8, PRIV)), expected)
  assert all(not p.requires_grad for p in base.mlp.parameters())
  p = Privileged(dict(use_real_sysid=True, dyn_pickup_kg=2.0))
  x = np.zeros(370, dtype=np.float32)
  assert p.build(x, 0)[0, 13] == 0
  v = p.build(x, 300)
  assert v[0, 13] == v[0, 16] < 0 and v[0, 43:62].max() > 2
  assert p.build(x, 700)[0, 16] == 0


def test_ring_order_wrap_and_reset():
  ring = History()
  assert ring.read().shape == (1, 1008)
  assert not ring.read().any()
  seq = []
  for i in range(39):
    obs = np.arange(370, dtype=np.float32) + i
    ring.push(obs)
    seq.append(frame(torch.from_numpy(obs[None])).numpy()[0])
    np.testing.assert_array_equal(
      ring.read().reshape(HORIZON, CHANNELS)[-len(seq) :], seq[-HORIZON:]
    )
  np.testing.assert_array_equal(ring.read()[0, -63:-44], np.full(19, -38))
  ring.reset()
  assert not ring.read().any() and ring.cursor == 0


def test_export_is_sensor_only_and_reset_matches_baseline():
  spec = json.loads((ART / "unit00_sim2real_p74_rma_100hz_deploy.json").read_text())
  v1 = json.loads(V1.read_text())
  assert spec["schema_version"] == "unit00_sim2real_deploy_v2"
  for key in (
    "obs_layout",
    "kp_nominal",
    "kd_nominal",
    "effort_limit_nm",
    "residual_scale_rad",
    "joint_names",
    "action_clip",
  ):
    assert spec[key] == v1[key]
  path = ROOT / spec["onnx_path"]
  assert hashlib.sha256(path.read_bytes()).hexdigest() == spec["onnx_sha256"]
  runtime = session(path)
  assert {i.name: i.shape for i in runtime.get_inputs()} == {
    "obs_370": [1, 370],
    "proprio_history": [1, HISTORY],
  }
  obs = np.zeros((1, 370), np.float32)
  obs[0, 38:57] = 0.002
  ring = History()

  def run() -> np.ndarray:
    return np.asarray(
      runtime.run(None, {"obs_370": obs, "proprio_history": ring.read()})[0]
    )

  cold = run()
  baseline = session(ROOT / v1["onnx_path"])
  np.testing.assert_allclose(
    cold, np.asarray(baseline.run(None, {"obs": obs})[0]), atol=1e-5
  )
  for _ in range(2 * HORIZON):
    ring.push(obs[0])
  assert np.abs(run() - cold).max() > 0.001
  ring.reset()
  np.testing.assert_array_equal(run(), cold)


def test_feedback_fades_in_and_rejects_broadband_jitter():
  model = Adapter(student=True)
  h = torch.zeros(3, HORIZON, CHANNELS)
  h[0, -1] = 0.01
  h[1] = 0.01
  h[2, ::2, :19] = 0.001
  gains = model.latent(h.flatten(1))
  assert gains[0].min() > 0 and gains[0].max() <= 5 / HORIZON
  assert gains[1].min() > 0 and gains[1].max() <= 5
  assert torch.count_nonzero(gains[2]) == 0


def test_gate_accounting_detects_single_bad_case():
  from scripts.gensong_unit00_bare_flange.p73_workspace_payload.eval_p73 import (
    build_p73_eval_jobs,
  )
  from scripts.gensong_unit00_bare_flange.p74_rma.compare import grade

  rows = {
    j["key"]: dict(
      flange_pos_rmse_mm=0.0, self_collision_pct=0.0, diverged=False, guard_trips=0
    )
    for j in build_p73_eval_jobs(V1)
  }
  assert len(rows) == 38
  for k, r in rows.items():
    if k.endswith("SIM260"):
      r["flange_pos_rmse_mm"] = 300.0
  assert grade(rows)["passed"] and len(grade(rows)["gates"]) == 17
  key = "ws::S1_nominal::W3a_tier3_full_yaw30"
  rows[key]["flange_pos_rmse_mm"] = 2.001
  assert not grade(rows)["passed"]
  rows[key]["flange_pos_rmse_mm"] = 2.0
  assert grade(rows)["passed"]
  rows[key]["self_collision_pct"] = 0.001
  assert not grade(rows)["passed"]
