"""Atomic 3-piece (+ ros2_policy.yaml) deployment exporter for Gensong Sim2Real.

Exports from an instantiated runtime environment (Single Source of Truth):
  1. `compiled_scene.xml` + `meshes/` — full compiled MJCF with all active actuators,
     damping, friction, contact overrides, hard-stop limits, and IMU sensors.
  2. `policy.onnx` — single-file ONNX with baked observation normalizer + contract
     metadata, asserting PyTorch vs ONNX Runtime max abs diff < 1e-5.
  3. `deploy.yaml` — complete runtime contract for `gate_sim2sim.py` & `replay_real2sim.py`.
  4. `ros2_policy.yaml` — auto-generated, order-locked config for `ros2_ws/gsrobot_deploy`
     (eliminates hand-edited joints_kp / joint_names mismatch bugs permanently).
"""

from __future__ import annotations

import argparse
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  DEFAULT_Q_SIM2REAL_2W,
  DEFAULT_Q_SIM2REAL_4W,
  ECCONFIG_EXPECTED_ORIEN,
  SIM2REAL_2W_WHEEL_TORQUE_SCALE,
  SIM2REAL_4W_LEG_ACTION_SCALE,
  SIM2REAL_4W_WHEEL_VEL_CLIP,
  SIM2REAL_4W_WHEEL_VEL_SCALE,
  SIM2REAL_ALL_ACTIVE_JOINTS,
  SIM2REAL_JOINT_VEL_LIMITS,
  SIM2REAL_LEG_JOINTS,
  SIM2REAL_LOWER_ACTIVE_JOINTS,
  SIM2REAL_POS_OBS_JOINTS,
  SIM2REAL_UPPER_JOINTS,
  SIM2REAL_WHEEL_JOINTS,
  get_active_joint_gains,
)
from mjlab.asset_zoo.robots.gensong_gs.leg5_coordinates import validate_leg5_policy
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_sim2real.config.env_cfgs import (
  SIM2REAL_ACTOR_OBS_DIM,
  SIM2REAL_HISTORY_LENGTH,
  SIM2REAL_SINGLE_OBS_DIM,
  gensong_sim2real_2w_env_cfg,
  gensong_sim2real_4w_env_cfg,
)
from mjlab.tasks.gensong_sim2real.config.rl_cfg import gensong_sim2real_ppo_runner_cfg
from mjlab.tasks.gensong_sim2real.mdp.actions import LegPositionWithLockedUpperAction
from mjlab.utils.spec import export_spec


class _ExportedSim2RealActor(torch.nn.Module):
  """Self-contained deterministic Actor with baked observation normalizer."""

  def __init__(self, actor_module: Any) -> None:
    super().__init__()
    self.obs_normalizer = actor_module.obs_normalizer
    self.mlp = actor_module.mlp

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.obs_normalizer(obs))


def _git_commit_short() -> str:
  try:
    return subprocess.check_output(
      ["git", "rev-parse", "--short", "HEAD"], text=True
    ).strip()
  except Exception:
    return "unknown"


def _resolve_scale_list(
  joint_names: tuple[str, ...], scale_patterns: dict[str, float]
) -> list[float]:
  out: list[float] = []
  for jn in joint_names:
    matched = None
    for pat, val in scale_patterns.items():
      if re.fullmatch(pat, jn):
        matched = float(val)
        break
    if matched is None:
      raise KeyError(f"No action scale matched {jn!r}")
    out.append(matched)
  return out


def export_sim2real_bundle(
  out_dir: Path,
  phase: Literal["4w", "2w"] = "4w",
  checkpoint: Path | None = None,
  sysid_yaml: Path | None = None,
  allow_untrained_smoke: bool = False,
) -> dict[str, Any]:
  """Atomically export compiled_scene.xml, policy.onnx, deploy.yaml, ros2_policy.yaml."""
  if checkpoint is None and not allow_untrained_smoke:
    raise ValueError("Provide --checkpoint or pass allow_untrained_smoke=True.")

  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  wheel_mode: Literal["velocity", "torque"] = "velocity" if phase == "4w" else "torque"
  env_cfg = (
    gensong_sim2real_4w_env_cfg(play=True, sysid_path=sysid_yaml)
    if phase == "4w"
    else gensong_sim2real_2w_env_cfg(
      play=True, wheel_mode=wheel_mode, sysid_path=sysid_yaml
    )
  )
  env_cfg.scene.num_envs = 1
  rl_cfg = gensong_sim2real_ppo_runner_cfg(experiment_name=f"gensong_sim2real_{phase}")

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
  env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(rl_cfg), device="cpu")

  if checkpoint is not None:
    runner.load(
      str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cpu"
    )

  # 1. Export compiled scene XML + referenced assets using mjlab's fix_spec_xml pipeline
  export_spec(raw_env.scene.spec, out_dir)
  scene_xml_tmp = out_dir / "scene.xml"
  compiled_xml_path = out_dir / "compiled_scene.xml"
  scene_xml_tmp.replace(compiled_xml_path)

  # 2. Export single-file ONNX with baked normalizer + metadata + numerical parity check
  actor = _ExportedSim2RealActor(runner.alg.actor).eval().cpu()
  dummy = torch.zeros((1, SIM2REAL_ACTOR_OBS_DIM), dtype=torch.float32)
  onnx_path = out_dir / "policy.onnx"
  torch.onnx.export(
    actor,
    (dummy,),
    str(onnx_path),
    input_names=["obs"],
    output_names=["actions"],
    dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    opset_version=18,
  )
  proto = onnx.load(str(onnx_path), load_external_data=True)
  ext_data = out_dir / "policy.onnx.data"
  if ext_data.exists():
    ext_data.unlink()

  git_sha = _git_commit_short()
  meta = {
    "git_commit": git_sha,
    "task": f"Mjlab-Gensong-Sim2Real-{phase.upper()}",
    "phase": phase,
    "wheel_mode": wheel_mode,
    "obs_dim": str(SIM2REAL_ACTOR_OBS_DIM),
    "single_obs_dim": str(SIM2REAL_SINGLE_OBS_DIM),
    "history_length": str(SIM2REAL_HISTORY_LENGTH),
    "history_order": "term_major_oldest_to_newest",
    "action_dim": str(raw_env.action_manager.total_action_dim),
    "control_hz": "50.0",
  }
  for k, v in meta.items():
    p = proto.metadata_props.add()
    p.key = k
    p.value = v
  onnx.save_model(proto, str(onnx_path), save_as_external_data=False)

  # Assert PyTorch vs ONNX Runtime parity < 1e-5 on in-distribution samples
  rng = np.random.default_rng(1234)
  norm_mod = actor.obs_normalizer
  if hasattr(norm_mod, "_mean") and hasattr(norm_mod, "_std"):
    obs_mean = norm_mod._mean.detach().cpu().numpy().reshape(1, -1)
    obs_std = np.maximum(norm_mod._std.detach().cpu().numpy().reshape(1, -1), 1e-3)
    sample_obs = (
      obs_mean + obs_std * rng.standard_normal((100, SIM2REAL_ACTOR_OBS_DIM))
    ).astype(np.float32)
  else:
    sample_obs = rng.standard_normal((100, SIM2REAL_ACTOR_OBS_DIM)).astype(np.float32)
  with torch.no_grad():
    pt_out = actor(torch.from_numpy(sample_obs)).numpy()
  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  ort_out = np.asarray(sess.run(None, {"obs": sample_obs})[0], dtype=np.float32)
  max_abs_err = float(np.max(np.abs(pt_out - ort_out)))
  if not np.allclose(pt_out, ort_out, rtol=1e-5, atol=1e-5):
    raise RuntimeError(
      f"ONNX export parity check failed: max_abs_err={max_abs_err:.3e}"
    )

  # 3. Extract runtime truth into deploy.yaml
  kp_map, kd_map, eff_map = get_active_joint_gains(
    wheel_mode=wheel_mode, sysid_path=sysid_yaml
  )
  default_q_full = DEFAULT_Q_SIM2REAL_4W if phase == "4w" else DEFAULT_Q_SIM2REAL_2W
  leg_scales = _resolve_scale_list(SIM2REAL_LEG_JOINTS, SIM2REAL_4W_LEG_ACTION_SCALE)
  wheel_scale = (
    SIM2REAL_4W_WHEEL_VEL_SCALE
    if wheel_mode == "velocity"
    else SIM2REAL_2W_WHEEL_TORQUE_SCALE
  )
  action_scales_12 = leg_scales + [wheel_scale, wheel_scale]

  # Read exact actuator prefix used in compiled_scene.xml (entity prefix `robot/`)
  robot = raw_env.scene["robot"]
  act_prefix = "robot/"

  deploy_contract: dict[str, Any] = {
    "schema_version": 1,
    "git_commit": git_sha,
    "task": f"Mjlab-Gensong-Sim2Real-{phase.upper()}",
    "phase": phase,
    "source_checkpoint": str(checkpoint.resolve()) if checkpoint else "untrained_smoke",
    "compiled_scene_xml": "compiled_scene.xml",
    "onnx_model": "policy.onnx",
    "onnx_parity_max_abs_err": max_abs_err,
    "physics_dt": 0.002,
    "decimation": 10,
    "control_dt": 0.02,
    "control_hz": 50.0,
    "wheel_mode": wheel_mode,
    "wheel_vel_clip": SIM2REAL_4W_WHEEL_VEL_CLIP,
    "entity_prefix": act_prefix,
    "obs_dim": SIM2REAL_ACTOR_OBS_DIM,
    "single_obs_dim": SIM2REAL_SINGLE_OBS_DIM,
    "history_length": SIM2REAL_HISTORY_LENGTH,
    "history_order": "term_major_oldest_to_newest",
    "obs_terms": [
      {"name": "base_ang_vel", "dim": 3, "scale": 0.25, "sensor": "robot/imu_gyro"},
      {"name": "projected_gravity", "dim": 3, "scale": 1.0, "sensor": "robot/imu_quat"},
      {
        "name": "commands",
        "dim": 5,
        "scale": 1.0,
        "layout": ["vx", "wz", "h_base", "mode", "flag"],
      },
      {"name": "joint_pos_rel", "dim": 22, "scale": 1.0},
      {"name": "joint_vel", "dim": 24, "scale": 0.05},
      {"name": "last_action", "dim": 24, "scale": 1.0, "upper_pad_dim": 12},
    ],
    "joint_names_24": list(SIM2REAL_ALL_ACTIVE_JOINTS),
    "pos_obs_joints_22": list(SIM2REAL_POS_OBS_JOINTS),
    "locked_upper_joints_12": list(SIM2REAL_UPPER_JOINTS),
    "active_action_joints_12": list(SIM2REAL_LOWER_ACTIVE_JOINTS),
    "leg_action_joints_10": list(SIM2REAL_LEG_JOINTS),
    "wheel_action_joints_2": list(SIM2REAL_WHEEL_JOINTS),
    "action_dim": 12,
    "action_clip": 10.0,
    "action_scales_12": action_scales_12,
    "default_q": {jn: float(default_q_full[jn]) for jn in SIM2REAL_ALL_ACTIVE_JOINTS},
    "default_head_q": float(default_q_full["joint_head"]),
    "kp": kp_map,
    "kd": kd_map,
    "effort_limit": eff_map,
    "vel_limit": {
      jn: float(SIM2REAL_JOINT_VEL_LIMITS[jn]) for jn in SIM2REAL_ALL_ACTIVE_JOINTS
    },
    "ecconfig_expected_orien": {
      jn: int(ECCONFIG_EXPECTED_ORIEN[jn]) for jn in SIM2REAL_ALL_ACTIVE_JOINTS
    },
    "nominal_height": 1.288 if phase == "4w" else 1.318,
    "mode_value": 0.0 if phase == "4w" else 1.0,
    "init_base_pos": [0.0, 0.0, 1.298 if phase == "4w" else 1.318],
    "safety_limits": {
      "leg5_gate_torque_nm": 11.5,
      "wheel1_torque_nm": 18.0,
      "tilt_soft_stop_deg": 18.0 if phase == "4w" else 15.0,
      "ramp_in_s": 1.0,
      "soft_stop_s": 1.0,
      "min_cmd_vx": -0.50 if phase == "4w" else -0.40,
      "max_cmd_vx": 0.60 if phase == "4w" else 0.50,
      "max_cmd_wz": 0.60,
    },
  }
  # Sanity verify action order matches live ActionManager
  leg_term = raw_env.action_manager.get_term("leg_pos")
  assert isinstance(leg_term, LegPositionWithLockedUpperAction)
  assert tuple(leg_term.target_names) == SIM2REAL_LEG_JOINTS
  _ = robot  # keep reference explicit

  deploy_yaml_path = out_dir / "deploy.yaml"
  deploy_yaml_path.write_text(
    yaml.safe_dump(deploy_contract, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
  )

  # 4. Auto-generate order-locked ros2_ws/gsrobot_deploy policy.yaml
  # Uses the EXACT SAME 24-joint order for joint_names, default_q, joints_kp, joints_kd,
  # and command_labels so index mismatch is structurally impossible.
  jn24 = list(SIM2REAL_ALL_ACTIVE_JOINTS)
  cmd_labels_24 = [
    f"{jn}/target_dq" if jn in SIM2REAL_WHEEL_JOINTS else f"{jn}/target_q"
    for jn in jn24
  ]
  if wheel_mode == "torque":
    cmd_labels_24 = [
      f"{jn}/target_tau" if jn in SIM2REAL_WHEEL_JOINTS else f"{jn}/target_q"
      for jn in jn24
    ]
  ros2_action_scale_24 = [0.0] * 12 + action_scales_12
  mj_model = raw_env.sim.mj_model
  joints_low_24: list[float] = []
  joints_high_24: list[float] = []
  for jn in jn24:
    if jn in SIM2REAL_WHEEL_JOINTS:
      joints_low_24.append(-1.0e6)
      joints_high_24.append(1.0e6)
    else:
      jid = mj_model.joint(f"{act_prefix}{jn}").id
      joints_low_24.append(float(mj_model.jnt_range[jid, 0]))
      joints_high_24.append(float(mj_model.jnt_range[jid, 1]))

  ros2_policy = {
    "gsrobot_deploy_node": {
      "ros__parameters": {
        "update_rate": 50.0,
        "policy_plugin": "gsrobot/GSPolicy",
        "observation_topic": "/observation",
        "command_topic": "/command",
        "policy": {
          "model_path": str(onnx_path.name),
          "model_type": "onnx",
          "command_labels": cmd_labels_24,
          "history_length": SIM2REAL_HISTORY_LENGTH,
          "history_order": "oldest_to_newest",
          "obs_exclude_wheel_pos": True,
          "cmd_dim": 5,
          "control_decimation": 1,
          "num_actions": 12,
          "upper_pad_dim": 12,
          "num_obs": SIM2REAL_SINGLE_OBS_DIM,
          "ang_vel_scale": 0.25,
          "dof_pos_scale": 1.0,
          "dof_vel_scale": 0.05,
          "action_scale": ros2_action_scale_24,
          "action_clip": 10.0,
          "wheel_vel_clip": SIM2REAL_4W_WHEEL_VEL_CLIP,
          "wheel_torque_clip": 18.0,
          "publish_debug_obs": True,
          "cmd_scale": 1.0,
          "wheel_joint_names": list(SIM2REAL_WHEEL_JOINTS),
          "cmd_init": [
            0.0,
            0.0,
            deploy_contract["nominal_height"],
            deploy_contract["mode_value"],
            0.0,
          ],
        },
      }
    },
    "/**": {
      "ros__parameters": {
        "initial_fsm_state": "Idle",
        "joint_names": jn24,
        "default_q": [float(default_q_full[jn]) for jn in jn24],
        "joints_low": joints_low_24,
        "joints_high": joints_high_24,
        "joints_kp": [float(kp_map[jn]) for jn in jn24],
        "joints_kd": [float(kd_map[jn]) for jn in jn24],
        "ramp_in_duration_s": 1.0,
        "soft_stop_duration_s": 1.0,
        "command_timeout_s": 0.10,
        "tilt_limit_deg": 18.0 if phase == "4w" else 15.0,
        "min_cmd_vx": -0.50 if phase == "4w" else -0.40,
        "max_cmd_vx": 0.60 if phase == "4w" else 0.50,
        "max_cmd_wz": 0.60,
        "cmd_vx_ramp_rate": 0.80,
        "cmd_wz_ramp_rate": 1.50,
      }
    },
  }
  if phase == "4w":
    validate_leg5_policy(ros2_policy)
  ros2_yaml_path = out_dir / "ros2_policy.yaml"
  ros2_yaml_path.write_text(
    yaml.safe_dump(ros2_policy, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
  )

  env.close()
  return {
    "hardware_ready": False,  # An offline export cannot establish physical calibration.
    "out_dir": str(out_dir),
    "compiled_scene_xml": str(compiled_xml_path),
    "policy_onnx": str(onnx_path),
    "deploy_yaml": str(deploy_yaml_path),
    "ros2_policy_yaml": str(ros2_yaml_path),
    "onnx_parity_max_abs_err": max_abs_err,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description="Export Sim2Real deployment bundle.")
  parser.add_argument("--out-dir", type=Path, required=True)
  parser.add_argument("--phase", choices=("4w", "2w"), default="4w")
  parser.add_argument("--checkpoint", type=Path, default=None)
  parser.add_argument("--sysid-yaml", type=Path, default=None)
  parser.add_argument(
    "--untrained-smoke",
    action="store_true",
    help="Export freshly initialized Actor for CI/Sim2Sim gate plumbing verification.",
  )
  args = parser.parse_args()

  res = export_sim2real_bundle(
    out_dir=args.out_dir,
    phase=args.phase,
    checkpoint=args.checkpoint,
    sysid_yaml=args.sysid_yaml,
    allow_untrained_smoke=args.untrained_smoke,
  )
  print(yaml.safe_dump(res, sort_keys=False))


if __name__ == "__main__":
  main()
