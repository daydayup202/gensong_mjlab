"""Export trained Gensong Omni policy to ONNX, TorchScript, and deploy_spec.yaml."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_GS_OMNI_POS_ACTION_SCALE,
  GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
  GENSONG_GS_OMNI_WHEEL_VEL_SCALE,
  GENSONG_OMNI_2W_HEIGHT_RANGE,
  GENSONG_OMNI_4W_HEIGHT_RANGE,
  GENSONG_OMNI_POS_JOINTS,
  GENSONG_WHEEL_1_JOINTS,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_omni.config.env_cfgs import gensong_omni_flat_env_cfg
from mjlab.tasks.gensong_omni.config.rl_cfg import gensong_omni_ppo_runner_cfg
from mjlab.utils.os import dump_yaml


class _StandaloneOmniActor(torch.nn.Module):
  """Self-contained actor wrapper: flat 577D obs -> obs_normalizer -> MLP -> 25D actions."""

  def __init__(self, actor_module):
    super().__init__()
    self.obs_normalizer = actor_module.obs_normalizer
    self.mlp = actor_module.mlp

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.obs_normalizer(obs))


def main() -> None:
  parser = argparse.ArgumentParser(description="Export Gensong Omni unified policy.")
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--out-dir", type=str, required=True)
  parser.add_argument(
    "--single-file",
    action="store_true",
    help="Inline ONNX weights into a single self-contained policy.onnx (ideal for browser ORT).",
  )
  args = parser.parse_args()

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  cfg = gensong_omni_flat_env_cfg(play=True)
  cfg.scene.num_envs = 1
  rl_cfg = gensong_omni_ppo_runner_cfg()

  raw_env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(rl_cfg), device="cpu")
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")

  actor = _StandaloneOmniActor(runner.alg.actor).eval().cpu()
  dummy = torch.zeros((1, 577), dtype=torch.float32)

  # 1. TorchScript export
  traced = torch.jit.trace(actor, dummy)
  jit_path = out_dir / "policy_jit.pt"
  traced.save(str(jit_path))

  # 2. ONNX export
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
  if args.single_file:
    import onnx

    model_proto = onnx.load(str(onnx_path), load_external_data=True)
    ext_data = out_dir / "policy.onnx.data"
    if ext_data.exists():
      ext_data.unlink()
    onnx.save_model(model_proto, str(onnx_path), save_as_external_data=False)

  # 3. Deployment specification YAML
  spec = {
    "task": "Mjlab-Gensong-Omni",
    "source_checkpoint": str(Path(args.checkpoint).resolve()),
    "control_hz": 50.0,
    "obs_dim": 577,
    "obs_layout": {
      "actor": 79,
      "obsHistory": 395,
      "perception": 94,
      "commands": 9,
    },
    "command_layout": [
      "vx", "vy", "wz",
      "m_4w", "m_2w", "m_1w_l", "m_1w_r",
      "h_cmd", "stair_override",
    ],
    "action_dim": 25,
    "action_pos_joints": list(GENSONG_OMNI_POS_JOINTS),
    "action_vel_joints": list(GENSONG_WHEEL_1_JOINTS),
    "action_pos_scales": GENSONG_GS_OMNI_POS_ACTION_SCALE,
    "action_vel_scale": GENSONG_GS_OMNI_WHEEL_VEL_SCALE,
    "action_vel_clip": GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
    "height_ranges": {
      "4w": list(GENSONG_OMNI_4W_HEIGHT_RANGE),
      "2w": list(GENSONG_OMNI_2W_HEIGHT_RANGE),
      "1w": [1.29, 1.29],
    },
  }
  dump_yaml(out_dir / "deploy_spec.yaml", spec)
  print(f"[INFO] Exported ONNX, TorchScript, and deploy_spec.yaml to {out_dir}", flush=True)
  env.close()


if __name__ == "__main__":
  main()
