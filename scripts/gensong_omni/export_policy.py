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
  GENSONG_OMNI_1W_HEIGHT_NOMINAL,
  GENSONG_OMNI_2W_HEIGHT_RANGE,
  GENSONG_OMNI_4W_HEIGHT_RANGE,
  GENSONG_OMNI_POS_JOINTS,
  GENSONG_WHEEL_1_JOINTS,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_omni.config.env_cfgs import gensong_omni_flat_env_cfg
from mjlab.tasks.gensong_omni.config.rl_cfg import gensong_omni_ppo_runner_cfg
from mjlab.tasks.gensong_omni.mdp.symmetry import (
  build_flat_actor_mirror_index_and_sign,
  remap_legacy_v8_checkpoint,
)
from mjlab.utils.os import dump_yaml


class _StandaloneOmniActor(torch.nn.Module):
  """Self-contained actor wrapper: flat 577D obs -> exact L/R equivariant 25D actions."""

  obs_perm: torch.Tensor
  obs_sign: torch.Tensor
  act_perm: torch.Tensor
  act_sign: torch.Tensor

  def __init__(self, actor_module, symmetrize: bool = True):
    super().__init__()
    self.obs_normalizer = actor_module.obs_normalizer
    self.mlp = actor_module.mlp
    self.symmetrize = symmetrize
    obs_perm, obs_sign, act_perm, act_sign = build_flat_actor_mirror_index_and_sign("cpu")
    self.register_buffer("obs_perm", obs_perm, persistent=True)
    self.register_buffer("obs_sign", obs_sign, persistent=True)
    self.register_buffer("act_perm", act_perm, persistent=True)
    self.register_buffer("act_sign", act_sign, persistent=True)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    if not self.symmetrize:
      return self.mlp(self.obs_normalizer(obs))
    obs_mir = obs[:, self.obs_perm] * self.obs_sign
    act_orig = self.mlp(self.obs_normalizer(obs))
    act_mir_raw = self.mlp(self.obs_normalizer(obs_mir))
    act_mir = act_mir_raw[:, self.act_perm] * self.act_sign
    return 0.5 * (act_orig + act_mir)


def main() -> None:
  parser = argparse.ArgumentParser(description="Export Gensong Omni unified policy.")
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--out-dir", type=str, required=True)
  parser.add_argument(
    "--single-file",
    action="store_true",
    help="Inline ONNX weights into a single self-contained policy.onnx (ideal for browser ORT).",
  )
  parser.add_argument(
    "--no-symmetrize",
    action="store_true",
    help="Disable exact left-right mirror equivariant wrapper on exported policy.",
  )
  parser.add_argument(
    "--remap-legacy-action-order",
    action="store_true",
    help="Remap legacy v8 action/last_action ordering before export.",
  )
  args = parser.parse_args()

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  cfg = gensong_omni_flat_env_cfg(play=True)
  cfg.scene.num_envs = 1
  rl_cfg = gensong_omni_ppo_runner_cfg()

  raw_env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  # Verify action target ordering matches GENSONG_OMNI_POS_JOINTS 1:1.
  pos_targets = tuple(raw_env.action_manager.get_term("joint_pos").target_names)
  assert pos_targets == GENSONG_OMNI_POS_JOINTS, (
    f"Action target mismatch: {pos_targets} != {GENSONG_OMNI_POS_JOINTS}"
  )

  env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(rl_cfg), device="cpu")

  load_path = Path(args.checkpoint)
  tmp_remapped: Path | None = None
  if args.remap_legacy_action_order:
    raw_ckpt = torch.load(str(load_path), map_location="cpu", weights_only=False)
    tmp_remapped = out_dir / "_tmp_remapped_export.pt"
    torch.save(remap_legacy_v8_checkpoint(raw_ckpt), str(tmp_remapped))
    load_path = tmp_remapped

  runner.load(str(load_path), load_cfg={"actor": True}, strict=True, map_location="cpu")
  if tmp_remapped is not None and tmp_remapped.exists():
    tmp_remapped.unlink()

  actor = _StandaloneOmniActor(
    runner.alg.actor, symmetrize=not args.no_symmetrize
  ).eval().cpu()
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
    "symmetrized": not args.no_symmetrize,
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
      "1w": [GENSONG_OMNI_1W_HEIGHT_NOMINAL, GENSONG_OMNI_1W_HEIGHT_NOMINAL],
    },
  }
  dump_yaml(out_dir / "deploy_spec.yaml", spec)
  print(
    f"[INFO] Exported ONNX, TorchScript, and deploy_spec.yaml to {out_dir} "
    f"(symmetrized={not args.no_symmetrize})",
    flush=True,
  )
  env.close()


if __name__ == "__main__":
  main()
