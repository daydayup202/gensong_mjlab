"""Unified 3-stage training script for Gensong Omni (4W / 2W / 1W + height + multi-terrain + DR).

All 3 stages share the exact same 577D -> 25D policy architecture & weights:
  Stage 1: Flat-ground 4W / 2W / 1W-L / 1W-R, variable height & live mode switching.
  Stage 2: Full 6-terrain curriculum (flat, rough, slope_up, slope_down, stairs_up, stairs_down).
  Stage 3: Full Sim2Real Domain Randomization (low friction 0.30-1.45, 0-40ms latency,
           inertia/CoM/PD/damping/friction/bias DR, mode-aware pushes & low-jitter polish).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_omni.config.env_cfgs import (
  gensong_omni_env_cfg,
  gensong_omni_flat_env_cfg,
)
from mjlab.tasks.gensong_omni.config.rl_cfg import gensong_omni_ppo_runner_cfg
from mjlab.tasks.gensong_omni.mdp.symmetry import (
  gensong_omni_symmetry_augmentation,
  remap_legacy_v8_checkpoint,
)
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends


def build_stage_configs(stage: int, num_envs: int, max_iterations: int, run_name: str):
  rl_cfg = gensong_omni_ppo_runner_cfg()
  rl_cfg.max_iterations = max_iterations
  rl_cfg.run_name = run_name

  if stage == 1:
    # Stage 1: Clean flat-ground foundation (4W + 2W + 1W-L/R + heights + transitions).
    env_cfg = gensong_omni_flat_env_cfg(play=False, enable_full_dr=False)
    env_cfg.scene.num_envs = num_envs
    rl_cfg.algorithm.learning_rate = 3.0e-4
    rl_cfg.algorithm.entropy_coef = 0.0025
    rl_cfg.algorithm.desired_kl = 0.01
    mirror_coeff = 1.0
  elif stage == 2:
    # Stage 2: Full 6-terrain curriculum (flat, rough, slopes, stairs) with mild DR.
    env_cfg = gensong_omni_env_cfg(play=False, enable_full_dr=False)
    env_cfg.scene.num_envs = num_envs
    # Enable mild observation noise so Stage 2->3 transition is smooth.
    env_cfg.observations["actor"].enable_corruption = True
    env_cfg.observations["obsHistory"].enable_corruption = True
    env_cfg.observations["perception"].enable_corruption = True
    rl_cfg.algorithm.learning_rate = 2.5e-4
    rl_cfg.algorithm.entropy_coef = 0.0020
    rl_cfg.algorithm.desired_kl = 0.01
    mirror_coeff = 1.0
  elif stage == 3:
    # Stage 3: Full Sim2Real DR (0.30-1.45 friction, 0-40ms delay, inertia/CoM, pushes) + polish.
    env_cfg = gensong_omni_env_cfg(play=False, enable_full_dr=True)
    env_cfg.scene.num_envs = num_envs
    # Tighten smoothness, heading, symmetry & orientation stability for Sim2Real polish.
    env_cfg.rewards["upright_orientation"].weight = -14.5
    env_cfg.rewards["ang_vel_xy_l2"].weight = -0.95
    env_cfg.rewards["ang_vel_z_err_l2"].weight = -1.10
    env_cfg.rewards["action_rate_l2"].weight = -0.12
    env_cfg.rewards["action_smoothness"].weight = -0.04
    rl_cfg.algorithm.learning_rate = 1.5e-4
    rl_cfg.algorithm.entropy_coef = 0.0003
    rl_cfg.algorithm.desired_kl = 0.008
    mirror_coeff = 1.5
  else:
    raise ValueError(f"Unsupported stage {stage}; expected 1, 2, or 3.")

  return env_cfg, rl_cfg, mirror_coeff


def main() -> None:
  parser = argparse.ArgumentParser(description="Train Gensong Omni unified RL policy.")
  parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
  parser.add_argument("--num-envs", type=int, default=4096)
  parser.add_argument("--max-iterations", type=int, default=1200)
  parser.add_argument("--save-interval", type=int, default=200)
  parser.add_argument("--run-name", type=str, default="")
  parser.add_argument("--init-ckpt", type=str, default="")
  parser.add_argument(
    "--remap-legacy-action-order",
    action="store_true",
    help="Losslessly permute v8 legacy action/last_action weights into GENSONG_OMNI_POS_JOINTS order.",
  )
  parser.add_argument("--reheat-std", type=float, default=0.0)
  parser.add_argument(
    "--max-std",
    type=float,
    default=0.0,
    help="Optional upper clamp on initial actor action std_param for low-noise polish.",
  )
  parser.add_argument(
    "--wheel-max-std",
    type=float,
    default=0.0,
    help="Optional upper clamp on the last 2 wheel velocity std_param dims.",
  )
  parser.add_argument("--lr", type=float, default=0.0, help="Optional learning rate override.")
  parser.add_argument(
    "--entropy-coef", type=float, default=-1.0, help="Optional entropy_coef override."
  )
  parser.add_argument("--init-terrain-level", type=int, default=-1)
  parser.add_argument("--device", type=str, default="cuda:0")
  args = parser.parse_args()

  os.environ.setdefault("MUJOCO_GL", "egl")
  configure_torch_backends()

  run_name = args.run_name or f"stage{args.stage}_omni"
  env_cfg, rl_cfg, mirror_coeff = build_stage_configs(
    stage=args.stage,
    num_envs=args.num_envs,
    max_iterations=args.max_iterations,
    run_name=run_name,
  )
  if args.lr > 0.0:
    rl_cfg.algorithm.learning_rate = args.lr
  if args.entropy_coef >= 0.0:
    rl_cfg.algorithm.entropy_coef = args.entropy_coef
  if args.init_terrain_level >= 0 and env_cfg.scene.terrain is not None:
    env_cfg.scene.terrain.max_init_terrain_level = args.init_terrain_level
  rl_cfg.save_interval = args.save_interval

  log_root = (Path("logs") / "rsl_rl" / rl_cfg.experiment_name).resolve()
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  log_dir = log_root / f"{stamp}_{run_name}"
  log_dir.mkdir(parents=True, exist_ok=True)

  print(
    f"[INFO] Starting Gensong Omni Stage {args.stage} | envs={args.num_envs} | "
    f"iters={args.max_iterations} | log_dir={log_dir}",
    flush=True,
  )

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)

  agent_cfg = asdict(rl_cfg)
  dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
  dump_yaml(log_dir / "params" / "agent.yaml", agent_cfg)

  # Native 2x exact left-right mirror symmetry augmentation + mirror loss.
  agent_cfg["algorithm"]["symmetry_cfg"] = {
    "use_data_augmentation": True,
    "use_mirror_loss": True,
    "mirror_loss_coeff": mirror_coeff,
    "data_augmentation_func": gensong_omni_symmetry_augmentation,
  }

  runner = MjlabOnPolicyRunner(env, agent_cfg, str(log_dir), args.device)
  runner.add_git_repo_to_log(__file__)

  if args.init_ckpt:
    ckpt_path = Path(args.init_ckpt)
    if not ckpt_path.exists():
      raise FileNotFoundError(f"Init checkpoint not found: {ckpt_path}")
    load_target = ckpt_path
    tmp_remapped: Path | None = None
    if args.remap_legacy_action_order:
      raw_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
      remapped_ckpt = remap_legacy_v8_checkpoint(raw_ckpt)
      tmp_remapped = log_dir / "_remapped_init_ckpt.pt"
      torch.save(remapped_ckpt, str(tmp_remapped))
      load_target = tmp_remapped
      print(
        f"[INFO] Remapped legacy v8 action/last_action channels from {ckpt_path}",
        flush=True,
      )
    runner.load(
      str(load_target),
      load_cfg={"actor": True, "critic": True},
      strict=True,
      map_location=args.device,
    )
    if tmp_remapped is not None and tmp_remapped.exists():
      tmp_remapped.unlink()
    if args.reheat_std > 0.0 or args.max_std > 0.0 or args.wheel_max_std > 0.0:
      with torch.no_grad():
        dist = getattr(runner.alg.actor, "distribution", None)
        if dist is not None and hasattr(dist, "std_param"):
          if args.reheat_std > 0.0:
            dist.std_param.clamp_(min=args.reheat_std)
          if args.max_std > 0.0:
            dist.std_param.clamp_(max=args.max_std)
          if args.wheel_max_std > 0.0:
            dist.std_param[-2:].clamp_(max=args.wheel_max_std)
    runner.current_learning_iteration = 0
    # Reset env common_step_counter so warm-start curricula begin cleanly at step 0
    # rather than inheriting a large counter from an earlier training stage.
    raw_env.common_step_counter = 0
    print(f"[INFO] Warm-started from {ckpt_path}", flush=True)

  runner.learn(num_learning_iterations=rl_cfg.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == "__main__":
  main()
