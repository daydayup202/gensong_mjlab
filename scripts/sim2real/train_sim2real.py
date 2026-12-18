"""Phased training entrypoint for Gensong 83.3 kg Sim-to-Real RL tasks."""

from __future__ import annotations

import argparse
import datetime as dt
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_sim2real.config.env_cfgs import (
  gensong_sim2real_2w_env_cfg,
  gensong_sim2real_4w_env_cfg,
)
from mjlab.tasks.gensong_sim2real.config.rl_cfg import gensong_sim2real_ppo_runner_cfg


def main() -> None:
  parser = argparse.ArgumentParser(description="Train Gensong Sim2Real RL policy.")
  parser.add_argument("--phase", choices=("4w", "2w"), default="4w")
  parser.add_argument("--wheel-mode", choices=("velocity", "torque"), default=None)
  parser.add_argument("--sysid-yaml", type=Path, default=None)
  parser.add_argument("--num-envs", type=int, default=4096)
  parser.add_argument("--max-iterations", type=int, default=800)
  parser.add_argument("--save-interval", type=int, default=100)
  parser.add_argument("--no-dr", action="store_true")
  parser.add_argument("--init-ckpt", type=Path, default=None)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", type=str, default=None)
  parser.add_argument("--run-name", type=str, default="sim2real_run")
  args = parser.parse_args()

  device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  enable_dr = not args.no_dr

  if args.phase == "4w":
    env_cfg = gensong_sim2real_4w_env_cfg(
      play=False, enable_dr=enable_dr, sysid_path=args.sysid_yaml
    )
    if args.wheel_mode is not None:
      from mjlab.tasks.gensong_sim2real.config.env_cfgs import _make_sim2real_env_cfg

      env_cfg = _make_sim2real_env_cfg(
        mode="4w",
        wheel_mode=args.wheel_mode,
        enable_dr=enable_dr,
        play=False,
        sysid_path=args.sysid_yaml,
      )
  else:
    env_cfg = gensong_sim2real_2w_env_cfg(
      play=False,
      enable_dr=enable_dr,
      wheel_mode=args.wheel_mode or "torque",
      sysid_path=args.sysid_yaml,
    )

  env_cfg.scene.num_envs = args.num_envs
  rl_cfg = gensong_sim2real_ppo_runner_cfg(
    experiment_name=f"gensong_sim2real_{args.phase}"
  )
  rl_cfg.seed = args.seed
  rl_cfg.max_iterations = args.max_iterations
  rl_cfg.save_interval = args.save_interval

  ts = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  log_dir = Path("logs") / "rsl_rl" / rl_cfg.experiment_name / f"{ts}_{args.run_name}"
  log_dir.mkdir(parents=True, exist_ok=True)

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(rl_cfg), log_dir=str(log_dir), device=device)

  if args.init_ckpt is not None:
    runner.load(
      str(args.init_ckpt), load_cfg={"actor": True, "critic": True}, strict=False
    )
    runner.current_learning_iteration = 0

  runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == "__main__":
  main()
