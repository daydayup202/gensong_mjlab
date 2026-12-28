"""Train Unit-01 P7.5 Option A (proprio_only) and Option B (with_wrist_ft)."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_unit01_clamp_force import EXPERIMENT, env_cfg, runner_cfg
from mjlab.utils.torch import configure_torch_backends


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--envs", type=int, default=2048)
  parser.add_argument("--iterations", type=int, default=400)
  parser.add_argument("--seed", type=int, default=75)
  parser.add_argument("--out", type=Path, default=Path("logs/rsl_rl") / EXPERIMENT)
  parser.add_argument(
    "--variant", choices=["both", "proprio_only", "with_wrist_ft"], default="both"
  )
  args = parser.parse_args()
  configure_torch_backends()
  for variant in ("proprio_only", "with_wrist_ft"):
    if args.variant not in ("both", variant):
      continue
    directory = args.out / variant
    directory.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
      torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cfg = env_cfg(use_wrist_ft_obs=variant == "with_wrist_ft", num_envs=args.envs)
    cfg.seed = args.seed
    agent = runner_cfg()
    agent.seed = args.seed
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    runner = MjlabOnPolicyRunner(
      RslRlVecEnvWrapper(env), asdict(agent), str(directory), device="cuda:0"
    )
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    runner.save(str(directory / "final.pt"))
    elapsed_s = time.perf_counter() - t0
    peak_vram_gib = (
      torch.cuda.max_memory_allocated() / (1024**3)
      if torch.cuda.is_available()
      else 0.0
    )
    peak_reserved_gib = (
      torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    meta = {
      "variant": variant,
      "envs": args.envs,
      "iterations": args.iterations,
      "seed": args.seed,
      "wall_clock_s": round(elapsed_s, 2),
      "peak_vram_allocated_gib": round(peak_vram_gib, 3),
      "peak_vram_reserved_gib": round(peak_reserved_gib, 3),
      "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (directory / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("TRAIN_DONE", json.dumps(meta), flush=True)
    env.close()


if __name__ == "__main__":
  main()
