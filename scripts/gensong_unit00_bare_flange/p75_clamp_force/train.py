"""Train both variants on identical seeded command distributions."""

import argparse
from dataclasses import asdict
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_unit00_clamp_force import EXPERIMENT, env_cfg, runner_cfg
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
    env.close()


if __name__ == "__main__":
  main()
