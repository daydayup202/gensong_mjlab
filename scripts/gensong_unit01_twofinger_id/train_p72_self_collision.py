"""Train Unit-01 V3 (twofinger_id) P7.2 Sim2Real + self-collision 100 Hz RL policy.

Supports training from scratch with the synchronized 3-stage 19-axis + mobile-base
curriculum (default, required because 6/19 Unit-01 joint axes are sign-flipped vs
Unit-00 and Unit-01 carries 1.65 kg/hand twofinger_id grippers) as well as optional
Stage-2 low-LR polish / warm-start from an earlier Unit-01 checkpoint.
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
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--task",
    type=str,
    default="Mjlab-Tracking-Gensong-Unit01-Sim2Real-P72-100Hz",
  )
  ap.add_argument("--warm-start", type=Path, default=None)
  ap.add_argument("--num-envs", type=int, default=2048)
  ap.add_argument("--max-iterations", type=int, default=2500)
  ap.add_argument("--save-interval", type=int, default=250)
  ap.add_argument("--run-name", type=str, default="unit01_p72_self_collision_100hz")
  ap.add_argument("--seed", type=int, default=101)
  ap.add_argument("--lr", type=float, default=3.0e-4)
  ap.add_argument("--desired-kl", type=float, default=0.015)
  ap.add_argument("--entropy-coef", type=float, default=0.002)
  ap.add_argument("--min-init-std", type=float, default=0.06)
  ap.add_argument("--disable-curriculum", action="store_true")
  ap.add_argument("--gpu", type=int, default=0)
  args = ap.parse_args()

  os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
  os.environ["MUJOCO_GL"] = "egl"
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  configure_torch_backends()

  env_cfg = load_env_cfg(args.task)
  agent_cfg = load_rl_cfg(args.task)
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.seed = args.seed
  if args.disable_curriculum and "mobile_tracking_difficulty" in env_cfg.curriculum:
    env_cfg.curriculum["mobile_tracking_difficulty"].params["enabled"] = False
  agent_cfg.seed = args.seed
  agent_cfg.max_iterations = args.max_iterations
  agent_cfg.save_interval = args.save_interval
  agent_cfg.run_name = args.run_name
  agent_cfg.algorithm.learning_rate = args.lr
  agent_cfg.algorithm.desired_kl = args.desired_kl
  agent_cfg.algorithm.entropy_coef = args.entropy_coef

  log_root = Path("logs") / "rsl_rl" / agent_cfg.experiment_name
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  log_dir = log_root / (f"{stamp}_{args.run_name}" if args.run_name else stamp)
  log_dir.mkdir(parents=True, exist_ok=True)
  print(f"[Unit-01 P7.2] Log directory: {log_dir}", flush=True)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  agent_dict = asdict(agent_cfg)
  dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
  dump_yaml(log_dir / "params" / "agent.yaml", agent_dict)

  runner = MjlabOnPolicyRunner(vec_env, agent_dict, str(log_dir), device=device)

  if args.warm_start is not None and str(args.warm_start).lower() != "none":
    ckpt_path = Path(args.warm_start)
    if not ckpt_path.is_file():
      raise FileNotFoundError(f"Warm-start checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    runner.alg.actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
    runner.alg.critic.load_state_dict(ckpt["critic_state_dict"], strict=True)
    if hasattr(runner.alg.actor, "distribution") and hasattr(
      runner.alg.actor.distribution, "std_param"
    ):
      with torch.no_grad():
        p = runner.alg.actor.distribution.std_param
        p.clamp_(min=float(args.min_init_std))
    print(
      f"[Unit-01 P7.2] Warm-started actor & critic from {ckpt_path} "
      f"(iter={ckpt.get('iter')}, std floor={args.min_init_std})",
      flush=True,
    )

  runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
  env.close()
  print(f"[Unit-01 P7.2] Training complete! Final log_dir={log_dir}", flush=True)


if __name__ == "__main__":
  main()
