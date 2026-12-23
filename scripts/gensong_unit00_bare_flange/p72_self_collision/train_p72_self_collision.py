"""Warm-start P7.2 self-collision fine-tuning from P7.1 best checkpoint (model_800.pt).

Loads actor/critic weights from the selected P7.1 checkpoint into
``Mjlab-Tracking-Gensong-Unit00-Sim2Real-P72-100Hz`` (same 370/422 obs dims,
19-axis action contract and Real2Sim DR as P7.1, plus upper-body self-collision
contact sensor and ``self_collision`` penalty), bumps the exploration std floor
gently, and fine-tunes with a fresh Adam optimizer.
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

DEFAULT_P71_CKPT = Path(
  "logs/rsl_rl/gensong_unit00_sim2real_p71_100hz/"
  "2026-12-21_10-35-51_p71_real2sim_100hz/model_800.pt"
)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--task",
    type=str,
    default="Mjlab-Tracking-Gensong-Unit00-Sim2Real-P72-100Hz",
  )
  ap.add_argument("--warm-start", type=Path, default=DEFAULT_P71_CKPT)
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--max-iterations", type=int, default=1200)
  ap.add_argument("--save-interval", type=int, default=200)
  ap.add_argument("--run-name", type=str, default="p72_self_collision_100hz")
  ap.add_argument("--seed", type=int, default=72)
  ap.add_argument("--lr", type=float, default=1.5e-4)
  ap.add_argument("--desired-kl", type=float, default=0.015)
  ap.add_argument("--entropy-coef", type=float, default=0.002)
  ap.add_argument("--min-init-std", type=float, default=0.06)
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
  print(f"[P7.2] Log directory: {log_dir}", flush=True)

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
      f"[P7.2] Warm-started actor & critic from {ckpt_path} "
      f"(iter={ckpt.get('iter')}, std floor={args.min_init_std})",
      flush=True,
    )

  runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
  env.close()
  print(f"[P7.2] Training complete! Final log_dir={log_dir}", flush=True)


if __name__ == "__main__":
  main()
