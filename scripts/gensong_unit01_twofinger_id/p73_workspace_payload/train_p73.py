"""Warm-start Unit-01 P7.3 full-workspace & two-tier 30 kg payload training from P7.2.

Reuses 100% of Unit-01 P7.2 model_2499.pt Actor weights (strict obs_dim=370 ABI),
clamps EmpiricalNormalization sample count (2M actor / 1M critic) so stats smoothly
re-adapt across full -520 mm deep squats and two-tier payloads, sets min_init_std=0.07,
and expands Critic input columns (422 -> 446) with zero-initialized new columns for
privileged payload/wrench/squat/ZMP observations.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

DEFAULT_UNIT01_P72_CKPT = Path(
  "logs/rsl_rl/gensong_unit01_sim2real_p72_100hz/"
  "2026-12-23_19-02-13_unit01_p72_self_collision_100hz/model_2499.pt"
)


def load_unit01_p72_warm_start_into_p73(
  actor: torch.nn.Module,
  critic: torch.nn.Module,
  ckpt: dict[str, Any],
  *,
  min_init_std: float = 0.07,
  max_actor_norm_count: int = 2_000_000,
  max_critic_norm_count: int = 1_000_000,
) -> dict[str, Any]:
  """Transfer Unit-01 P7.2 Actor (strict 370) & expanded Critic (422 -> 446)."""
  # 1. Actor: strict 370-dim weight transfer.
  actor_sd = ckpt["actor_state_dict"]
  actor.load_state_dict(actor_sd, strict=True)

  actor_norm_count_before = None
  actor_norm_count_after = None
  obs_norm = getattr(actor, "obs_normalizer", None)
  cnt = getattr(obs_norm, "count", None) if obs_norm is not None else None
  if isinstance(cnt, torch.Tensor):
    actor_norm_count_before = int(cnt.item())
    if max_actor_norm_count > 0:
      cnt.clamp_(max=int(max_actor_norm_count))
    actor_norm_count_after = int(cnt.item())

  dist = getattr(actor, "distribution", None)
  std_p = getattr(dist, "std_param", None) if dist is not None else None
  if isinstance(std_p, torch.Tensor):
    with torch.no_grad():
      std_p.clamp_(min=float(min_init_std))

  # 2. Critic: copy shared 422 dims & zero-init 24 expanded privileged columns.
  src_critic_sd: dict[str, torch.Tensor] = ckpt["critic_state_dict"]
  dst_critic_sd = critic.state_dict()
  expanded_cols = 0

  for k, dst_t in dst_critic_sd.items():
    if k not in src_critic_sd:
      continue
    src_t = src_critic_sd[k].to(device=dst_t.device, dtype=dst_t.dtype)
    if src_t.shape == dst_t.shape:
      dst_t.copy_(src_t)
    elif k == "mlp.0.weight" and src_t.ndim == 2 and dst_t.ndim == 2:
      if src_t.shape[0] != dst_t.shape[0] or src_t.shape[1] > dst_t.shape[1]:
        raise ValueError(f"Incompatible critic {k}: {src_t.shape} vs {dst_t.shape}")
      dst_t.zero_()
      dst_t[:, : src_t.shape[1]].copy_(src_t)
      expanded_cols = int(dst_t.shape[1] - src_t.shape[1])
    elif (
      k in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std")
      and src_t.ndim == 2
      and dst_t.ndim == 2
      and src_t.shape[0] == dst_t.shape[0]
      and src_t.shape[1] < dst_t.shape[1]
    ):
      if k.endswith("_mean"):
        dst_t.zero_()
      else:
        dst_t.fill_(1.0)
      dst_t[:, : src_t.shape[1]].copy_(src_t)
    else:
      raise ValueError(
        f"Unexpected critic tensor mismatch on {k}: {src_t.shape} vs {dst_t.shape}"
      )

  critic.load_state_dict(dst_critic_sd, strict=True)
  critic_norm = getattr(critic, "obs_normalizer", None)
  cnt_c = getattr(critic_norm, "count", None) if critic_norm is not None else None
  critic_norm_count_after = None
  if isinstance(cnt_c, torch.Tensor):
    if max_critic_norm_count > 0:
      cnt_c.clamp_(max=int(max_critic_norm_count))
    critic_norm_count_after = int(cnt_c.item())

  return {
    "src_iter": ckpt.get("iter"),
    "actor_norm_count_before": actor_norm_count_before,
    "actor_norm_count_after": actor_norm_count_after,
    "critic_norm_count_after": critic_norm_count_after,
    "critic_expanded_cols": expanded_cols,
  }


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--task",
    type=str,
    default="Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz",
  )
  ap.add_argument("--warm-start", type=Path, default=DEFAULT_UNIT01_P72_CKPT)
  ap.add_argument(
    "--resume",
    type=Path,
    default=None,
    help="Resume an interrupted P7.3 run from its latest model_*.pt in-place",
  )
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--max-iterations", type=int, default=1800)
  ap.add_argument("--save-interval", type=int, default=200)
  ap.add_argument("--run-name", type=str, default="unit01_p73_workspace_payload_100hz")
  ap.add_argument("--seed", type=int, default=73)
  ap.add_argument("--lr", type=float, default=1.5e-4)
  ap.add_argument("--desired-kl", type=float, default=0.015)
  ap.add_argument("--entropy-coef", type=float, default=0.0025)
  ap.add_argument("--min-init-std", type=float, default=0.07)
  ap.add_argument("--max-actor-norm-count", type=int, default=2_000_000)
  ap.add_argument("--max-critic-norm-count", type=int, default=1_000_000)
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
  assert isinstance(agent_cfg, RslRlOnPolicyRunnerCfg)
  agent_cfg.algorithm.learning_rate = args.lr
  agent_cfg.algorithm.desired_kl = args.desired_kl
  agent_cfg.algorithm.entropy_coef = args.entropy_coef

  if args.resume is not None:
    resume_path = Path(args.resume)
    if not resume_path.is_file():
      raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    log_dir = resume_path.parent
    print(f"[Unit-01 P7.3] Resuming in-place: {log_dir} from {resume_path}", flush=True)
  else:
    log_root = Path("logs") / "rsl_rl" / agent_cfg.experiment_name
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = log_root / (f"{stamp}_{args.run_name}" if args.run_name else stamp)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Unit-01 P7.3] Log directory: {log_dir}", flush=True)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  agent_dict = asdict(agent_cfg)
  if args.resume is None:
    dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
    dump_yaml(log_dir / "params" / "agent.yaml", agent_dict)

  runner = MjlabOnPolicyRunner(vec_env, agent_dict, str(log_dir), device=device)

  remaining_iters = int(args.max_iterations)
  if args.resume is not None:
    runner.load(str(args.resume), map_location=device)
    # Apply restored curriculum stage immediately before first resumed rollout.
    env.curriculum_manager.compute(
      torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    )
    remaining_iters = max(
      0, int(args.max_iterations) - int(runner.current_learning_iteration)
    )
    print(
      f"[Unit-01 P7.3] Resumed iter={runner.current_learning_iteration}, "
      f"common_step_counter={env.common_step_counter}, remaining_iters={remaining_iters}",
      flush=True,
    )
  elif args.warm_start is not None and str(args.warm_start).lower() != "none":
    ckpt_path = Path(args.warm_start)
    if not ckpt_path.is_file():
      raise FileNotFoundError(f"Warm-start checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    info = load_unit01_p72_warm_start_into_p73(
      runner.alg.actor,
      runner.alg.critic,
      ckpt,
      min_init_std=args.min_init_std,
      max_actor_norm_count=args.max_actor_norm_count,
      max_critic_norm_count=args.max_critic_norm_count,
    )
    print(
      f"[Unit-01 P7.3] Warm-started from {ckpt_path}: iter={info['src_iter']}, "
      f"actor_norm_count={info['actor_norm_count_before']}->{info['actor_norm_count_after']}, "
      f"critic_norm_count={info['critic_norm_count_after']}, "
      f"critic_expanded_cols=+{info['critic_expanded_cols']}, std_floor={args.min_init_std}",
      flush=True,
    )

  if remaining_iters > 0:
    runner.learn(num_learning_iterations=remaining_iters, init_at_random_ep_len=True)
  env.close()
  print(f"[Unit-01 P7.3] Training complete! Final log_dir={log_dir}", flush=True)


if __name__ == "__main__":
  main()
