"""Held-out latency/noise ablation on the randomized P7.4 GPU distribution."""

import argparse
import json
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.gensong_unit00_tracking.config.p74_rma import TASK
from mjlab.tasks.registry import load_env_cfg

from .policy import (
  CHANNELS,
  HISTORY,
  PRIV,
  Adapter,
  HistoryEncoder,
  coverage,
  frame,
  load_model,
)


@torch.no_grad()
def measure(teacher: Adapter, student: Adapter, method: str) -> dict[str, float]:
  # Reconstruct with the same seed to match the whole DR draw and noise stream.
  assert isinstance(student.encoder, HistoryEncoder)
  student.encoder.attenuate = method != "untapered"
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 512
  cfg.seed = 8374
  torch.manual_seed(cfg.seed)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))
  try:
    history = torch.zeros(env.num_envs, HISTORY, device="cuda")
    batch = env.get_observations()
    errors = []
    gains = []
    resets = 0
    for t in range(300):
      actor = batch["actor"]
      critic = batch["critic"]
      assert isinstance(actor, torch.Tensor) and isinstance(critic, torch.Tensor)
      if method in ("untapered", "student"):
        z = student.latent(history)
      elif method == "teacher":
        z = teacher.latent(critic[:, -PRIV:])
      else:
        z = torch.full_like(actor[:, :19], 4.25 if method == "constant" else 0.0)
        z = z * coverage(history)
      if t >= 50:
        errors.append(critic[:, 323:329].reshape(-1, 2, 3).square().sum(-1))
        gains.append(z.mean())
      action = student.control(actor, z)
      history = torch.cat((history[:, CHANNELS:], frame(actor)), dim=1)
      batch, _, done, _ = env.step(action)
      history.masked_fill_(done[:, None].bool(), 0.0)
      resets += int(done.sum())
    rmse = 1000 * torch.stack(errors).mean(0).sqrt().mean(1)
    return dict(
      mean_per_episode_mm=float(rmse.mean()),
      median_mm=float(rmse.median()),
      p95_mm=float(rmse.quantile(0.95)),
      mean_gain=float(torch.stack(gains).mean()),
      resets=resets,
    )
  finally:
    env.close()


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("teacher", type=Path)
  ap.add_argument("student", type=Path)
  ap.add_argument("--out", type=Path, required=True)
  a = ap.parse_args()
  teacher = load_model(a.teacher).cuda()
  student = load_model(a.student).cuda()
  results = {}
  for method in ("base", "constant", "teacher", "untapered", "student"):
    results[method] = measure(teacher, student, method)
    print(method, results[method], flush=True)
    a.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
  main()
