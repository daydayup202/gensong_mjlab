"""Online regularized residual fitting and frozen-teacher DAgger on MJWarp."""

import argparse
import time
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.gensong_unit00_tracking.config.p74_rma import TASK
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (
  Unit00Sim2RealResidualPDAction,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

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


def teacher_loss(
  z: torch.Tensor, obs: torch.Tensor, clean: torch.Tensor, p: torch.Tensor
) -> torch.Tensor:
  """Local servo surrogate. Penalize response to stale feedback and heavy-load transients."""
  measured = ((obs[:, 38:57] - obs[:, :19]) * 500).clamp(-2, 2)
  goal = ((clean[:, 38:57] - clean[:, :19]) * 500).clamp(-2, 2)
  delay = p[:, -2:].sum(1, keepdim=True)
  load = p[:, :2].sum(1, keepdim=True) + p[:, 8:10].sum(1, keepdim=True)
  load = load + p[:, 11:17].abs().sum(1, keepdim=True) * 0.4
  # Quasi-static local closed-loop error response, with load and delay regularization.
  target = (4.25 + 0.10 * (p[:, 43:62] - 1)) / (1 + delay * 2 + 0.65 * load)
  return ((measured * z - goal * target).square() + 0.8 * (z - target).square()).mean()


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("stage", choices=["teacher", "student"])
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--teacher", type=Path)
  ap.add_argument("--iterations", type=int, default=800)
  ap.add_argument("--num-envs", type=int, default=2048)
  ap.add_argument("--seed", type=int, default=74)
  a = ap.parse_args()
  a.out.mkdir(exist_ok=True, parents=True)
  torch.manual_seed(a.seed)
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = a.num_envs
  cfg.seed = a.seed
  rl = load_rl_cfg(TASK)
  student = a.stage == "student"
  teacher = None
  model = Adapter(student)
  if student:
    # Deployment confidence taper is applied after fitting the latent.
    assert isinstance(model.encoder, HistoryEncoder)
    model.encoder.attenuate = False
    if a.teacher is None:
      ap.error("student requires --teacher")
    teacher = load_model(a.teacher).requires_grad_(False).cuda()
    model.mlp.load_state_dict(teacher.mlp.state_dict())
    model.obs_mean.copy_(teacher.obs_mean)
    model.obs_denom.copy_(teacher.obs_denom)
  else:
    model.warm_start()
  model.cuda()
  opt = torch.optim.Adam(model.encoder.parameters(), lr=0.002 if student else 0.004)
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=rl.clip_actions
  )
  act = env.unwrapped.action_manager.get_term("body_residual")
  assert isinstance(act, Unit00Sim2RealResidualPDAction)
  hist = torch.zeros(a.num_envs, HISTORY, device="cuda")
  state = env.get_observations()
  # Half synchronous, half with the original P7.3 sensor and transport DR.
  sync = a.num_envs // 2
  stats = []
  start = time.monotonic()
  peak = 0.0
  for i in range(1, a.iterations + 1):
    act.action_delay_substeps[:sync] = 0
    act.obs_delay_substeps[:sync] = 0
    actor, critic = state["actor"], state["critic"]
    assert isinstance(actor, torch.Tensor) and isinstance(critic, torch.Tensor)
    clean = critic[:, :370]
    obs = torch.cat((clean[:sync], actor[sync:]))
    p = critic[:, -PRIV:].clone()
    p[:sync, -2:] = 0
    z = model.latent(hist if student else p)
    if teacher is None:
      loss = teacher_loss(z, obs, clean, p)
      roll = z.detach()
    else:
      target = teacher.latent(p) * coverage(hist)
      err = (obs[:, 38:57] - obs[:, :19]) * model.inv_scale
      loss = ((z - target).square() * (1 + 10 * err.square().clamp(max=0.5))).mean()
      beta = max(0.0, 1.0 - 2 * i / a.iterations)
      roll = torch.where(
        torch.rand(a.num_envs, 1, device="cuda") < beta, target, z.detach()
      )
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
      model.encoder.parameters(), 5.0, error_if_nonfinite=True
    )
    opt.step()
    if i == a.iterations * 3 // 4:
      opt.param_groups[0]["lr"] = 0.001
    with torch.no_grad():
      actions = model.control(obs, roll)
      hist = torch.cat((hist[:, CHANNELS:], frame(obs)), dim=1)
      state, reward, done, _ = env.step(actions)
      hist.masked_fill_(done[:, None].bool(), 0.0)
      stats.append(
        torch.stack(
          [
            loss.detach(),
            reward.mean(),
            done.float().mean(),
            roll[:sync].mean(),
            roll[sync:].mean(),
            obs[:, 62:76].abs().amax() * 5,
          ]
        )
      )
    if i % 50 == 0 or i in (1, a.iterations):
      logs = torch.stack(stats)
      if not torch.isfinite(logs).all():
        raise FloatingPointError(i)
      peak = max(peak, float(logs[:, -1].max()))
      print(
        f"{a.stage} {i} elapsed={time.monotonic() - start:.1f}s loss/reward/done/g_sync/g_dr={logs.mean(0)[:-1].tolist()} peak_arm_ref={peak:.3f} vram={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
        flush=True,
      )
      stats = []
    if i % rl.save_interval == 0 or i == a.iterations:
      torch.save(
        dict(
          stage=a.stage,
          iteration=i,
          model=model.state_dict(),
          seed=a.seed,
          num_envs=a.num_envs,
        ),
        a.out / f"{a.stage}_{i}.pt",
      )
  env.close()


if __name__ == "__main__":
  main()
