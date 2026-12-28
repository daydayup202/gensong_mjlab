"""Unit-01 P7.3 frozen trunk with the shared P7.4 history and feedback ABI."""

import json
from pathlib import Path

import torch
from rsl_rl.modules import EmpiricalNormalization
from scripts.gensong_unit00_bare_flange.p74_rma import policy as shared

CHANNELS, HISTORY, HORIZON, PRIV = (
  shared.CHANNELS,
  shared.HISTORY,
  shared.HORIZON,
  shared.PRIV,
)
History, HistoryEncoder = shared.History, shared.HistoryEncoder
coverage, frame = shared.coverage, shared.frame

ROOT = Path(__file__).resolve().parents[3]
V1 = (
  ROOT
  / "docs/benchmarks/unit01_p73_workspace_payload/unit01_sim2real_p73_100hz_deploy.json"
)
ART = ROOT / "docs/benchmarks/unit01_p74_rma"


class Adapter(shared.Adapter):
  def forward(self, obs: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    z = self.latent(context)
    if isinstance(self.encoder, HistoryEncoder):
      # With both shoulders yawing inward, extra tracking stiffness can
      # oppose the base actor's contact response. Fade to P7.3 before the
      # neutral-arm gripper touch onset (~0.45 rad on each side).
      inward = torch.minimum(obs[:, 45:46], -obs[:, 52:53])
      z = z * ((0.35 - inward) / 0.15).clamp(0.0, 1.0)
      # A delayed servo can oscillate on only a few axes, below the
      # broadband noise threshold. Use uncapped second differences too.
      err = context.reshape(-1, HORIZON, CHANNELS)[:, :, :19]
      dx = err[:, 1:] - err[:, :-1]
      ripple = (dx[:, 1:] - dx[:, :-1]).abs().mean((1, 2))
      z = z * ((0.00012 - ripple[:, None]) / 0.00008).clamp(0.0, 1.0)
    return self.control(obs, z)

  @torch.no_grad()
  def warm_start(self) -> None:
    ckpt = ROOT / json.loads(V1.read_text())["checkpoint_path"]
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    norm = EmpiricalNormalization(370)
    norm.load_state_dict(
      {
        k.removeprefix("obs_normalizer."): v
        for k, v in sd.items()
        if k.startswith("obs_normalizer.")
      }
    )
    self.obs_mean.copy_(norm.mean)
    self.obs_denom.copy_(norm.std + norm.eps)
    self.mlp.load_state_dict(
      {k.removeprefix("mlp."): v for k, v in sd.items() if k.startswith("mlp.")}
    )


def load_model(path: Path) -> Adapter:
  ckpt = torch.load(path, map_location="cpu", weights_only=True)
  model = Adapter(ckpt["stage"] == "student")
  model.load_state_dict(ckpt["model"])
  return model.eval()
