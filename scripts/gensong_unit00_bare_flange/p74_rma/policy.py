"""One P7.3 residual MLP with a bounded, latent-conditioned error feedback path."""

import json
from pathlib import Path

import numpy as np
import torch
from rsl_rl.modules import EmpiricalNormalization
from torch import nn

from mjlab.tasks.gensong_unit00_tracking.mdp.actions import DEFAULT_RESIDUAL_SCALE

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "docs/benchmarks/unit00_p73/unit00_sim2real_p73_100hz_deploy.json"
ART = ROOT / "docs/benchmarks/unit00_p74"
HORIZON = 16
CHANNELS = 63
HISTORY = HORIZON * CHANNELS
PRIV = 64


def frame(obs: torch.Tensor) -> torch.Tensor:
  return torch.cat((obs[:, :19] - obs[:, 38:57], obs[:, 19:38], obs[:, 335:360]), 1)


class History:
  """Native mirror of the deployment ring. Read before pushing current sample."""

  def __init__(self) -> None:
    self.data = np.zeros((HORIZON, CHANNELS), np.float32)
    self.cursor = 0

  def reset(self) -> None:
    self.data.fill(0)
    self.cursor = 0

  def read(self) -> np.ndarray:
    return np.roll(self.data, -self.cursor, axis=0).reshape(1, HISTORY)

  def push(self, obs: np.ndarray) -> None:
    row = self.data[self.cursor]
    row[:19] = obs[:19] - obs[38:57]
    row[19:38] = obs[19:38]
    row[38:] = obs[335:360]
    self.cursor = (self.cursor + 1) % HORIZON


def coverage(hist: torch.Tensor) -> torch.Tensor:
  x = hist.reshape(-1, HORIZON, CHANNELS)
  return (x.abs().amax(dim=2) > 0).float().mean(1, keepdim=True)


class HistoryEncoder(nn.Module):
  """Pool temporal statistics, including high-frequency position error jitter."""

  scale: torch.Tensor
  attenuate: bool = True

  def __init__(self) -> None:
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(2 * CHANNELS + 19, 96),
      nn.ELU(),
      nn.Linear(96, 48),
      nn.ELU(),
      nn.Linear(48, 19),
    )
    self.register_buffer("scale", torch.tensor([120.0] * 19 + [2.0] * 19 + [1.0] * 25))

  def forward(self, h: torch.Tensor) -> torch.Tensor:
    x = h.reshape(-1, HORIZON, CHANNELS) * self.scale
    dx = x[:, 1:] - x[:, :-1]
    dd = dx[:, 1:, :19] - dx[:, :-1, :19]
    # Robust summaries prevent one saturated wrist or braking pulse from
    # dominating the estimate of common encoder jitter across all joints.
    jitter = dd.abs().clamp(max=0.08).mean(1) * 15.0
    pooled = x.clamp(-0.45, 0.45)
    features = torch.cat((pooled.mean(1), pooled.abs().mean(1), jitter), dim=-1)
    # Zero history gives exactly the P7.3 action. Fade in as the ring fills.
    gain = 5 * torch.sigmoid(self.net(features)) * coverage(h)
    if self.attenuate:
      # Confidence falls as many axes show simultaneous high-frequency
      # error. At the DR noise floor leave the frozen base in control.
      gain = gain * ((0.915 - jitter.mean(1, keepdim=True)) / 0.24).clamp(0.0, 1.0)
    return gain


class Adapter(nn.Module):
  obs_mean: torch.Tensor
  obs_denom: torch.Tensor
  inv_scale: torch.Tensor

  def __init__(self, student: bool = False) -> None:
    super().__init__()
    self.register_buffer("obs_mean", torch.zeros(370))
    self.register_buffer("obs_denom", torch.ones(370))
    self.register_buffer("inv_scale", 1 / torch.tensor(DEFAULT_RESIDUAL_SCALE))
    self.mlp = nn.Sequential(
      nn.Linear(370, 512),
      nn.ELU(),
      nn.Linear(512, 256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.ELU(),
      nn.Linear(128, 19),
    )
    self.mlp.requires_grad_(False)
    if student:
      self.encoder = HistoryEncoder()
    else:
      head = nn.Linear(48, 19)
      nn.init.zeros_(head.weight)
      nn.init.zeros_(head.bias)
      self.encoder = nn.Sequential(nn.Linear(PRIV, 48), nn.ELU(), head)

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

  def latent(self, context: torch.Tensor) -> torch.Tensor:
    if isinstance(self.encoder, HistoryEncoder):
      return self.encoder(context)
    return 5 * torch.tanh(self.encoder(context))

  def control(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    raw = self.mlp((obs - self.obs_mean) / self.obs_denom)
    error = obs[:, 38:57] - obs[:, :19]
    return (raw.clamp(-2.0, 2.0) + (z * error * self.inv_scale).clamp(-0.7, 0.7)).clamp(
      -2.0, 2.0
    )

  def forward(self, obs: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    return self.control(obs, self.latent(context))


def load_model(path: Path) -> Adapter:
  ckpt = torch.load(path, map_location="cpu", weights_only=True)
  model = Adapter(ckpt["stage"] == "student")
  model.load_state_dict(ckpt["model"])
  return model.eval()
