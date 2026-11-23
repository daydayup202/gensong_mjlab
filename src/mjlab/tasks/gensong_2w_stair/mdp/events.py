"""Event terms for Gensong 2W multi-terrain & stair climbing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def push_robot_velocity(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  velocity_range: dict[str, tuple[float, float]],
) -> None:
  """Apply random planar linear-velocity impulse perturbations for robustness."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  robot = env.scene["robot"]
  vel = robot.data.root_link_vel_w[env_ids].clone()
  for axis_idx, key in ((0, "x"), (1, "y"), (5, "yaw")):
    if key in velocity_range:
      lo, hi = velocity_range[key]
      vel[:, axis_idx] += lo + torch.rand(len(env_ids), device=env.device) * (hi - lo)
  robot.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
