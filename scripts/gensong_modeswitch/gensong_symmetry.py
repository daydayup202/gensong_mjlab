"""Exact left-right mirror symmetry augmentation for Gensong EasyWheel ModeSwitch."""
from __future__ import annotations

from tensordict import TensorDict
import torch

# Verified against MuJoCo joint world axes & perturbation kinematics:
# All 5 leg joints (leg_1..5) and rear drive wheels (wheel_1) have exact mirror sign = -1.
_LEG10_PERM = (5, 6, 7, 8, 9, 0, 1, 2, 3, 4)
_VEL12_PERM = (6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5)
_ACT12_PERM = (5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 11, 10)

# Critic 27-joint order (robot.joint_names):
# 0: head (yaw -> -1)
# 1..5: left_arm_1..5 <-> 6..10: right_arm_1..5 (signs: -1, -1, -1, +1, -1)
# 11: waist1 (yaw -> -1), 12: waist2 (roll -> -1)
# 13..19: left_leg_1..4, left_w1, left_leg_5, left_w2 <-> 20..26: right_... (all -1)
_CRITIC27_PERM = (
  0,
  6, 7, 8, 9, 10,
  1, 2, 3, 4, 5,
  11, 12,
  20, 21, 22, 23, 24, 25, 26,
  13, 14, 15, 16, 17, 18, 19,
)
_CRITIC27_SIGN = (
  -1.0,
  -1.0, -1.0, -1.0, 1.0, -1.0,
  -1.0, -1.0, -1.0, 1.0, -1.0,
  -1.0, -1.0,
  -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
  -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
)

_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}


def _tables(device: torch.device) -> dict[str, torch.Tensor]:
  t = _CACHE.get(device)
  if t is None:
    t = {
      'lin3': torch.tensor([1.0, -1.0, 1.0], device=device),
      'ang3': torch.tensor([-1.0, 1.0, -1.0], device=device),
      'cmd4': torch.tensor([1.0, -1.0, -1.0, 1.0], device=device),
      'leg10_perm': torch.tensor(_LEG10_PERM, dtype=torch.long, device=device),
      'vel12_perm': torch.tensor(_VEL12_PERM, dtype=torch.long, device=device),
      'act12_perm': torch.tensor(_ACT12_PERM, dtype=torch.long, device=device),
      'c27_perm': torch.tensor(_CRITIC27_PERM, dtype=torch.long, device=device),
      'c27_sign': torch.tensor(_CRITIC27_SIGN, dtype=torch.float32, device=device),
    }
    _CACHE[device] = t
  return t


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
  t = _tables(actions.device)
  return -actions[..., t['act12_perm']]


def mirror_actor(x: torch.Tensor) -> torch.Tensor:
  # actor (40): base_ang_vel(3), proj_gravity(3), joint_pos(10), joint_vel(12), last_action(12)
  t = _tables(x.device)
  return torch.cat(
    [
      x[..., 0:3] * t['ang3'],
      x[..., 3:6] * t['lin3'],
      -x[..., 6:16][..., t['leg10_perm']],
      -x[..., 16:28][..., t['vel12_perm']],
      -x[..., 28:40][..., t['act12_perm']],
    ],
    dim=-1,
  )


def mirror_obs_history(x: torch.Tensor) -> torch.Tensor:
  # obsHistory (400), term-major: 10x3, 10x3, 10x10, 10x12, 10x12
  t = _tables(x.device)
  lead = x.shape[:-1]
  ang = (x[..., 0:30].reshape(*lead, 10, 3) * t['ang3']).reshape(*lead, 30)
  grav = (x[..., 30:60].reshape(*lead, 10, 3) * t['lin3']).reshape(*lead, 30)
  jpos = (-x[..., 60:160].reshape(*lead, 10, 10)[..., t['leg10_perm']]).reshape(*lead, 100)
  jvel = (-x[..., 160:280].reshape(*lead, 10, 12)[..., t['vel12_perm']]).reshape(*lead, 120)
  lact = (-x[..., 280:400].reshape(*lead, 10, 12)[..., t['act12_perm']]).reshape(*lead, 120)
  return torch.cat([ang, grav, jpos, jvel, lact], dim=-1)


def mirror_critic(x: torch.Tensor) -> torch.Tensor:
  # critic (75): base_lin_vel(3), base_ang_vel(3), proj_gravity(3), joint_pos(27), joint_vel(27), last_action(12)
  t = _tables(x.device)
  return torch.cat(
    [
      x[..., 0:3] * t['lin3'],
      x[..., 3:6] * t['ang3'],
      x[..., 6:9] * t['lin3'],
      x[..., 9:36][..., t['c27_perm']] * t['c27_sign'],
      x[..., 36:63][..., t['c27_perm']] * t['c27_sign'],
      -x[..., 63:75][..., t['act12_perm']],
    ],
    dim=-1,
  )


def mirror_commands(x: torch.Tensor) -> torch.Tensor:
  # commands (4): vx, vy, wz, wheel_mode
  t = _tables(x.device)
  return x * t['cmd4']


def mirror_obs_td(obs: TensorDict) -> TensorDict:
  mirrored = {}
  for key in obs.keys():
    val = obs[key]
    if key == 'actor':
      mirrored[key] = mirror_actor(val)
    elif key == 'obsHistory':
      mirrored[key] = mirror_obs_history(val)
    elif key == 'critic':
      mirrored[key] = mirror_critic(val)
    elif key == 'commands':
      mirrored[key] = mirror_commands(val)
    else:
      mirrored[key] = val.clone()
  return TensorDict(mirrored, batch_size=obs.batch_size, device=obs.device)


def _permute_actor(x: torch.Tensor) -> torch.Tensor:
  t = _tables(x.device)
  return torch.cat(
    [
      x[..., 0:3],
      x[..., 3:6],
      x[..., 6:16][..., t['leg10_perm']],
      x[..., 16:28][..., t['vel12_perm']],
      x[..., 28:40][..., t['act12_perm']],
    ],
    dim=-1,
  )


def _permute_obs_history(x: torch.Tensor) -> torch.Tensor:
  t = _tables(x.device)
  lead = x.shape[:-1]
  ang = x[..., 0:30]
  grav = x[..., 30:60]
  jpos = x[..., 60:160].reshape(*lead, 10, 10)[..., t['leg10_perm']].reshape(*lead, 100)
  jvel = x[..., 160:280].reshape(*lead, 10, 12)[..., t['vel12_perm']].reshape(*lead, 120)
  lact = x[..., 280:400].reshape(*lead, 10, 12)[..., t['act12_perm']].reshape(*lead, 120)
  return torch.cat([ang, grav, jpos, jvel, lact], dim=-1)


def _permute_critic(x: torch.Tensor) -> torch.Tensor:
  t = _tables(x.device)
  return torch.cat(
    [
      x[..., 0:3],
      x[..., 3:6],
      x[..., 6:9],
      x[..., 9:36][..., t['c27_perm']],
      x[..., 36:63][..., t['c27_perm']],
      x[..., 63:75][..., t['act12_perm']],
    ],
    dim=-1,
  )


def _symmetrize_norm_module(norm, mirror_fn, permute_fn) -> None:
  if not hasattr(norm, '_mean') or not hasattr(norm, '_var') or not hasattr(norm, '_std'):
    return
  with torch.no_grad():
    mu = norm._mean
    var = norm._var
    mu_sym = 0.5 * (mu + mirror_fn(mu))
    ex2 = var + mu.square()
    ex2_sym = 0.5 * (ex2 + permute_fn(ex2))
    var_sym = (ex2_sym - mu_sym.square()).clamp_min(1e-8)
    norm._mean.copy_(mu_sym)
    norm._var.copy_(var_sym)
    norm._std.copy_(var_sym.sqrt())


def symmetrize_normalizers(actor, critic) -> None:
  """Symmetrize loaded actor (444) and critic (79) obs_normalizers as exact 50/50 mirror mixtures."""
  def mirror_actor_cat(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([mirror_actor(x[..., :40]), mirror_obs_history(x[..., 40:440]), mirror_commands(x[..., 440:444])], dim=-1)

  def permute_actor_cat(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([_permute_actor(x[..., :40]), _permute_obs_history(x[..., 40:440]), x[..., 440:444]], dim=-1)

  def mirror_critic_cat(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([mirror_critic(x[..., :75]), mirror_commands(x[..., 75:79])], dim=-1)

  def permute_critic_cat(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([_permute_critic(x[..., :75]), x[..., 75:79]], dim=-1)

  _symmetrize_norm_module(actor.obs_normalizer, mirror_actor_cat, permute_actor_cat)
  _symmetrize_norm_module(critic.obs_normalizer, mirror_critic_cat, permute_critic_cat)


def gensong_symmetry_augmentation(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
  """RSL-RL data_augmentation_func returning [orig; left-right mirrored]."""
  del env
  obs_aug = None
  if obs is not None:
    obs_mir = mirror_obs_td(obs)
    obs_aug = torch.cat([obs, obs_mir], dim=0)
  act_aug = None
  if actions is not None:
    act_mir = mirror_actions(actions)
    act_aug = torch.cat([actions, act_mir], dim=0)
  return obs_aug, act_aug

