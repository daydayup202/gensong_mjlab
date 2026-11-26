"""Exact left-right mirror symmetry augmentation for Gensong Omni (25 DoF + 91D scan + 4 modes).

All joint mirror signs were verified directly from gs.xml MuJoCo world axes:
  - joint_head: -1
  - joint_waist1, joint_waist2: -1, -1
  - joint_left_arm_1..5 <-> joint_right_arm_1..5: (-1, -1, -1, +1, -1)
  - joint_left_leg_1..5 <-> joint_right_leg_1..5: (-1, -1, -1, -1, -1)
  - joint_left_wheel_1/2 <-> joint_right_wheel_1/2: (-1, -1)
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

# ---------------------------------------------------------------------------
# Joint index mappings
# ---------------------------------------------------------------------------
# GENSONG_OMNI_POS_JOINTS (23):
#   0: head
#   1: waist1, 2: waist2
#   3..7: left_arm_1..5
#   8..12: right_arm_1..5
#   13..17: left_leg_1..5
#   18..22: right_leg_1..5
_POS23_PERM = (
  0,
  1, 2,
  8, 9, 10, 11, 12,
  3, 4, 5, 6, 7,
  18, 19, 20, 21, 22,
  13, 14, 15, 16, 17,
)
_POS23_SIGN = (
  -1.0,
  -1.0, -1.0,
  -1.0, -1.0, -1.0, 1.0, -1.0,
  -1.0, -1.0, -1.0, 1.0, -1.0,
  -1.0, -1.0, -1.0, -1.0, -1.0,
  -1.0, -1.0, -1.0, -1.0, -1.0,
)

# GENSONG_OMNI_VEL_JOINTS & Action (25) = POS23 + (left_wheel_1, right_wheel_1):
_ACT25_PERM = _POS23_PERM + (24, 23)
_ACT25_SIGN = _POS23_SIGN + (-1.0, -1.0)

# Critic full 27-joint MuJoCo order (robot.joint_names):
#   0: head
#   1..5: left_arm_1..5, 6..10: right_arm_1..5
#   11: waist1, 12: waist2
#   13..19: left_leg_1..4, left_w1, left_leg_5, left_w2
#   20..26: right_leg_1..4, right_w1, right_leg_5, right_w2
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

# Commands (9): [vx, vy, wz, m_4w, m_2w, m_1w_l, m_1w_r, h_cmd, stair_override]
_CMD9_PERM = (0, 1, 2, 3, 4, 6, 5, 7, 8)
_CMD9_SIGN = (1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)

# 4-wheel order: (w1_L, w1_R, w2_L, w2_R) -> (w1_R, w1_L, w2_R, w2_L)
_WHEEL4_PERM = (1, 0, 3, 2)

# Grid shape for 91D height_scan (Ny=7, Nx=13)
_SCAN_NY = 7
_SCAN_NX = 13

# Actor single-frame dim = 3 + 3 + 23 + 25 + 25 = 79
ACTOR_FRAME_DIM = 79
HISTORY_LEN = 5
PERCEPTION_DIM = 94  # 1 (stair_regime) + 2 (sin, cos) + 91 (7x13 height_scan)
COMMANDS_DIM = 9

_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}


def _tables(device: torch.device) -> dict[str, torch.Tensor]:
  t = _CACHE.get(device)
  if t is None:
    t = {
      "lin3": torch.tensor([1.0, -1.0, 1.0], device=device),
      "ang3": torch.tensor([-1.0, 1.0, -1.0], device=device),
      "pos23_perm": torch.tensor(_POS23_PERM, dtype=torch.long, device=device),
      "pos23_sign": torch.tensor(_POS23_SIGN, dtype=torch.float32, device=device),
      "act25_perm": torch.tensor(_ACT25_PERM, dtype=torch.long, device=device),
      "act25_sign": torch.tensor(_ACT25_SIGN, dtype=torch.float32, device=device),
      "c27_perm": torch.tensor(_CRITIC27_PERM, dtype=torch.long, device=device),
      "c27_sign": torch.tensor(_CRITIC27_SIGN, dtype=torch.float32, device=device),
      "cmd9_perm": torch.tensor(_CMD9_PERM, dtype=torch.long, device=device),
      "cmd9_sign": torch.tensor(_CMD9_SIGN, dtype=torch.float32, device=device),
      "w4_perm": torch.tensor(_WHEEL4_PERM, dtype=torch.long, device=device),
      "phase2_sign": torch.tensor([-1.0, 1.0], device=device),  # sin(phi) swaps L/R!
    }
    _CACHE[device] = t
  return t


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
  t = _tables(actions.device)
  return actions[..., t["act25_perm"]] * t["act25_sign"]


def mirror_actor(x: torch.Tensor) -> torch.Tensor:
  # [base_ang_vel(3), proj_gravity(3), joint_pos(23), joint_vel(25), last_action(25)]
  t = _tables(x.device)
  return torch.cat(
    [
      x[..., 0:3] * t["ang3"],
      x[..., 3:6] * t["lin3"],
      x[..., 6:29][..., t["pos23_perm"]] * t["pos23_sign"],
      x[..., 29:54][..., t["act25_perm"]] * t["act25_sign"],
      x[..., 54:79][..., t["act25_perm"]] * t["act25_sign"],
    ],
    dim=-1,
  )


def mirror_obs_history(x: torch.Tensor, history_len: int = HISTORY_LEN) -> torch.Tensor:
  # Term-major flattened history: H*3, H*3, H*23, H*25, H*25
  t = _tables(x.device)
  lead = x.shape[:-1]
  h = history_len
  i0 = 0
  i1 = i0 + h * 3
  i2 = i1 + h * 3
  i3 = i2 + h * 23
  i4 = i3 + h * 25
  i5 = i4 + h * 25
  ang = (x[..., i0:i1].reshape(*lead, h, 3) * t["ang3"]).reshape(*lead, h * 3)
  grav = (x[..., i1:i2].reshape(*lead, h, 3) * t["lin3"]).reshape(*lead, h * 3)
  jpos = (
    x[..., i2:i3].reshape(*lead, h, 23)[..., t["pos23_perm"]] * t["pos23_sign"]
  ).reshape(*lead, h * 23)
  jvel = (
    x[..., i3:i4].reshape(*lead, h, 25)[..., t["act25_perm"]] * t["act25_sign"]
  ).reshape(*lead, h * 25)
  lact = (
    x[..., i4:i5].reshape(*lead, h, 25)[..., t["act25_perm"]] * t["act25_sign"]
  ).reshape(*lead, h * 25)
  return torch.cat([ang, grav, jpos, jvel, lact], dim=-1)


def _mirror_height_scan(scan: torch.Tensor) -> torch.Tensor:
  lead = scan.shape[:-1]
  grid = scan.reshape(*lead, _SCAN_NY, _SCAN_NX)
  return torch.flip(grid, dims=(-2,)).reshape(*lead, _SCAN_NY * _SCAN_NX)


def mirror_perception(x: torch.Tensor) -> torch.Tensor:
  # [stair_regime(1), gait_phase(2), height_scan(91)]
  t = _tables(x.device)
  return torch.cat(
    [
      x[..., 0:1],
      x[..., 1:3] * t["phase2_sign"],
      _mirror_height_scan(x[..., 3:94]),
    ],
    dim=-1,
  )


def mirror_commands(x: torch.Tensor) -> torch.Tensor:
  # [vx, vy, wz, m_4w, m_2w, m_1w_l, m_1w_r, h_cmd, stair_override]
  t = _tables(x.device)
  return x[..., t["cmd9_perm"]] * t["cmd9_sign"]


def mirror_critic(x: torch.Tensor) -> torch.Tensor:
  # critic layout (205D):
  #   base_lin_vel(3):    0..3
  #   base_ang_vel(3):    3..6
  #   proj_gravity(3):    6..9
  #   joint_pos(27):      9..36
  #   joint_vel(27):      36..63
  #   last_action(25):    63..88
  #   stair_regime(1):    88..89
  #   gait_phase(2):      89..91
  #   height_scan(91):    91..182
  #   wheel_clearance(4): 182..186
  #   wheel_contacts(4):  186..190
  #   wheel_pos_b(12):    190..202
  #   com_rel_wheels(3):  202..205
  t = _tables(x.device)
  lead = x.shape[:-1]
  wpos = x[..., 190:202].reshape(*lead, 4, 3)[..., t["w4_perm"], :] * t["lin3"]
  return torch.cat(
    [
      x[..., 0:3] * t["lin3"],
      x[..., 3:6] * t["ang3"],
      x[..., 6:9] * t["lin3"],
      x[..., 9:36][..., t["c27_perm"]] * t["c27_sign"],
      x[..., 36:63][..., t["c27_perm"]] * t["c27_sign"],
      x[..., 63:88][..., t["act25_perm"]] * t["act25_sign"],
      x[..., 88:89],
      x[..., 89:91] * t["phase2_sign"],
      _mirror_height_scan(x[..., 91:182]),
      x[..., 182:186][..., t["w4_perm"]],
      x[..., 186:190][..., t["w4_perm"]],
      wpos.reshape(*lead, 12),
      x[..., 202:205] * t["lin3"],
    ],
    dim=-1,
  )


def mirror_obs_td(obs: TensorDict) -> TensorDict:
  mirrored: dict[str, torch.Tensor] = {}
  for key in obs.keys():
    k = str(key)
    val = obs[key]
    assert isinstance(val, torch.Tensor)
    if k == "actor":
      mirrored[k] = mirror_actor(val)
    elif k == "obsHistory":
      mirrored[k] = mirror_obs_history(val)
    elif k == "perception":
      mirrored[k] = mirror_perception(val)
    elif k == "commands":
      mirrored[k] = mirror_commands(val)
    elif k == "critic":
      mirrored[k] = mirror_critic(val)
    else:
      mirrored[k] = val.clone()
  return TensorDict(mirrored, batch_size=obs.batch_size, device=obs.device)  # type: ignore[arg-type]


def gensong_omni_symmetry_augmentation(
  env,
  obs: TensorDict | None = None,
  actions: torch.Tensor | None = None,
):
  """RSL-RL data_augmentation_func returning [orig; left-right mirrored]."""
  del env
  obs_aug = None
  if obs is not None:
    mir = mirror_obs_td(obs)
    obs_aug = torch.cat([obs, mir], dim=0)  # type: ignore[call-overload]
  act_aug = None
  if actions is not None:
    act_aug = torch.cat([actions, mirror_actions(actions)], dim=0)
  return obs_aug, act_aug
