"""Reset and mode-aware external disturbance events for Gensong Omni."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch

from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_OMNI_1W_HEIGHT_NOMINAL,
  GENSONG_OMNI_2W_HEIGHT_RANGE,
  GENSONG_OMNI_2W_STAIR_HEIGHT_RANGE,
  GENSONG_OMNI_4W_HEIGHT_RANGE,
  GENSONG_OMNI_POS_JOINTS,
)
from mjlab.entity import Entity
from mjlab.tasks.gensong_omni.mdp.actions import compute_omni_reference_joint_pos
from mjlab.tasks.gensong_omni.mdp.commands import (
  MODE_1W_L,
  MODE_1W_R,
  MODE_2W,
  MODE_4W,
  _terrain_is_flat_mask,
  _terrain_is_stair_mask,
  clamp_height_for_mode,
  nominal_height_for_mode,
  peek_omni_reset_override,
  set_omni_reset_override,
)
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass
class _OmniEventState:
  pos_joint_ids: list[int] | None = None
  wrench_body_ids: list[int] | None = None
  push_rem: torch.Tensor | None = None
  push_cd: torch.Tensor | None = None


_STATES: WeakKeyDictionary[ManagerBasedRlEnv, _OmniEventState] = WeakKeyDictionary()


def _get_state(env: ManagerBasedRlEnv) -> _OmniEventState:
  st = _STATES.get(env)
  if st is None:
    st = _OmniEventState()
    _STATES[env] = st
  return st


def _heading_yaw(quat: torch.Tensor) -> torch.Tensor:
  w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
  return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def reset_omni_state(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  flat_mode_probs: tuple[float, float, float, float] = (0.32, 0.38, 0.15, 0.15),
  nonflat_mode_probs: tuple[float, float, float, float] = (0.48, 0.52, 0.0, 0.0),
  nominal_height_prob: float = 0.45,
  xy_noise: float = 0.30,
  joint_noise: float = 0.03,
  vel_noise_xy: float = 0.12,
  ang_vel_noise: float = 0.10,
) -> None:
  """Spawn each reset env cleanly into its sampled (4W / 2W / 1W-L / 1W-R, height) pose."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return

  dev = env.device
  n = len(env_ids)
  robot: Entity = env.scene["robot"]
  st = _get_state(env)

  # Clear any active external wrench on reset envs.
  if st.wrench_body_ids is not None:
    zeros = torch.zeros((n, len(st.wrench_body_ids), 3), device=dev)
    robot.write_external_wrench_to_sim(
      zeros, zeros, env_ids=env_ids, body_ids=st.wrench_body_ids
    )
  if st.push_rem is not None and st.push_cd is not None:
    st.push_rem[env_ids] = 0.0
    st.push_cd[env_ids] = 2.0 + torch.rand(n, device=dev) * 3.0

  # Sample initial mode respecting terrain patch type.
  stair_mask = _terrain_is_stair_mask(env, env_ids)
  flat_mask = _terrain_is_flat_mask(env, env_ids)

  p_flat = torch.tensor(flat_mode_probs, device=dev, dtype=torch.float32)
  p_flat = p_flat / p_flat.sum().clamp_min(1.0e-6)
  p_nonflat = torch.tensor(nonflat_mode_probs, device=dev, dtype=torch.float32)
  p_nonflat = p_nonflat / p_nonflat.sum().clamp_min(1.0e-6)

  m_flat = torch.multinomial(p_flat, n, replacement=True)
  m_nonflat = torch.multinomial(p_nonflat, n, replacement=True)
  mode_idx = torch.where(flat_mask, m_flat, m_nonflat)
  mode_idx = torch.where(stair_mask, torch.full_like(mode_idx, MODE_2W), mode_idx)

  # Sample initial height matching mode.
  u = torch.rand(n, device=dev)
  nom_mask = torch.rand(n, device=dev) < nominal_height_prob
  h_4w = GENSONG_OMNI_4W_HEIGHT_RANGE[0] + u * (
    GENSONG_OMNI_4W_HEIGHT_RANGE[1] - GENSONG_OMNI_4W_HEIGHT_RANGE[0]
  )
  h_2w = GENSONG_OMNI_2W_HEIGHT_RANGE[0] + u * (
    GENSONG_OMNI_2W_HEIGHT_RANGE[1] - GENSONG_OMNI_2W_HEIGHT_RANGE[0]
  )
  h_stair = GENSONG_OMNI_2W_STAIR_HEIGHT_RANGE[0] + u * (
    GENSONG_OMNI_2W_STAIR_HEIGHT_RANGE[1] - GENSONG_OMNI_2W_STAIR_HEIGHT_RANGE[0]
  )
  h_1w = torch.full((n,), GENSONG_OMNI_1W_HEIGHT_NOMINAL, device=dev)
  height = torch.where(mode_idx == MODE_4W, h_4w, h_2w)
  height = torch.where((mode_idx == MODE_2W) & stair_mask, h_stair, height)
  height = torch.where((mode_idx == MODE_1W_L) | (mode_idx == MODE_1W_R), h_1w, height)
  height = torch.where(nom_mask, nominal_height_for_mode(mode_idx), height)
  height = clamp_height_for_mode(mode_idx, height, stair_mask=stair_mask)

  # Honor externally injected reset overrides (e.g. deterministic evaluation).
  hs = peek_omni_reset_override(env)
  if hs is not None:
    use_ext = hs.valid[env_ids]
    mode_idx = torch.where(use_ext, hs.mode[env_ids], mode_idx)
    height = torch.where(use_ext, hs.height[env_ids], height)
  set_omni_reset_override(env, env_ids, mode_idx, height)

  # Build 6D mode vector for kinematic reference lookup.
  mode_vec = torch.zeros((n, 6), device=dev, dtype=torch.float32)
  mode_vec.scatter_(1, mode_idx.unsqueeze(1), 1.0)
  mode_vec[:, 4] = height

  q_ref_23 = compute_omni_reference_joint_pos(GENSONG_OMNI_POS_JOINTS, mode_vec, dev)
  if st.pos_joint_ids is None:
    st.pos_joint_ids, _ = robot.find_joints(
      GENSONG_OMNI_POS_JOINTS, preserve_order=True
    )

  q_full = robot.data.default_joint_pos[env_ids].clone()
  q_full[:, st.pos_joint_ids] = q_ref_23
  # Add tiny joint perturbation (smaller for 1W so initial CoM alignment is clean).
  is_1w = ((mode_idx == MODE_1W_L) | (mode_idx == MODE_1W_R)).float().unsqueeze(1)
  j_noise_scale = joint_noise * (1.0 - 0.65 * is_1w)
  q_full[:, st.pos_joint_ids] += (
    (torch.rand((n, len(GENSONG_OMNI_POS_JOINTS)), device=dev) * 2.0 - 1.0)
    * j_noise_scale
  )
  limits = robot.data.soft_joint_pos_limits[env_ids]
  q_full = torch.clamp(q_full, limits[..., 0], limits[..., 1])

  qd_full = torch.zeros_like(q_full)
  robot.write_joint_state_to_sim(q_full, qd_full, env_ids=env_ids)

  # Build root state at exact target height + 1.5 cm clearance above env_origin Z.
  root = robot.data.default_root_state[env_ids].clone()
  root[:, :3] = env.scene.env_origins[env_ids].clone()
  root[:, 0] += (torch.rand(n, device=dev) * 2.0 - 1.0) * xy_noise
  root[:, 1] += (torch.rand(n, device=dev) * 2.0 - 1.0) * xy_noise
  root[:, 2] += height + 0.015

  tilt_scale = 0.025 * (1.0 - 0.7 * is_1w.squeeze(1))
  roll = (torch.rand(n, device=dev) * 2.0 - 1.0) * tilt_scale
  pitch = (torch.rand(n, device=dev) * 2.0 - 1.0) * tilt_scale
  yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
  # On flat terrain columns (100m long along X), align 80% of driving spawns roughly along +-X
  # so high-speed 3 m/s sprint episodes enjoy long uninterrupted straight runways.
  align_flat = flat_mask & (is_1w.squeeze(1) < 0.5) & (torch.rand(n, device=dev) < 0.80)
  if align_flat.any():
    n_af = int(align_flat.sum().item())
    base_dir = torch.where(
      torch.rand(n_af, device=dev) < 0.5,
      torch.zeros(n_af, device=dev),
      torch.full((n_af,), math.pi, device=dev),
    )
    yaw_af = base_dir + (torch.rand(n_af, device=dev) * 2.0 - 1.0) * math.radians(16.0)
    yaw = yaw.clone()
    yaw[align_flat] = yaw_af
  root[:, 3:7] = quat_mul(
    quat_from_euler_xyz(roll, pitch, yaw),
    torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(n, -1),
  )

  vel_scale = 1.0 - 0.8 * is_1w.squeeze(1)
  root[:, 7] = (torch.rand(n, device=dev) * 2.0 - 1.0) * vel_noise_xy * vel_scale
  root[:, 8] = (torch.rand(n, device=dev) * 2.0 - 1.0) * (0.6 * vel_noise_xy) * vel_scale
  root[:, 9] = 0.0
  root[:, 10] = (torch.rand(n, device=dev) * 2.0 - 1.0) * ang_vel_noise * vel_scale
  root[:, 11] = (torch.rand(n, device=dev) * 2.0 - 1.0) * ang_vel_noise * vel_scale
  root[:, 12] = (torch.rand(n, device=dev) * 2.0 - 1.0) * ang_vel_noise * vel_scale
  robot.write_root_state_to_sim(root, env_ids=env_ids)


def omni_disturbance_push(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  wrench_prob: float = 0.55,
  force_4w: tuple[float, float] = (90.0, 220.0),
  force_2w: tuple[float, float] = (80.0, 240.0),
  force_1w: tuple[float, float] = (20.0, 65.0),
  dur_range: tuple[float, float] = (0.20, 0.36),
  vel_dv_x: float = 0.50,
  vel_dv_y: float = 0.30,
  vel_dw_yaw: float = 0.35,
  cooldown_range: tuple[float, float] = (3.5, 7.0),
  mode_command_name: str = "omni_mode",
) -> None:
  """Mode-aware external wrench & velocity impulse perturbations (step event)."""
  del env_ids
  dev = env.device
  robot: Entity = env.scene["robot"]
  st = _get_state(env)
  if st.wrench_body_ids is None or st.push_rem is None or st.push_cd is None:
    st.wrench_body_ids, _ = robot.find_bodies(("body",))
    st.push_rem = torch.zeros(env.num_envs, device=dev)
    st.push_cd = cooldown_range[0] + torch.rand(env.num_envs, device=dev) * (
      cooldown_range[1] - cooldown_range[0]
    )

  body_ids = st.wrench_body_ids
  was_active = st.push_rem > 0.0
  st.push_rem = (st.push_rem - env.step_dt).clamp_min(0.0)
  just_finished = was_active & (st.push_rem <= 0.0)
  if just_finished.any():
    fin_ids = just_finished.nonzero(as_tuple=False).squeeze(-1)
    zeros = torch.zeros((len(fin_ids), len(body_ids), 3), device=dev)
    robot.write_external_wrench_to_sim(
      zeros, zeros, env_ids=fin_ids, body_ids=body_ids
    )

  idle = st.push_rem <= 0.0
  st.push_cd[idle] -= env.step_dt
  trigger = idle & (st.push_cd <= 0.0) & (env.episode_length_buf > 35)
  ids = trigger.nonzero(as_tuple=False).squeeze(-1)
  if len(ids) == 0:
    return

  mode_all = env.command_manager.get_command(mode_command_name)
  assert mode_all is not None
  mode_cmd = mode_all[ids]
  is_4w = mode_cmd[:, 0] > 0.5
  is_1w = (mode_cmd[:, 2] + mode_cmd[:, 3]) > 0.5

  n = len(ids)
  is_wrench = torch.rand(n, device=dev) < wrench_prob
  w_ids = ids[is_wrench]
  v_ids = ids[~is_wrench]

  if len(w_ids) > 0:
    nw = len(w_ids)
    w_is_4w = is_4w[is_wrench]
    w_is_1w = is_1w[is_wrench]
    u = torch.rand(nw, device=dev)
    f4 = force_4w[0] + u * (force_4w[1] - force_4w[0])
    f2 = force_2w[0] + u * (force_2w[1] - force_2w[0])
    f1 = force_1w[0] + u * (force_1w[1] - force_1w[0])
    f_mag = torch.where(w_is_4w, f4, torch.where(w_is_1w, f1, f2))
    ang = torch.rand(nw, device=dev) * (2.0 * math.pi)
    dur = dur_range[0] + torch.rand(nw, device=dev) * (dur_range[1] - dur_range[0])

    forces = torch.zeros((nw, len(body_ids), 3), device=dev)
    forces[:, 0, 0] = f_mag * torch.cos(ang)
    forces[:, 0, 1] = f_mag * torch.sin(ang)
    torques = torch.zeros((nw, len(body_ids), 3), device=dev)
    robot.write_external_wrench_to_sim(forces, torques, env_ids=w_ids, body_ids=body_ids)
    st.push_rem[w_ids] = dur
    st.push_cd[w_ids] = cooldown_range[0] + torch.rand(nw, device=dev) * (
      cooldown_range[1] - cooldown_range[0]
    )

  if len(v_ids) > 0:
    nv = len(v_ids)
    v_is_1w = is_1w[~is_wrench].float()
    v_scale = 1.0 - 0.75 * v_is_1w
    vel_w = robot.data.root_link_vel_w[v_ids].clone()
    yaw = _heading_yaw(robot.data.root_link_quat_w[v_ids])
    dv_bx = (torch.rand(nv, device=dev) * 2.0 - 1.0) * vel_dv_x * v_scale
    dv_by = (torch.rand(nv, device=dev) * 2.0 - 1.0) * vel_dv_y * v_scale
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    vel_w[:, 0] += dv_bx * cy - dv_by * sy
    vel_w[:, 1] += dv_bx * sy + dv_by * cy
    vel_w[:, 5] += (torch.rand(nv, device=dev) * 2.0 - 1.0) * vel_dw_yaw * v_scale
    robot.write_root_link_velocity_to_sim(vel_w, env_ids=v_ids)
    st.push_cd[v_ids] = cooldown_range[0] + torch.rand(nv, device=dev) * (
      cooldown_range[1] - cooldown_range[0]
    )
