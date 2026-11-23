"""Mode-aware double-tap lateral-bracing, anti-exploit 4W preload & 2W longitudinal push recovery (v23).

Built directly from GPU forensics of v22/model_2399.pt (81.4% robust, 96.9% Push-1 survival on 4W 220N,
0 lateral failures on 2W 200N):
1. Anti-exploit early-|vy| lateral calm gate (_lateral_calm_gate_v23):
   - v22's roll_free=0.035 (2.0 deg) was exploited during 0.8 rad/s 4W turns: the policy leaned 5.5 deg
     (|roll|=0.095) to cut calm_gate to 0.44-0.50, halving symmetry & grounding penalties.
   - Raising roll_free=0.065 (3.7 deg), roll_crisis=0.24, wx_free=0.30 while keeping vy_free=0.12
     preserves v22's +0.24s early lateral bracing trigger AND keeps calm_gate==1.000 during fast 4W
     turns AND snaps stance re-centering back to 100% strength immediately after Push 1 arrests |vy|.
2. True contact-force preload penalty for 4W fast turning (pen_front_wheel_preload_4w_v23):
   - v22's z>0.082m height check never fired (front casters unload at z=0.0763m vs 0.0750m loaded).
   - Smooth 12 N contact-force floor via `contact_forces` sensor keeps both front casters firmly loaded
     during ±0.8-1.0 rad/s 4W turns without blocking crisis bracing or mode transitions.
3. Pitch-crisis soft gate (_pitch_calm_gate_v23) for 2W 200-300N fore/aft recovery:
   - Unlocks crouch/torque/reference-pose constraints during large fore/aft pitch crises (|gx|>0.24 or
     |wy|>0.85) while keeping left-right symmetry 100% locked.
4. Mode-aware + same-side double-tap calibrated disturbance (calibrated_disturbance_v23):
   - 4W mode: 60% lateral (110-235N x 0.24-0.42s) with 35% same-side follow-up double-tap 1.8-2.4s later
     (directly fixing v22/m2399's 1/32 Push-1 vs 10/32 Push-2 gap!) + 40% longitudinal/diagonal (100-280N).
   - 2W mode: 35% physically survivable lateral (90-210N x 0.22-0.34s, eliminating impossible 235N x 0.42s
     gradient-poisoning kills) + 65% longitudinal-focused (0/180 deg ± 55 deg, 110-310N x 0.22-0.40s)
     to recover/exceed v20 on 2W_200N, 2W_HeavyDR_200N, and 2W_300N.
5. Warm-start from v22/model_2399.pt with gentle std re-heat [0.24, 0.29], lr=1.2e-4, desired_kl=0.005,
   ramp_iters=300, 2400 total iterations.
"""
from dataclasses import asdict, replace
from datetime import datetime
import inspect
import math
import os
from pathlib import Path
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scripts.train import TrainConfig
from mjlab.tasks.gensong_easywheel import mdp
from mjlab.tasks.gensong_easywheel.mdp.rewards import _contact_body_indices
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from gensong_symmetry import gensong_symmetry_augmentation, symmetrize_normalizers
from train_unified_robust_v16 import reset_warm_pose_randomized_v16
from train_unified_robust_v18 import (
  _heading_yaw,
  drive_schedule_v18,
  mode_change_push_v18,
)
from train_unified_speed_v12 import (
  lift_aware_stand_still,
  sharp_front_wheel_lift_2w,
)
from train_unified_symmetric_v14 import (
  drive_boosted_ang_vel_z_v14,
  drive_boosted_lin_vel_xy_v14,
  pen_wheel_mirror_pos,
  symmetric_reference_mode_pose_v14,
)
from train_unified_symmetric_v15 import (
  NOMINAL_FRONT_WHEEL_SPAN,
  NOMINAL_REAR_WHEEL_SPAN,
  pen_excess_pitch_2w_v15,
  pen_hip_roll_yaw_v15,
  pen_hip_roll_yaw_vel_v15,
  pen_leg_joint_mirror_v15,
  pen_leg_vel_mirror_v15,
  pen_wheel_span_v15,
)
from unified_stage1_reference_v3 import JOINTS, make_reference_cfg

DEFAULT_INIT_CKPT = (
  'logs/rsl_rl/gensong_unified_v1/'
  '2026-11-22_08-50-19_stage2_lateral_brace_v22/model_2399.pt'
)


def _lateral_calm_gate_v23(
  env,
  vy_free: float = 0.12,
  vy_crisis: float = 0.45,
  roll_free: float = 0.065,
  roll_crisis: float = 0.24,
  wx_free: float = 0.30,
  wx_crisis: float = 1.00,
  min_gate: float = 0.0,
) -> torch.Tensor:
  """Early-|vy| lateral crisis gate immune to fast 4W-turn roll-lean exploits."""
  robot = env.scene['robot']
  vy_mag = robot.data.root_link_lin_vel_b[:, 1].abs()
  roll_mag = robot.data.projected_gravity_b[:, 1].abs()
  wx_mag = robot.data.root_link_ang_vel_b[:, 0].abs()
  c_vy = ((vy_mag - vy_free) / max(1e-4, vy_crisis - vy_free)).clamp(0.0, 1.0)
  c_roll = ((roll_mag - roll_free) / max(1e-4, roll_crisis - roll_free)).clamp(0.0, 1.0)
  c_wx = ((wx_mag - wx_free) / max(1e-4, wx_crisis - wx_free)).clamp(0.0, 1.0)
  crisis = torch.maximum(c_vy, torch.maximum(c_roll, c_wx))
  return 1.0 - (1.0 - min_gate) * crisis


def _pitch_calm_gate_v23(
  env,
  pitch_free: float = 0.24,
  pitch_crisis: float = 0.55,
  wy_free: float = 0.85,
  wy_crisis: float = 2.00,
  min_gate: float = 0.0,
) -> torch.Tensor:
  """Fore/aft pitch crisis gate unlocking crouch/torque freedom on 200-300N 2W longitudinal shoves."""
  robot = env.scene['robot']
  pitch_mag = robot.data.projected_gravity_b[:, 0].abs()
  wy_mag = robot.data.root_link_ang_vel_b[:, 1].abs()
  c_pitch = ((pitch_mag - pitch_free) / max(1e-4, pitch_crisis - pitch_free)).clamp(0.0, 1.0)
  c_wy = ((wy_mag - wy_free) / max(1e-4, wy_crisis - wy_free)).clamp(0.0, 1.0)
  crisis = torch.maximum(c_pitch, c_wy)
  return 1.0 - (1.0 - min_gate) * crisis


def _any_calm_gate_v23(env) -> torch.Tensor:
  return torch.minimum(_lateral_calm_gate_v23(env), _pitch_calm_gate_v23(env))


def pen_leg_joint_mirror_v23(env, asset_cfg: SceneEntityCfg, l2_scale: float = 25.0, l1_scale: float = 3.0) -> torch.Tensor:
  return _lateral_calm_gate_v23(env) * pen_leg_joint_mirror_v15(env, asset_cfg=asset_cfg, l2_scale=l2_scale, l1_scale=l1_scale)


def pen_leg_vel_mirror_v23(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _lateral_calm_gate_v23(env) * pen_leg_vel_mirror_v15(env, asset_cfg=asset_cfg)


def pen_hip_roll_yaw_v23(env, asset_cfg: SceneEntityCfg, l2_scale: float = 25.0, l1_scale: float = 4.0) -> torch.Tensor:
  return _lateral_calm_gate_v23(env) * pen_hip_roll_yaw_v15(env, asset_cfg=asset_cfg, l2_scale=l2_scale, l1_scale=l1_scale)


def pen_hip_roll_yaw_vel_v23(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _lateral_calm_gate_v23(env) * pen_hip_roll_yaw_vel_v15(env, asset_cfg=asset_cfg)


def pen_wheel_span_v23(
  env,
  body_cfg: SceneEntityCfg,
  rear_target: float = NOMINAL_REAR_WHEEL_SPAN,
  front_target: float = NOMINAL_FRONT_WHEEL_SPAN,
  l2_scale: float = 25.0,
  l1_scale: float = 6.0,
) -> torch.Tensor:
  return _lateral_calm_gate_v23(env) * pen_wheel_span_v15(
    env, body_cfg=body_cfg, rear_target=rear_target, front_target=front_target, l2_scale=l2_scale, l1_scale=l1_scale
  )


def pen_wheel_mirror_pos_v23(env, body_cfg: SceneEntityCfg) -> torch.Tensor:
  return _lateral_calm_gate_v23(env) * pen_wheel_mirror_pos(env, body_cfg=body_cfg)


def pen_feet_distance_v23(
  env,
  asset_cfg: SceneEntityCfg,
  min_feet_distance: float = 0.33,
  max_feet_distance: float = 0.38,
) -> torch.Tensor:
  robot = env.scene[asset_cfg.name]
  pos_w = robot.data.body_link_pos_w[:, asset_cfg.body_ids, :]
  dist = torch.linalg.vector_norm(pos_w[:, 0, :2] - pos_w[:, 1, :2], dim=-1)
  under = (min_feet_distance - dist).clamp_min(0.0)
  over = (dist - max_feet_distance).clamp_min(0.0)
  return _lateral_calm_gate_v23(env) * (under + over)


def pen_same_foot_x_v23(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _lateral_calm_gate_v23(env) * mdp.same_feet_x_position(env, asset_cfg=asset_cfg)


def pen_joint_torque_v23(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  gate = 0.35 + 0.65 * _any_calm_gate_v23(env)
  return gate * envs_mdp.joint_torques_l2(env, asset_cfg=asset_cfg)


def pen_non_wheel_dev_v23(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _any_calm_gate_v23(env) * mdp.joint_deviation_l1(env, asset_cfg=asset_cfg)


def pen_base_height_v23(env, target_height: float = 1.32) -> torch.Tensor:
  return _any_calm_gate_v23(env) * mdp.base_com_height(env, target_height=target_height)


def rew_lin_vel_xy_v23(
  env,
  command_name: str = 'base_velocity',
  std: float = 0.22,
  lift_grace_s: float = 1.5,
  lift_scale: float = 0.25,
  drive_boost: float = 2.0,
) -> torch.Tensor:
  val = drive_boosted_lin_vel_xy_v14(
    env, command_name=command_name, std=std, lift_grace_s=lift_grace_s, lift_scale=lift_scale, drive_boost=drive_boost
  )
  gate = 0.30 + 0.70 * _any_calm_gate_v23(env)
  return val * gate


def rew_ang_vel_z_v23(
  env,
  command_name: str = 'base_velocity',
  std: float = 0.22,
  drive_boost: float = 2.0,
) -> torch.Tensor:
  val = drive_boosted_ang_vel_z_v14(env, command_name=command_name, std=std, drive_boost=drive_boost)
  gate = 0.20 + 0.80 * _lateral_calm_gate_v23(env)
  return val * gate


def rew_mode_reference_pose_v23(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  gate = 0.25 + 0.75 * _any_calm_gate_v23(env)
  return gate * symmetric_reference_mode_pose_v14(env, asset_cfg=asset_cfg)


def rew_front_wheel_lift_2w_v23(env, body_cfg: SceneEntityCfg) -> torch.Tensor:
  gate = 0.45 + 0.55 * _any_calm_gate_v23(env)
  return gate * sharp_front_wheel_lift_2w(env, body_cfg=body_cfg)


def pen_front_wheel_contact_2w_v23(
  env,
  sensor_name: str = 'contact_forces',
  body_patterns: tuple[str, ...] = ('left_wheel_2', 'right_wheel_2'),
) -> torch.Tensor:
  return _any_calm_gate_v23(env) * mdp.front_wheel_contact_in_two_wheel_mode(
    env, sensor_name=sensor_name, body_patterns=body_patterns
  )


def pen_front_wheel_preload_4w_v23(
  env,
  sensor_name: str = 'contact_forces',
  body_patterns: tuple[str, ...] = ('left_wheel_2', 'right_wheel_2'),
  min_force_n: float = 12.0,
  grace_s: float = 0.6,
  command_name: str = 'wheel_mode',
) -> torch.Tensor:
  """Smooth contact-force preload penalty keeping both front casters loaded during fast 4W turns."""
  sensor = env.scene[sensor_name]
  selected = _contact_body_indices(sensor, body_patterns)
  if not selected:
    return torch.zeros(env.num_envs, device=env.device)
  force = sensor.data.force
  assert force is not None
  f_norm = torch.norm(force[:, selected], dim=-1)
  deficit = (1.0 - (f_norm / max(1.0, min_force_n)).clamp(0.0, 1.0)).sum(dim=1)
  mode = env.command_manager.get_term(command_name)
  four_wheel = (env.command_manager.get_command(command_name)[:, 0] < 0.5).float()
  settled = (mode.mode_elapsed > grace_s).float()
  return _lateral_calm_gate_v23(env) * four_wheel * settled * deficit


def pen_lateral_slide_crisis_v23(env, deadzone: float = 0.14) -> torch.Tensor:
  """Dense early gradient to arrest body-frame lateral slide immediately upon side push impact."""
  vy_mag = env.scene['robot'].data.root_link_lin_vel_b[:, 1].abs()
  return (vy_mag - deadzone).clamp_min(0.0).square()


def calibrated_disturbance_v23(
  env,
  env_ids,
  wrench_prob: float = 0.65,
  # 4W mode: strong lateral + 35% same-side double-tap at 1.8-2.4s
  lat_prob_4w: float = 0.60,
  lat_force_4w: tuple[float, float] = (110.0, 235.0),
  lat_dur_4w: tuple[float, float] = (0.24, 0.42),
  lat_torque_4w: float = 15.0,
  double_tap_prob_4w: float = 0.35,
  double_tap_gap_range: tuple[float, float] = (1.8, 2.4),
  # 2W mode: survivable lateral + heavy longitudinal (0/180 deg ± 55 deg) up to 310N
  lat_prob_2w: float = 0.35,
  lat_force_2w: tuple[float, float] = (90.0, 210.0),
  lat_dur_2w: tuple[float, float] = (0.22, 0.34),
  lat_torque_2w: float = 12.0,
  lon_force_range: tuple[float, float] = (110.0, 310.0),
  lon_dur_range: tuple[float, float] = (0.22, 0.40),
  lon_torque_rp: float = 22.0,
  max_force_z: float = 35.0,
  max_torque_yaw: float = 22.0,
  imp_dv_x: float = 0.85,
  imp_dv_y_4w: float = 0.65,
  imp_dv_y_2w: float = 0.55,
  imp_dw_rp: float = 0.26,
  imp_dw_yaw: float = 0.32,
  cooldown_range: tuple[float, float] = (2.6, 4.6),
  ramp_iters: int = 300,
  steps_per_iter: int = 24,
) -> None:
  """Mode-aware disturbance scheduler with 4W same-side double-tap lateral pushes and 2W heavy longitudinal pushes."""
  del env_ids
  dev = env.device
  robot = env.scene['robot']
  if not hasattr(env, '_v16_wrench_body_ids'):
    env._v16_wrench_body_ids, _ = robot.find_bodies(('body',))
    env._v16_push_rem = torch.zeros(env.num_envs, device=dev)
    env._v16_push_cd = cooldown_range[0] + torch.rand(env.num_envs, device=dev) * (cooldown_range[1] - cooldown_range[0])
    # Pending same-side double-tap lateral push sign (+1 left, -1 right, 0 none)
    env._v23_dtap_side = torch.zeros(env.num_envs, device=dev)

  # Clear pending double-tap on episode reset
  reset_mask = env.episode_length_buf <= 1
  if reset_mask.any():
    env._v23_dtap_side[reset_mask] = 0.0

  body_ids = env._v16_wrench_body_ids
  was_active = env._v16_push_rem > 0.0
  env._v16_push_rem = (env._v16_push_rem - env.step_dt).clamp_min(0.0)
  just_finished = was_active & (env._v16_push_rem <= 0.0)
  if just_finished.any():
    fin_ids = just_finished.nonzero(as_tuple=False).squeeze(-1)
    zeros = torch.zeros((len(fin_ids), len(body_ids), 3), device=dev)
    robot.write_external_wrench_to_sim(zeros, zeros, env_ids=fin_ids, body_ids=body_ids)

  idle = env._v16_push_rem <= 0.0
  env._v16_push_cd[idle] -= env.step_dt
  trigger = idle & (env._v16_push_cd <= 0.0) & (env.episode_length_buf > 30)
  ids = trigger.nonzero(as_tuple=False).squeeze(-1)
  if len(ids) == 0:
    return

  prog = min(1.0, float(env.common_step_counter) / float(max(1, ramp_iters * steps_per_iter)))
  scale = 0.80 + 0.20 * prog

  is_2w_all = env.command_manager.get_command('wheel_mode')[:, 0] > 0.5
  is_2w = is_2w_all[ids]
  n = len(ids)

  # Pending same-side double-tap only fires if still in 4W mode; otherwise clear
  dtap_pending = (env._v23_dtap_side[ids] != 0.0) & (~is_2w)
  env._v23_dtap_side[ids[is_2w]] = 0.0

  is_wrench = dtap_pending | (torch.rand(n, device=dev) < wrench_prob)
  w_ids = ids[is_wrench]
  v_ids = ids[~is_wrench]

  if len(w_ids) > 0:
    nw = len(w_ids)
    w_is_2w = is_2w_all[w_ids]
    w_dtap_side = env._v23_dtap_side[w_ids]
    w_is_dtap = (w_dtap_side != 0.0) & (~w_is_2w)

    yaw = _heading_yaw(robot.data.root_link_quat_w[w_ids])
    lat_prob = torch.where(w_is_2w, torch.full((nw,), lat_prob_2w, device=dev), torch.full((nw,), lat_prob_4w, device=dev))
    lat_mask = w_is_dtap | (torch.rand(nw, device=dev) < lat_prob)

    rand_side = torch.where(torch.rand(nw, device=dev) < 0.5, torch.ones(nw, device=dev), -torch.ones(nw, device=dev))
    side_sign = torch.where(w_is_dtap, w_dtap_side, rand_side)
    lat_jitter = (torch.rand(nw, device=dev) * 2.0 - 1.0) * math.radians(20.0)
    ang_lat = yaw + side_sign * (0.5 * math.pi) + lat_jitter

    # Longitudinal-focused cone (0 or pi ± 55 deg) for strong fore/aft & diagonal coverage
    lon_side = torch.where(torch.rand(nw, device=dev) < 0.5, 0.0, math.pi)
    lon_jitter = (torch.rand(nw, device=dev) * 2.0 - 1.0) * math.radians(55.0)
    ang_lon = yaw + lon_side + lon_jitter
    ang = torch.where(lat_mask, ang_lat, ang_lon)

    u_f = torch.rand(nw, device=dev)
    f_lat_4w = (lat_force_4w[0] + u_f * (lat_force_4w[1] - lat_force_4w[0])) * scale
    f_lat_2w = (lat_force_2w[0] + u_f * (lat_force_2w[1] - lat_force_2w[0])) * scale
    f_lat = torch.where(w_is_2w, f_lat_2w, f_lat_4w)
    f_lon = (lon_force_range[0] + u_f * (lon_force_range[1] - lon_force_range[0])) * scale
    f_mag = torch.where(lat_mask, f_lat, f_lon)

    u_d = torch.rand(nw, device=dev)
    dur_lat_4w = lat_dur_4w[0] + u_d * (lat_dur_4w[1] - lat_dur_4w[0])
    dur_lat_2w = lat_dur_2w[0] + u_d * (lat_dur_2w[1] - lat_dur_2w[0])
    dur_lat = torch.where(w_is_2w, dur_lat_2w, dur_lat_4w)
    dur_lon = lon_dur_range[0] + u_d * (lon_dur_range[1] - lon_dur_range[0])
    dur = torch.where(lat_mask, dur_lat, dur_lon)

    trp_lat = torch.where(w_is_2w, torch.full((nw,), lat_torque_2w, device=dev), torch.full((nw,), lat_torque_4w, device=dev))
    trp_lim = torch.where(lat_mask, trp_lat, torch.full((nw,), lon_torque_rp, device=dev)) * scale

    forces = torch.zeros((nw, len(body_ids), 3), device=dev)
    forces[:, 0, 0] = f_mag * torch.cos(ang)
    forces[:, 0, 1] = f_mag * torch.sin(ang)
    forces[:, 0, 2] = (torch.rand(nw, device=dev) * 2.0 - 1.0) * max_force_z * scale

    torques = torch.zeros((nw, len(body_ids), 3), device=dev)
    torques[:, 0, 0] = (torch.rand(nw, device=dev) * 2.0 - 1.0) * trp_lim
    torques[:, 0, 1] = (torch.rand(nw, device=dev) * 2.0 - 1.0) * trp_lim
    torques[:, 0, 2] = (torch.rand(nw, device=dev) * 2.0 - 1.0) * max_torque_yaw * scale

    robot.write_external_wrench_to_sim(forces, torques, env_ids=w_ids, body_ids=body_ids)
    env._v16_push_rem[w_ids] = dur

    # Schedule a same-side follow-up tap for 35% of initial 4W lateral pushes; clear after executing double-tap
    new_dtap = (~w_is_2w) & lat_mask & (~w_is_dtap) & (torch.rand(nw, device=dev) < double_tap_prob_4w)
    env._v23_dtap_side[w_ids] = torch.where(new_dtap, side_sign, torch.zeros_like(side_sign))
    std_cd = cooldown_range[0] + torch.rand(nw, device=dev) * (cooldown_range[1] - cooldown_range[0])
    dtap_cd = double_tap_gap_range[0] + torch.rand(nw, device=dev) * (double_tap_gap_range[1] - double_tap_gap_range[0])
    env._v16_push_cd[w_ids] = torch.where(new_dtap, dtap_cd, std_cd)

  if len(v_ids) > 0:
    nv = len(v_ids)
    v_is_2w = is_2w_all[v_ids]
    vel_w = robot.data.root_link_vel_w[v_ids].clone()
    yaw = _heading_yaw(robot.data.root_link_quat_w[v_ids])
    rel_ang = torch.rand(nv, device=dev) * (2.0 * math.pi)
    r = (0.35 + 0.65 * torch.rand(nv, device=dev)) * scale
    dv_y_lim = torch.where(v_is_2w, torch.full((nv,), imp_dv_y_2w, device=dev), torch.full((nv,), imp_dv_y_4w, device=dev))
    dv_bx = r * imp_dv_x * torch.cos(rel_ang)
    dv_by = r * dv_y_lim * torch.sin(rel_ang)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    vel_w[:, 0] += dv_bx * cy - dv_by * sy
    vel_w[:, 1] += dv_bx * sy + dv_by * cy
    vel_w[:, 3] += (torch.rand(nv, device=dev) * 2.0 - 1.0) * imp_dw_rp * scale
    vel_w[:, 4] += (torch.rand(nv, device=dev) * 2.0 - 1.0) * imp_dw_rp * scale
    vel_w[:, 5] += (torch.rand(nv, device=dev) * 2.0 - 1.0) * imp_dw_yaw * scale
    robot.write_root_link_velocity_to_sim(vel_w, env_ids=v_ids)
    env._v16_push_cd[v_ids] = cooldown_range[0] + torch.rand(nv, device=dev) * (cooldown_range[1] - cooldown_range[0])


def make_v23_cfg() -> TrainConfig:
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  config = replace(TrainConfig.from_task(task), env=make_reference_cfg())

  config.env.commands['wheel_mode'].resampling_time_range = (7.5, 12.5)
  config.env.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  config.env.commands['base_velocity'].init_velocity_prob = 0.0

  config.env.terminations['fell_over'] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={'limit_angle': 1.05},
  )

  # --- 1. Actuator Latency DR (0 - 40 ms) ---
  for act in config.env.scene.entities['robot'].articulation.actuators:
    act.delay_min_lag = 0
    act.delay_max_lag = 2
    act.delay_hold_prob = 0.10
    act.delay_update_period = 200

  # --- 2. Realistic Sensor Observation Noise (Actor + ObsHistory; Critic stays clean) ---
  config.env.observations['actor'].enable_corruption = True
  config.env.observations['obsHistory'].enable_corruption = True
  config.env.observations['critic'].enable_corruption = False
  actor_terms = config.env.observations['actor'].terms
  actor_terms['base_ang_vel'].noise = UniformNoiseCfg(n_min=-0.18, n_max=0.18)
  actor_terms['proj_gravity'].noise = UniformNoiseCfg(n_min=-0.045, n_max=0.045)
  actor_terms['joint_pos'].noise = UniformNoiseCfg(n_min=-0.02, n_max=0.02)
  actor_terms['joint_vel'].noise = UniformNoiseCfg(n_min=-0.60, n_max=0.60)
  hist_terms = config.env.observations['obsHistory'].terms
  for k in ('base_ang_vel', 'proj_gravity', 'joint_pos', 'joint_vel'):
    hist_terms[k].noise = actor_terms[k].noise

  # --- 3. Comprehensive Physics-Consistent Domain Randomization (matching/exceeding Heavy DR) ---
  config.env.events['dr_upper_inertia'] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', body_names=('body', 'waist2', 'waist1', 'head')),
      'alpha_range': (-0.12, 0.16),
      'd_range': (-0.10, 0.10),
      't1_range': (-0.05, 0.05),
      't2_range': (-0.03, 0.03),
      't3_range': (-0.05, 0.05),
    },
  )
  config.env.events['dr_limb_mass'] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', body_names=(r'.*_leg_.*', r'.*_arm_.*')),
      'alpha_range': (-0.08, 0.08),
    },
  )
  config.env.events['rear_wheel_physics_material'].params['ranges'] = (0.35, 1.50)
  config.env.events['rear_wheel_physics_material'].params['shared_random'] = True
  config.env.events['front_wheel_physics_material'].params['ranges'] = (0.005, 0.08)
  config.env.events['front_wheel_physics_material'].params['shared_random'] = True
  config.env.events['robot_physics_material'].params['ranges'] = (0.40, 1.00)

  config.env.events['randomize_actuator_gains'].params['kp_range'] = (0.75, 1.25)
  config.env.events['randomize_actuator_gains'].params['kd_range'] = (0.75, 1.25)
  config.env.events['dr_leg_effort'] = EventTermCfg(
    func=dr.effort_limits,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', actuator_names=(r'(?!.*wheel).*',)),
      'effort_limit_range': (0.75, 1.25),
      'operation': 'scale',
    },
  )
  config.env.events['dr_leg_friction'] = EventTermCfg(
    func=dr.joint_friction,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', joint_names=(r'joint_.*_leg_.*',)),
      'ranges': (0.70, 1.35),
      'operation': 'scale',
    },
  )
  config.env.events['dr_leg_armature'] = EventTermCfg(
    func=dr.joint_armature,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', joint_names=(r'joint_.*_leg_.*',)),
      'ranges': (0.80, 1.25),
      'operation': 'scale',
    },
  )
  config.env.events['dr_wheel_friction'] = EventTermCfg(
    func=dr.joint_friction,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', joint_names=(r'joint_.*_wheel_1',)),
      'ranges': (0.02, 0.40),
      'operation': 'abs',
    },
  )
  config.env.events['dr_wheel_armature'] = EventTermCfg(
    func=dr.joint_armature,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', joint_names=(r'joint_.*_wheel_1',)),
      'ranges': (0.60, 1.80),
      'operation': 'scale',
    },
  )
  config.env.events['dr_encoder_bias'] = EventTermCfg(
    func=dr.encoder_bias,
    mode='reset',
    params={
      'asset_cfg': SceneEntityCfg('robot', joint_names=(r'joint_.*_leg_.*',)),
      'bias_range': (-0.025, 0.025),
    },
  )

  # --- 4. Rewards: Anti-Exploit Crisis-Gated Symmetry + 4W Contact Preload + 2W Pitch Recovery ---
  config.env.rewards['keep_balance'].weight = 2.5
  config.env.rewards['stand_still'] = RewardTermCfg(
    func=lift_aware_stand_still,
    weight=-3.0,
    params={'lin_threshold': 0.05, 'ang_threshold': 0.05, 'lift_grace_s': 1.5},
  )
  config.env.rewards['rew_lin_vel_xy'] = RewardTermCfg(
    func=rew_lin_vel_xy_v23,
    weight=5.5,
    params={'command_name': 'base_velocity', 'std': 0.22, 'lift_grace_s': 1.5, 'lift_scale': 0.25, 'drive_boost': 2.0},
  )
  config.env.rewards['rew_ang_vel_z'] = RewardTermCfg(
    func=rew_ang_vel_z_v23,
    weight=3.8,
    params={'command_name': 'base_velocity', 'std': 0.22, 'drive_boost': 2.0},
  )
  front_wheel_cfg = SceneEntityCfg('robot', body_names=('left_wheel_2', 'right_wheel_2'), preserve_order=True)
  rear_wheel_cfg = SceneEntityCfg('robot', body_names=('left_wheel_1', 'right_wheel_1'), preserve_order=True)
  wheel_cfg = SceneEntityCfg(
    'robot',
    body_names=('left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'),
    preserve_order=True,
  )
  leg_cfg = SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)

  config.env.rewards['rew_front_wheel_lift_2w'] = RewardTermCfg(
    func=rew_front_wheel_lift_2w_v23,
    weight=18.0,
    params={'body_cfg': front_wheel_cfg},
  )
  config.env.rewards['pen_front_wheel_contact_2w'] = RewardTermCfg(
    func=pen_front_wheel_contact_2w_v23,
    weight=-2.0,
    params={'sensor_name': 'contact_forces', 'body_patterns': ('left_wheel_2', 'right_wheel_2')},
  )
  config.env.rewards['rew_front_wheel_contact_4w'].weight = 11.0
  config.env.rewards['pen_front_wheel_preload_4w'] = RewardTermCfg(
    func=pen_front_wheel_preload_4w_v23,
    weight=-4.0,
    params={
      'sensor_name': 'contact_forces',
      'body_patterns': ('left_wheel_2', 'right_wheel_2'),
      'min_force_n': 12.0,
      'grace_s': 0.6,
    },
  )
  config.env.rewards['rew_mode_reference_pose'] = RewardTermCfg(
    func=rew_mode_reference_pose_v23,
    weight=4.0,
    params={'asset_cfg': leg_cfg},
  )

  # Always-active upright, damping, and early lateral-slide arrest terms
  config.env.rewards['pen_ang_vel_xy'].weight = -1.2
  config.env.rewards['pen_lin_vel_z'].weight = -0.8
  config.env.rewards['pen_flat_orientation_l2'].weight = -5.0
  config.env.rewards['pen_lateral_slide_crisis'] = RewardTermCfg(
    func=pen_lateral_slide_crisis_v23,
    weight=-2.0,
    params={'deadzone': 0.14},
  )
  config.env.rewards['pen_action_rate'].weight = -0.05
  config.env.rewards['pen_action_smoothness'].weight = -0.01

  # Crisis-gated torque, same-foot-x, joint-deviation, and base-height
  config.env.rewards['rew_same_foot_x_position'] = RewardTermCfg(
    func=pen_same_foot_x_v23,
    weight=-10.0,
    params={'asset_cfg': rear_wheel_cfg},
  )
  config.env.rewards['pen_joint_torque'] = RewardTermCfg(
    func=pen_joint_torque_v23,
    weight=-0.00016,
    params={'asset_cfg': SceneEntityCfg('robot', actuator_names=(r'(?!.*wheel).*',))},
  )
  config.env.rewards['pen_non_wheel_joint_deviation'] = RewardTermCfg(
    func=pen_non_wheel_dev_v23,
    weight=-0.05,
    params={'asset_cfg': config.env.rewards['pen_non_wheel_joint_deviation'].params['asset_cfg']},
  )
  config.env.rewards['pen_base_height'] = RewardTermCfg(
    func=pen_base_height_v23,
    weight=-0.2,
    params={'target_height': 1.32},
  )

  # Strict calm-gated narrow stance & mirror symmetry (100% active on fast turns & post-push centering)
  config.env.rewards['pen_feet_distance'] = RewardTermCfg(
    func=pen_feet_distance_v23,
    weight=-8.0,
    params={'asset_cfg': rear_wheel_cfg, 'min_feet_distance': 0.33, 'max_feet_distance': 0.38},
  )
  config.env.rewards['pen_leg_joint_mirror_v15'] = RewardTermCfg(
    func=pen_leg_joint_mirror_v23,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 3.0},
  )
  config.env.rewards['pen_leg_vel_mirror_v15'] = RewardTermCfg(
    func=pen_leg_vel_mirror_v23,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_hip_roll_yaw_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_v23,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 4.0},
  )
  config.env.rewards['pen_hip_roll_yaw_vel_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_vel_v23,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_wheel_span_v15'] = RewardTermCfg(
    func=pen_wheel_span_v23,
    weight=-1.0,
    params={
      'body_cfg': wheel_cfg,
      'rear_target': NOMINAL_REAR_WHEEL_SPAN,
      'front_target': NOMINAL_FRONT_WHEEL_SPAN,
      'l2_scale': 25.0,
      'l1_scale': 6.0,
    },
  )
  config.env.rewards['pen_wheel_mirror_pos'] = RewardTermCfg(
    func=pen_wheel_mirror_pos_v23,
    weight=-12.0,
    params={'body_cfg': wheel_cfg},
  )
  config.env.rewards['pen_excess_pitch_2w_v15'] = RewardTermCfg(
    func=pen_excess_pitch_2w_v15,
    weight=-8.0,
    params={'deadzone': 0.36},
  )

  config.env.metrics = {
    'raw_' + name: MetricsTermCfg(func=term.func, params=term.params.copy())
    for name, term in config.env.rewards.items()
    if term is not None and inspect.isfunction(term.func)
  }

  # --- 5. Randomized Reset + Mode-Aware Double-Tap Disturbances + Full ±1.0 m/s Schedule ---
  config.env.events['reset_unified_pose'] = EventTermCfg(
    func=reset_warm_pose_randomized_v16,
    mode='reset',
    params={'two_wheel_probability': 0.5},
  )
  config.env.events['mode_change_push'] = EventTermCfg(func=mode_change_push_v18, mode='step')
  config.env.events['calibrated_disturbance'] = EventTermCfg(func=calibrated_disturbance_v23, mode='step')
  config.env.events['low_speed_schedule'] = EventTermCfg(func=drive_schedule_v18, mode='step')
  config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '3072'))

  config.agent.resume = False
  config.agent.clip_actions = 15.0
  config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2400'))
  config.agent.save_interval = int(os.environ.get('GENSONG_SAVE_INTERVAL', '400'))
  config.agent.algorithm.num_mini_batches = int(os.environ.get('GENSONG_NUM_MINI_BATCHES', '8'))
  config.agent.algorithm.learning_rate = float(os.environ.get('GENSONG_LR', '1.2e-4'))
  config.agent.algorithm.schedule = 'adaptive'
  config.agent.algorithm.desired_kl = float(os.environ.get('GENSONG_DESIRED_KL', '0.005'))
  config.agent.algorithm.entropy_coef = float(os.environ.get('GENSONG_ENTROPY_COEF', '0.00012'))
  config.agent.logger = 'tensorboard'
  config.agent.experiment_name = 'gensong_unified_v1'
  config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage2_doubletap_preload_v23')
  return config


def main() -> None:
  os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
  os.environ['MUJOCO_GL'] = 'egl'
  os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
  device = 'cuda:0'

  configure_torch_backends()
  cfg = make_v23_cfg()

  log_root_path = (Path('logs') / 'rsl_rl' / cfg.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
  if cfg.agent.run_name:
    log_dir_name += f'_{cfg.agent.run_name}'
  log_dir = log_root_path / log_dir_name

  init_ckpt = os.environ.get('GENSONG_INIT_CKPT', DEFAULT_INIT_CKPT)
  print(f'[INFO] Logging v23 Mode-Aware Double-Tap & 4W-Preload training in: {log_dir}', flush=True)
  print(f'[INFO] Warm-starting from v22/model_2399.pt: {init_ckpt}', flush=True)

  raw_env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=cfg.agent.clip_actions)

  agent_cfg = asdict(cfg.agent)
  env_cfg = asdict(cfg.env)
  dump_yaml(log_dir / 'params' / 'env.yaml', env_cfg)
  dump_yaml(log_dir / 'params' / 'agent.yaml', agent_cfg)

  mirror_coeff = float(os.environ.get('GENSONG_MIRROR_COEFF', '1.5'))
  agent_cfg['algorithm']['symmetry_cfg'] = {
    'use_data_augmentation': True,
    'use_mirror_loss': True,
    'mirror_loss_coeff': mirror_coeff,
    'data_augmentation_func': gensong_symmetry_augmentation,
  }

  runner = MjlabOnPolicyRunner(env, agent_cfg, str(log_dir), device)
  runner.add_git_repo_to_log(__file__)

  if init_ckpt and Path(init_ckpt).exists():
    runner.load(init_ckpt, load_cfg={'actor': True, 'critic': True}, strict=True, map_location=device)
    symmetrize_normalizers(runner.alg.actor, runner.alg.critic)
    with torch.no_grad():
      dist = getattr(runner.alg.actor, 'distribution', None)
      if dist is not None and hasattr(dist, 'std_param'):
        dist.std_param.clamp_(min=0.24, max=0.29)
        mean_std = float(dist.std_param.mean())
      else:
        mean_std = -1.0
    runner.current_learning_iteration = 0
    print(f'[INFO] Loaded v22/model_2399 actor+critic, symmetrized obs_normalizers, re-heated std_param to mean={mean_std:.3f} ([0.24, 0.29]).', flush=True)

  runner.learn(num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == '__main__':
  main()
