"""Root-cause lateral-bracing & 4W-grounding tuned high-speed (±1.0 m/s) symmetric 4W + 2W control (v22).

Designed from frame-by-frame forensics of v20/model_1999.pt (79.5% robust, 550/576 0.8 m/s drive):
1. Early |vy|-triggered lateral crisis gate (_lateral_calm_gate_v22):
   - v20's gate only watched roll (>3.2 deg) & wx (>0.30), keeping 100% narrow-stance lock for the
     first 0.28s of a 220N side shove while |vy| was already 0.17 -> 0.85 m/s!
   - Adding |vy| (0.12 -> 0.45 m/s) + lowering roll/wx thresholds + min_gate=0.0 gives +0.24s
     earlier abduction/bracing freedom while keeping gate==1.000 during normal driving (|vy|<0.08).
2. Gate ALL conflicting posture/torque constraints during lateral crisis:
   - Calm-gate rew_same_foot_x_position (-10.0), pen_front_wheel_contact_2w (-2.0),
     pen_non_wheel_joint_deviation, pen_base_height, and partially relax rew_mode_reference_pose,
     rew_lin_vel_xy, rew_ang_vel_z, rew_front_wheel_lift_2w, and pen_joint_torque during crisis.
   - Add pen_lateral_slide_crisis (-2.0 above |vy|>0.14) and boost keep_balance (1.5 -> 2.5) so
     both 4W and 2W immediately abduct leeward leg + counter-steer to arrest side shoves.
3. Fix v20's only 0.8 m/s drive weakness (4w_turn_L/R caster bounce: 51/64):
   - Boost rew_front_wheel_contact_4w (8.0 -> 11.0) and add calm-gated pen_front_wheel_lift_4w (-15.0).
4. Re-heat exploration from v20/model_1999.pt (std_param clamped to [0.28, 0.34] instead of v21's
   frozen 0.186 + lr=5e-5), ramp physics-calibrated disturbances over 500 iters (covering 235N x 0.42s
   lateral, 290N omni, 0.82/0.65 m/s impulses, double-tap cooldown 2.6–4.8s), then hold stationary
   for 1900 iters (2400 total) to converge smoothly to a flat plateau.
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
  '2026-11-21_19-02-43_stage2_convergence_v20/model_1999.pt'
)


def _lateral_calm_gate_v22(
  env,
  vy_free: float = 0.12,
  vy_crisis: float = 0.45,
  roll_free: float = 0.035,
  roll_crisis: float = 0.15,
  wx_free: float = 0.22,
  wx_crisis: float = 0.90,
  min_gate: float = 0.0,
) -> torch.Tensor:
  """Return 1.0 during calm upright driving (|vy|<0.12, |roll|<2 deg), decaying to 0.0 on early lateral push."""
  robot = env.scene['robot']
  vy_mag = robot.data.root_link_lin_vel_b[:, 1].abs()
  roll_mag = robot.data.projected_gravity_b[:, 1].abs()
  wx_mag = robot.data.root_link_ang_vel_b[:, 0].abs()
  c_vy = ((vy_mag - vy_free) / max(1e-4, vy_crisis - vy_free)).clamp(0.0, 1.0)
  c_roll = ((roll_mag - roll_free) / max(1e-4, roll_crisis - roll_free)).clamp(0.0, 1.0)
  c_wx = ((wx_mag - wx_free) / max(1e-4, wx_crisis - wx_free)).clamp(0.0, 1.0)
  crisis = torch.maximum(c_vy, torch.maximum(c_roll, c_wx))
  return 1.0 - (1.0 - min_gate) * crisis


def pen_leg_joint_mirror_v22(env, asset_cfg: SceneEntityCfg, l2_scale: float = 25.0, l1_scale: float = 3.0) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * pen_leg_joint_mirror_v15(env, asset_cfg=asset_cfg, l2_scale=l2_scale, l1_scale=l1_scale)


def pen_leg_vel_mirror_v22(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * pen_leg_vel_mirror_v15(env, asset_cfg=asset_cfg)


def pen_hip_roll_yaw_v22(env, asset_cfg: SceneEntityCfg, l2_scale: float = 25.0, l1_scale: float = 4.0) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * pen_hip_roll_yaw_v15(env, asset_cfg=asset_cfg, l2_scale=l2_scale, l1_scale=l1_scale)


def pen_hip_roll_yaw_vel_v22(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * pen_hip_roll_yaw_vel_v15(env, asset_cfg=asset_cfg)


def pen_wheel_span_v22(
  env,
  body_cfg: SceneEntityCfg,
  rear_target: float = NOMINAL_REAR_WHEEL_SPAN,
  front_target: float = NOMINAL_FRONT_WHEEL_SPAN,
  l2_scale: float = 25.0,
  l1_scale: float = 6.0,
) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * pen_wheel_span_v15(
    env, body_cfg=body_cfg, rear_target=rear_target, front_target=front_target, l2_scale=l2_scale, l1_scale=l1_scale
  )


def pen_wheel_mirror_pos_v22(env, body_cfg: SceneEntityCfg) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * pen_wheel_mirror_pos(env, body_cfg=body_cfg)


def pen_feet_distance_v22(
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
  return _lateral_calm_gate_v22(env) * (under + over)


def pen_same_foot_x_v22(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * mdp.same_feet_x_position(env, asset_cfg=asset_cfg)


def pen_joint_torque_v22(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  gate = 0.35 + 0.65 * _lateral_calm_gate_v22(env)
  return gate * envs_mdp.joint_torques_l2(env, asset_cfg=asset_cfg)


def pen_non_wheel_dev_v22(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * mdp.joint_deviation_l1(env, asset_cfg=asset_cfg)


def pen_base_height_v22(env, target_height: float = 1.32) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * mdp.base_com_height(env, target_height=target_height)


def rew_lin_vel_xy_v22(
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
  gate = 0.30 + 0.70 * _lateral_calm_gate_v22(env)
  return val * gate


def rew_ang_vel_z_v22(
  env,
  command_name: str = 'base_velocity',
  std: float = 0.22,
  drive_boost: float = 2.0,
) -> torch.Tensor:
  val = drive_boosted_ang_vel_z_v14(env, command_name=command_name, std=std, drive_boost=drive_boost)
  gate = 0.20 + 0.80 * _lateral_calm_gate_v22(env)
  return val * gate


def rew_mode_reference_pose_v22(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  gate = 0.25 + 0.75 * _lateral_calm_gate_v22(env)
  return gate * symmetric_reference_mode_pose_v14(env, asset_cfg=asset_cfg)


def rew_front_wheel_lift_2w_v22(env, body_cfg: SceneEntityCfg) -> torch.Tensor:
  gate = 0.45 + 0.55 * _lateral_calm_gate_v22(env)
  return gate * sharp_front_wheel_lift_2w(env, body_cfg=body_cfg)


def pen_front_wheel_contact_2w_v22(
  env,
  sensor_name: str = 'contact_forces',
  body_patterns: tuple[str, ...] = ('left_wheel_2', 'right_wheel_2'),
) -> torch.Tensor:
  return _lateral_calm_gate_v22(env) * mdp.front_wheel_contact_in_two_wheel_mode(
    env, sensor_name=sensor_name, body_patterns=body_patterns
  )


def pen_front_wheel_lift_4w_v22(
  env,
  body_cfg: SceneEntityCfg,
  max_height: float = 0.082,
  command_name: str = 'wheel_mode',
) -> torch.Tensor:
  """Keep both front casters firmly planted during fast 4W turns without blocking lateral crisis bracing."""
  heights = env.scene[body_cfg.name].data.body_link_pos_w[:, body_cfg.body_ids, 2]
  excess = (heights - max_height).clamp_min(0.0).sum(dim=1)
  four_wheel = (env.command_manager.get_command(command_name)[:, 0] < 0.5).float()
  return _lateral_calm_gate_v22(env) * four_wheel * excess


def pen_lateral_slide_crisis_v22(env, deadzone: float = 0.14) -> torch.Tensor:
  """Dense early gradient to arrest body-frame lateral slide immediately upon side push impact."""
  vy_mag = env.scene['robot'].data.root_link_lin_vel_b[:, 1].abs()
  return (vy_mag - deadzone).clamp_min(0.0).square()


def calibrated_disturbance_v22(
  env,
  env_ids,
  wrench_prob: float = 0.65,
  lateral_focus_prob: float = 0.55,
  lat_force_range: tuple[float, float] = (100.0, 235.0),
  lat_dur_range: tuple[float, float] = (0.24, 0.42),
  lat_torque_rp: float = 15.0,
  omni_force_range: tuple[float, float] = (100.0, 290.0),
  omni_dur_range: tuple[float, float] = (0.22, 0.42),
  omni_torque_rp: float = 22.0,
  max_force_z: float = 35.0,
  max_torque_yaw: float = 22.0,
  imp_dv_x: float = 0.82,
  imp_dv_y: float = 0.65,
  imp_dw_rp: float = 0.26,
  imp_dw_yaw: float = 0.32,
  cooldown_range: tuple[float, float] = (2.6, 4.8),
  ramp_iters: int = 500,
  steps_per_iter: int = 24,
) -> None:
  """Mutually-exclusive disturbance scheduler covering 220N x 0.40s lateral, 290N omni, 0.80 m/s impulses & double-tap recovery."""
  del env_ids
  dev = env.device
  robot = env.scene['robot']
  if not hasattr(env, '_v16_wrench_body_ids'):
    env._v16_wrench_body_ids, _ = robot.find_bodies(('body',))
    env._v16_push_rem = torch.zeros(env.num_envs, device=dev)
    env._v16_push_cd = cooldown_range[0] + torch.rand(env.num_envs, device=dev) * (cooldown_range[1] - cooldown_range[0])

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
  scale = 0.75 + 0.25 * prog

  n = len(ids)
  is_wrench = torch.rand(n, device=dev) < wrench_prob
  w_ids = ids[is_wrench]
  v_ids = ids[~is_wrench]

  if len(w_ids) > 0:
    nw = len(w_ids)
    yaw = _heading_yaw(robot.data.root_link_quat_w[w_ids])
    lat_mask = torch.rand(nw, device=dev) < lateral_focus_prob
    lat_side = torch.where(torch.rand(nw, device=dev) < 0.5, 0.5 * math.pi, -0.5 * math.pi)
    lat_jitter = (torch.rand(nw, device=dev) * 2.0 - 1.0) * math.radians(25.0)
    ang_lat = yaw + lat_side + lat_jitter
    ang_omni = torch.rand(nw, device=dev) * (2.0 * math.pi)
    ang = torch.where(lat_mask, ang_lat, ang_omni)

    f_lat = (lat_force_range[0] + torch.rand(nw, device=dev) * (lat_force_range[1] - lat_force_range[0])) * scale
    f_omni = (omni_force_range[0] + torch.rand(nw, device=dev) * (omni_force_range[1] - omni_force_range[0])) * scale
    f_mag = torch.where(lat_mask, f_lat, f_omni)

    dur_lat = lat_dur_range[0] + torch.rand(nw, device=dev) * (lat_dur_range[1] - lat_dur_range[0])
    dur_omni = omni_dur_range[0] + torch.rand(nw, device=dev) * (omni_dur_range[1] - omni_dur_range[0])
    dur = torch.where(lat_mask, dur_lat, dur_omni)

    trp_lim = torch.where(
      lat_mask,
      torch.full((nw,), lat_torque_rp, device=dev),
      torch.full((nw,), omni_torque_rp, device=dev),
    ) * scale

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

  if len(v_ids) > 0:
    nv = len(v_ids)
    vel_w = robot.data.root_link_vel_w[v_ids].clone()
    yaw = _heading_yaw(robot.data.root_link_quat_w[v_ids])
    rel_ang = torch.rand(nv, device=dev) * (2.0 * math.pi)
    r = (0.35 + 0.65 * torch.rand(nv, device=dev)) * scale
    dv_bx = r * imp_dv_x * torch.cos(rel_ang)
    dv_by = r * imp_dv_y * torch.sin(rel_ang)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    vel_w[:, 0] += dv_bx * cy - dv_by * sy
    vel_w[:, 1] += dv_bx * sy + dv_by * cy
    vel_w[:, 3] += (torch.rand(nv, device=dev) * 2.0 - 1.0) * imp_dw_rp * scale
    vel_w[:, 4] += (torch.rand(nv, device=dev) * 2.0 - 1.0) * imp_dw_rp * scale
    vel_w[:, 5] += (torch.rand(nv, device=dev) * 2.0 - 1.0) * imp_dw_yaw * scale
    robot.write_root_link_velocity_to_sim(vel_w, env_ids=v_ids)

  env._v16_push_cd[ids] = cooldown_range[0] + torch.rand(n, device=dev) * (cooldown_range[1] - cooldown_range[0])


def make_v22_cfg() -> TrainConfig:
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

  # --- 4. Rewards: Early-|vy| Crisis-Gated Symmetry + Lateral Bracing + 4W Grounding ---
  config.env.rewards['keep_balance'].weight = 2.5
  config.env.rewards['stand_still'] = RewardTermCfg(
    func=lift_aware_stand_still,
    weight=-3.0,
    params={'lin_threshold': 0.05, 'ang_threshold': 0.05, 'lift_grace_s': 1.5},
  )
  config.env.rewards['rew_lin_vel_xy'] = RewardTermCfg(
    func=rew_lin_vel_xy_v22,
    weight=5.5,
    params={'command_name': 'base_velocity', 'std': 0.22, 'lift_grace_s': 1.5, 'lift_scale': 0.25, 'drive_boost': 2.0},
  )
  config.env.rewards['rew_ang_vel_z'] = RewardTermCfg(
    func=rew_ang_vel_z_v22,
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
    func=rew_front_wheel_lift_2w_v22,
    weight=18.0,
    params={'body_cfg': front_wheel_cfg},
  )
  config.env.rewards['pen_front_wheel_contact_2w'] = RewardTermCfg(
    func=pen_front_wheel_contact_2w_v22,
    weight=-2.0,
    params={'sensor_name': 'contact_forces', 'body_patterns': ('left_wheel_2', 'right_wheel_2')},
  )
  config.env.rewards['rew_front_wheel_contact_4w'].weight = 11.0
  config.env.rewards['pen_front_wheel_lift_4w'] = RewardTermCfg(
    func=pen_front_wheel_lift_4w_v22,
    weight=-15.0,
    params={'body_cfg': front_wheel_cfg, 'max_height': 0.082},
  )
  config.env.rewards['rew_mode_reference_pose'] = RewardTermCfg(
    func=rew_mode_reference_pose_v22,
    weight=4.0,
    params={'asset_cfg': leg_cfg},
  )

  # Always-active upright, damping, and early lateral-slide arrest terms
  config.env.rewards['pen_ang_vel_xy'].weight = -1.2
  config.env.rewards['pen_lin_vel_z'].weight = -0.8
  config.env.rewards['pen_flat_orientation_l2'].weight = -5.0
  config.env.rewards['pen_lateral_slide_crisis'] = RewardTermCfg(
    func=pen_lateral_slide_crisis_v22,
    weight=-2.0,
    params={'deadzone': 0.14},
  )
  config.env.rewards['pen_action_rate'].weight = -0.05
  config.env.rewards['pen_action_smoothness'].weight = -0.01

  # Calm-gate torque, same-foot-x, joint-deviation, and base-height so aggressive lateral bracing is free
  config.env.rewards['rew_same_foot_x_position'] = RewardTermCfg(
    func=pen_same_foot_x_v22,
    weight=-10.0,
    params={'asset_cfg': rear_wheel_cfg},
  )
  config.env.rewards['pen_joint_torque'] = RewardTermCfg(
    func=pen_joint_torque_v22,
    weight=-0.00016,
    params={'asset_cfg': SceneEntityCfg('robot', actuator_names=(r'(?!.*wheel).*',))},
  )
  config.env.rewards['pen_non_wheel_joint_deviation'] = RewardTermCfg(
    func=pen_non_wheel_dev_v22,
    weight=-0.05,
    params={'asset_cfg': config.env.rewards['pen_non_wheel_joint_deviation'].params['asset_cfg']},
  )
  config.env.rewards['pen_base_height'] = RewardTermCfg(
    func=pen_base_height_v22,
    weight=-0.2,
    params={'target_height': 1.32},
  )

  # Strict calm-gated narrow stance & mirror symmetry (100% active normally; 0% during lateral push crisis)
  config.env.rewards['pen_feet_distance'] = RewardTermCfg(
    func=pen_feet_distance_v22,
    weight=-8.0,
    params={'asset_cfg': rear_wheel_cfg, 'min_feet_distance': 0.33, 'max_feet_distance': 0.38},
  )
  config.env.rewards['pen_leg_joint_mirror_v15'] = RewardTermCfg(
    func=pen_leg_joint_mirror_v22,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 3.0},
  )
  config.env.rewards['pen_leg_vel_mirror_v15'] = RewardTermCfg(
    func=pen_leg_vel_mirror_v22,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_hip_roll_yaw_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_v22,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 4.0},
  )
  config.env.rewards['pen_hip_roll_yaw_vel_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_vel_v22,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_wheel_span_v15'] = RewardTermCfg(
    func=pen_wheel_span_v22,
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
    func=pen_wheel_mirror_pos_v22,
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

  # --- 5. Randomized Reset + Calibrated Disturbances + Full ±1.0 m/s Schedule ---
  config.env.events['reset_unified_pose'] = EventTermCfg(
    func=reset_warm_pose_randomized_v16,
    mode='reset',
    params={'two_wheel_probability': 0.5},
  )
  config.env.events['mode_change_push'] = EventTermCfg(func=mode_change_push_v18, mode='step')
  config.env.events['calibrated_disturbance'] = EventTermCfg(func=calibrated_disturbance_v22, mode='step')
  config.env.events['low_speed_schedule'] = EventTermCfg(func=drive_schedule_v18, mode='step')
  config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '3072'))

  config.agent.resume = False
  config.agent.clip_actions = 15.0
  config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '2400'))
  config.agent.save_interval = int(os.environ.get('GENSONG_SAVE_INTERVAL', '400'))
  config.agent.algorithm.num_mini_batches = int(os.environ.get('GENSONG_NUM_MINI_BATCHES', '8'))
  config.agent.algorithm.learning_rate = float(os.environ.get('GENSONG_LR', '1.5e-4'))
  config.agent.algorithm.schedule = 'adaptive'
  config.agent.algorithm.desired_kl = float(os.environ.get('GENSONG_DESIRED_KL', '0.006'))
  config.agent.algorithm.entropy_coef = float(os.environ.get('GENSONG_ENTROPY_COEF', '0.00015'))
  config.agent.logger = 'tensorboard'
  config.agent.experiment_name = 'gensong_unified_v1'
  config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage2_lateral_brace_v22')
  return config


def main() -> None:
  os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
  os.environ['MUJOCO_GL'] = 'egl'
  os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
  device = 'cuda:0'

  configure_torch_backends()
  cfg = make_v22_cfg()

  log_root_path = (Path('logs') / 'rsl_rl' / cfg.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
  if cfg.agent.run_name:
    log_dir_name += f'_{cfg.agent.run_name}'
  log_dir = log_root_path / log_dir_name

  init_ckpt = os.environ.get('GENSONG_INIT_CKPT', DEFAULT_INIT_CKPT)
  print(f'[INFO] Logging v22 Early-|vy| Lateral-Brace & 4W-Grounding training in: {log_dir}', flush=True)
  print(f'[INFO] Warm-starting from converged v20 baseline: {init_ckpt}', flush=True)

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
    # Re-heat std_param from v20's converged ~0.186 to [0.28, 0.34] so PPO can explore 2W/4W lateral bracing!
    with torch.no_grad():
      dist = getattr(runner.alg.actor, 'distribution', None)
      if dist is not None and hasattr(dist, 'std_param'):
        dist.std_param.clamp_(min=0.28, max=0.34)
        mean_std = float(dist.std_param.mean())
      else:
        mean_std = -1.0
    runner.current_learning_iteration = 0
    print(f'[INFO] Loaded v20 actor+critic, symmetrized obs_normalizers, re-heated std_param to mean={mean_std:.3f} ([0.28, 0.34]).', flush=True)

  runner.learn(num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == '__main__':
  main()
