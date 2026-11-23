"""High-speed, lateral-crisis-gated, long-horizon robust symmetric 4W + 2W driving & mode-switching (v17)."""
from dataclasses import asdict, replace
from datetime import datetime
import inspect
import math
import os
from pathlib import Path
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.scripts.train import TrainConfig
from mjlab.tasks.gensong_easywheel import mdp
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from gensong_symmetry import gensong_symmetry_augmentation, symmetrize_normalizers
from train_unified_robust_v16 import (
  mode_change_push_v16,
  periodic_velocity_push_v16,
  reset_warm_pose_randomized_v16,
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
  '2026-11-21_07-12-31_stage2_robust_dr_push_v16/model_600.pt'
)


def _lateral_calm_gate(
  env,
  roll_free: float = 0.055,
  roll_crisis: float = 0.195,
  wx_free: float = 0.30,
  wx_crisis: float = 1.20,
  min_gate: float = 0.08,
) -> torch.Tensor:
  """Return 1.0 during normal upright operation, smoothly decaying to min_gate during lateral-push crisis.

  This preserves v15/v16's strict narrow straight-leg symmetry during normal 4W/2W driving & turning,
  while momentarily releasing hip-roll / wheel-span / mirror locks when hit by a heavy lateral shove
  so the robot can brace or counter-steer to survive and then snap right back to 0.355m symmetry.
  """
  robot = env.scene['robot']
  roll_mag = robot.data.projected_gravity_b[:, 1].abs()
  wx_mag = robot.data.root_link_ang_vel_b[:, 0].abs()
  c_roll = ((roll_mag - roll_free) / max(1e-4, roll_crisis - roll_free)).clamp(0.0, 1.0)
  c_wx = ((wx_mag - wx_free) / max(1e-4, wx_crisis - wx_free)).clamp(0.0, 1.0)
  crisis = torch.maximum(c_roll, c_wx)
  return 1.0 - (1.0 - min_gate) * crisis


def pen_leg_joint_mirror_v17(
  env,
  asset_cfg: SceneEntityCfg,
  l2_scale: float = 25.0,
  l1_scale: float = 3.0,
) -> torch.Tensor:
  return _lateral_calm_gate(env) * pen_leg_joint_mirror_v15(env, asset_cfg=asset_cfg, l2_scale=l2_scale, l1_scale=l1_scale)


def pen_leg_vel_mirror_v17(
  env,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  return _lateral_calm_gate(env) * pen_leg_vel_mirror_v15(env, asset_cfg=asset_cfg)


def pen_hip_roll_yaw_v17(
  env,
  asset_cfg: SceneEntityCfg,
  l2_scale: float = 25.0,
  l1_scale: float = 4.0,
) -> torch.Tensor:
  return _lateral_calm_gate(env) * pen_hip_roll_yaw_v15(env, asset_cfg=asset_cfg, l2_scale=l2_scale, l1_scale=l1_scale)


def pen_hip_roll_yaw_vel_v17(
  env,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  return _lateral_calm_gate(env) * pen_hip_roll_yaw_vel_v15(env, asset_cfg=asset_cfg)


def pen_wheel_span_v17(
  env,
  body_cfg: SceneEntityCfg,
  rear_target: float = NOMINAL_REAR_WHEEL_SPAN,
  front_target: float = NOMINAL_FRONT_WHEEL_SPAN,
  l2_scale: float = 25.0,
  l1_scale: float = 6.0,
) -> torch.Tensor:
  return _lateral_calm_gate(env) * pen_wheel_span_v15(
    env,
    body_cfg=body_cfg,
    rear_target=rear_target,
    front_target=front_target,
    l2_scale=l2_scale,
    l1_scale=l1_scale,
  )


def pen_wheel_mirror_pos_v17(
  env,
  body_cfg: SceneEntityCfg,
) -> torch.Tensor:
  return _lateral_calm_gate(env) * pen_wheel_mirror_pos(env, body_cfg=body_cfg)


def pen_feet_distance_v17(
  env,
  asset_cfg: SceneEntityCfg,
  min_feet_distance: float = 0.33,
  max_feet_distance: float = 0.38,
) -> torch.Tensor:
  """Calm-gated feet-distance band so lateral bracing is not penalized during heavy side pushes."""
  robot = env.scene[asset_cfg.name]
  pos_w = robot.data.body_link_pos_w[:, asset_cfg.body_ids, :]
  dist = torch.linalg.vector_norm(pos_w[:, 0, :2] - pos_w[:, 1, :2], dim=-1)
  under = (min_feet_distance - dist).clamp_min(0.0)
  over = (dist - max_feet_distance).clamp_min(0.0)
  return _lateral_calm_gate(env) * (under + over)


def drive_boosted_ang_vel_z_v17(
  env,
  command_name: str = 'base_velocity',
  std: float = 0.22,
  drive_boost: float = 2.0,
) -> torch.Tensor:
  """Track yaw rate with 2x boost while driving, mildly relaxed during lateral crisis to allow centrifugal counter-steer."""
  val = drive_boosted_ang_vel_z_v14(env, command_name=command_name, std=std, drive_boost=drive_boost)
  # Keep >= 0.35 weight even in crisis so yaw tracking returns immediately once upright.
  gate = 0.35 + 0.65 * _lateral_calm_gate(env)
  return val * gate


def external_wrench_push_v17(
  env,
  env_ids,
  max_force_xy: float = 260.0,
  max_force_z: float = 60.0,
  max_torque_rp: float = 50.0,
  max_torque_yaw: float = 35.0,
  lateral_focus_prob: float = 0.55,
  duration_range: tuple[float, float] = (0.25, 0.65),
  cooldown_range: tuple[float, float] = (2.4, 5.2),
  ramp_iters: int = 250,
  steps_per_iter: int = 24,
) -> None:
  """Sustained torso external force & torque pushes with 55% focus on lateral (±Y ±35 deg) shoves in body frame."""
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
  trigger = idle & (env._v16_push_cd <= 0.0) & (env.episode_length_buf > 25)
  ids = trigger.nonzero(as_tuple=False).squeeze(-1)
  if len(ids) == 0:
    return

  prog = min(1.0, float(env.common_step_counter) / float(max(1, ramp_iters * steps_per_iter)))
  scale = 0.55 + 0.45 * prog  # Warm-starting from robust v16/model_600 -> start at 55% immediately

  n = len(ids)
  # 55% lateral-focused around ±pi/2 (±35 deg in robot's heading frame), 45% uniform 360 deg.
  quat = robot.data.root_link_quat_w[ids]
  # Extract robot heading yaw from quaternion [w, x, y, z]
  yaw = torch.atan2(
    2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
    1.0 - 2.0 * (quat[:, 2] * quat[:, 2] + quat[:, 3] * quat[:, 3]),
  )
  lat_mask = torch.rand(n, device=dev) < lateral_focus_prob
  lat_side = torch.where(torch.rand(n, device=dev) < 0.5, 0.5 * math.pi, -0.5 * math.pi)
  lat_jitter = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.radians(35.0)
  ang_lat = yaw + lat_side + lat_jitter
  ang_uni = torch.rand(n, device=dev) * (2.0 * math.pi)
  ang = torch.where(lat_mask, ang_lat, ang_uni)

  f_mag = (0.40 + 0.60 * torch.rand(n, device=dev)) * max_force_xy * scale
  forces = torch.zeros((n, len(body_ids), 3), device=dev)
  forces[:, 0, 0] = f_mag * torch.cos(ang)
  forces[:, 0, 1] = f_mag * torch.sin(ang)
  forces[:, 0, 2] = (torch.rand(n, device=dev) * 2.0 - 1.0) * max_force_z * scale

  torques = torch.zeros((n, len(body_ids), 3), device=dev)
  torques[:, 0, 0] = (torch.rand(n, device=dev) * 2.0 - 1.0) * max_torque_rp * scale
  torques[:, 0, 1] = (torch.rand(n, device=dev) * 2.0 - 1.0) * max_torque_rp * scale
  torques[:, 0, 2] = (torch.rand(n, device=dev) * 2.0 - 1.0) * max_torque_yaw * scale

  robot.write_external_wrench_to_sim(forces, torques, env_ids=ids, body_ids=body_ids)
  env._v16_push_rem[ids] = duration_range[0] + torch.rand(n, device=dev) * (duration_range[1] - duration_range[0])
  env._v16_push_cd[ids] = cooldown_range[0] + torch.rand(n, device=dev) * (cooldown_range[1] - cooldown_range[0])


def drive_schedule_v17(
  env,
  env_ids,
  start_speed: float = 0.60,
  max_speed: float = 1.00,
  min_speed: float = 0.15,
  start_yaw: float = 0.60,
  max_yaw: float = 1.00,
  min_yaw: float = 0.15,
  start_combo_speed: float = 0.45,
  max_combo_speed: float = 0.75,
  start_combo_yaw: float = 0.45,
  max_combo_yaw: float = 0.75,
  min_accel: float = 0.35,
  max_accel: float = 0.90,
  min_seg_s: float = 2.5,
  max_seg_s: float = 4.5,
  ramp_iters: int = 300,
  steps_per_iter: int = 24,
) -> None:
  """Higher-speed symmetric driving + hard-braking schedule ramping smoothly from ±0.60 to ±1.00 m/s & rad/s."""
  del env_ids
  mode = env.command_manager.get_term('wheel_mode')
  velocity = env.command_manager.get_term('base_velocity')
  if not hasattr(env, '_v17_goal'):
    env._v17_goal = torch.zeros((env.num_envs, 3), device=env.device)
    env._v17_seg_left = torch.zeros(env.num_envs, device=env.device)
    env._v17_accel = torch.full((env.num_envs,), 0.55, device=env.device)

  goal = env._v17_goal
  seg_left = env._v17_seg_left
  accel = env._v17_accel

  reset_mask = env.episode_length_buf == 0
  if reset_mask.any():
    velocity.vel_command_b[reset_mask] = 0.0
    seg_left[reset_mask] = 0.0

  seg_left -= env.step_dt

  prog = min(1.0, float(env.common_step_counter) / float(max(1, ramp_iters * steps_per_iter)))
  cur_max_v = start_speed + (max_speed - start_speed) * prog
  cur_max_w = start_yaw + (max_yaw - start_yaw) * prog
  cur_combo_v = start_combo_speed + (max_combo_speed - start_combo_speed) * prog
  cur_combo_w = start_combo_yaw + (max_combo_yaw - start_combo_yaw) * prog

  new = (mode.mode_elapsed < env.step_dt * 1.5) | reset_mask | (seg_left <= 0.0)
  count = int(new.sum())
  if count:
    samples = torch.zeros((count, 3), device=env.device)
    u = torch.rand(count, device=env.device)
    # 20% brake/stationary, 22% fwd, 22% bwd, 20% pure turn (L/R 50/50), 16% combined
    fwd = (u >= 0.20) & (u < 0.42)
    bwd = (u >= 0.42) & (u < 0.64)
    turn = (u >= 0.64) & (u < 0.84)
    both = u >= 0.84

    if fwd.any():
      n = int(fwd.sum())
      samples[fwd, 0] = min_speed + torch.rand(n, device=env.device) * (cur_max_v - min_speed)
    if bwd.any():
      n = int(bwd.sum())
      samples[bwd, 0] = -(min_speed + torch.rand(n, device=env.device) * (cur_max_v - min_speed))
    if turn.any():
      n = int(turn.sum())
      sign = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      samples[turn, 2] = sign * (min_yaw + torch.rand(n, device=env.device) * (cur_max_w - min_yaw))
    if both.any():
      n = int(both.sum())
      s_vx = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      s_wz = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      samples[both, 0] = s_vx * (0.12 + torch.rand(n, device=env.device) * (cur_combo_v - 0.12))
      samples[both, 2] = s_wz * (0.12 + torch.rand(n, device=env.device) * (cur_combo_w - 0.12))

    goal[new] = samples
    seg_left[new] = min_seg_s + torch.rand(count, device=env.device) * (max_seg_s - min_seg_s)
    accel[new] = min_accel + torch.rand(count, device=env.device) * (max_accel - min_accel)

  moving = (mode.mode_elapsed >= 1.8) & (mode.time_left > 2.2)
  desired = torch.where(moving[:, None], goal, torch.zeros_like(goal))
  step_delta = (accel * env.step_dt)[:, None]
  delta = torch.clamp(desired - velocity.vel_command_b, -step_delta, step_delta)
  velocity.vel_command_b += delta
  velocity.vel_command_w[:] = velocity.vel_command_b
  velocity.is_standing_env[:] = False
  velocity.is_world_env[:] = False
  velocity.is_forward_env[:] = False


def make_v17_cfg() -> TrainConfig:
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

  # --- 3. Comprehensive Physics-Consistent Domain Randomization ---
  config.env.events['dr_upper_inertia'] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', body_names=('body', 'waist2')),
      'alpha_range': (-0.10, 0.14),
      'd_range': (-0.08, 0.08),
      't1_range': (-0.05, 0.05),
      't2_range': (-0.025, 0.025),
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

  # --- 4. Lateral-Crisis-Gated Narrow-Stance & High-Speed Tracking Rewards ---
  config.env.rewards['stand_still'] = RewardTermCfg(
    func=lift_aware_stand_still,
    weight=-1.5,
    params={'lin_threshold': 0.05, 'ang_threshold': 0.05, 'lift_grace_s': 1.5},
  )
  config.env.rewards['rew_lin_vel_xy'] = RewardTermCfg(
    func=drive_boosted_lin_vel_xy_v14,
    weight=5.5,
    params={'command_name': 'base_velocity', 'std': 0.22, 'lift_grace_s': 1.5, 'lift_scale': 0.25, 'drive_boost': 2.0},
  )
  config.env.rewards['rew_ang_vel_z'] = RewardTermCfg(
    func=drive_boosted_ang_vel_z_v17,
    weight=3.8,
    params={'command_name': 'base_velocity', 'std': 0.22, 'drive_boost': 2.0},
  )
  config.env.rewards['rew_front_wheel_lift_2w'] = RewardTermCfg(
    func=sharp_front_wheel_lift_2w,
    weight=18.0,
    params={'body_cfg': SceneEntityCfg('robot', body_names=('left_wheel_2', 'right_wheel_2'))},
  )
  config.env.rewards['pen_front_wheel_contact_2w'].weight = -2.0
  config.env.rewards['rew_front_wheel_contact_4w'].weight = 8.0
  config.env.rewards['rew_mode_reference_pose'] = RewardTermCfg(
    func=symmetric_reference_mode_pose_v14,
    weight=4.0,
    params={'asset_cfg': SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)},
  )

  # Strong upright & roll-damping guidance (NEVER attenuated in crisis -> drives instant recovery!)
  config.env.rewards['pen_ang_vel_xy'].weight = -1.2
  config.env.rewards['pen_lin_vel_z'].weight = -0.8
  config.env.rewards['pen_flat_orientation_l2'].weight = -5.0
  config.env.rewards['pen_action_rate'].weight = -0.05
  config.env.rewards['pen_action_smoothness'].weight = -0.01

  leg_cfg = SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)
  wheel_cfg = SceneEntityCfg(
    'robot',
    body_names=('left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'),
    preserve_order=True,
  )
  rear_wheel_cfg = SceneEntityCfg(
    'robot',
    body_names=('left_wheel_1', 'right_wheel_1'),
    preserve_order=True,
  )

  # Calm-gated strict symmetry & narrow stance (100% active normally; releases briefly during lateral push crisis).
  config.env.rewards['pen_feet_distance'] = RewardTermCfg(
    func=pen_feet_distance_v17,
    weight=-8.0,
    params={'asset_cfg': rear_wheel_cfg, 'min_feet_distance': 0.33, 'max_feet_distance': 0.38},
  )
  config.env.rewards['pen_leg_joint_mirror_v15'] = RewardTermCfg(
    func=pen_leg_joint_mirror_v17,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 3.0},
  )
  config.env.rewards['pen_leg_vel_mirror_v15'] = RewardTermCfg(
    func=pen_leg_vel_mirror_v17,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_hip_roll_yaw_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_v17,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 4.0},
  )
  config.env.rewards['pen_hip_roll_yaw_vel_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_vel_v17,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_wheel_span_v15'] = RewardTermCfg(
    func=pen_wheel_span_v17,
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
    func=pen_wheel_mirror_pos_v17,
    weight=-12.0,
    params={'body_cfg': wheel_cfg},
  )
  # Allow up to ~21 deg pitch lean in 2W for 1.0 m/s fast acceleration/braking + 260N push rejection.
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

  # --- 5. Randomized Reset + Lateral-Focused Sustained Push + High-Speed Schedule ---
  config.env.events['reset_unified_pose'] = EventTermCfg(
    func=reset_warm_pose_randomized_v16,
    mode='reset',
    params={'two_wheel_probability': 0.5},
  )
  config.env.events['mode_change_push'] = EventTermCfg(
    func=mode_change_push_v16,
    mode='step',
    params={'max_dv_xy': 0.42, 'max_dw_rp': 0.25, 'ramp_iters': 200},
  )
  config.env.events['periodic_vel_push'] = EventTermCfg(
    func=periodic_velocity_push_v16,
    mode='step',
    params={'max_dv_xy': 0.70, 'max_dw_xyz': 0.38, 'ramp_iters': 250},
  )
  config.env.events['external_wrench_push'] = EventTermCfg(func=external_wrench_push_v17, mode='step')
  config.env.events['low_speed_schedule'] = EventTermCfg(func=drive_schedule_v17, mode='step')
  config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '3072'))

  # Longer fine-grained convergence with low entropy_coef so action_std stays tight & steady (no drift!).
  config.agent.resume = False
  config.agent.clip_actions = 15.0
  config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '1800'))
  config.agent.save_interval = int(os.environ.get('GENSONG_SAVE_INTERVAL', '200'))
  config.agent.algorithm.num_mini_batches = int(os.environ.get('GENSONG_NUM_MINI_BATCHES', '8'))
  config.agent.algorithm.learning_rate = float(os.environ.get('GENSONG_LR', '2.5e-4'))
  config.agent.algorithm.schedule = 'adaptive'
  config.agent.algorithm.desired_kl = float(os.environ.get('GENSONG_DESIRED_KL', '0.008'))
  config.agent.algorithm.entropy_coef = float(os.environ.get('GENSONG_ENTROPY_COEF', '0.0004'))
  config.agent.logger = 'tensorboard'
  config.agent.experiment_name = 'gensong_unified_v1'
  config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage2_robust_highspeed_lateral_v17')
  return config


def main() -> None:
  os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
  os.environ['MUJOCO_GL'] = 'egl'
  os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
  device = 'cuda:0'

  configure_torch_backends()
  cfg = make_v17_cfg()

  log_root_path = (Path('logs') / 'rsl_rl' / cfg.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
  if cfg.agent.run_name:
    log_dir_name += f'_{cfg.agent.run_name}'
  log_dir = log_root_path / log_dir_name

  init_ckpt = os.environ.get('GENSONG_INIT_CKPT', DEFAULT_INIT_CKPT)
  print(f'[INFO] Logging v17 High-Speed + Lateral-Crisis Robust training in directory: {log_dir}', flush=True)
  print(f'[INFO] Warm-starting from healthy checkpoint: {init_ckpt}', flush=True)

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
    # Clamp drifted ankle/wheel std_param cleanly so long-horizon refinement stays crisp & steady.
    with torch.no_grad():
      dist = getattr(runner.alg.actor, 'distribution', None)
      if dist is not None and hasattr(dist, 'std_param'):
        dist.std_param.clamp_(max=0.42)
    runner.current_learning_iteration = 0
    print('[INFO] Loaded v16/model_600 actor+critic cleanly, symmetrized obs_normalizers, clamped init std_param<=0.42.', flush=True)

  runner.learn(num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == '__main__':
  main()
