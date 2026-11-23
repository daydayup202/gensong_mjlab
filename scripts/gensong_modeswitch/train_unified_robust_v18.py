"""Full-convergence, physics-calibrated robust high-speed (±1.0 m/s) symmetric 4W + 2W control (v18).

Key upgrades over v17 to achieve flat, well-fitted convergence across all training & eval metrics:
1. Warm-start from v17/model_600.pt (already 100% on 0.4/0.8/1.0 m/s & switch_dv=0.25).
2. Mutually-exclusive, physics-calibrated disturbance scheduler (no simultaneous wrench + vel-impulse
   collisions, no physically impossible 260N x 0.65s + 50Nm lateral kills on a 0.355m track):
   - 65% sustained torso wrenches:
       * 50% body-frame lateral (±90° ± 30°): 80–205 N for 0.22–0.36 s, torque_rp <= 18 N·m
       * 50% longitudinal / diagonal (360°):  90–260 N for 0.22–0.45 s, torque_rp <= 25 N·m
   - 35% elliptical velocity impulses: dv_x <= 0.68 m/s, dv_y <= 0.45 m/s, dw_rp <= 0.26 rad/s
   - Mode-change pushes never overlap an active wrench push and enforce a post-push cooldown.
3. Stronger stand_still braking (-3.0) eliminating late-iteration 4W stationary creep (~0.11 m/s).
4. Tight convergence hyperparameters: entropy_coef=0.0001, desired_kl=0.006, lr=2.0e-4,
   init std_param <= 0.36, 1800 iterations so mean_reward, mean_episode_length, Loss/value,
   Policy/mean_std, fell_over, and time_out all converge to a clean flat plateau.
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
from train_unified_robust_v17 import (
  drive_boosted_ang_vel_z_v17,
  pen_feet_distance_v17,
  pen_hip_roll_yaw_v17,
  pen_hip_roll_yaw_vel_v17,
  pen_leg_joint_mirror_v17,
  pen_leg_vel_mirror_v17,
  pen_wheel_mirror_pos_v17,
  pen_wheel_span_v17,
)
from train_unified_speed_v12 import (
  lift_aware_stand_still,
  sharp_front_wheel_lift_2w,
)
from train_unified_symmetric_v14 import (
  drive_boosted_lin_vel_xy_v14,
  symmetric_reference_mode_pose_v14,
)
from train_unified_symmetric_v15 import (
  NOMINAL_FRONT_WHEEL_SPAN,
  NOMINAL_REAR_WHEEL_SPAN,
  pen_excess_pitch_2w_v15,
)
from unified_stage1_reference_v3 import JOINTS, make_reference_cfg

DEFAULT_INIT_CKPT = (
  'logs/rsl_rl/gensong_unified_v1/'
  '2026-11-21_09-08-05_stage2_robust_highspeed_lateral_v17/model_600.pt'
)


def _heading_yaw(quat: torch.Tensor) -> torch.Tensor:
  return torch.atan2(
    2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
    1.0 - 2.0 * (quat[:, 2] * quat[:, 2] + quat[:, 3] * quat[:, 3]),
  )


def mode_change_push_v18(
  env,
  env_ids,
  max_dv_x: float = 0.40,
  max_dv_y: float = 0.30,
  max_dw_rp: float = 0.20,
  ramp_iters: int = 100,
  steps_per_iter: int = 24,
) -> None:
  """Transition-time velocity impulse that never overlaps an active external wrench push."""
  del env_ids
  dev = env.device
  mode = env.command_manager.get_term('wheel_mode')
  if not hasattr(env, '_v16_mode_pushed'):
    env._v16_mode_pushed = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)

  reset_mask = (env.episode_length_buf == 0) | (mode.mode_elapsed < env.step_dt * 1.5)
  env._v16_mode_pushed[reset_mask] = False

  switched = env.episode_length_buf.float() * env.step_dt > mode.mode_elapsed + 0.05
  wrench_idle = (
    env._v16_push_rem <= 0.0
    if hasattr(env, '_v16_push_rem')
    else torch.ones(env.num_envs, dtype=torch.bool, device=dev)
  )
  ready = switched & wrench_idle & (~env._v16_mode_pushed) & (mode.mode_elapsed >= 0.15) & (mode.mode_elapsed <= 1.2)
  if not ready.any():
    return
  fire = ready & (torch.rand(env.num_envs, device=dev) < 0.08)
  ids = fire.nonzero(as_tuple=False).squeeze(-1)
  if len(ids) == 0:
    return
  env._v16_mode_pushed[ids] = True

  prog = min(1.0, float(env.common_step_counter) / float(max(1, ramp_iters * steps_per_iter)))
  scale = 0.70 + 0.30 * prog

  robot = env.scene['robot']
  vel_w = robot.data.root_link_vel_w[ids].clone()
  yaw = _heading_yaw(robot.data.root_link_quat_w[ids])
  n = len(ids)
  rel_ang = torch.rand(n, device=dev) * (2.0 * math.pi)
  r = (0.35 + 0.65 * torch.rand(n, device=dev)) * scale
  dv_bx = r * max_dv_x * torch.cos(rel_ang)
  dv_by = r * max_dv_y * torch.sin(rel_ang)
  cy, sy = torch.cos(yaw), torch.sin(yaw)
  vel_w[:, 0] += dv_bx * cy - dv_by * sy
  vel_w[:, 1] += dv_bx * sy + dv_by * cy
  vel_w[:, 3] += (torch.rand(n, device=dev) * 2.0 - 1.0) * max_dw_rp * scale
  vel_w[:, 4] += (torch.rand(n, device=dev) * 2.0 - 1.0) * max_dw_rp * scale
  robot.write_root_link_velocity_to_sim(vel_w, env_ids=ids)

  if hasattr(env, '_v16_push_cd'):
    env._v16_push_cd[ids] = torch.maximum(env._v16_push_cd[ids], torch.full((n,), 2.2, device=dev))


def calibrated_disturbance_v18(
  env,
  env_ids,
  wrench_prob: float = 0.65,
  lateral_focus_prob: float = 0.50,
  lat_force_range: tuple[float, float] = (80.0, 205.0),
  lat_dur_range: tuple[float, float] = (0.22, 0.36),
  lat_torque_rp: float = 18.0,
  omni_force_range: tuple[float, float] = (90.0, 260.0),
  omni_dur_range: tuple[float, float] = (0.22, 0.45),
  omni_torque_rp: float = 25.0,
  max_force_z: float = 40.0,
  max_torque_yaw: float = 25.0,
  imp_dv_x: float = 0.68,
  imp_dv_y: float = 0.45,
  imp_dw_rp: float = 0.26,
  imp_dw_yaw: float = 0.32,
  cooldown_range: tuple[float, float] = (3.2, 5.8),
  ramp_iters: int = 100,
  steps_per_iter: int = 24,
) -> None:
  """Unified, mutually-exclusive disturbance scheduler calibrated to the survivable high-intensity boundary."""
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
  scale = 0.70 + 0.30 * prog

  n = len(ids)
  is_wrench = torch.rand(n, device=dev) < wrench_prob
  w_ids = ids[is_wrench]
  v_ids = ids[~is_wrench]

  if len(w_ids) > 0:
    nw = len(w_ids)
    yaw = _heading_yaw(robot.data.root_link_quat_w[w_ids])
    lat_mask = torch.rand(nw, device=dev) < lateral_focus_prob
    lat_side = torch.where(torch.rand(nw, device=dev) < 0.5, 0.5 * math.pi, -0.5 * math.pi)
    lat_jitter = (torch.rand(nw, device=dev) * 2.0 - 1.0) * math.radians(30.0)
    ang_lat = yaw + lat_side + lat_jitter
    # Non-lateral cone centered around forward/backward (±60 deg around 0 or pi)
    lon_side = torch.where(torch.rand(nw, device=dev) < 0.5, 0.0, math.pi)
    lon_jitter = (torch.rand(nw, device=dev) * 2.0 - 1.0) * math.radians(60.0)
    ang_lon = yaw + lon_side + lon_jitter
    ang = torch.where(lat_mask, ang_lat, ang_lon)

    f_lat = (lat_force_range[0] + torch.rand(nw, device=dev) * (lat_force_range[1] - lat_force_range[0])) * scale
    f_lon = (omni_force_range[0] + torch.rand(nw, device=dev) * (omni_force_range[1] - omni_force_range[0])) * scale
    f_mag = torch.where(lat_mask, f_lat, f_lon)

    dur_lat = lat_dur_range[0] + torch.rand(nw, device=dev) * (lat_dur_range[1] - lat_dur_range[0])
    dur_lon = omni_dur_range[0] + torch.rand(nw, device=dev) * (omni_dur_range[1] - omni_dur_range[0])
    dur = torch.where(lat_mask, dur_lat, dur_lon)

    trp_lim = torch.where(lat_mask, torch.full((nw,), lat_torque_rp, device=dev), torch.full((nw,), omni_torque_rp, device=dev)) * scale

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
    r = (0.30 + 0.70 * torch.rand(nv, device=dev)) * scale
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


def drive_schedule_v18(
  env,
  env_ids,
  max_speed: float = 1.00,
  min_speed: float = 0.15,
  max_yaw: float = 1.00,
  min_yaw: float = 0.15,
  max_combo_speed: float = 0.75,
  max_combo_yaw: float = 0.75,
  min_accel: float = 0.45,
  max_accel: float = 1.05,
  min_seg_s: float = 2.5,
  max_seg_s: float = 4.5,
) -> None:
  """Full ±1.00 m/s & ±1.00 rad/s symmetric driving + crisp pre-switch braking schedule (no ramp delay)."""
  del env_ids
  mode = env.command_manager.get_term('wheel_mode')
  velocity = env.command_manager.get_term('base_velocity')
  if not hasattr(env, '_v18_goal'):
    env._v18_goal = torch.zeros((env.num_envs, 3), device=env.device)
    env._v18_seg_left = torch.zeros(env.num_envs, device=env.device)
    env._v18_accel = torch.full((env.num_envs,), 0.65, device=env.device)

  goal = env._v18_goal
  seg_left = env._v18_seg_left
  accel = env._v18_accel

  reset_mask = env.episode_length_buf == 0
  if reset_mask.any():
    velocity.vel_command_b[reset_mask] = 0.0
    seg_left[reset_mask] = 0.0

  seg_left -= env.step_dt

  new = (mode.mode_elapsed < env.step_dt * 1.5) | reset_mask | (seg_left <= 0.0)
  count = int(new.sum())
  if count:
    samples = torch.zeros((count, 3), device=env.device)
    u = torch.rand(count, device=env.device)
    # 22% stationary hold, 22% fwd, 22% bwd, 18% pure turn, 16% combined
    fwd = (u >= 0.22) & (u < 0.44)
    bwd = (u >= 0.44) & (u < 0.66)
    turn = (u >= 0.66) & (u < 0.84)
    both = u >= 0.84

    if fwd.any():
      n = int(fwd.sum())
      samples[fwd, 0] = min_speed + torch.rand(n, device=env.device) * (max_speed - min_speed)
    if bwd.any():
      n = int(bwd.sum())
      samples[bwd, 0] = -(min_speed + torch.rand(n, device=env.device) * (max_speed - min_speed))
    if turn.any():
      n = int(turn.sum())
      sign = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      samples[turn, 2] = sign * (min_yaw + torch.rand(n, device=env.device) * (max_yaw - min_yaw))
    if both.any():
      n = int(both.sum())
      s_vx = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      s_wz = torch.where(torch.rand(n, device=env.device) < 0.5, -1.0, 1.0)
      samples[both, 0] = s_vx * (0.12 + torch.rand(n, device=env.device) * (max_combo_speed - 0.12))
      samples[both, 2] = s_wz * (0.12 + torch.rand(n, device=env.device) * (max_combo_yaw - 0.12))

    goal[new] = samples
    seg_left[new] = min_seg_s + torch.rand(count, device=env.device) * (max_seg_s - min_seg_s)
    accel[new] = min_accel + torch.rand(count, device=env.device) * (max_accel - min_accel)

  moving = (mode.mode_elapsed >= 1.8) & (mode.time_left > 2.4)
  desired = torch.where(moving[:, None], goal, torch.zeros_like(goal))
  step_delta = (accel * env.step_dt)[:, None]
  delta = torch.clamp(desired - velocity.vel_command_b, -step_delta, step_delta)
  velocity.vel_command_b += delta
  velocity.vel_command_w[:] = velocity.vel_command_b
  velocity.is_standing_env[:] = False
  velocity.is_world_env[:] = False
  velocity.is_forward_env[:] = False


def make_v18_cfg() -> TrainConfig:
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

  # --- 4. Rewards: Stronger Stand-Still Braking + Calm-Gated Symmetry + High-Speed Tracking ---
  config.env.rewards['stand_still'] = RewardTermCfg(
    func=lift_aware_stand_still,
    weight=-3.0,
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

  # --- 5. Randomized Reset + Calibrated Non-Overlapping Disturbances + Full ±1.0 m/s Schedule ---
  config.env.events['reset_unified_pose'] = EventTermCfg(
    func=reset_warm_pose_randomized_v16,
    mode='reset',
    params={'two_wheel_probability': 0.5},
  )
  config.env.events['mode_change_push'] = EventTermCfg(func=mode_change_push_v18, mode='step')
  config.env.events['calibrated_disturbance'] = EventTermCfg(func=calibrated_disturbance_v18, mode='step')
  config.env.events['low_speed_schedule'] = EventTermCfg(func=drive_schedule_v18, mode='step')
  config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '3072'))

  # Smooth, clean full-convergence PPO hyperparameters.
  config.agent.resume = False
  config.agent.clip_actions = 15.0
  config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '1800'))
  config.agent.save_interval = int(os.environ.get('GENSONG_SAVE_INTERVAL', '200'))
  config.agent.algorithm.num_mini_batches = int(os.environ.get('GENSONG_NUM_MINI_BATCHES', '8'))
  config.agent.algorithm.learning_rate = float(os.environ.get('GENSONG_LR', '2.0e-4'))
  config.agent.algorithm.schedule = 'adaptive'
  config.agent.algorithm.desired_kl = float(os.environ.get('GENSONG_DESIRED_KL', '0.006'))
  config.agent.algorithm.entropy_coef = float(os.environ.get('GENSONG_ENTROPY_COEF', '0.0001'))
  config.agent.logger = 'tensorboard'
  config.agent.experiment_name = 'gensong_unified_v1'
  config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage2_robust_converged_v18')
  return config


def main() -> None:
  os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
  os.environ['MUJOCO_GL'] = 'egl'
  os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
  device = 'cuda:0'

  configure_torch_backends()
  cfg = make_v18_cfg()

  log_root_path = (Path('logs') / 'rsl_rl' / cfg.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
  if cfg.agent.run_name:
    log_dir_name += f'_{cfg.agent.run_name}'
  log_dir = log_root_path / log_dir_name

  init_ckpt = os.environ.get('GENSONG_INIT_CKPT', DEFAULT_INIT_CKPT)
  print(f'[INFO] Logging v18 Full-Convergence Robust High-Speed training in directory: {log_dir}', flush=True)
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
    with torch.no_grad():
      dist = getattr(runner.alg.actor, 'distribution', None)
      if dist is not None and hasattr(dist, 'std_param'):
        dist.std_param.clamp_(max=0.36)
    runner.current_learning_iteration = 0
    print('[INFO] Loaded v17/model_600 actor+critic cleanly, symmetrized obs_normalizers, clamped init std_param<=0.36.', flush=True)

  runner.learn(num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == '__main__':
  main()
