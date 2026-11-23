"""Robust generalized symmetric 4W + 2W driving & mode-switching with Domain Randomization and External Force/Impulse Rejection (v16)."""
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
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from gensong_symmetry import gensong_symmetry_augmentation, symmetrize_normalizers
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
from unified_stage1_warm import reset_warm_pose

DEFAULT_INIT_CKPT = (
  'logs/rsl_rl/gensong_unified_v1/'
  '2026-11-21_00-16-34_stage2_narrow_sym_stable_v15/model_500.pt'
)


def reset_warm_pose_randomized_v16(
  env,
  env_ids,
  two_wheel_probability: float = 0.5,
) -> None:
  """Reset to 4W/2W warm pose with randomized initial heading, slight tilt, velocities, joint offsets, and cleared wrenches."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return

  dev = env.device
  n = len(env_ids)
  robot = env.scene['robot']

  if not hasattr(env, '_unified_start_two'):
    env._unified_start_two = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
  two = torch.rand(n, device=dev) < two_wheel_probability
  env._unified_start_two[env_ids] = two
  four = ~two

  # Clear any lingering external wrench on reset environments.
  if hasattr(env, '_v16_wrench_body_ids'):
    zeros = torch.zeros((n, len(env._v16_wrench_body_ids), 3), device=dev)
    robot.write_external_wrench_to_sim(zeros, zeros, env_ids=env_ids, body_ids=env._v16_wrench_body_ids)
  if hasattr(env, '_v16_push_rem'):
    env._v16_push_rem[env_ids] = 0.0
    env._v16_push_cd[env_ids] = 1.5 + torch.rand(n, device=dev) * 3.0
  if hasattr(env, '_v16_vpush_cd'):
    env._v16_vpush_cd[env_ids] = 1.5 + torch.rand(n, device=dev) * 3.0

  # Build clean root state directly from defaults (never read stale pre-forward root_link_pose_w!).
  root = robot.data.default_root_state[env_ids].clone()
  root[:, :3] += env.scene.env_origins[env_ids]
  root[four, 2] = env.scene.env_origins[env_ids[four], 2] + 1.4
  root[four, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
  root[:, 2] += 0.015  # Slight clearance so tilted/perturbed spawns never penetrate ground
  root[:, 7:] = 0.0

  # Randomize heading (full 360 deg), slight roll/pitch perturbation, and initial linear/angular velocities.
  roll = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.03
  pitch = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.03
  yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
  dq = quat_from_euler_xyz(roll, pitch, yaw)
  root[:, 3:7] = quat_mul(dq, root[:, 3:7])

  root[:, 7] = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.20
  root[:, 8] = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.15
  root[:, 10] = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.15
  root[:, 11] = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.25
  root[:, 12] = (torch.rand(n, device=dev) * 2.0 - 1.0) * 0.20
  robot.write_root_state_to_sim(root, env_ids=env_ids)

  # Build clean joint state directly from defaults + warm 4W pose + slight leg noise.
  if not hasattr(env, '_v16_leg_ids'):
    env._v16_leg_ids, _ = robot.find_joints(JOINTS, preserve_order=True)
    env._v16_four_joint_vals = [
      (robot.find_joints((jname,))[0][0], val)
      for jname, val in (
        ('joint_left_leg_3', 0.0),
        ('joint_left_leg_4', 0.6544984695),
        ('joint_left_leg_5', -1.308996939),
        ('joint_right_leg_3', 0.0),
        ('joint_right_leg_4', -0.6544984695),
        ('joint_right_leg_5', 1.308996939),
      )
    ]
  positions = robot.data.default_joint_pos[env_ids].clone()
  for jid, val in env._v16_four_joint_vals:
    positions[four, jid] = val
  leg_ids = env._v16_leg_ids
  positions[:, leg_ids] += (torch.rand((n, len(leg_ids)), device=dev) * 2.0 - 1.0) * 0.02
  velocities = torch.zeros_like(positions)
  velocities[:, leg_ids] = (torch.rand((n, len(leg_ids)), device=dev) * 2.0 - 1.0) * 0.08
  robot.write_joint_state_to_sim(positions, velocities, env_ids=env_ids)


def mode_change_push_v16(
  env,
  env_ids,
  max_dv_xy: float = 0.40,
  max_dw_rp: float = 0.25,
  ramp_iters: int = 200,
  steps_per_iter: int = 24,
) -> None:
  """Stronger post-switch velocity impulse (0.20->0.40 m/s) during mode transitions."""
  del env_ids
  mode = env.command_manager.get_term('wheel_mode')
  if not hasattr(env, '_v16_mode_pushed'):
    env._v16_mode_pushed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  reset_mask = (env.episode_length_buf == 0) | (mode.mode_elapsed < env.step_dt * 1.5)
  env._v16_mode_pushed[reset_mask] = False

  # Trigger ~0.15s - 0.8s after a mode switch (when lifting/lowering is active).
  switched = env.episode_length_buf.float() * env.step_dt > mode.mode_elapsed + 0.05
  ready = switched & (~env._v16_mode_pushed) & (mode.mode_elapsed >= 0.15) & (mode.mode_elapsed <= 1.2)
  if not ready.any():
    return
  fire = ready & (torch.rand(env.num_envs, device=env.device) < 0.08)
  ids = fire.nonzero(as_tuple=False).squeeze(-1)
  if len(ids) == 0:
    return
  env._v16_mode_pushed[ids] = True

  prog = min(1.0, float(env.common_step_counter) / float(max(1, ramp_iters * steps_per_iter)))
  scale = 0.50 + 0.50 * prog

  robot = env.scene['robot']
  vel_w = robot.data.root_link_vel_w[ids].clone()
  ang = torch.rand(len(ids), device=env.device) * (2.0 * math.pi)
  mag = (0.35 + 0.65 * torch.rand(len(ids), device=env.device)) * max_dv_xy * scale
  vel_w[:, 0] += mag * torch.cos(ang)
  vel_w[:, 1] += mag * torch.sin(ang)
  vel_w[:, 3] += (torch.rand(len(ids), device=env.device) * 2.0 - 1.0) * max_dw_rp * scale
  vel_w[:, 4] += (torch.rand(len(ids), device=env.device) * 2.0 - 1.0) * max_dw_rp * scale
  robot.write_root_link_velocity_to_sim(vel_w, env_ids=ids)


def periodic_velocity_push_v16(
  env,
  env_ids,
  max_dv_xy: float = 0.65,
  max_dw_xyz: float = 0.35,
  cooldown_range: tuple[float, float] = (2.5, 5.5),
  ramp_iters: int = 250,
  steps_per_iter: int = 24,
) -> None:
  """Periodic 360-deg velocity + angular impulses during standing, driving, turning, and switching."""
  del env_ids
  dev = env.device
  if not hasattr(env, '_v16_vpush_cd'):
    env._v16_vpush_cd = cooldown_range[0] + torch.rand(env.num_envs, device=dev) * (cooldown_range[1] - cooldown_range[0])

  env._v16_vpush_cd -= env.step_dt
  trigger = (env._v16_vpush_cd <= 0.0) & (env.episode_length_buf > 25)
  ids = trigger.nonzero(as_tuple=False).squeeze(-1)
  if len(ids) == 0:
    return

  prog = min(1.0, float(env.common_step_counter) / float(max(1, ramp_iters * steps_per_iter)))
  scale = 0.40 + 0.60 * prog

  robot = env.scene['robot']
  vel_w = robot.data.root_link_vel_w[ids].clone()
  n = len(ids)
  ang = torch.rand(n, device=dev) * (2.0 * math.pi)
  mag = (0.30 + 0.70 * torch.rand(n, device=dev)) * max_dv_xy * scale
  vel_w[:, 0] += mag * torch.cos(ang)
  vel_w[:, 1] += mag * torch.sin(ang)
  vel_w[:, 3] += (torch.rand(n, device=dev) * 2.0 - 1.0) * max_dw_xyz * scale
  vel_w[:, 4] += (torch.rand(n, device=dev) * 2.0 - 1.0) * max_dw_xyz * scale
  vel_w[:, 5] += (torch.rand(n, device=dev) * 2.0 - 1.0) * max_dw_xyz * scale
  robot.write_root_link_velocity_to_sim(vel_w, env_ids=ids)

  env._v16_vpush_cd[ids] = cooldown_range[0] + torch.rand(n, device=dev) * (cooldown_range[1] - cooldown_range[0])


def external_wrench_push_v16(
  env,
  env_ids,
  max_force_xy: float = 260.0,
  max_force_z: float = 60.0,
  max_torque_rp: float = 45.0,
  max_torque_yaw: float = 35.0,
  duration_range: tuple[float, float] = (0.20, 0.65),
  cooldown_range: tuple[float, float] = (2.5, 5.5),
  ramp_iters: int = 250,
  steps_per_iter: int = 24,
) -> None:
  """Sustained external force & torque pushes applied to robot torso ('body') in world frame."""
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
  scale = 0.35 + 0.65 * prog

  n = len(ids)
  ang = torch.rand(n, device=dev) * (2.0 * math.pi)
  f_mag = (0.35 + 0.65 * torch.rand(n, device=dev)) * max_force_xy * scale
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


def drive_schedule_v16(
  env,
  env_ids,
  max_speed: float = 0.60,
  min_speed: float = 0.15,
  max_yaw: float = 0.60,
  min_yaw: float = 0.15,
  combo_speed: float = 0.45,
  combo_yaw: float = 0.45,
  min_accel: float = 0.30,
  max_accel: float = 0.70,
  min_seg_s: float = 2.5,
  max_seg_s: float = 4.5,
) -> None:
  """Dynamic multi-segment symmetric driving + hard-braking schedule across wider speed range in BOTH 4W and 2W."""
  del env_ids
  mode = env.command_manager.get_term('wheel_mode')
  velocity = env.command_manager.get_term('base_velocity')
  if not hasattr(env, '_v16_goal'):
    env._v16_goal = torch.zeros((env.num_envs, 3), device=env.device)
    env._v16_seg_left = torch.zeros(env.num_envs, device=env.device)
    env._v16_accel = torch.full((env.num_envs,), 0.45, device=env.device)

  goal = env._v16_goal
  seg_left = env._v16_seg_left
  accel = env._v16_accel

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
    # 25% brake/stationary, 20% fwd, 20% bwd, 20% pure turn (L/R 50/50), 15% combined
    fwd = (u >= 0.25) & (u < 0.45)
    bwd = (u >= 0.45) & (u < 0.65)
    turn = (u >= 0.65) & (u < 0.85)
    both = u >= 0.85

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
      samples[both, 0] = s_vx * (0.10 + torch.rand(n, device=env.device) * (combo_speed - 0.10))
      samples[both, 2] = s_wz * (0.10 + torch.rand(n, device=env.device) * (combo_yaw - 0.10))

    goal[new] = samples
    seg_left[new] = min_seg_s + torch.rand(count, device=env.device) * (max_seg_s - min_seg_s)
    accel[new] = min_accel + torch.rand(count, device=env.device) * (max_accel - min_accel)

  moving = (mode.mode_elapsed >= 1.8) & (mode.time_left > 2.0)
  desired = torch.where(moving[:, None], goal, torch.zeros_like(goal))
  step_delta = (accel * env.step_dt)[:, None]
  delta = torch.clamp(desired - velocity.vel_command_b, -step_delta, step_delta)
  velocity.vel_command_b += delta
  velocity.vel_command_w[:] = velocity.vel_command_b
  velocity.is_standing_env[:] = False
  velocity.is_world_env[:] = False
  velocity.is_forward_env[:] = False


def make_v16_cfg() -> TrainConfig:
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  config = replace(TrainConfig.from_task(task), env=make_reference_cfg())

  # Mode windows 7.5-12.5s allow multiple dynamic command shifts + pushes + 2+ mode switches/episode.
  config.env.commands['wheel_mode'].resampling_time_range = (7.5, 12.5)
  config.env.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  config.env.commands['base_velocity'].init_velocity_prob = 0.0

  # Terminate fallen robots cleanly at 60 deg.
  config.env.terminations['fell_over'] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={'limit_angle': 1.05},
  )

  # --- 1. Actuator Communication Latency DR (0 - 40 ms randomized per env & periodically updated) ---
  for act in config.env.scene.entities['robot'].articulation.actuators:
    act.delay_min_lag = 0
    act.delay_max_lag = 2
    act.delay_hold_prob = 0.10
    act.delay_update_period = 200

  # --- 2. Realistic Sensor Observation Noise (Actor & ObsHistory ONLY; Critic stays clean privileged) ---
  config.env.observations['actor'].enable_corruption = True
  config.env.observations['obsHistory'].enable_corruption = True
  config.env.observations['critic'].enable_corruption = False
  actor_terms = config.env.observations['actor'].terms
  actor_terms['base_ang_vel'].noise = UniformNoiseCfg(n_min=-0.18, n_max=0.18)
  actor_terms['proj_gravity'].noise = UniformNoiseCfg(n_min=-0.045, n_max=0.045)
  actor_terms['joint_pos'].noise = UniformNoiseCfg(n_min=-0.02, n_max=0.02)
  actor_terms['joint_vel'].noise = UniformNoiseCfg(n_min=-0.60, n_max=0.60)
  # Ensure obsHistory mirrors the exact corrupted actor terms.
  hist_terms = config.env.observations['obsHistory'].terms
  for k in ('base_ang_vel', 'proj_gravity', 'joint_pos', 'joint_vel'):
    hist_terms[k].noise = actor_terms[k].noise

  # --- 3. Comprehensive Physics Domain Randomization ---
  # Physics-consistent upper-body mass, inertia, and CoM randomization (payload + CoM shift!).
  config.env.events['dr_upper_inertia'] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', body_names=('body', 'waist2')),
      'alpha_range': (-0.10, 0.14),  # ~0.82x - 1.32x torso/waist mass & inertia
      'd_range': (-0.08, 0.08),
      't1_range': (-0.05, 0.05),  # CoM X +-5cm
      't2_range': (-0.025, 0.025),  # CoM Y +-2.5cm
      't3_range': (-0.05, 0.05),  # CoM Z +-5cm
    },
  )
  # Leg & arm link physics-consistent mass + inertia scaling (~0.85x - 1.17x).
  config.env.events['dr_limb_mass'] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode='startup',
    params={
      'asset_cfg': SceneEntityCfg('robot', body_names=(r'.*_leg_.*', r'.*_arm_.*')),
      'alpha_range': (-0.08, 0.08),
    },
  )
  # Ground & wheel contact friction randomization (slick tile 0.35 -> high-grip rubber 1.50).
  config.env.events['rear_wheel_physics_material'].params['ranges'] = (0.35, 1.50)
  config.env.events['rear_wheel_physics_material'].params['shared_random'] = True
  config.env.events['front_wheel_physics_material'].params['ranges'] = (0.005, 0.08)
  config.env.events['front_wheel_physics_material'].params['shared_random'] = True
  config.env.events['robot_physics_material'].params['ranges'] = (0.40, 1.00)

  # Actuator PD gains (+-25% every episode!), effort limits (+-25%), joint friction, armature, and encoder bias.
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

  # --- 4. Core v15 Narrow-Stance, Strict-Symmetry, & Stability Rewards ---
  config.env.rewards['stand_still'] = RewardTermCfg(
    func=lift_aware_stand_still,
    weight=-1.5,
    params={'lin_threshold': 0.05, 'ang_threshold': 0.05, 'lift_grace_s': 1.5},
  )
  config.env.rewards['rew_lin_vel_xy'] = RewardTermCfg(
    func=drive_boosted_lin_vel_xy_v14,
    weight=5.0,
    params={'command_name': 'base_velocity', 'std': 0.16, 'lift_grace_s': 1.5, 'lift_scale': 0.25, 'drive_boost': 2.0},
  )
  config.env.rewards['rew_ang_vel_z'] = RewardTermCfg(
    func=drive_boosted_ang_vel_z_v14,
    weight=3.5,
    params={'command_name': 'base_velocity', 'std': 0.16, 'drive_boost': 2.0},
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

  config.env.rewards['pen_feet_distance'].weight = -8.0
  config.env.rewards['pen_feet_distance'].params['min_feet_distance'] = 0.33
  config.env.rewards['pen_feet_distance'].params['max_feet_distance'] = 0.38

  config.env.rewards['pen_ang_vel_xy'].weight = -1.0
  config.env.rewards['pen_lin_vel_z'].weight = -0.8
  config.env.rewards['pen_flat_orientation_l2'].weight = -4.0
  config.env.rewards['pen_action_rate'].weight = -0.05
  config.env.rewards['pen_action_smoothness'].weight = -0.01

  leg_cfg = SceneEntityCfg('robot', joint_names=JOINTS, preserve_order=True)
  wheel_cfg = SceneEntityCfg(
    'robot',
    body_names=('left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'),
    preserve_order=True,
  )

  config.env.rewards['pen_leg_joint_mirror_v15'] = RewardTermCfg(
    func=pen_leg_joint_mirror_v15,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 3.0},
  )
  config.env.rewards['pen_leg_vel_mirror_v15'] = RewardTermCfg(
    func=pen_leg_vel_mirror_v15,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_hip_roll_yaw_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_v15,
    weight=-1.0,
    params={'asset_cfg': leg_cfg, 'l2_scale': 25.0, 'l1_scale': 4.0},
  )
  config.env.rewards['pen_hip_roll_yaw_vel_v15'] = RewardTermCfg(
    func=pen_hip_roll_yaw_vel_v15,
    weight=-0.5,
    params={'asset_cfg': leg_cfg},
  )
  config.env.rewards['pen_wheel_span_v15'] = RewardTermCfg(
    func=pen_wheel_span_v15,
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
    func=pen_wheel_mirror_pos,
    weight=-12.0,
    params={'body_cfg': wheel_cfg},
  )
  # Allow up to ~18.5 deg lean in 2W to absorb 260N external pushes cleanly before penalizing excess pitch.
  config.env.rewards['pen_excess_pitch_2w_v15'] = RewardTermCfg(
    func=pen_excess_pitch_2w_v15,
    weight=-8.0,
    params={'deadzone': 0.32},
  )

  config.env.metrics = {
    'raw_' + name: MetricsTermCfg(func=term.func, params=term.params.copy())
    for name, term in config.env.rewards.items()
    if term is not None and inspect.isfunction(term.func)
  }

  # --- 5. Randomized Reset + External Force/Torque & Velocity Impulse Disturbances ---
  config.env.events['reset_unified_pose'] = EventTermCfg(
    func=reset_warm_pose_randomized_v16,
    mode='reset',
    params={'two_wheel_probability': 0.5},
  )
  config.env.events['mode_change_push'] = EventTermCfg(func=mode_change_push_v16, mode='step')
  config.env.events['periodic_vel_push'] = EventTermCfg(func=periodic_velocity_push_v16, mode='step')
  config.env.events['external_wrench_push'] = EventTermCfg(func=external_wrench_push_v16, mode='step')
  config.env.events['low_speed_schedule'] = EventTermCfg(func=drive_schedule_v16, mode='step')
  config.env.scene.num_envs = int(os.environ.get('GENSONG_TRAIN_ENVS', '3072'))

  # Clean warm-start from ultra-healthy v15/model_500.pt with exact 2x PPO symmetry.
  config.agent.resume = False
  config.agent.clip_actions = 15.0
  config.agent.max_iterations = int(os.environ.get('GENSONG_TRAIN_ITERS', '1000'))
  config.agent.save_interval = int(os.environ.get('GENSONG_SAVE_INTERVAL', '200'))
  config.agent.algorithm.num_mini_batches = int(os.environ.get('GENSONG_NUM_MINI_BATCHES', '8'))
  config.agent.algorithm.learning_rate = float(os.environ.get('GENSONG_LR', '3e-4'))
  config.agent.algorithm.schedule = 'adaptive'
  config.agent.algorithm.desired_kl = float(os.environ.get('GENSONG_DESIRED_KL', '0.01'))
  config.agent.algorithm.entropy_coef = float(os.environ.get('GENSONG_ENTROPY_COEF', '0.0015'))
  config.agent.logger = 'tensorboard'
  config.agent.experiment_name = 'gensong_unified_v1'
  config.agent.run_name = os.environ.get('GENSONG_RUN_NAME', 'stage2_robust_dr_push_v16')
  return config


def main() -> None:
  os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
  os.environ['MUJOCO_GL'] = 'egl'
  os.environ['MUJOCO_EGL_DEVICE_ID'] = '0'
  device = 'cuda:0'

  configure_torch_backends()
  cfg = make_v16_cfg()

  log_root_path = (Path('logs') / 'rsl_rl' / cfg.agent.experiment_name).resolve()
  log_dir_name = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
  if cfg.agent.run_name:
    log_dir_name += f'_{cfg.agent.run_name}'
  log_dir = log_root_path / log_dir_name

  init_ckpt = os.environ.get('GENSONG_INIT_CKPT', DEFAULT_INIT_CKPT)
  print(f'[INFO] Logging v16 Robust DR+Push training in directory: {log_dir}', flush=True)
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
    # Load actor & critic weights cleanly with a fresh optimizer & exact symmetrized obs normalizers.
    runner.load(init_ckpt, load_cfg={'actor': True, 'critic': True}, strict=True, map_location=device)
    symmetrize_normalizers(runner.alg.actor, runner.alg.critic)
    runner.current_learning_iteration = 0
    print('[INFO] Loaded v15/model_500 actor+critic cleanly and symmetrized obs_normalizers.', flush=True)

  runner.learn(num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True)
  env.close()


if __name__ == '__main__':
  main()
