"""Environment configurations for Gensong Sim-to-Real (Stage 1: 4W, Stage 2: 2W)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  SIM2REAL_2W_WHEEL_TORQUE_SCALE,
  SIM2REAL_4W_LEG_ACTION_SCALE,
  SIM2REAL_4W_WHEEL_VEL_CLIP,
  SIM2REAL_4W_WHEEL_VEL_SCALE,
  SIM2REAL_ALL_ACTIVE_JOINTS,
  SIM2REAL_ILLEGAL_CONTACT_BODIES,
  SIM2REAL_LEG_JOINTS,
  SIM2REAL_POS_OBS_JOINTS,
  SIM2REAL_UPPER_JOINTS,
  SIM2REAL_WHEEL_JOINTS,
  get_gensong_sim2real_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointEffortActionCfg, JointVelocityActionCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import BuiltinSensorCfg, ContactMatch, ContactSensorCfg, ObjRef
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.gensong_sim2real import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

SIM2REAL_HISTORY_LENGTH: int = 8
SIM2REAL_SINGLE_OBS_DIM: int = 81  # 3 + 3 + 5 + 22 + 24 + 24
SIM2REAL_ACTOR_OBS_DIM: int = SIM2REAL_SINGLE_OBS_DIM * SIM2REAL_HISTORY_LENGTH  # 648


def _make_sim2real_env_cfg(
  mode: Literal["4w", "2w"] = "4w",
  wheel_mode: Literal["velocity", "torque"] | None = None,
  enable_dr: bool = True,
  play: bool = False,
  sysid_path: Path | None = None,
) -> ManagerBasedRlEnvCfg:
  resolved_wheel_mode: Literal["velocity", "torque"] = (
    wheel_mode if wheel_mode is not None else ("velocity" if mode == "4w" else "torque")
  )
  use_dr = enable_dr and not play

  # --- Sensors (IMU site sensors track dr.site_quat randomization) ---
  imu_quat_sensor = BuiltinSensorCfg(
    name="imu_quat",
    sensor_type="framequat",
    obj=ObjRef(type="site", name="imu", entity="robot"),
  )
  imu_gyro_sensor = BuiltinSensorCfg(
    name="imu_gyro",
    sensor_type="gyro",
    obj=ObjRef(type="site", name="imu", entity="robot"),
  )
  wheel_contacts = ContactSensorCfg(
    name="wheel_contacts",
    primary=ContactMatch(
      mode="body",
      pattern=r"(left|right)_wheel_[12]",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=2,
  )
  illegal_contacts = ContactSensorCfg(
    name="illegal_contacts",
    primary=ContactMatch(
      mode="body",
      pattern="|".join(f"^{b}$" for b in SIM2REAL_ILLEGAL_CONTACT_BODIES),
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )

  # --- Actor Observations (81D * 8 = 648D, pure proprioceptive, zero height-scan) ---
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.imu_ang_vel,
      params={"sensor_name": "robot/imu_gyro"},
      scale=0.25,
      noise=Unoise(n_min=-0.12, n_max=0.12),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.imu_projected_gravity,
      params={"sensor_name": "robot/imu_quat"},
      noise=Unoise(n_min=-0.035, n_max=0.035),
    ),
    "commands": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "sim2real_cmd"},
    ),
    "joint_pos_rel": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=SIM2REAL_POS_OBS_JOINTS, preserve_order=True
        ),
        "biased": True,
      },
      noise=Unoise(n_min=-0.015, n_max=0.015),
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=SIM2REAL_ALL_ACTIVE_JOINTS, preserve_order=True
        )
      },
      scale=0.05,
      noise=Unoise(n_min=-0.60, n_max=0.60),
    ),
    "last_action": ObservationTermCfg(
      func=mdp.last_action_24d_padded,
      params={"upper_pad_dim": 12},
    ),
  }

  # --- Privileged Critic Observations (noise-free, separate group -> independent history) ---
  critic_terms = {
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.imu_ang_vel,
      params={"sensor_name": "robot/imu_gyro"},
      scale=0.25,
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.imu_projected_gravity,
      params={"sensor_name": "robot/imu_quat"},
    ),
    "commands": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "sim2real_cmd"},
    ),
    "joint_pos_rel": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=SIM2REAL_POS_OBS_JOINTS, preserve_order=True
        )
      },
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=SIM2REAL_ALL_ACTIVE_JOINTS, preserve_order=True
        )
      },
      scale=0.05,
    ),
    "last_action": ObservationTermCfg(
      func=mdp.last_action_24d_padded,
      params={"upper_pad_dim": 12},
    ),
    "wheel_contact_forces": ObservationTermCfg(
      func=mdp.privileged_wheel_contact_forces,
      params={"sensor_name": "wheel_contacts"},
    ),
    "wheel_slip": ObservationTermCfg(func=mdp.privileged_wheel_slip),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=use_dr,
      history_length=SIM2REAL_HISTORY_LENGTH,
      flatten_history_dim=True,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
    ),
  }

  # --- Actions (12D lower-body active + upper-body 13 joints held safely at default_q) ---
  locked_upper = ("joint_head",) + SIM2REAL_UPPER_JOINTS
  if resolved_wheel_mode == "velocity":
    wheel_action = JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=SIM2REAL_WHEEL_JOINTS,
      scale=SIM2REAL_4W_WHEEL_VEL_SCALE,
      use_default_offset=False,
      clip={".*wheel_1": (-SIM2REAL_4W_WHEEL_VEL_CLIP, SIM2REAL_4W_WHEEL_VEL_CLIP)},
    )
  else:
    wheel_action = JointEffortActionCfg(
      entity_name="robot",
      actuator_names=SIM2REAL_WHEEL_JOINTS,
      scale=SIM2REAL_2W_WHEEL_TORQUE_SCALE,
      clip={
        ".*wheel_1": (-SIM2REAL_2W_WHEEL_TORQUE_SCALE, SIM2REAL_2W_WHEEL_TORQUE_SCALE)
      },
    )

  actions = {
    "leg_pos": mdp.LegPositionWithLockedUpperActionCfg(
      entity_name="robot",
      active_joint_names=SIM2REAL_LEG_JOINTS,
      locked_joint_names=locked_upper,
      scale=SIM2REAL_4W_LEG_ACTION_SCALE,
      clip_raw=10.0,
    ),
    "wheel_cmd": wheel_action,
  }

  # --- Commands (unified 5D slot) ---
  commands: dict[str, CommandTermCfg] = {
    "sim2real_cmd": mdp.Sim2RealCommandCfg(
      mode_value=mdp.SIM2REAL_MODE_4W if mode == "4w" else mdp.SIM2REAL_MODE_2W,
      nominal_height=1.288 if mode == "4w" else 1.318,
      height_range=(1.288, 1.288) if mode == "4w" else (1.318, 1.318),
      lin_vel_x_range=(-0.50, 0.80) if mode == "4w" else (-0.40, 0.60),
      ang_vel_z_range=(-0.60, 0.60),
      rel_standing_envs=0.25 if not play else 0.0,
    )
  }

  # --- Events & Startup/Reset Split Domain Randomization (avoids Warp set_const cliff) ---
  events: dict[str, EventTermCfg | None] = {
    "reset_base": EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-math.pi, math.pi)},
        "velocity_range": {},
      },
    ),
    "reset_joints": EventTermCfg(
      func=envs_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.02, 0.02),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=SIM2REAL_LEG_JOINTS),
      },
    ),
  }

  if use_dr:
    events.update(
      {
        # Startup-only inertial DR (never triggers per-reset MuJoCo Warp set_const)
        "dr_torso_payload": EventTermCfg(
          func=dr.body_mass,
          mode="startup",
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("body",)),
            "ranges": (-3.0, 8.0),
            "operation": "add",
          },
        ),
        "dr_torso_com": EventTermCfg(
          func=dr.body_com_offset,
          mode="startup",
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("body",)),
            "ranges": {0: (-0.03, 0.03), 1: (-0.015, 0.015), 2: (-0.03, 0.03)},
            "operation": "add",
          },
        ),
        "dr_link_inertia": EventTermCfg(
          func=dr.pseudo_inertia,
          mode="startup",
          params={
            "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
            "alpha_range": (-0.08, 0.08),
          },
        ),
        # Reset-time non-inertial DR
        "dr_wheel1_friction": EventTermCfg(
          func=dr.geom_friction,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_wheel_1_collision",)),
            "ranges": {0: (0.40, 1.30), 1: (0.005, 0.05), 2: (0.0005, 0.01)},
            "operation": "abs",
            "shared_random": True,
          },
        ),
        # Passive double-row omni-wheel: low lateral/longitudinal roller resistance
        "dr_wheel2_omni_friction": EventTermCfg(
          func=dr.geom_friction,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_wheel_2_collision",)),
            "ranges": {0: (0.02, 0.12), 1: (0.0005, 0.005), 2: (0.0002, 0.002)},
            "operation": "abs",
            "shared_random": True,
          },
        ),
        "dr_pd_gains": EventTermCfg(
          func=dr.pd_gains,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", actuator_names=(r"(?!.*wheel).*",)),
            "kp_range": (0.80, 1.20),
            "kd_range": (0.80, 1.20),
            "operation": "scale",
          },
        ),
        "dr_effort_limits": EventTermCfg(
          func=dr.effort_limits,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
            "effort_limit_range": (0.85, 1.05),
            "operation": "scale",
          },
        ),
        "dr_leg_damping": EventTermCfg(
          func=dr.joint_damping,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=SIM2REAL_LEG_JOINTS),
            "ranges": (0.70, 1.50),
            "operation": "scale",
          },
        ),
        "dr_wheel1_deadzone": EventTermCfg(
          func=dr.joint_friction,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=SIM2REAL_WHEEL_JOINTS),
            "ranges": (0.15, 0.45),
            "operation": "abs",
          },
        ),
        "dr_encoder_bias": EventTermCfg(
          func=dr.encoder_bias,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=SIM2REAL_POS_OBS_JOINTS),
            "bias_range": (-0.02, 0.02),
          },
        ),
        "dr_imu_mount": EventTermCfg(
          func=dr.site_quat,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", site_names=("imu",)),
            "roll_range": (-math.radians(1.5), math.radians(1.5)),
            "pitch_range": (-math.radians(1.5), math.radians(1.5)),
            "yaw_range": (-math.radians(3.0), math.radians(3.0)),
          },
        ),
        "push_robot": EventTermCfg(
          func=envs_mdp.push_by_setting_velocity,
          mode="interval",
          interval_range_s=(6.0, 10.0),
          params={
            "velocity_range": {
              "x": (-0.35, 0.35),
              "y": (-0.25, 0.25),
              "roll": (-0.20, 0.20),
              "pitch": (-0.25, 0.25),
              "yaw": (-0.25, 0.25),
            },
          },
        ),
      }
    )
    if resolved_wheel_mode == "velocity":
      events["dr_wheel1_vel_gain"] = EventTermCfg(
        func=dr.pd_gains,
        mode="reset",
        params={
          "asset_cfg": SceneEntityCfg("robot", actuator_names=SIM2REAL_WHEEL_JOINTS),
          "kp_range": (1.0, 1.0),
          "kd_range": (0.80, 1.20),
          "operation": "scale",
        },
      )

  # --- Rewards (tracking + upright + leg_5 redline + harmonic speed + 1st/2nd smoothness) ---
  rewards: dict[str, RewardTermCfg] = {
    "track_lin_vel_x": RewardTermCfg(
      func=mdp.track_lin_vel_x_exp,
      weight=3.0,
      params={"command_name": "sim2real_cmd", "std": 0.25},
    ),
    "track_ang_vel_z": RewardTermCfg(
      func=mdp.track_ang_vel_z_exp,
      weight=2.0,
      params={"command_name": "sim2real_cmd", "std": 0.25},
    ),
    "upright_orientation": RewardTermCfg(
      func=mdp.upright_orientation_l2,
      weight=-10.0 if mode == "4w" else -15.0,
    ),
    "base_ang_vel_xy": RewardTermCfg(
      func=mdp.base_ang_vel_xy_l2,
      weight=-0.5,
    ),
    "base_height": RewardTermCfg(
      func=mdp.base_height_l2,
      weight=-8.0,
      params={"command_name": "sim2real_cmd"},
    ),
    "leg_pose_reg": RewardTermCfg(
      func=mdp.joint_pos_deviation_l2,
      weight=-1.5 if mode == "4w" else -0.8,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=SIM2REAL_LEG_JOINTS)},
    ),
    "leg5_redline": RewardTermCfg(
      func=mdp.leg5_torque_redline_l2,
      weight=-2.0,
      params={"soft_threshold_nm": 10.0},
    ),
    "harmonic_vel_limit": RewardTermCfg(
      func=mdp.harmonic_vel_limit_l2,
      weight=-2.5,
      params={"margin": 0.85},
    ),
    "action_rate": RewardTermCfg(
      func=mdp.action_rate_l2,
      weight=-0.05,
    ),
    "action_accel": RewardTermCfg(
      func=mdp.ActionAccelL2,
      weight=-0.03,
    ),
    "standstill_wheel": RewardTermCfg(
      func=mdp.standstill_wheel_vel_l2,
      weight=-0.4,
      params={"command_name": "sim2real_cmd"},
    ),
  }
  if mode == "4w":
    rewards["four_wheel_grounded"] = RewardTermCfg(
      func=mdp.four_wheel_grounded_reward,
      weight=1.0,
      params={"sensor_name": "wheel_contacts"},
    )

  # --- Terminations ---
  terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "bad_orientation": TerminationTermCfg(
      func=mdp.bad_orientation_angle,
      params={"limit_deg": 22.0 if mode == "4w" else 28.0},
    ),
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": "illegal_contacts"},
    ),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=1 if play else 4096,
      env_spacing=3.0,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={
        "robot": get_gensong_sim2real_robot_cfg(
          mode=mode,
          wheel_mode=resolved_wheel_mode,
          enable_delay=use_dr,
          sysid_path=sysid_path,
        )
      },
      sensors=(imu_quat_sensor, imu_gyro_sensor, wheel_contacts, illegal_contacts),
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    decimation=10,  # 500 Hz physics / 10 = 50 Hz policy
    episode_length_s=20.0,
    sim=SimulationCfg(
      mujoco=MujocoCfg(
        timestep=0.002,
        integrator="implicitfast",
        solver="newton",
        iterations=20,
        ls_iterations=20,
        cone="elliptic",
        impratio=10.0,
      ),
      nconmax=256,
      njmax=400,
    ),
    viewer=ViewerConfig(
      lookat=(0.0, 0.0, 0.9),
      distance=3.2,
      elevation=-15.0,
      azimuth=135.0,
    ),
  )


def gensong_sim2real_4w_env_cfg(
  play: bool = False,
  enable_dr: bool = True,
  sysid_path: Path | None = None,
) -> ManagerBasedRlEnvCfg:
  """Stage 1: 4W steady cruise, pure proprioceptive 81D x 8, leg_5 hard-stop safe."""
  return _make_sim2real_env_cfg(
    mode="4w",
    wheel_mode="velocity",
    enable_dr=enable_dr,
    play=play,
    sysid_path=sysid_path,
  )


def gensong_sim2real_2w_env_cfg(
  play: bool = False,
  enable_dr: bool = True,
  wheel_mode: Literal["torque", "velocity"] = "torque",
  sysid_path: Path | None = None,
) -> ManagerBasedRlEnvCfg:
  """Stage 2: 2W inverted-pendulum balance & agile drive (default direct torque +/-18 Nm)."""
  return _make_sim2real_env_cfg(
    mode="2w",
    wheel_mode=wheel_mode,
    enable_dr=enable_dr,
    play=play,
    sysid_path=sysid_path,
  )
