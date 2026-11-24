"""Environment configurations for Gensong 2W multi-terrain & stair locomotion."""

from __future__ import annotations

import math
from dataclasses import replace

from mjlab.asset_zoo.robots import get_gensong_gs_2w_robot_cfg
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_LEG_JOINTS,
  GENSONG_2W_NOMINAL_BASE_HEIGHT,
  GENSONG_2W_POLICY_POS_JOINTS,
  GENSONG_2W_POLICY_VEL_JOINTS,
  GENSONG_2W_WHEEL_RADIUS,
  GENSONG_GS_2W_LEG_ACTION_SCALE,
  GENSONG_GS_2W_WHEEL_VEL_CLIP,
  GENSONG_GS_2W_WHEEL_VEL_SCALE,
  GENSONG_UNDESIRED_CONTACT_BODIES,
  GENSONG_WHEEL_1_BODIES,
  GENSONG_WHEEL_1_JOINTS,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.gensong_2w_stair import mdp
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.config import (
  flat,
  hf_pyramid_slope,
  hf_pyramid_slope_inv,
  pyramid_stairs,
  pyramid_stairs_inv,
  random_rough,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

_SCAN_GRID_SIZE = (1.8, 0.9)
_SCAN_RESOLUTION = 0.15
_SCAN_GRID_SHAPE = (7, 13)  # (Ny, Nx) for size=(1.8, 0.9), res=0.15

_SAGITTAL_LEG_JOINTS = (
  "joint_left_leg_3",
  "joint_left_leg_4",
  "joint_right_leg_3",
  "joint_right_leg_4",
)
_HIP_ROLL_YAW_JOINTS = (
  "joint_left_leg_1",
  "joint_left_leg_2",
  "joint_right_leg_1",
  "joint_right_leg_2",
)

# 6-column curriculum terrain suite:
#   - flat / random_rough / slope_up / slope_down  -> ground parallel wheel-drive regime
#   - stairs_up (BoxInvertedPyramidStairs) / stairs_down -> staggered stair-climbing regime
GENSONG_2W_STAIR_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(10.0, 10.0),
  border_width=15.0,
  num_rows=10,
  num_cols=6,
  curriculum=True,
  sub_terrains={
    "flat": flat(proportion=0.14),
    "random_rough": random_rough(
      proportion=0.12,
      noise_range=(0.01, 0.045),
      noise_step=0.01,
      border_width=0.5,
    ),
    "slope_up": hf_pyramid_slope_inv(
      proportion=0.10,
      slope_range=(0.05, 0.28),
      platform_width=2.0,
      border_width=0.5,
    ),
    "slope_down": hf_pyramid_slope(
      proportion=0.08,
      slope_range=(0.05, 0.26),
      platform_width=2.0,
      border_width=0.5,
    ),
    "stairs_up": pyramid_stairs_inv(
      proportion=0.42,
      step_height_range=(0.04, 0.15),
      step_width=0.34,
      platform_width=1.4,
      border_width=0.6,
    ),
    "stairs_down": pyramid_stairs(
      proportion=0.14,
      step_height_range=(0.04, 0.14),
      step_width=0.34,
      platform_width=1.4,
      border_width=0.6,
    ),
  },
  add_lights=True,
)


def _base_2w_stair_env_cfg() -> ManagerBasedRlEnvCfg:
  contact_sensor = ContactSensorCfg(
    name="contact_forces",
    primary=ContactMatch(mode="body", pattern=r".*", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
    track_air_time=True,
  )

  terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="body", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=_SCAN_GRID_SIZE, resolution=_SCAN_RESOLUTION),
    max_distance=4.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),  # Terrain only.
    debug_vis=True,
  )

  wheel_height_scan = TerrainHeightSensorCfg(
    name="wheel_height_scan",
    frame=(
      ObjRef(type="body", name="left_wheel_1", entity="robot"),
      ObjRef(type="body", name="right_wheel_1", entity="robot"),
    ),
    ray_alignment="yaw",
    pattern=RingPatternCfg.single_ring(radius=0.05, num_samples=6),
    max_distance=1.5,
    reduction="min",
    exclude_parent_body=True,
    include_geom_groups=(0,),  # Terrain only.
    debug_vis=False,
  )

  proprio_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.base_ang_vel,
      scale=0.25,
      noise=Unoise(n_min=-0.15, n_max=0.15),
    ),
    "proj_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity,
      noise=Unoise(n_min=-0.04, n_max=0.04),
    ),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=GENSONG_2W_POLICY_POS_JOINTS, preserve_order=True
        )
      },
      noise=Unoise(n_min=-0.015, n_max=0.015),
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=GENSONG_2W_POLICY_VEL_JOINTS, preserve_order=True
        )
      },
      scale=0.05,
      noise=Unoise(n_min=-0.75, n_max=0.75),
    ),
    "last_action": ObservationTermCfg(func=envs_mdp.last_action),
  }

  perception_terms = {
    "stair_regime": ObservationTermCfg(
      func=mdp.terrain_stair_regime,
      params={"sensor_name": "terrain_scan", "grid_shape": _SCAN_GRID_SHAPE},
    ),
    "gait_phase": ObservationTermCfg(
      func=mdp.stair_gait_phase_obs,
      params={"period_s": 0.72, "sensor_name": "terrain_scan", "grid_shape": _SCAN_GRID_SHAPE},
    ),
    "height_scan": ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={
        "sensor_name": "terrain_scan",
        "offset": GENSONG_2W_NOMINAL_BASE_HEIGHT,
      },
      scale=0.5,
      noise=Unoise(n_min=-0.03, n_max=0.03),
    ),
  }

  critic_terms = {
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
    "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel, scale=0.25),
    "proj_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
      scale=0.05,
    ),
    "last_action": ObservationTermCfg(func=envs_mdp.last_action),
    "stair_regime": ObservationTermCfg(
      func=mdp.terrain_stair_regime,
      params={"sensor_name": "terrain_scan", "grid_shape": _SCAN_GRID_SHAPE},
    ),
    "gait_phase": ObservationTermCfg(
      func=mdp.stair_gait_phase_obs,
      params={"period_s": 0.72, "sensor_name": "terrain_scan", "grid_shape": _SCAN_GRID_SHAPE},
    ),
    "height_scan": ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={
        "sensor_name": "terrain_scan",
        "offset": GENSONG_2W_NOMINAL_BASE_HEIGHT,
      },
      scale=0.5,
    ),
    "wheel_clearance": ObservationTermCfg(
      func=mdp.wheel_clearance_obs,
      params={
        "sensor_name": "wheel_height_scan",
        "wheel_radius": GENSONG_2W_WHEEL_RADIUS,
      },
    ),
    "wheel_contacts": ObservationTermCfg(
      func=mdp.wheel_contacts_obs,
      params={
        "sensor_name": "contact_forces",
        "body_patterns": GENSONG_WHEEL_1_BODIES,
      },
    ),
    "wheel_pos_b": ObservationTermCfg(
      func=mdp.wheel_pos_in_base_obs,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=GENSONG_WHEEL_1_BODIES, preserve_order=True
        )
      },
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=proprio_terms,
      concatenate_terms=True,
      enable_corruption=True,
      nan_policy="sanitize",
    ),
    "obsHistory": ObservationGroupCfg(
      terms=proprio_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=5,
      flatten_history_dim=True,
      nan_policy="sanitize",
    ),
    "perception": ObservationGroupCfg(
      terms=perception_terms,
      concatenate_terms=True,
      enable_corruption=True,
      nan_policy="sanitize",
    ),
    "commands": ObservationGroupCfg(
      terms={
        "velocity_commands": ObservationTermCfg(
          func=envs_mdp.generated_commands,
          params={"command_name": "base_velocity"},
        )
      },
      concatenate_terms=True,
      enable_corruption=False,
      nan_policy="sanitize",
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      nan_policy="sanitize",
    ),
  }

  actions = {
    "joint_pos": mdp.DualRegimeLegPositionActionCfg(
      entity_name="robot",
      actuator_names=GENSONG_2W_LEG_JOINTS,
      scale=GENSONG_GS_2W_LEG_ACTION_SCALE,
      use_default_offset=True,
      command_name="base_velocity",
      sensor_name="terrain_scan",
      grid_shape=_SCAN_GRID_SHAPE,
      period_s=0.72,
      hip_amp=0.36,
      knee_lift_amp=0.56,
      knee_extend_amp=0.16,
    ),
    "joint_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=GENSONG_WHEEL_1_JOINTS,
      scale=GENSONG_GS_2W_WHEEL_VEL_SCALE,
      clip={
        r"joint_.*_wheel_1": (
          -GENSONG_GS_2W_WHEEL_VEL_CLIP,
          GENSONG_GS_2W_WHEEL_VEL_CLIP,
        )
      },
      use_default_offset=True,
    ),
  }

  commands = {
    "base_velocity": mdp.UniformVelocityCommandCfg(
      entity_name="robot",
      heading_command=False,
      heading_control_stiffness=1.0,
      rel_standing_envs=0.10,
      rel_heading_envs=0.0,
      debug_vis=True,
      resampling_time_range=(4.0, 10.0),
      ranges=mdp.UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.4, 0.8),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(-0.6, 0.6),
        heading=None,
      ),
      viz=mdp.UniformVelocityCommandCfg.VizCfg(z_offset=1.2, scale=0.5),
    )
  }

  events = {
    "wheel_friction_dr": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_wheel_1_collision",)),
        "ranges": (0.30, 1.45),
        "operation": "abs",
        "axes": [0],
        "shared_random": True,
      },
    ),
    "wheel_roll_spin_friction_dr": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_wheel_1_collision",)),
        "ranges": (0.50, 2.00),
        "operation": "scale",
        "axes": [1, 2],
        "shared_random": True,
      },
    ),
    "trunk_inertia_com_dr": EventTermCfg(
      func=dr.pseudo_inertia,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("body", "waist2")),
        "alpha_range": (-0.08, 0.08),
        "t1_range": (-0.035, 0.035),
        "t2_range": (-0.02, 0.02),
        "t3_range": (-0.03, 0.03),
      },
    ),
    "leg_inertia_dr": EventTermCfg(
      func=dr.pseudo_inertia,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=(r".*_leg_[1-4]", r".*_wheel_1")
        ),
        "alpha_range": (-0.05, 0.05),
      },
    ),
    "effort_limits_dr": EventTermCfg(
      func=dr.effort_limits,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=(r"joint_.*_leg_[1-4]",)),
        "effort_limit_range": (0.85, 1.15),
        "operation": "scale",
      },
    ),
    "joint_damping_dr": EventTermCfg(
      func=dr.joint_damping,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=GENSONG_2W_LEG_JOINTS),
        "ranges": (0.75, 1.35),
        "operation": "scale",
      },
    ),
    "joint_friction_dr": EventTermCfg(
      func=dr.joint_friction,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=GENSONG_2W_LEG_JOINTS),
        "ranges": (0.60, 1.50),
        "operation": "scale",
      },
    ),
    "actuator_gains_dr": EventTermCfg(
      func=dr.pd_gains,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=(r"joint_.*_leg_[1-4]",)),
        "kp_range": (0.82, 1.18),
        "kd_range": (0.82, 1.18),
        "operation": "scale",
      },
    ),
    "encoder_bias_dr": EventTermCfg(
      func=dr.encoder_bias,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=GENSONG_2W_LEG_JOINTS),
        "bias_range": (-0.015, 0.015),
      },
    ),
    "reset_robot_base": EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.35, 0.35),
          "y": (-0.35, 0.35),
          "yaw": (-math.pi, math.pi),
        },
        "velocity_range": {
          "x": (-0.15, 0.15),
          "y": (-0.08, 0.08),
          "z": (0.0, 0.0),
          "roll": (-0.08, 0.08),
          "pitch": (-0.15, 0.15),
          "yaw": (-0.15, 0.15),
        },
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=envs_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.06, 0.06),
        "velocity_range": (-0.15, 0.15),
        "asset_cfg": SceneEntityCfg("robot", joint_names=GENSONG_2W_LEG_JOINTS),
      },
    ),
    "push_robot": EventTermCfg(
      func=mdp.push_robot_velocity,
      mode="interval",
      interval_range_s=(4.0, 8.0),
      params={
        "velocity_range": {
          "x": (-0.55, 0.55),
          "y": (-0.35, 0.35),
          "yaw": (-0.40, 0.40),
        }
      },
    ),
  }

  wheel_body_cfg = SceneEntityCfg(
    "robot", body_names=GENSONG_WHEEL_1_BODIES, preserve_order=True
  )
  wheel_joint_cfg = SceneEntityCfg(
    "robot", joint_names=GENSONG_WHEEL_1_JOINTS, preserve_order=True
  )
  sagittal_leg_cfg = SceneEntityCfg(
    "robot", joint_names=_SAGITTAL_LEG_JOINTS, preserve_order=True
  )
  all_leg_cfg = SceneEntityCfg(
    "robot", joint_names=GENSONG_2W_LEG_JOINTS, preserve_order=True
  )
  hip_ry_cfg = SceneEntityCfg(
    "robot", joint_names=_HIP_ROLL_YAW_JOINTS, preserve_order=True
  )

  rewards = {
    # --- Universal tracking & balance ---
    "keep_balance": RewardTermCfg(func=envs_mdp.is_alive, weight=0.6),
    "track_lin_vel_xy": RewardTermCfg(
      func=mdp.track_lin_vel_xy_exp,
      weight=10.0,
      params={"command_name": "base_velocity", "std": 0.30},
    ),
    "track_ang_vel_z": RewardTermCfg(
      func=mdp.track_ang_vel_z_exp,
      weight=7.0,
      params={"command_name": "base_velocity", "std": 0.22},
    ),
    "upright_orientation": RewardTermCfg(
      func=mdp.mode_conditioned_flat_orientation_l2,
      weight=-14.0,
      params={
        "stair_pitch_free": 0.10,
        "stair_roll_free": 0.03,
        "roll_weight": 2.5,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "base_height_rel": RewardTermCfg(
      func=mdp.relative_base_height_l2,
      weight=-3.5,
      params={
        "target_height": 1.29,
        "stair_height_offset": -0.05,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "wheel_lateral_span": RewardTermCfg(
      func=mdp.wheel_lateral_span_penalty,
      weight=-10.0,
      params={"asset_cfg": wheel_body_cfg, "min_span": 0.28, "max_span": 0.44},
    ),
    "hip_roll_yaw_reg": RewardTermCfg(
      func=mdp.hip_roll_yaw_reg_l2,
      weight=-1.5,
      params={
        "asset_cfg": hip_ry_cfg,
        "stair_relax": 0.70,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    # --- Normal ground regime: parallel legs + wheel-dominant drive ---
    "ground_parallel_x": RewardTermCfg(
      func=mdp.ground_parallel_wheels_x_penalty,
      weight=-12.0,
      params={
        "asset_cfg": wheel_body_cfg,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ground_leg_symmetry": RewardTermCfg(
      func=mdp.ground_leg_symmetry_penalty,
      weight=-3.0,
      params={
        "asset_cfg": sagittal_leg_cfg,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ground_leg_vel_l2": RewardTermCfg(
      func=mdp.ground_leg_vel_l2_penalty,
      weight=-0.35,
      params={
        "asset_cfg": all_leg_cfg,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ground_leg_pose_reg": RewardTermCfg(
      func=mdp.ground_leg_pose_deviation_l2,
      weight=-1.0,
      params={
        "asset_cfg": all_leg_cfg,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ground_both_wheels_grounded": RewardTermCfg(
      func=mdp.ground_both_wheels_grounded,
      weight=2.0,
      params={
        "contact_sensor_name": "contact_forces",
        "body_patterns": GENSONG_WHEEL_1_BODIES,
        "force_threshold": 5.0,
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ground_wheel_drive_align": RewardTermCfg(
      func=mdp.ground_wheel_drive_alignment,
      weight=1.5,
      params={
        "asset_cfg": wheel_joint_cfg,
        "command_name": "base_velocity",
        "std": 0.35,
        "wheel_radius": GENSONG_2W_WHEEL_RADIUS,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ground_lin_vel_z_l2": RewardTermCfg(
      func=mdp.ground_lin_vel_z_l2,
      weight=-0.8,
      params={
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    # --- Stair regime: phase-coupled staggered legs + alternating stepping + wheel traction ---
    "stair_staggered_stance": RewardTermCfg(
      func=mdp.stair_staggered_stance_reward,
      weight=5.0,
      params={
        "asset_cfg": wheel_body_cfg,
        "command_name": "base_velocity",
        "stagger_amp": 0.26,
        "std": 0.16,
        "period_s": 0.72,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_alternating_lift": RewardTermCfg(
      func=mdp.stair_alternating_wheel_lift,
      weight=5.5,
      params={
        "contact_sensor_name": "contact_forces",
        "height_sensor_name": "wheel_height_scan",
        "body_patterns": GENSONG_WHEEL_1_BODIES,
        "force_threshold": 5.0,
        "wheel_radius": GENSONG_2W_WHEEL_RADIUS,
        "target_clearance": 0.14,
        "period_s": 0.72,
        "command_name": "base_velocity",
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_feet_air_time": RewardTermCfg(
      func=mdp.stair_feet_air_time,
      weight=3.0,
      params={
        "contact_sensor_name": "contact_forces",
        "body_patterns": GENSONG_WHEEL_1_BODIES,
        "threshold_min": 0.08,
        "threshold_max": 0.55,
        "command_name": "base_velocity",
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_wheel_traction": RewardTermCfg(
      func=mdp.stair_wheel_traction_assist,
      weight=1.5,
      params={
        "asset_cfg": wheel_joint_cfg,
        "contact_sensor_name": "contact_forces",
        "body_patterns": GENSONG_WHEEL_1_BODIES,
        "force_threshold": 5.0,
        "wheel_radius": GENSONG_2W_WHEEL_RADIUS,
        "command_name": "base_velocity",
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_forward_progress": RewardTermCfg(
      func=mdp.stair_forward_progress,
      weight=5.0,
      params={
        "command_name": "base_velocity",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_upward_climb_vel": RewardTermCfg(
      func=mdp.stair_upward_climb_vel,
      weight=10.0,
      params={
        "command_name": "base_velocity",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_cpg_residual_reg": RewardTermCfg(
      func=mdp.stair_cpg_residual_reg,
      weight=-0.50,
      params={
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    # --- Safety, smoothness & regularization ---
    "stand_still": RewardTermCfg(
      func=mdp.stand_still_penalty,
      weight=-2.0,
      params={"command_name": "base_velocity"},
    ),
    "ang_vel_xy_l2": RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.90),
    "ang_vel_z_err_l2": RewardTermCfg(
      func=mdp.ang_vel_z_err_l2,
      weight=-0.80,
      params={"command_name": "base_velocity"},
    ),
    "undesired_contacts": RewardTermCfg(
      func=mdp.undesired_contacts,
      weight=-2.0,
      params={
        "sensor_name": "contact_forces",
        "body_patterns": GENSONG_UNDESIRED_CONTACT_BODIES,
        "threshold": 10.0,
      },
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.mode_conditioned_action_rate_l2,
      weight=-0.15,
      params={
        "stair_scale": 0.45,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "action_smoothness": RewardTermCfg(
      func=mdp.ActionSmoothnessPenalty, weight=-0.05
    ),
    "joint_torques_l2": RewardTermCfg(
      func=envs_mdp.joint_torques_l2,
      weight=-2.0e-6,
      params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(r"joint_.*_leg_[1-4]",))},
    ),
    "joint_acc_l2": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-1.0e-7),
    "joint_pos_limits": RewardTermCfg(
      func=envs_mdp.joint_pos_limits,
      weight=-2.0,
      params={"asset_cfg": all_leg_cfg},
    ),
  }

  curriculum = {
    "terrain_levels": CurriculumTermCfg(
      func=mdp.terrain_levels_vel,
      params={"command_name": "base_velocity"},
    ),
    "command_vel": CurriculumTermCfg(
      func=mdp.velocity_command_curriculum,
      params={
        "command_name": "base_velocity",
        "velocity_stages": [
          {"step": 0, "lin_vel_x": (-0.3, 0.7), "ang_vel_z": (-0.5, 0.5)},
          {"step": 300 * 24, "lin_vel_x": (-0.5, 1.0), "ang_vel_z": (-0.7, 0.7)},
          {"step": 700 * 24, "lin_vel_x": (-0.6, 1.2), "ang_vel_z": (-0.8, 0.8)},
        ],
      },
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "nan_detection": TerminationTermCfg(func=envs_mdp.nan_detection),
    "fell_over": TerminationTermCfg(
      func=envs_mdp.bad_orientation,
      params={"limit_angle": math.radians(58.0)},
    ),
    "base_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={
        "sensor_name": "contact_forces",
        "body_patterns": ("body", "waist2", "left_leg_1", "right_leg_1", "left_leg_2", "right_leg_2"),
        "force_threshold": 5.0,
      },
    ),
    "out_of_terrain_bounds": TerminationTermCfg(
      func=mdp.out_of_terrain_bounds,
      time_out=True,
    ),
  }

  return ManagerBasedRlEnvCfg(
    decimation=4,
    scene=SceneCfg(
      num_envs=4096,
      env_spacing=2.5,
      terrain=TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=replace(GENSONG_2W_STAIR_TERRAINS_CFG),
        max_init_terrain_level=2,
      ),
      entities={"robot": get_gensong_gs_2w_robot_cfg()},
      sensors=(contact_sensor, terrain_scan, wheel_height_scan),
      extent=3.0,
    ),
    observations=observations,
    actions=actions,
    events=events,
    sim=SimulationCfg(
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=100),
      contact_sensor_maxmatch=128,
      njmax=384,
      nconmax=96,
    ),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="body",
      lookat=(0.0, 0.0, 1.0),
      distance=3.6,
      elevation=-18.0,
      azimuth=90.0,
    ),
    episode_length_s=20.0,
    rewards=rewards,
    terminations=terminations,
    commands=commands,
    curriculum=curriculum,
    seed=42,
  )


def gensong_2w_stair_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _base_2w_stair_env_cfg()
  if play:
    cfg.scene.num_envs = 24
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.observations["obsHistory"].enable_corruption = False
    cfg.observations["perception"].enable_corruption = False
    for key in list(cfg.events.keys()):
      if key.endswith("_dr") or key == "push_robot":
        cfg.events.pop(key, None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_rows = 5
      cfg.scene.terrain.terrain_generator.num_cols = 6
      cfg.scene.terrain.terrain_generator.border_width = 8.0
  return cfg


def gensong_2w_stair_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat-ground 2W parallel wheel-drive variant for fast debugging / ablation."""
  cfg = gensong_2w_stair_env_cfg(play=play)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.curriculum.pop("terrain_levels", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)
  return cfg
