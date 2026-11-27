"""Environment configurations for Gensong Omni unified whole-body RL."""

from __future__ import annotations

import math
from dataclasses import replace

from mjlab.asset_zoo.robots import get_gensong_gs_omni_robot_cfg
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_LEG_JOINTS,
  GENSONG_2W_NOMINAL_BASE_HEIGHT,
  GENSONG_2W_WHEEL_RADIUS,
  GENSONG_ALL_WHEEL_BODIES,
  GENSONG_ARM_JOINTS,
  GENSONG_GS_OMNI_POS_ACTION_SCALE,
  GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
  GENSONG_GS_OMNI_WHEEL_VEL_SCALE,
  GENSONG_OMNI_ILLEGAL_CONTACT_BODIES,
  GENSONG_OMNI_POS_JOINTS,
  GENSONG_OMNI_UNDESIRED_CONTACT_BODIES,
  GENSONG_OMNI_VEL_JOINTS,
  GENSONG_UPPER_BODY_JOINTS,
  GENSONG_WHEEL_1_BODIES,
  GENSONG_WHEEL_1_JOINTS,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointVelocityActionCfg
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
from mjlab.tasks.gensong_omni import mdp
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.config import (
  discrete_obstacles,
  flat,
  hf_pyramid_slope,
  hf_pyramid_slope_inv,
  pyramid_stairs,
  pyramid_stairs_inv,
  random_rough,
  wave_terrain,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

_SCAN_GRID_SIZE = (1.8, 0.9)
_SCAN_RESOLUTION = 0.15
_SCAN_GRID_SHAPE = (7, 13)  # (Ny, Nx) -> 91 rays

_SAGITTAL_2W_JOINTS = (
  "joint_left_leg_3",
  "joint_left_leg_4",
  "joint_right_leg_3",
  "joint_right_leg_4",
)
_SAGITTAL_4W_JOINTS = (
  "joint_left_leg_3",
  "joint_left_leg_4",
  "joint_left_leg_5",
  "joint_right_leg_3",
  "joint_right_leg_4",
  "joint_right_leg_5",
)
_AUX_LINK_JOINTS = ("joint_left_leg_5", "joint_right_leg_5")
_HIP_ROLL_YAW_JOINTS = (
  "joint_left_leg_1",
  "joint_left_leg_2",
  "joint_right_leg_1",
  "joint_right_leg_2",
)
_HEAD_JOINTS = ("joint_head",)
_WAIST_JOINTS = ("joint_waist1", "joint_waist2")

# 8-column multi-terrain curriculum suite:
#   - flat:         4W + 2W + 1W-L/1W-R + variable height + live switching
#   - random_rough: 4W + 2W + variable height + live 4W<->2W switching (smooth bumps)
#   - slope_up:     4W + 2W uphill ramps up to ~17 deg + hill-hold
#   - slope_down:   4W + 2W downhill ramps up to ~16 deg
#   - stairs_up:    2W staggered climbing (4-15 cm)
#   - stairs_down:  2W staggered descent  (4-14 cm)
#   - cobble_rough: 4W + 2W discrete vertical-step cobblestones (1.0-4.2 cm, matching web park/slopes)
#   - wave_crests:  4W + 2W continuous uphill->convex crest->downhill waves (ramp crest traversal)
GENSONG_OMNI_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(10.0, 10.0),
  border_width=15.0,
  num_rows=10,
  num_cols=8,
  curriculum=True,
  sub_terrains={
    "flat": flat(proportion=0.28),
    "random_rough": random_rough(
      proportion=0.08,
      noise_range=(0.01, 0.045),
      noise_step=0.01,
      border_width=0.5,
    ),
    "slope_up": hf_pyramid_slope_inv(
      proportion=0.10,
      slope_range=(0.06, 0.30),
      platform_width=2.0,
      border_width=0.5,
    ),
    "slope_down": hf_pyramid_slope(
      proportion=0.07,
      slope_range=(0.06, 0.28),
      platform_width=2.0,
      border_width=0.5,
    ),
    "stairs_up": pyramid_stairs_inv(
      proportion=0.15,
      step_height_range=(0.04, 0.15),
      step_width=0.34,
      platform_width=1.4,
      border_width=0.6,
    ),
    "stairs_down": pyramid_stairs(
      proportion=0.06,
      step_height_range=(0.04, 0.14),
      step_width=0.34,
      platform_width=1.4,
      border_width=0.6,
    ),
    "cobble_rough": discrete_obstacles(
      proportion=0.12,
      obstacle_width_range=(0.35, 0.70),
      obstacle_height_range=(0.012, 0.044),
      num_obstacles=55,
      platform_width=1.4,
      border_width=0.5,
    ),
    "wave_crests": wave_terrain(
      proportion=0.14,
      amplitude_range=(0.06, 0.26),
      num_waves=3,
      border_width=0.5,
    ),
  },
  add_lights=True,
)


def _base_omni_env_cfg(enable_full_dr: bool = True) -> ManagerBasedRlEnvCfg:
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
    include_geom_groups=(0,),
    debug_vis=True,
  )

  wheel_height_scan = TerrainHeightSensorCfg(
    name="wheel_height_scan",
    frame=(
      ObjRef(type="body", name="left_wheel_1", entity="robot"),
      ObjRef(type="body", name="right_wheel_1", entity="robot"),
      ObjRef(type="body", name="left_wheel_2", entity="robot"),
      ObjRef(type="body", name="right_wheel_2", entity="robot"),
    ),
    ray_alignment="yaw",
    pattern=RingPatternCfg.single_ring(radius=0.05, num_samples=6),
    max_distance=1.5,
    reduction="min",
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=False,
  )

  # --- Observations (Actor 577D, Critic 214D) ---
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
          "robot", joint_names=GENSONG_OMNI_POS_JOINTS, preserve_order=True
        )
      },
      noise=Unoise(n_min=-0.015, n_max=0.015),
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=GENSONG_OMNI_VEL_JOINTS, preserve_order=True
        )
      },
      scale=0.05,
      noise=Unoise(n_min=-0.75, n_max=0.75),
    ),
    "last_action": ObservationTermCfg(func=envs_mdp.last_action),
  }

  perception_terms = {
    "stair_regime": ObservationTermCfg(
      func=mdp.effective_stair_regime_obs,
      params={
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "gait_phase": ObservationTermCfg(
      func=mdp.omni_gait_phase_obs,
      params={
        "period_s": 0.72,
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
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
      func=mdp.effective_stair_regime_obs,
      params={
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "gait_phase": ObservationTermCfg(
      func=mdp.omni_gait_phase_obs,
      params={
        "period_s": 0.72,
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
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
      func=mdp.all_four_wheel_clearance_obs,
      params={
        "sensor_name": "wheel_height_scan",
        "wheel_1_radius": GENSONG_2W_WHEEL_RADIUS,
        "wheel_2_radius": 0.075,
      },
    ),
    "wheel_contacts": ObservationTermCfg(
      func=mdp.all_four_wheel_contacts_obs,
      params={
        "sensor_name": "contact_forces",
        "body_patterns": GENSONG_ALL_WHEEL_BODIES,
      },
    ),
    "wheel_pos_b": ObservationTermCfg(
      func=mdp.all_four_wheel_pos_in_base_obs,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=GENSONG_ALL_WHEEL_BODIES, preserve_order=True
        )
      },
    ),
    "com_rel_wheels": ObservationTermCfg(
      func=mdp.com_rel_wheels_obs,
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
      enable_corruption=enable_full_dr,
      nan_policy="sanitize",
    ),
    "obsHistory": ObservationGroupCfg(
      terms=proprio_terms,
      concatenate_terms=True,
      enable_corruption=enable_full_dr,
      history_length=5,
      flatten_history_dim=True,
      nan_policy="sanitize",
    ),
    "perception": ObservationGroupCfg(
      terms=perception_terms,
      concatenate_terms=True,
      enable_corruption=enable_full_dr,
      nan_policy="sanitize",
    ),
    "commands": ObservationGroupCfg(
      terms={
        "velocity_commands": ObservationTermCfg(
          func=envs_mdp.generated_commands,
          params={"command_name": "base_velocity"},
        ),
        "omni_mode": ObservationTermCfg(
          func=envs_mdp.generated_commands,
          params={"command_name": "omni_mode"},
        ),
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

  # --- Actions (All 25 Actuated Joints: 23 Pos + 2 Wheel Vel) ---
  actions = {
    "joint_pos": mdp.OmniWholeBodyPositionActionCfg(
      entity_name="robot",
      actuator_names=GENSONG_OMNI_POS_JOINTS,
      preserve_order=True,
      scale=GENSONG_GS_OMNI_POS_ACTION_SCALE,
      use_default_offset=False,  # Offset comes dynamically from (mode, h_cmd) manifold.
      command_name="base_velocity",
      mode_command_name="omni_mode",
      sensor_name="terrain_scan",
      grid_shape=_SCAN_GRID_SHAPE,
      ref_filter_tau_s=0.35,
      period_s=0.72,
      hip_amp=0.36,
      knee_lift_amp=0.56,
      knee_extend_amp=0.16,
      stair_hip_abduction=0.075,
    ),
    "joint_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=GENSONG_WHEEL_1_JOINTS,
      preserve_order=True,
      scale=GENSONG_GS_OMNI_WHEEL_VEL_SCALE,
      clip={
        r"joint_.*_wheel_1": (
          -GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
          GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
        )
      },
      use_default_offset=True,
    ),
  }

  # --- Commands (omni_mode registered BEFORE base_velocity so velocity sees new mode) ---
  commands = {
    "omni_mode": mdp.OmniModeCommandCfg(
      resampling_time_range=(6.0, 11.0),
      debug_vis=False,
      flat_mode_probs=(0.38, 0.38, 0.12, 0.12),
      nonflat_mode_probs=(0.48, 0.52, 0.0, 0.0),
      nominal_height_prob=0.32,
      force_switch_prob=0.65,
      height_resampling_time_range=(3.5, 7.5),
      height_slew_rate=0.22,
    ),
    "base_velocity": mdp.OmniVelocityCommandCfg(
      entity_name="robot",
      mode_command_name="omni_mode",
      heading_command=False,
      heading_control_stiffness=1.0,
      rel_standing_envs=0.22,
      rel_forward_envs=0.28,
      rel_heading_envs=0.0,
      debug_vis=True,
      resampling_time_range=(3.0, 6.8),
      ranges=mdp.OmniVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.90, 1.45),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(-0.75, 0.75),
        heading=None,
      ),
      vx_range_4w=(-0.90, 1.45),
      wz_range_4w=(-0.65, 0.65),
      vx_range_slope=(-1.0, 2.0),
      vx_range_rough=(-0.85, 1.35),
      vx_range_stair=(-0.45, 0.85),
      wz_range_stair=(-0.45, 0.45),
      frontier_speed_prob=0.52,
      centripetal_ay_max=1.35,
      stop_after_move_prob=0.30,
      move_after_stop_prob=0.82,
      slew_prob=0.45,
      slew_accel_lin=2.2,
      slew_accel_4w=1.45,
      slew_decel_lin=3.2,
      viz=mdp.OmniVelocityCommandCfg.VizCfg(z_offset=1.2, scale=0.5),
    ),
  }

  # --- Events & Sim2Real Domain Randomization ---
  events: dict[str, EventTermCfg | None] = {
    "reset_omni_state": EventTermCfg(
      func=mdp.reset_omni_state,
      mode="reset",
      params={
        "flat_mode_probs": (0.38, 0.38, 0.12, 0.12),
        "nonflat_mode_probs": (0.48, 0.52, 0.0, 0.0),
        "nominal_height_prob": 0.45,
        "xy_noise": 0.30,
        "joint_noise": 0.03,
        "vel_noise_xy": 0.12,
        "ang_vel_noise": 0.10,
      },
    ),
  }

  if enable_full_dr:
    events.update(
      {
        "wheel_1_friction_dr": EventTermCfg(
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
        "wheel_1_roll_spin_friction_dr": EventTermCfg(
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
        "wheel_2_friction_dr": EventTermCfg(
          func=dr.geom_friction,
          mode="startup",
          params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_wheel_2_collision",)),
            "ranges": (0.005, 0.08),
            "operation": "abs",
            "axes": [0],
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
        "limbs_inertia_dr": EventTermCfg(
          func=dr.pseudo_inertia,
          mode="startup",
          params={
            "asset_cfg": SceneEntityCfg(
              "robot", body_names=(r".*_leg_[1-5]", r".*_arm_[1-5]", r".*_wheel_[12]")
            ),
            "alpha_range": (-0.05, 0.05),
          },
        ),
        "effort_limits_dr": EventTermCfg(
          func=dr.effort_limits,
          mode="startup",
          params={
            "asset_cfg": SceneEntityCfg("robot", actuator_names=(r"(?!.*wheel).*",)),
            "effort_limit_range": (0.85, 1.15),
            "operation": "scale",
          },
        ),
        "joint_damping_dr": EventTermCfg(
          func=dr.joint_damping,
          mode="startup",
          params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=GENSONG_OMNI_POS_JOINTS),
            "ranges": (0.75, 1.35),
            "operation": "scale",
          },
        ),
        "joint_friction_dr": EventTermCfg(
          func=dr.joint_friction,
          mode="startup",
          params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=GENSONG_OMNI_POS_JOINTS),
            "ranges": (0.60, 1.50),
            "operation": "scale",
          },
        ),
        "actuator_gains_dr": EventTermCfg(
          func=dr.pd_gains,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", actuator_names=(r"(?!.*wheel).*",)),
            "kp_range": (0.82, 1.18),
            "kd_range": (0.82, 1.18),
            "operation": "scale",
          },
        ),
        "encoder_bias_dr": EventTermCfg(
          func=dr.encoder_bias,
          mode="reset",
          params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=GENSONG_OMNI_POS_JOINTS),
            "bias_range": (-0.015, 0.015),
          },
        ),
        "push_robot": EventTermCfg(
          func=mdp.omni_disturbance_push,
          mode="step",
          params={
            "wrench_prob": 0.55,
            "force_4w": (90.0, 220.0),
            "force_2w": (80.0, 240.0),
            "force_1w": (20.0, 65.0),
            "dur_range": (0.20, 0.36),
            "vel_dv_x": 0.50,
            "vel_dv_y": 0.30,
            "vel_dw_yaw": 0.35,
            "cooldown_range": (3.5, 7.0),
          },
        ),
      }
    )

  # --- Entity Cfgs for Rewards ---
  wheel1_body_cfg = SceneEntityCfg(
    "robot", body_names=GENSONG_WHEEL_1_BODIES, preserve_order=True
  )
  all_wheels_body_cfg = SceneEntityCfg(
    "robot", body_names=GENSONG_ALL_WHEEL_BODIES, preserve_order=True
  )
  wheel1_joint_cfg = SceneEntityCfg(
    "robot", joint_names=GENSONG_WHEEL_1_JOINTS, preserve_order=True
  )
  sagittal_2w_cfg = SceneEntityCfg(
    "robot", joint_names=_SAGITTAL_2W_JOINTS, preserve_order=True
  )
  sagittal_4w_cfg = SceneEntityCfg(
    "robot", joint_names=_SAGITTAL_4W_JOINTS, preserve_order=True
  )
  aux_link_cfg = SceneEntityCfg(
    "robot", joint_names=_AUX_LINK_JOINTS, preserve_order=True
  )
  leg_1_4_cfg = SceneEntityCfg(
    "robot", joint_names=GENSONG_2W_LEG_JOINTS, preserve_order=True
  )
  hip_ry_cfg = SceneEntityCfg(
    "robot", joint_names=_HIP_ROLL_YAW_JOINTS, preserve_order=True
  )
  upper_body_cfg = SceneEntityCfg(
    "robot", joint_names=GENSONG_UPPER_BODY_JOINTS, preserve_order=True
  )
  head_cfg = SceneEntityCfg("robot", joint_names=_HEAD_JOINTS, preserve_order=True)
  waist_cfg = SceneEntityCfg("robot", joint_names=_WAIST_JOINTS, preserve_order=True)
  arm_all_cfg = SceneEntityCfg(
    "robot", joint_names=GENSONG_ARM_JOINTS, preserve_order=True
  )
  arm_abd_cfg = SceneEntityCfg(
    "robot",
    joint_names=("joint_left_arm_2", "joint_right_arm_2"),
    preserve_order=True,
  )
  arm_swing_cfg = SceneEntityCfg(
    "robot",
    joint_names=(
      "joint_left_arm_1",
      "joint_right_arm_1",
      "joint_left_arm_4",
      "joint_right_arm_4",
    ),
    preserve_order=True,
  )
  all_pos_cfg = SceneEntityCfg(
    "robot", joint_names=GENSONG_OMNI_POS_JOINTS, preserve_order=True
  )

  # --- Mode-Partitioned Rewards ---
  rewards = {
    # Universal tracking, height, posture & upper-body active participation
    "keep_balance": RewardTermCfg(func=envs_mdp.is_alive, weight=0.8),
    "track_lin_vel_xy": RewardTermCfg(
      func=mdp.omni_track_lin_vel_xy_exp,
      weight=14.0,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "std": 0.24,
        "standstill_std": 0.06,
        "vy_weight": 2.0,
      },
    ),
    "lin_vel_x_err_l1": RewardTermCfg(
      func=mdp.omni_lin_vel_x_err_l1,
      weight=-5.0,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
        "cmd_thresh": 0.25,
        "max_err_clip": 2.2,
      },
    ),
    "track_ang_vel_z": RewardTermCfg(
      func=mdp.omni_track_ang_vel_z_exp,
      weight=8.5,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "std": 0.20,
        "stair_std": 0.28,
        "standstill_std": 0.06,
        "stair_boost": 0.55,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "standstill_vel_lock": RewardTermCfg(
      func=mdp.standstill_vel_lock_exp,
      weight=12.0,
      params={
        "wheel_cfg": wheel1_joint_cfg,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "std_lin": 0.035,
        "std_yaw": 0.055,
        "std_wheel": 0.50,
        "capture_std_lin": 0.30,
        "capture_std_yaw": 0.32,
        "capture_std_wheel": 4.5,
      },
    ),
    "standstill_pos_lock": RewardTermCfg(
      func=mdp.StandstillPositionLockPenalty,
      weight=-12.0,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "lock_delay_s": 0.85,
        "lock_speed_thresh": 0.065,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "sustained_yaw_drift": RewardTermCfg(
      func=mdp.SustainedYawDriftPenalty,
      weight=-12.0,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "tau_s": 0.50,
        "stair_mult": 1.8,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "lateral_vel_y_l2": RewardTermCfg(
      func=mdp.lateral_vel_y_l2,
      weight=-2.2,
      params={
        "mode_command_name": "omni_mode",
        "stair_mult": 1.4,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "track_height_exp": RewardTermCfg(
      func=mdp.omni_track_commanded_height,
      weight=4.0,
      params={
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
        "stair_height_offset": -0.04,
        "std": 0.065,
      },
    ),
    "base_height_l2": RewardTermCfg(
      func=mdp.omni_commanded_height_l2,
      weight=-6.0,
      params={
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
        "stair_height_offset": -0.04,
      },
    ),
    "upright_orientation": RewardTermCfg(
      func=mdp.omni_upright_orientation_l2,
      weight=-14.0,
      params={
        "mode_command_name": "omni_mode",
        "stair_pitch_free": 0.10,
        "stair_roll_free": 0.04,
        "one_wheel_roll_free": 0.14,
        "roll_weight": 3.0,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "upper_body_vel_l2": RewardTermCfg(
      func=mdp.omni_upper_body_vel_l2,
      weight=-0.14,
      params={
        "asset_cfg": upper_body_cfg,
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "arm_abduction_limit_pen": RewardTermCfg(
      func=mdp.arm_abduction_limit_penalty,
      weight=-8.0,
      params={
        "asset_cfg": arm_abd_cfg,
        "mode_command_name": "omni_mode",
        "max_abd_ground": 0.24,
        "max_abd_active": 0.42,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "arm_symmetry_pen": RewardTermCfg(
      func=mdp.arm_symmetry_penalty,
      weight=-3.5,
      params={
        "asset_cfg": arm_all_cfg,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "arm_human_posture_reg": RewardTermCfg(
      func=mdp.arm_human_posture_reg_l2,
      weight=-2.2,
      params={
        "asset_cfg": arm_all_cfg,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "arm_human_swing_track": RewardTermCfg(
      func=mdp.arm_human_swing_track,
      weight=1.2,
      params={
        "asset_cfg": arm_swing_cfg,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "period_s": 0.72,
        "arm_swing_amp": 0.22,
        "arm_elbow_swing_amp": 0.12,
        "std": 0.25,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "head_waist_reg": RewardTermCfg(
      func=mdp.omni_head_waist_reg_l2,
      weight=-2.5,
      params={
        "head_cfg": head_cfg,
        "waist_cfg": waist_cfg,
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "whole_body_symmetry": RewardTermCfg(
      func=mdp.whole_body_symmetry_penalty,
      weight=-5.0,
      params={
        "leg_cfg": leg_1_4_cfg,
        "head_cfg": head_cfg,
        "waist_cfg": waist_cfg,
        "wheel1_body_cfg": wheel1_body_cfg,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "wheel_lateral_span": RewardTermCfg(
      func=mdp.wheel_lateral_span_penalty,
      weight=-16.0,
      params={
        "asset_cfg": all_wheels_body_cfg,
        "mode_command_name": "omni_mode",
        "min_span": 0.35,
        "max_span": 0.47,
        "min_w2_span": 0.145,
        "stair_extra_span": 0.035,
        "stair_weight_mult": 1.5,
        "hard_w1_span": 0.32,
        "hard_w2_span": 0.115,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "hip_roll_yaw_reg": RewardTermCfg(
      func=mdp.hip_roll_yaw_reg_l2,
      weight=-2.4,
      params={
        "asset_cfg": hip_ry_cfg,
        "mode_command_name": "omni_mode",
        "stair_relax": 0.35,
        "inward_weight": 5.0,
        "stair_hip_abduction": 0.075,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    # Auxiliary wheel link (leg_5) deployed (-/+75 deg) in 4W vs parallel (0 rad) in 2W & 1W
    "aux_link_mode_track": RewardTermCfg(
      func=mdp.aux_link_mode_tracking,
      weight=3.0,
      params={
        "asset_cfg": aux_link_cfg,
        "mode_command_name": "omni_mode",
        "std": 0.18,
        "rough_extra_std": 0.16,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "aux_link_parallel_pen": RewardTermCfg(
      func=mdp.aux_link_parallel_penalty_2w_1w,
      weight=-3.5,
      params={"asset_cfg": aux_link_cfg, "mode_command_name": "omni_mode", "grace_s": 0.65},
    ),
    # 4W mode (flat, rough, cobblestones, wave crests, slope_up, slope_down)
    "four_wheel_preload": RewardTermCfg(
      func=mdp.four_wheel_all_grounded_preload,
      weight=6.0,
      params={
        "sensor_name": "contact_forces",
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
        "mode_command_name": "omni_mode",
        "min_front_force_n": 20.0,
        "min_rear_force_n": 70.0,
        "grace_s": 0.65,
      },
    ),
    "four_wheel_rear_liftoff": RewardTermCfg(
      func=mdp.four_wheel_rear_liftoff_penalty,
      weight=-20.0,
      params={
        "contact_sensor_name": "contact_forces",
        "height_sensor_name": "wheel_height_scan",
        "mode_command_name": "omni_mode",
        "min_rear_force_n": 65.0,
        "grace_s": 0.50,
      },
    ),
    "four_wheel_front_liftoff": RewardTermCfg(
      func=mdp.four_wheel_front_liftoff_penalty,
      weight=-11.5,
      params={
        "contact_sensor_name": "contact_forces",
        "height_sensor_name": "wheel_height_scan",
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "min_front_force_n": 18.0,
        "grace_s": 0.55,
      },
    ),
    "four_wheel_sagittal_reg": RewardTermCfg(
      func=mdp.four_wheel_sagittal_pose_reg,
      weight=-3.5,
      params={
        "asset_cfg": sagittal_2w_cfg,
        "mode_command_name": "omni_mode",
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
        "ref_indices": (15, 16, 20, 21),
        "grace_s": 0.60,
      },
    ),
    "four_wheel_parallel_x": RewardTermCfg(
      func=mdp.four_wheel_parallel_x_penalty,
      weight=-8.0,
      params={
        "asset_cfg": wheel1_body_cfg,
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "four_wheel_leg_symmetry": RewardTermCfg(
      func=mdp.four_wheel_leg_symmetry_penalty,
      weight=-2.5,
      params={
        "asset_cfg": sagittal_4w_cfg,
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    # 2W normal ground (parallel legs + wheel-dominant drive)
    "two_wheel_ground_parallel_x": RewardTermCfg(
      func=mdp.two_wheel_ground_parallel_x_penalty,
      weight=-10.0,
      params={
        "asset_cfg": wheel1_body_cfg,
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "two_wheel_ground_leg_sym": RewardTermCfg(
      func=mdp.two_wheel_ground_leg_symmetry_penalty,
      weight=-2.5,
      params={
        "asset_cfg": sagittal_2w_cfg,
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ground_leg_vel_l2": RewardTermCfg(
      func=mdp.two_wheel_ground_leg_vel_l2_penalty,
      weight=-0.25,
      params={
        "asset_cfg": leg_1_4_cfg,
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "two_wheel_both_grounded": RewardTermCfg(
      func=mdp.two_wheel_ground_both_wheels_grounded,
      weight=2.0,
      params={
        "contact_sensor_name": "contact_forces",
        "body_patterns": GENSONG_WHEEL_1_BODIES,
        "force_threshold": 5.0,
        "mode_command_name": "omni_mode",
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ground_wheel_drive_align": RewardTermCfg(
      func=mdp.ground_wheel_drive_alignment,
      weight=3.8,
      params={
        "asset_cfg": wheel1_joint_cfg,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "std": 0.35,
        "wheel_radius": GENSONG_2W_WHEEL_RADIUS,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ground_lin_vel_z_l2": RewardTermCfg(
      func=mdp.ground_lin_vel_z_l2,
      weight=-0.6,
      params={
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    # 2W stair climbing regime
    "stair_staggered_stance": RewardTermCfg(
      func=mdp.stair_staggered_stance_reward,
      weight=5.0,
      params={
        "asset_cfg": wheel1_body_cfg,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "stagger_amp": 0.26,
        "std": 0.16,
        "period_s": 0.72,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_alternating_lift": RewardTermCfg(
      func=mdp.stair_alternating_wheel_lift,
      weight=7.5,
      params={
        "contact_sensor_name": "contact_forces",
        "height_sensor_name": "wheel_height_scan",
        "body_patterns": GENSONG_WHEEL_1_BODIES,
        "force_threshold": 5.0,
        "wheel_radius": GENSONG_2W_WHEEL_RADIUS,
        "target_clearance": 0.14,
        "period_s": 0.72,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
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
        "mode_command_name": "omni_mode",
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_wheel_traction": RewardTermCfg(
      func=mdp.stair_wheel_traction_assist,
      weight=1.5,
      params={
        "asset_cfg": wheel1_joint_cfg,
        "contact_sensor_name": "contact_forces",
        "body_patterns": GENSONG_WHEEL_1_BODIES,
        "force_threshold": 5.0,
        "wheel_radius": GENSONG_2W_WHEEL_RADIUS,
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "scan_sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_forward_progress": RewardTermCfg(
      func=mdp.stair_forward_progress,
      weight=7.5,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_upward_climb_vel": RewardTermCfg(
      func=mdp.stair_upward_climb_vel,
      weight=15.0,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "stair_cpg_residual_reg": RewardTermCfg(
      func=mdp.stair_cpg_residual_reg,
      weight=-0.45,
      params={
        "mode_command_name": "omni_mode",
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
        "leg_start_idx": 13,
      },
    ),
    # 1W single-wheel stationary balance (1W-L & 1W-R)
    "one_wheel_stance_lift": RewardTermCfg(
      func=mdp.one_wheel_stance_and_swing_lift,
      weight=10.0,
      params={
        "contact_sensor_name": "contact_forces",
        "height_sensor_name": "wheel_height_scan",
        "mode_command_name": "omni_mode",
        "wheel_radius": GENSONG_2W_WHEEL_RADIUS,
        "target_lift_m": 0.14,
        "stance_force_n": 60.0,
        "grace_s": 1.0,
      },
    ),
    "one_wheel_com_align": RewardTermCfg(
      func=mdp.one_wheel_com_align,
      weight=8.0,
      params={
        "asset_cfg": wheel1_body_cfg,
        "mode_command_name": "omni_mode",
        "std": 0.12,
      },
    ),
    "one_wheel_hold_still": RewardTermCfg(
      func=mdp.one_wheel_hold_still,
      weight=6.5,
      params={
        "mode_command_name": "omni_mode",
        "std_lin": 0.14,
        "std_yaw": 0.16,
      },
    ),
    "one_wheel_swing_touch_pen": RewardTermCfg(
      func=mdp.one_wheel_swing_wheel_contact_penalty,
      weight=-4.0,
      params={
        "contact_sensor_name": "contact_forces",
        "mode_command_name": "omni_mode",
        "force_threshold": 5.0,
        "grace_s": 1.0,
      },
    ),
    # Safety, smoothness & regularization
    "stand_still": RewardTermCfg(
      func=mdp.stand_still_penalty,
      weight=-8.5,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "wheel_cfg": wheel1_joint_cfg,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "ang_vel_xy_l2": RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.70),
    "ang_vel_z_err_l2": RewardTermCfg(
      func=mdp.ang_vel_z_err_l2,
      weight=-1.00,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "stair_mult": 1.6,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "undesired_contacts": RewardTermCfg(
      func=mdp.undesired_contacts,
      weight=-2.5,
      params={
        "sensor_name": "contact_forces",
        "body_patterns": GENSONG_OMNI_UNDESIRED_CONTACT_BODIES,
        "threshold": 10.0,
      },
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.mode_conditioned_action_rate_l2,
      weight=-0.06,
      params={
        "mode_command_name": "omni_mode",
        "stair_scale": 0.45,
        "one_wheel_scale": 0.55,
        "sensor_name": "terrain_scan",
        "grid_shape": _SCAN_GRID_SHAPE,
      },
    ),
    "action_smoothness": RewardTermCfg(
      func=mdp.ActionSmoothnessPenalty, weight=-0.02
    ),
    "joint_torques_l2": RewardTermCfg(
      func=envs_mdp.joint_torques_l2,
      weight=-1.5e-6,
      params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(r"(?!.*wheel).*",))},
    ),
    "joint_acc_l2": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-1.0e-7),
    "joint_pos_limits": RewardTermCfg(
      func=envs_mdp.joint_pos_limits,
      weight=-2.0,
      params={"asset_cfg": all_pos_cfg},
    ),
  }

  curriculum = {
    "terrain_levels": CurriculumTermCfg(
      func=mdp.terrain_levels_omni,
      params={"command_name": "base_velocity", "mode_command_name": "omni_mode"},
    ),
    "command_vel": CurriculumTermCfg(
      func=mdp.omni_velocity_curriculum,
      params={
        "command_name": "base_velocity",
        "mode_command_name": "omni_mode",
        "adaptive": True,
        "init_max_vx": 3.55,
        "target_max_vx": 3.55,
        "init_min_vx": -1.65,
        "target_min_vx": -1.65,
        "step_delta": 0.25,
        "track_thresh": 0.85,
        "surv_thresh": 0.75,
        "cooldown_steps": 15 * 24,
        "velocity_stages": [
          {"step": 0, "lin_vel_x": (-1.65, 3.55), "vx_range_4w": (-1.65, 3.55), "ang_vel_z": (-0.80, 0.80)},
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
        "body_patterns": GENSONG_OMNI_ILLEGAL_CONTACT_BODIES,
        "force_threshold": 5.0,
      },
    ),
    "out_of_terrain_bounds": TerminationTermCfg(
      func=mdp.out_of_terrain_bounds,
      time_out=True,
    ),
  }

  robot_cfg = get_gensong_gs_omni_robot_cfg()
  if enable_full_dr and robot_cfg.articulation is not None:
    # Actuator latency DR: 0 - 40 ms (0 - 2 control steps at 50 Hz) + 10% hold prob.
    for act in robot_cfg.articulation.actuators:
      act.delay_min_lag = 0
      act.delay_max_lag = 2
      act.delay_hold_prob = 0.10
      act.delay_update_period = 200

  return ManagerBasedRlEnvCfg(
    decimation=4,
    scene=SceneCfg(
      num_envs=4096,
      env_spacing=2.5,
      terrain=TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=replace(GENSONG_OMNI_TERRAINS_CFG),
        max_init_terrain_level=2,
      ),
      entities={"robot": robot_cfg},
      sensors=(contact_sensor, terrain_scan, wheel_height_scan),
      extent=3.0,
    ),
    observations=observations,
    actions=actions,
    events=events,
    sim=SimulationCfg(
      mujoco=MujocoCfg(
        timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=100
      ),
      contact_sensor_maxmatch=192,
      njmax=448,
      nconmax=128,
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


def gensong_omni_env_cfg(
  play: bool = False, enable_full_dr: bool = True
) -> ManagerBasedRlEnvCfg:
  cfg = _base_omni_env_cfg(enable_full_dr=enable_full_dr)
  if play:
    cfg.scene.num_envs = 24
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.observations["obsHistory"].enable_corruption = False
    cfg.observations["perception"].enable_corruption = False
    for key in list(cfg.events.keys()):
      if key.endswith("_dr") or key == "push_robot":
        cfg.events.pop(key, None)
    if cfg.scene.entities["robot"].articulation is not None:
      for act in cfg.scene.entities["robot"].articulation.actuators:
        act.delay_min_lag = 0
        act.delay_max_lag = 0
        act.delay_hold_prob = 0.0
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    vel_cmd_cfg = cfg.commands.get("base_velocity")
    if isinstance(vel_cmd_cfg, mdp.OmniVelocityCommandCfg):
      vel_cmd_cfg.ranges.lin_vel_x = (-1.65, 3.55)
      vel_cmd_cfg.vx_range_4w = (-1.65, 3.55)
      vel_cmd_cfg.ranges.ang_vel_z = (-0.80, 0.80)
    if (
      cfg.scene.terrain is not None
      and cfg.scene.terrain.terrain_generator is not None
    ):
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_rows = 5
      cfg.scene.terrain.terrain_generator.num_cols = 8
      cfg.scene.terrain.terrain_generator.border_width = 8.0
  return cfg


def gensong_omni_flat_env_cfg(
  play: bool = False, enable_full_dr: bool = False
) -> ManagerBasedRlEnvCfg:
  """Stage-1 flat-ground multi-mode (4W / 2W / 1W-L / 1W-R) & variable-height config."""
  cfg = gensong_omni_env_cfg(play=play, enable_full_dr=enable_full_dr)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.curriculum.pop("terrain_levels", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)
  return cfg
