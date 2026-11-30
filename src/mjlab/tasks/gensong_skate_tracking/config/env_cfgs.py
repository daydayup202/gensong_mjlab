"""Environment configurations for Gensong GS 2W skating & motion imitation."""

from __future__ import annotations

from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_SKATE_EE_BODIES,
  GENSONG_2W_SKATE_NON_WHEEL_TRACKED_BODIES,
  GENSONG_2W_SKATE_POS_JOINTS,
  GENSONG_2W_SKATE_TRACKED_BODIES,
  GENSONG_2W_SKATE_VEL_JOINTS,
  GENSONG_GS_2W_SKATE_POS_ACTION_SCALE,
  GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
  GENSONG_GS_OMNI_WHEEL_VEL_SCALE,
  GENSONG_WHEEL_1_JOINTS,
  get_gensong_gs_2w_skate_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.gensong_skate_tracking import mdp
from mjlab.tasks.gensong_skate_tracking.mdp import WheeledMotionCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

SKATE_PUSH_VELOCITY_RANGE = {
  "x": (-0.35, 0.35),
  "y": (-0.35, 0.35),
  "z": (-0.15, 0.15),
  "roll": (-0.35, 0.35),
  "pitch": (-0.35, 0.35),
  "yaw": (-0.50, 0.50),
}


def gensong_2w_skate_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Gensong GS 2W whole-body skating / motion imitation env config.

  Args:
    has_state_estimation:
      - True  (Stage 1): includes ``motion_anchor_pos_b`` & ``base_lin_vel``
        for fast imitation validation.
      - False (Stage 2 / Sim2Real): removes privileged global position &
        linear velocity, aligns with ``gensong_omni`` proprioception + history.
    play: disable noise, pushes, and RSI randomization for deterministic eval.
  """
  ##
  # Sensors
  ##

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="body", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="body", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  undesired_contact_cfg = ContactSensorCfg(
    name="undesired_contact",
    primary=ContactMatch(
      mode="body",
      pattern=r"^(body|head|waist1|waist2|(left|right)_leg_[1-4]|(left|right)_arm_[1-5])$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )

  illegal_contact_cfg = ContactSensorCfg(
    name="illegal_contact",
    primary=ContactMatch(
      mode="body",
      pattern=r"^(body|head|waist1|waist2|(left|right)_leg_[1-3])$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )

  ##
  # Observations (Asymmetric Actor-Critic)
  ##

  pos_joint_cfg = SceneEntityCfg(
    "robot", joint_names=GENSONG_2W_SKATE_POS_JOINTS, preserve_order=True
  )
  vel_joint_cfg = SceneEntityCfg(
    "robot", joint_names=GENSONG_2W_SKATE_VEL_JOINTS, preserve_order=True
  )

  actor_terms: dict[str, ObservationTermCfg] = {
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "motion"}
    ),
    "motion_anchor_pos_b": ObservationTermCfg(
      func=mdp.motion_anchor_pos_b,
      params={"command_name": "motion"},
      noise=Unoise(n_min=-0.15, n_max=0.15),
    ),
    "motion_anchor_ori_b": ObservationTermCfg(
      func=mdp.motion_anchor_ori_b,
      params={"command_name": "motion"},
      noise=Unoise(n_min=-0.04, n_max=0.04),
    ),
    "proj_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity,
      noise=Unoise(n_min=-0.04, n_max=0.04),
    ),
    "base_lin_vel": ObservationTermCfg(
      func=envs_mdp.base_lin_vel,
      noise=Unoise(n_min=-0.3, n_max=0.3),
    ),
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.base_ang_vel,
      scale=0.25,
      noise=Unoise(n_min=-0.15, n_max=0.15),
    ),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"asset_cfg": pos_joint_cfg},
      noise=Unoise(n_min=-0.015, n_max=0.015),
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": vel_joint_cfg},
      scale=0.05,
      noise=Unoise(n_min=-0.5, n_max=0.5),
    ),
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
  }

  if not has_state_estimation:
    actor_terms.pop("motion_anchor_pos_b")
    actor_terms.pop("base_lin_vel")

  critic_terms: dict[str, ObservationTermCfg] = {
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "motion"}
    ),
    "motion_anchor_pos_b": ObservationTermCfg(
      func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}
    ),
    "motion_anchor_ori_b": ObservationTermCfg(
      func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}
    ),
    "body_pos": ObservationTermCfg(
      func=mdp.robot_body_pos_b, params={"command_name": "motion"}
    ),
    "body_ori": ObservationTermCfg(
      func=mdp.robot_body_ori_b, params={"command_name": "motion"}
    ),
    "proj_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
    "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel, scale=0.25),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel, params={"asset_cfg": pos_joint_cfg}
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel, params={"asset_cfg": vel_joint_cfg}, scale=0.05
    ),
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
  }

  actor_history = 4 if not has_state_estimation else 0
  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=actor_history,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  ##
  # Actions (Hybrid 23D = 21D Articulated Position + 2D Wheel Velocity)
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=GENSONG_2W_SKATE_POS_JOINTS,
      preserve_order=True,
      scale=GENSONG_GS_2W_SKATE_POS_ACTION_SCALE,
      use_default_offset=True,
    ),
    "wheel_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=GENSONG_WHEEL_1_JOINTS,
      preserve_order=True,
      scale=GENSONG_GS_OMNI_WHEEL_VEL_SCALE,
      clip={
        r"joint_.*_wheel_1": (
          -GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
          GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
        ),
      },
    ),
  }

  ##
  # Commands (2W Wheeled Motion Tracking)
  ##

  commands: dict[str, CommandTermCfg] = {
    "motion": WheeledMotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      debug_vis=True,
      pose_range={
        "x": (-0.04, 0.04),
        "y": (-0.04, 0.04),
        "z": (-0.01, 0.01),
        "roll": (-0.08, 0.08),
        "pitch": (-0.08, 0.08),
        "yaw": (-0.15, 0.15),
      },
      velocity_range=SKATE_PUSH_VELOCITY_RANGE,
      joint_position_range=(-0.08, 0.08),
      motion_file="",
      anchor_body_name="body",
      body_names=GENSONG_2W_SKATE_TRACKED_BODIES,
      tracked_pos_joint_names=GENSONG_2W_SKATE_POS_JOINTS,
      tracked_vel_joint_names=GENSONG_2W_SKATE_VEL_JOINTS,
    )
  }

  ##
  # Events & Sim2Real-aligned Domain Randomization
  ##

  friction_range = (0.5, 1.4) if not has_state_estimation else (0.7, 1.3)
  events: dict[str, EventTermCfg] = {
    "push_robot": EventTermCfg(
      func=envs_mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(2.0, 4.0),
      params={"velocity_range": SKATE_PUSH_VELOCITY_RANGE},
    ),
    "wheel_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", geom_names=r"^(left|right)_wheel_1_collision$"
        ),
        "operation": "abs",
        "ranges": friction_range,
        "shared_random": True,
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("body",)),
        "operation": "add",
        "ranges": {
          0: (-0.025, 0.025),
          1: (-0.03, 0.03),
          2: (-0.03, 0.03),
        },
      },
    ),
  }

  ##
  # Rewards
  ##

  rewards: dict[str, RewardTermCfg] = {
    "motion_global_anchor_pos": RewardTermCfg(
      func=mdp.motion_global_anchor_position_error_exp,
      weight=0.5,
      params={"command_name": "motion", "std": 0.35},
    ),
    "motion_global_anchor_ori": RewardTermCfg(
      func=mdp.motion_global_anchor_orientation_error_exp,
      weight=0.7,
      params={"command_name": "motion", "std": 0.40},
    ),
    "motion_body_pos": RewardTermCfg(
      func=mdp.motion_relative_body_position_error_exp,
      weight=1.2,
      params={"command_name": "motion", "std": 0.30},
    ),
    "motion_body_ori": RewardTermCfg(
      func=mdp.motion_relative_body_orientation_error_exp,
      weight=1.0,
      params={
        "command_name": "motion",
        "std": 0.40,
        "body_names": GENSONG_2W_SKATE_NON_WHEEL_TRACKED_BODIES,
      },
    ),
    "motion_body_lin_vel": RewardTermCfg(
      func=mdp.motion_global_body_linear_velocity_error_exp,
      weight=1.0,
      params={"command_name": "motion", "std": 1.0},
    ),
    "motion_body_ang_vel": RewardTermCfg(
      func=mdp.motion_global_body_angular_velocity_error_exp,
      weight=0.8,
      params={
        "command_name": "motion",
        "std": 3.14,
        "body_names": GENSONG_2W_SKATE_NON_WHEEL_TRACKED_BODIES,
      },
    ),
    "motion_joint_pos": RewardTermCfg(
      func=mdp.motion_articulated_joint_pos_error_exp,
      weight=1.2,
      params={"command_name": "motion", "std": 0.45},
    ),
    "action_rate_l2": RewardTermCfg(
      func=envs_mdp.action_rate_l2,
      weight=-0.03,
    ),
    "joint_limit": RewardTermCfg(
      func=envs_mdp.joint_pos_limits,
      weight=-10.0,
      params={"asset_cfg": pos_joint_cfg},
    ),
    "undesired_contacts": RewardTermCfg(
      func=mdp.undesired_terrain_contacts,
      weight=-2.0,
      params={"sensor_name": "undesired_contact", "force_threshold": 5.0},
    ),
    "self_collisions": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-5.0,
      params={"sensor_name": "self_collision", "force_threshold": 10.0},
    ),
  }

  ##
  # Terminations
  ##

  terminations: dict[str, TerminationTermCfg] = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
    "anchor_pos": TerminationTermCfg(
      func=mdp.bad_anchor_pos_z_only,
      params={"command_name": "motion", "threshold": 0.35},
    ),
    "anchor_ori": TerminationTermCfg(
      func=mdp.bad_anchor_ori,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "command_name": "motion",
        "threshold": 0.85,
      },
    ),
    "ee_body_pos": TerminationTermCfg(
      func=mdp.bad_motion_body_pos_z_only,
      params={
        "command_name": "motion",
        "threshold": 0.35,
        "body_names": GENSONG_2W_SKATE_EE_BODIES,
      },
    ),
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_terrain_contact,
      params={"sensor_name": "illegal_contact", "force_threshold": 10.0},
    ),
  }

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_gensong_gs_2w_skate_robot_cfg()},
      sensors=(self_collision_cfg, undesired_contact_cfg, illegal_contact_cfg),
      num_envs=2048,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="body",
      distance=3.0,
      fovy=55.0,
      elevation=-12.0,
      azimuth=135.0,
    ),
    sim=SimulationCfg(
      nconmax=45,
      njmax=250,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
      ),
    ),
    decimation=4,
    episode_length_s=10.0,
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion_cmd = cfg.commands["motion"]
    assert isinstance(motion_cmd, WheeledMotionCommandCfg)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.joint_position_range = (0.0, 0.0)
    motion_cmd.sampling_mode = "start"

  return cfg
