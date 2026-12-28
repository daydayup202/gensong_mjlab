"""Environment configuration for Unit-01 V3 (twofinger_id) P7.2 RL tracking."""

from __future__ import annotations

from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  BODY_JOINTS,
  get_unit01_scene_cfg,
  get_unit01_sim_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.gensong_unit01_tracking import mdp
from mjlab.viewer import ViewerConfig

_UNIT01_SIM2REAL_UPPER_LINK_BODIES: tuple[str, ...] = (
  "ankle_link",
  "knee_link",
  "hip_pitch_link",
  "hip_roll_link",
  "waist_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "left_elbow_link",
  "wrist1_left_link",
  "wrist2_left_link",
  "wrist3_left_link",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "right_elbow_link",
  "wrist1_right_link",
  "wrist2_right_link",
  "wrist3_right_link",
)


def gensong_unit01_sim2real_p72_tracking_env_cfg(
  *,
  play: bool = False,
  decimation: int = 5,
  num_envs: int = 2048,
  enable_dr: bool = True,
  enable_curriculum: bool = True,
  enable_deploy_guard: bool = True,
  self_collision: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Create Unit-01 V3 (twofinger_id) P7.2 Sim2Real + self-collision 100 Hz env cfg.

  Mirrors the Unit-00 P7.2 methodology identically (exact 370-dim deployable Actor /
  422-dim privileged Critic / 19-dim residual-PD Action contract, 500 Hz physics,
  100 Hz policy, deploy guard, 3-regime Real2Sim joint dynamics DR, 0-10 ms action /
  0-8 ms obs delay, Mid-360 noise, +/-15% servo gain DR, +/-2% torque bias,
  upper-body inertia DR, 0-1 kg carried TCP payload DR, floor/wheel DR, 78% torque
  envelope penalty, and upper-body + twofinger_id gripper self-collision penalty).
  """
  use_s2r = enable_dr and not play

  actor_terms: dict[str, ObservationTermCfg] = {
    "joint_pos": ObservationTermCfg(
      func=mdp.sim2real_body_joint_pos,
      params={"command_name": "tracking", "action_name": "body_residual"},
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.sim2real_body_joint_vel,
      params={"command_name": "tracking", "action_name": "body_residual"},
    ),
    "q_ref": ObservationTermCfg(
      func=mdp.ref_joint_pos,
      params={"command_name": "tracking"},
    ),
    "dq_ref": ObservationTermCfg(
      func=mdp.ref_joint_vel,
      params={"command_name": "tracking"},
    ),
    "q_err_history": ObservationTermCfg(
      func=mdp.sim2real_joint_pos_error,
      params={"command_name": "tracking", "action_name": "body_residual"},
      history_length=mdp.Q_ERR_HISTORY_LEN,
      flatten_history_dim=True,
    ),
    "dq_err": ObservationTermCfg(
      func=mdp.sim2real_joint_vel_error,
      params={"command_name": "tracking", "action_name": "body_residual"},
    ),
    "future_q_delta": ObservationTermCfg(
      func=mdp.future_ref_pos_delta,
      params={"command_name": "tracking"},
    ),
    "future_dq": ObservationTermCfg(
      func=mdp.future_ref_vel,
      params={"command_name": "tracking"},
    ),
    "flange_pos_err": ObservationTermCfg(
      func=mdp.sim2real_flange_pos_error,
      params={"command_name": "tracking", "action_name": "body_residual"},
    ),
    "flange_rot_err": ObservationTermCfg(
      func=mdp.sim2real_flange_rot_error,
      params={"command_name": "tracking", "action_name": "body_residual"},
    ),
    "last_action": ObservationTermCfg(
      func=mdp.last_residual_action,
      params={"action_name": "body_residual"},
    ),
    "base_vel_body": ObservationTermCfg(
      func=mdp.sim2real_base_vel_body,
      params={"command_name": "tracking", "action_name": "body_residual"},
    ),
    "base_acc_body": ObservationTermCfg(
      func=mdp.sim2real_base_acc_body,
      params={"command_name": "tracking", "action_name": "body_residual"},
    ),
    "base_cmd_curr": ObservationTermCfg(
      func=mdp.base_cmd_curr,
      params={"command_name": "tracking"},
    ),
    "future_base_cmd": ObservationTermCfg(
      func=mdp.future_base_cmd,
      params={"command_name": "tracking"},
    ),
  }

  critic_terms: dict[str, ObservationTermCfg] = {
    "joint_pos": ObservationTermCfg(
      func=mdp.body_joint_pos,
      params={"command_name": "tracking"},
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.body_joint_vel,
      params={"command_name": "tracking"},
    ),
    "q_ref": ObservationTermCfg(
      func=mdp.ref_joint_pos,
      params={"command_name": "tracking"},
    ),
    "dq_ref": ObservationTermCfg(
      func=mdp.ref_joint_vel,
      params={"command_name": "tracking"},
    ),
    "q_err_history": ObservationTermCfg(
      func=mdp.joint_pos_error,
      params={"command_name": "tracking"},
      history_length=mdp.Q_ERR_HISTORY_LEN,
      flatten_history_dim=True,
    ),
    "dq_err": ObservationTermCfg(
      func=mdp.joint_vel_error,
      params={"command_name": "tracking"},
    ),
    "future_q_delta": ObservationTermCfg(
      func=mdp.future_ref_pos_delta,
      params={"command_name": "tracking"},
    ),
    "future_dq": ObservationTermCfg(
      func=mdp.future_ref_vel,
      params={"command_name": "tracking"},
    ),
    "flange_pos_err": ObservationTermCfg(
      func=mdp.flange_pos_error,
      params={"command_name": "tracking"},
    ),
    "flange_rot_err": ObservationTermCfg(
      func=mdp.flange_rot_error,
      params={"command_name": "tracking"},
    ),
    "last_action": ObservationTermCfg(
      func=mdp.last_residual_action,
      params={"action_name": "body_residual"},
    ),
    "base_vel_body": ObservationTermCfg(
      func=mdp.base_vel_body,
      params={"command_name": "tracking"},
    ),
    "base_acc_body": ObservationTermCfg(
      func=mdp.base_acc_body,
      params={"command_name": "tracking"},
    ),
    "base_cmd_curr": ObservationTermCfg(
      func=mdp.base_cmd_curr,
      params={"command_name": "tracking"},
    ),
    "future_base_cmd": ObservationTermCfg(
      func=mdp.future_base_cmd,
      params={"command_name": "tracking"},
    ),
    "joint_acc": ObservationTermCfg(
      func=mdp.body_joint_acc,
      params={"command_name": "tracking"},
    ),
    "actuator_torque_norm": ObservationTermCfg(
      func=mdp.actuator_torque_norm,
      params={"action_name": "body_residual"},
    ),
    "flange_pos_curr": ObservationTermCfg(
      func=mdp.flange_pos_current,
      params={"command_name": "tracking"},
    ),
    "base_qacc_body": ObservationTermCfg(
      func=mdp.base_qacc_body,
      params={"command_name": "tracking"},
    ),
    "drive_wheel_vel": ObservationTermCfg(
      func=mdp.drive_wheel_vel,
      params={"command_name": "tracking"},
    ),
    "wheel_torque_norm": ObservationTermCfg(
      func=mdp.wheel_torque_norm,
      params={"action_name": "body_residual"},
    ),
    "base_vel_track_err_norm": ObservationTermCfg(
      func=mdp.base_vel_track_err_norm,
      params={"command_name": "tracking"},
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=use_s2r,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  actions: dict[str, ActionTermCfg] = {
    "body_residual": mdp.Unit01Sim2RealResidualPDActionCfg(
      entity_name="robot",
      command_name="tracking",
      enable_sim2real_dr=use_s2r,
      enable_deploy_guard=enable_deploy_guard,
      obs_delay_substeps_range=(0, 4),
      action_delay_substeps_range=(0, 5),
      tau_bias_frac=0.02,
    ),
  }

  episode_length_s = 10.0
  commands: dict[str, CommandTermCfg] = {
    "tracking": mdp.Unit01MobileTrackingCommandCfg(
      entity_name="robot",
      resampling_time_range=(episode_length_s + 5.0, episode_length_s + 5.0),
      preview_offsets_s=mdp.DEFAULT_PREVIEW_OFFSETS_S,
      stage_probs=(0.20, 0.25, 0.55),
      amplitude_scale=1.0,
      freq_scale=1.0,
      base_regime_probs=(0.25, 0.30, 0.20, 0.25),
      base_vel_scale=1.0,
      base_acc_scale=1.0,
      causal_preview_prob=0.0 if play else 0.25,
      zero_posture_prob=0.30,
      home_posture_prob=0.15,
      init_pos_noise_std=0.0 if play else 0.015,
      init_vel_noise_std=0.0 if play else 0.03,
      horizon_s=episode_length_s + 0.5,
    ),
  }

  events: dict[str, EventTermCfg | None] = {
    "reset_scene": EventTermCfg(
      func=mdp.reset_scene_to_default,
      mode="reset",
    ),
  }
  if use_s2r:
    body_joint_cfg = SceneEntityCfg("robot", joint_names=BODY_JOINTS)
    upper_body_cfg = SceneEntityCfg(
      "robot", body_names=_UNIT01_SIM2REAL_UPPER_LINK_BODIES
    )
    gripper_body_cfg = SceneEntityCfg(
      "robot", body_names=("left_gripper_body_link", "right_gripper_body_link")
    )
    events["real2sim_joint_dynamics_dr"] = EventTermCfg(
      func=mdp.unit01_real2sim_joint_dynamics_dr,
      mode="reset",
      params={
        "asset_cfg": body_joint_cfg,
        "friction_scale_ranges": mdp.UNIT01_P71_FRICTION_SCALE_RANGES,
        "damping_scale_ranges": mdp.UNIT01_P71_DAMPING_SCALE_RANGES,
        "real_friction_ratios": mdp.UNIT01_REAL_SYSID_FRICTION_RATIOS,
        "real_damping_ratios": mdp.UNIT01_REAL_SYSID_DAMPING_RATIOS,
        "nominal_regime_prob": 0.20,
        "real_neighborhood_prob": 0.30,
        "nominal_friction_range": (0.75, 1.35),
        "nominal_damping_range": (0.80, 1.25),
        "real_neighborhood_margin": 0.20,
      },
    )
    events["upper_body_inertia_dr"] = EventTermCfg(
      func=dr.pseudo_inertia,
      mode="reset",
      params={
        "asset_cfg": upper_body_cfg,
        "alpha_range": (-0.05, 0.05),
        "t_range": (-0.01, 0.01),
      },
    )
    events["gripper_payload_dr"] = EventTermCfg(
      func=mdp.unit01_gripper_payload_dr,
      mode="reset",
      params={
        "asset_cfg": gripper_body_cfg,
        "mass_range": (0.0, 1.0),
        "com_jitter_m": 0.025,
      },
    )
    events["floor_friction_dr"] = EventTermCfg(
      func=mdp.unit01_floor_friction_dr,
      mode="reset",
      params={
        "friction_scale_range": (0.60, 1.20),
      },
    )

  q_s0, q_s1, q_s2 = mdp.JOINT_POS_SCALES_RAD
  fp_s0, fp_s1, fp_s2 = mdp.FLANGE_POS_SCALES_M
  fr_s0, fr_s1, fr_s2 = mdp.FLANGE_ROT_SCALES_RAD

  rewards: dict[str, RewardTermCfg] = {
    "track_q_5deg": RewardTermCfg(
      func=mdp.track_joint_pos_exp,
      weight=2.0,
      params={"command_name": "tracking", "std": q_s0},
    ),
    "track_q_1deg": RewardTermCfg(
      func=mdp.track_joint_pos_exp,
      weight=3.0,
      params={"command_name": "tracking", "std": q_s1},
    ),
    "track_q_0p2deg": RewardTermCfg(
      func=mdp.track_joint_pos_exp,
      weight=4.0,
      params={"command_name": "tracking", "std": q_s2},
    ),
    "track_flange_pos_50mm": RewardTermCfg(
      func=mdp.track_flange_pos_exp,
      weight=1.5,
      params={"command_name": "tracking", "std": fp_s0},
    ),
    "track_flange_pos_10mm": RewardTermCfg(
      func=mdp.track_flange_pos_exp,
      weight=2.5,
      params={"command_name": "tracking", "std": fp_s1},
    ),
    "track_flange_pos_2mm": RewardTermCfg(
      func=mdp.track_flange_pos_exp,
      weight=3.5,
      params={"command_name": "tracking", "std": fp_s2},
    ),
    "track_flange_rot_10deg": RewardTermCfg(
      func=mdp.track_flange_rot_exp,
      weight=1.0,
      params={"command_name": "tracking", "std": fr_s0},
    ),
    "track_flange_rot_2deg": RewardTermCfg(
      func=mdp.track_flange_rot_exp,
      weight=2.0,
      params={"command_name": "tracking", "std": fr_s1},
    ),
    "track_flange_rot_0p5deg": RewardTermCfg(
      func=mdp.track_flange_rot_exp,
      weight=3.0,
      params={"command_name": "tracking", "std": fr_s2},
    ),
    "track_dq_coarse": RewardTermCfg(
      func=mdp.track_joint_vel_exp,
      weight=2.0,
      params={"command_name": "tracking", "std": 0.15},
    ),
    "track_dq_fine": RewardTermCfg(
      func=mdp.track_joint_vel_exp,
      weight=2.0,
      params={"command_name": "tracking", "std": 0.03},
    ),
    "action_l2": RewardTermCfg(
      func=mdp.residual_action_l2,
      weight=-0.005,
      params={"action_name": "body_residual"},
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.residual_action_rate_l2,
      weight=-0.07,
    ),
    "action_acc_l2": RewardTermCfg(
      func=mdp.residual_action_acc_l2,
      weight=-0.03,
    ),
    "torque_l2": RewardTermCfg(
      func=mdp.normalized_torque_l2,
      weight=-0.02,
      params={"action_name": "body_residual"},
    ),
    "torque_saturation": RewardTermCfg(
      func=mdp.torque_saturation_penalty,
      weight=-2.0,
      params={"threshold": 0.95, "action_name": "body_residual"},
    ),
    "torque_envelope_78": RewardTermCfg(
      func=mdp.torque_saturation_penalty,
      weight=-8.0,
      params={"threshold": 0.78, "action_name": "body_residual"},
    ),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.unit00_joint_pos_limits,
      weight=-20.0,
      params={"command_name": "tracking"},
    ),
    "joint_acc_l2": RewardTermCfg(
      func=mdp.unit00_joint_acc_l2,
      weight=-1.0e-4,
      params={"command_name": "tracking"},
    ),
    "track_q_per_axis_0p08deg": RewardTermCfg(
      func=mdp.track_joint_pos_per_axis_exp,
      weight=3.5,
      params={"command_name": "tracking", "std": mdp.JOINT_POS_ULTRA_FINE_RAD},
    ),
    "track_q_max_0p15deg": RewardTermCfg(
      func=mdp.track_joint_pos_max_exp,
      weight=3.5,
      params={"command_name": "tracking", "std": mdp.JOINT_POS_MAX_SCALE_RAD},
    ),
    "track_dq_max_fine": RewardTermCfg(
      func=mdp.track_joint_vel_max_exp,
      weight=1.0,
      params={"command_name": "tracking", "std": 0.04},
    ),
    "idle_q_fine": RewardTermCfg(
      func=mdp.idle_joint_pos_fine_penalty,
      weight=-1.5,
      params={"command_name": "tracking", "std": 5.0e-4},
    ),
    "idle_dq_l2": RewardTermCfg(
      func=mdp.idle_joint_vel_l2_penalty,
      weight=-1.0,
      params={"command_name": "tracking"},
    ),
    "idle_dq_fine": RewardTermCfg(
      func=mdp.idle_joint_vel_fine_penalty,
      weight=-1.2,
      params={"command_name": "tracking", "std": 3.0e-3},
    ),
    "idle_action_rate_l2": RewardTermCfg(
      func=mdp.mobile_idle_action_rate_l2_penalty,
      weight=-0.10,
      params={"command_name": "tracking"},
    ),
  }

  terminations: dict[str, TerminationTermCfg] = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "tracking_divergence": TerminationTermCfg(
      func=mdp.mobile_tracking_divergence,
      params={"max_pos_err_rad": 1.2, "command_name": "tracking"},
    ),
  }

  curriculum: dict[str, CurriculumTermCfg] = {
    "mobile_tracking_difficulty": CurriculumTermCfg(
      func=mdp.mobile_tracking_curriculum,
      params={
        "command_name": "tracking",
        "action_name": "body_residual",
        "enabled": enable_curriculum and not play,
      },
    ),
  }

  scene = get_unit01_scene_cfg(
    mjwarp=True, fixed_base=False, self_collision=self_collision
  )
  scene.num_envs = 1 if play else num_envs
  scene.env_spacing = 3.0

  sim = get_unit01_sim_cfg()
  if self_collision:
    scene.sensors = (
      ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
        fields=("found", "force"),
        reduce="maxforce",
        num_slots=1,
        history_length=decimation,
      ),
    )
    sim.nconmax = 48
    sim.njmax = 192
    rewards["self_collision"] = RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-8.0,
      params={"sensor_name": "self_collision", "force_threshold": 10.0},
    )
  else:
    sim.nconmax = 24
    sim.njmax = 96

  return ManagerBasedRlEnvCfg(
    scene=scene,
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="waist_link",
      distance=2.8,
      fovy=50.0,
      elevation=-12.0,
      azimuth=180.0,
    ),
    sim=sim,
    decimation=decimation,
    episode_length_s=episode_length_s,
  )


# Upper-body links for Unit-01 P7.3 link inertia DR (excludes waist_link &
# left/right_elbow_link which receive explicit two-tier rigid-body payload DR).
_UNIT01_P73_UPPER_LINK_BODIES: tuple[str, ...] = (
  "ankle_link",
  "knee_link",
  "hip_pitch_link",
  "hip_roll_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "wrist1_left_link",
  "wrist2_left_link",
  "wrist3_left_link",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "wrist1_right_link",
  "wrist2_right_link",
  "wrist3_right_link",
)


def gensong_unit01_sim2real_p73_tracking_env_cfg(
  *,
  play: bool = False,
  decimation: int = 5,
  num_envs: int = 4096,
  enable_dr: bool = True,
  enable_curriculum: bool = True,
  enable_deploy_guard: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Create Unit-01 V3 (twofinger_id) P7.3 full-workspace & two-tier payload env cfg.

  Preserves 100% drop-in obs_dim=370 Actor ABI (v1) while expanding:
    1. Full Unit-00 MPC+WBC workspace parity via Unit-01 flipped closed-form 2-link
       GPU leg IK (forward-reach dz -520..0 mm, dx 0..+250 mm, pitch 0..30 deg,
       yaw +/-30 deg + pure vertical squat dz -491..0 mm respecting hip_pitch stop
       +1.3324 rad), 3-stage curriculum, and 16-hull GPU SC reference screener;
    2. HAL-aligned leg effort limits [300, 360, 240, 70, 70] Nm (78% op-cap
       [234.0, 280.8, 187.2, 54.6, 54.6] Nm) and conservative 9.6 Nm continuous
       wrists ([84, 84, 30, 50, 9.6, 9.6, 9.6] Nm, 78% wrist cap 7.488 Nm);
    3. Two-tier rigid-body payload DR on top of 1.650071 kg/hand twofinger_id gripper
       (Tier A 0-2.5 kg/hand at +157 mm TCP + +/-25 mm CoM jitter + box inertia +
       static wrist clamp + dynamic pickup/release/slosh wrench DR; Tier B 30 kg
       total 0-15 kg/hand vertical-hang & forearm-braced strictly on upright/pure-
       vertical squats dz in [-491, 0] mm, paced v_z <= 0.08 m/s + 0-10 kg torso DR);
    4. Expanded 446-dim Privileged Critic (+24 dims: payload, dynamic wrench, squat,
       ZMP) for zero-init warm-start from Unit-01 P7.2 model_2499.pt.
  """
  cfg = gensong_unit01_sim2real_p72_tracking_env_cfg(
    play=play,
    decimation=decimation,
    num_envs=num_envs,
    enable_dr=enable_dr,
    enable_curriculum=False,
    enable_deploy_guard=enable_deploy_guard,
    self_collision=True,
  )

  use_s2r = enable_dr and not play

  # 1. Scene: 16-hull self-collision + Unit-01 HAL PT leg actuator limits.
  scene = get_unit01_scene_cfg(
    mjwarp=True,
    fixed_base=False,
    self_collision=True,
    hal_leg_limits=True,
  )
  scene.num_envs = 1 if play else num_envs
  scene.env_spacing = 3.0
  scene.sensors = cfg.scene.sensors
  cfg.scene = scene

  # 2. Action: align leg effort_limit to REAL_UNIT01_PT_TAU_MAX (arms stay 9.6 Nm wrists).
  body_action = cfg.actions["body_residual"]
  assert isinstance(body_action, mdp.Unit01Sim2RealResidualPDActionCfg)
  body_action.effort_limit = mdp.REAL_UNIT01_PT_TAU_MAX

  # 3. Command: Unit-01 P7.3 flipped 2-link sagittal IK + 16-hull GPU SC screener.
  episode_length_s = cfg.episode_length_s
  use_curr = enable_curriculum and not play
  cfg.commands["tracking"] = mdp.Unit01P73TrackingCommandCfg(
    entity_name="robot",
    resampling_time_range=(episode_length_s + 5.0, episode_length_s + 5.0),
    preview_offsets_s=mdp.DEFAULT_PREVIEW_OFFSETS_S,
    stage_probs=(0.20, 0.25, 0.55),
    amplitude_scale=1.0,
    freq_scale=1.0,
    base_regime_probs=(0.30, 0.25, 0.20, 0.25)
    if use_curr
    else (0.25, 0.30, 0.20, 0.25),
    base_vel_scale=1.0,
    base_acc_scale=1.0,
    causal_preview_prob=0.0 if play else 0.25,
    zero_posture_prob=0.25,
    home_posture_prob=0.15,
    init_pos_noise_std=0.0 if play else 0.015,
    init_vel_noise_std=0.0 if play else 0.03,
    horizon_s=episode_length_s + 0.5,
    dz_min_m=-0.25 if use_curr else -0.52,
    dx_min_m=-0.05,
    dx_max_m=0.15 if use_curr else 0.25,
    pitch_min_rad=-0.14,
    pitch_max_rad=0.314159265 if use_curr else 0.523598776,
    waist_yaw_focus_rad=0.610865238 if use_curr else 1.047197551,
    nominal_upright_prob=0.20,
    deep_squat_transition_prob=0.25,
    payload_scale=0.50 if use_curr else 1.0,
    enable_collision_screening=True,
    collision_clearance_m=0.012,
    collision_resample_rounds=3,
    collision_traj_check_points=5,
    center_blend_scale=0.65,
  )

  # 4. Privileged Critic expansion (+24 dims -> 446 dims); Actor stays 370 dims!
  cfg.observations["critic"].terms["p73_payload_privileged"] = ObservationTermCfg(
    func=mdp.unit01_p73_payload_privileged,
    params={"command_name": "tracking"},
  )
  cfg.observations["critic"].terms["p73_squat_zmp_privileged"] = ObservationTermCfg(
    func=mdp.unit01_p73_squat_zmp_privileged,
    params={"command_name": "tracking"},
  )

  # 5. Events: replace P7.2 0-1 kg gripper point payload with P7.3 two-tier
  #    rigid-body payload DR + GPU-native dynamic xfrc_applied wrench DR.
  if use_s2r:
    cfg.events.pop("gripper_payload_dr", None)
    cfg.events["upper_body_inertia_dr"] = EventTermCfg(
      func=dr.pseudo_inertia,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=_UNIT01_P73_UPPER_LINK_BODIES),
        "alpha_range": (-0.05, 0.05),
        "t_range": (-0.01, 0.01),
      },
    )
    cfg.events["p73_payload_dr"] = EventTermCfg(
      func=mdp.unit01_p73_payload_dr,
      mode="reset",
      params={
        "command_name": "tracking",
        "unloaded_prob": 0.25,
        "tier_a_prob": 0.45,
        "tier_b_forearm_prob": 0.12,
        "tier_b_hang_prob": 0.10,
        "tier_a_max_kg": 2.5,
        "tier_a_com_jitter_m": 0.025,
        "tier_a_max_static_wrist_nm": 6.8,
        "tier_b_max_kg": 15.0,
        "torso_max_kg": 10.0,
        "torso_prob": 0.35,
      },
    )
    cfg.events["p73_dynamic_wrench"] = EventTermCfg(
      func=mdp.unit01_p73_dynamic_wrench,
      mode="step",
      params={
        "command_name": "tracking",
        "pickup_prob": 0.25,
        "slosh_prob": 0.15,
        "impulse_prob": 0.10,
        "pickup_max_kg": 1.5,
        "slosh_max_n": 5.0,
        "impulse_max_n": 20.0,
      },
    )

  # 6. Curriculum: 3-stage workspace & two-tier payload progression (0 / 250 / 700 iters).
  cfg.curriculum = {
    "p73_workspace_payload": CurriculumTermCfg(
      func=mdp.unit01_p73_workspace_payload_curriculum,
      params={
        "command_name": "tracking",
        "stages": mdp.CURRICULUM_STAGES_UNIT01_P73_100HZ,
        "enabled": use_curr,
      },
    ),
  }

  return cfg
