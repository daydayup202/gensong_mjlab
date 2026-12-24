"""Environment configuration for Unit00 V2.2 19-axis whole-body RL tracking."""

from __future__ import annotations

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_JOINTS,
  get_unit00_scene_cfg,
  get_unit00_sim_cfg,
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
from mjlab.tasks.gensong_unit00_tracking import mdp
from mjlab.viewer import ViewerConfig


def gensong_unit00_tracking_env_cfg(
  *,
  play: bool = False,
  decimation: int = 10,
  num_envs: int = 4096,
  round2_rewards: bool = False,
  enable_dr: bool = False,
  curriculum_preset: str = "default",
) -> ManagerBasedRlEnvCfg:
  """Create fixed-base Unit00 V2.2 19-axis whole-body residual-PD tracking env cfg.

  Args:
    play: Disable training noise / initial-state perturbations / DR for deterministic eval.
    decimation: Physics substeps per policy step at 500 Hz (10 -> 50 Hz, 5 -> 100 Hz).
    num_envs: Default parallel GPU environments.
    round2_rewards: Enable Round 2 worst-axis / per-axis fine / idle-axis anti-jitter terms.
    enable_dr: Enable lightweight per-env joint friction & damping DR (training only).
    curriculum_preset: Named stage schedule in ``mdp.CURRICULUM_PRESETS``.
  """
  ##
  # Observations
  # Actor: 354 dims, 100% real-robot deployable (encoders + reference + analytical FK).
  # Critic: 398 dims = 354 clean actor dims + 44 privileged sim dims.
  ##
  actor_terms: dict[str, ObservationTermCfg] = {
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
  }

  critic_terms: dict[str, ObservationTermCfg] = {
    **actor_terms,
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
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=not play,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  ##
  # Actions (19-axis residual around 500 Hz reference + exact P2 low-level PD)
  ##
  actions: dict[str, ActionTermCfg] = {
    "body_residual": mdp.Unit00ResidualPDActionCfg(
      entity_name="robot",
      command_name="tracking",
    ),
  }

  ##
  # Commands (pure-GPU analytical trajectory generator, 3 curriculum stages)
  ##
  episode_length_s = 10.0
  default_stage_probs = (0.20, 0.30, 0.50) if round2_rewards else (0.15, 0.25, 0.60)
  commands: dict[str, CommandTermCfg] = {
    "tracking": mdp.Unit00TrackingCommandCfg(
      entity_name="robot",
      resampling_time_range=(episode_length_s + 5.0, episode_length_s + 5.0),
      preview_offsets_s=mdp.DEFAULT_PREVIEW_OFFSETS_S,
      stage_probs=default_stage_probs,
      amplitude_scale=1.0,
      freq_scale=1.0,
      init_pos_noise_std=0.0 if play else 0.01,
      init_vel_noise_std=0.0 if play else 0.02,
      horizon_s=episode_length_s + 0.5,
    ),
  }

  ##
  # Events (plus optional lightweight joint friction & damping DR on training resets)
  ##
  events: dict[str, EventTermCfg | None] = {
    "reset_scene": EventTermCfg(
      func=mdp.reset_scene_to_default,
      mode="reset",
    ),
  }
  if enable_dr and not play:
    body_joint_cfg = SceneEntityCfg("robot", joint_names=BODY_JOINTS)
    events["joint_friction_dr"] = EventTermCfg(
      func=dr.joint_friction,
      mode="reset",
      params={
        "asset_cfg": body_joint_cfg,
        "ranges": (0.85, 1.20),
        "operation": "scale",
      },
    )
    events["joint_damping_dr"] = EventTermCfg(
      func=dr.joint_damping,
      mode="reset",
      params={
        "asset_cfg": body_joint_cfg,
        "ranges": (0.90, 1.10),
        "operation": "scale",
      },
    )

  ##
  # Rewards (multi-scale joint pos, dual-flange pos/rot, velocity, smoothness, safety)
  ##
  q_s0, q_s1, q_s2 = mdp.JOINT_POS_SCALES_RAD
  fp_s0, fp_s1, fp_s2 = mdp.FLANGE_POS_SCALES_M
  fr_s0, fr_s1, fr_s2 = mdp.FLANGE_ROT_SCALES_RAD

  rewards: dict[str, RewardTermCfg] = {
    # Joint position multi-scale: 5 deg / 1 deg / 0.2 deg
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
    # Dual-flange position multi-scale: 50 mm / 10 mm / 2 mm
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
    # Dual-flange orientation multi-scale: 10 deg / 2 deg / 0.5 deg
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
    # Joint velocity tracking (coarse + fine)
    "track_dq_coarse": RewardTermCfg(
      func=mdp.track_joint_vel_exp,
      weight=2.0,
      params={"command_name": "tracking", "std": 0.15},
    ),
    "track_dq_fine": RewardTermCfg(
      func=mdp.track_joint_vel_exp,
      weight=2.0 if round2_rewards else 1.5,
      params={"command_name": "tracking", "std": 0.03},
    ),
    # Action regularization and smoothness (1st & 2nd difference)
    "action_l2": RewardTermCfg(
      func=mdp.residual_action_l2,
      weight=-0.005,
      params={"action_name": "body_residual"},
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.residual_action_rate_l2,
      weight=-0.05,
    ),
    "action_acc_l2": RewardTermCfg(
      func=mdp.residual_action_acc_l2,
      weight=-0.02,
    ),
    # Torque, saturation, joint limits, and acceleration stability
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
  }
  if round2_rewards:
    rewards.update(
      {
        # Per-axis ultra-fine & worst-axis (L_inf) tracking so low-leverage yaw axes
        # cannot hide inside the 19-axis mean squared error.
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
        # Stationary/idle-axis anti-jitter regularization (preview-aware; never adds
        # |a_i|^2 so static gravity-compensation residuals remain unobstructed; balanced
        # so low-inertia wrist exploration std does not collapse prematurely at 100 Hz).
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
          func=mdp.idle_action_rate_l2_penalty,
          weight=-0.08,
          params={"command_name": "tracking"},
        ),
      }
    )

  ##
  # Terminations
  ##
  terminations: dict[str, TerminationTermCfg] = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "tracking_divergence": TerminationTermCfg(
      func=mdp.tracking_divergence,
      params={"max_pos_err_rad": 1.2, "command_name": "tracking"},
    ),
  }

  ##
  # Curriculum interface (exposes runtime schedule & logs difficulty state)
  ##
  curriculum: dict[str, CurriculumTermCfg] = {
    "tracking_difficulty": CurriculumTermCfg(
      func=mdp.tracking_difficulty_curriculum,
      params={
        "command_name": "tracking",
        "action_name": "body_residual",
        "stage_preset": curriculum_preset,
        "enabled": False,
      },
    ),
  }

  ##
  # Scene & Simulation (strictly P2.5 fixed_base=True, 500 Hz physics)
  ##
  scene = get_unit00_scene_cfg(mjwarp=True, fixed_base=True)
  scene.num_envs = 1 if play else num_envs
  scene.env_spacing = 2.5

  sim = get_unit00_sim_cfg()
  # Fixed-base Unit00 has 0 wheel-floor contacts and <= 40 total constraints;
  # tight allocation keeps RTX 5060 (8 GB) VRAM low even at 2048-4096 envs.
  sim.nconmax = 16
  sim.njmax = 64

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
      distance=2.6,
      fovy=50.0,
      elevation=-10.0,
      azimuth=180.0,
    ),
    sim=sim,
    decimation=decimation,
    episode_length_s=episode_length_s,
  )


def gensong_unit00_mobile_tracking_env_cfg(
  *,
  play: bool = False,
  decimation: int = 5,
  num_envs: int = 4096,
  enable_dr: bool = True,
  enable_curriculum: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Create P6 mobile-base Unit00 V2.2 19-axis whole-body residual-PD tracking env cfg.

  Strictly follows Route 11A:
    - Real planar mobile base (``fixed_base=False``) with 4 wheel-ground contacts.
    - 2 drive wheels are driven exclusively by the ``kuavo-ros2`` differential wheel
      speed controller at 500 Hz.
    - 100 Hz RL outputs only the 19-axis body residual ``Δq_RL`` while observing
      deployable base twist/acceleration and future base command preview.
  """
  ##
  # Observations
  # Actor: 370 dims = 354 P4 local body/flange dims + 16 deployable mobile-base dims.
  # Critic: 422 dims = 370 clean actor dims + 44 P4 privileged body + 8 privileged base/wheel.
  ##
  actor_terms: dict[str, ObservationTermCfg] = {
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
    # Mobile-base deployable observations (wheel odometry / IMU / planner preview).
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
  }

  critic_terms: dict[str, ObservationTermCfg] = {
    **actor_terms,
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
      enable_corruption=not play,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  ##
  # Actions (Route 11A: 19-axis RL residual PD + 500 Hz differential wheel controller)
  ##
  actions: dict[str, ActionTermCfg] = {
    "body_residual": mdp.Unit00MobileResidualPDActionCfg(
      entity_name="robot",
      command_name="tracking",
    ),
  }

  ##
  # Commands (coupled 19-axis [3.0 rad/s elbow/wrist] + 4-regime mobile base)
  ##
  episode_length_s = 10.0
  commands: dict[str, CommandTermCfg] = {
    "tracking": mdp.Unit00MobileTrackingCommandCfg(
      entity_name="robot",
      resampling_time_range=(episode_length_s + 5.0, episode_length_s + 5.0),
      preview_offsets_s=mdp.DEFAULT_PREVIEW_OFFSETS_S,
      stage_probs=(0.20, 0.25, 0.55),
      amplitude_scale=1.0,
      freq_scale=1.0,
      base_regime_probs=(0.20, 0.30, 0.20, 0.30),
      base_vel_scale=1.0,
      base_acc_scale=1.0,
      causal_preview_prob=0.0 if play else 0.20,
      init_pos_noise_std=0.0 if play else 0.01,
      init_vel_noise_std=0.0 if play else 0.02,
      horizon_s=episode_length_s + 0.5,
    ),
  }

  ##
  # Events (lightweight body joint friction & damping DR during training)
  ##
  events: dict[str, EventTermCfg | None] = {
    "reset_scene": EventTermCfg(
      func=mdp.reset_scene_to_default,
      mode="reset",
    ),
  }
  if enable_dr and not play:
    body_joint_cfg = SceneEntityCfg("robot", joint_names=BODY_JOINTS)
    events["joint_friction_dr"] = EventTermCfg(
      func=dr.joint_friction,
      mode="reset",
      params={
        "asset_cfg": body_joint_cfg,
        "ranges": (0.85, 1.20),
        "operation": "scale",
      },
    )
    events["joint_damping_dr"] = EventTermCfg(
      func=dr.joint_damping,
      mode="reset",
      params={
        "asset_cfg": body_joint_cfg,
        "ranges": (0.90, 1.10),
        "operation": "scale",
      },
    )

  ##
  # Rewards (proven P4 Round 2 multi-scale + worst-axis + base-aware idle suppression)
  ##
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
      weight=-0.05,
    ),
    "action_acc_l2": RewardTermCfg(
      func=mdp.residual_action_acc_l2,
      weight=-0.02,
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
    # Round 2 ultra-fine & worst-axis precision terms.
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
    # Base-motion-aware idle action-rate penalty (active only when base is also still).
    "idle_action_rate_l2": RewardTermCfg(
      func=mdp.mobile_idle_action_rate_l2_penalty,
      weight=-0.08,
      params={"command_name": "tracking"},
    ),
  }

  ##
  # Terminations (body divergence + mobile base/wheel anomaly guard)
  ##
  terminations: dict[str, TerminationTermCfg] = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "tracking_divergence": TerminationTermCfg(
      func=mdp.mobile_tracking_divergence,
      params={"max_pos_err_rad": 1.2, "command_name": "tracking"},
    ),
  }

  ##
  # Curriculum (synchronized 19-axis + mobile base speed/acceleration ramp)
  ##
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

  ##
  # Scene & Simulation (real planar mobile base + 4 wheel-ground contacts, 500 Hz)
  ##
  scene = get_unit00_scene_cfg(mjwarp=True, fixed_base=False)
  scene.num_envs = 1 if play else num_envs
  scene.env_spacing = 3.0

  sim = get_unit00_sim_cfg()
  # Mobile Unit00 has 6 wheel-floor contacts (2x2 drive + 2 passive) and ~32-48 constraints.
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


_SIM2REAL_UPPER_LINK_BODIES: tuple[str, ...] = (
  "ankle_link",
  "knee_link",
  "hip_pitch_link",
  "hip_roll_link",
  "waist_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "left_elbow_link",
  "left_wrist_roll_link",
  "left_wrist_yaw_link",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "right_elbow_link",
  "right_wrist_roll_link",
  "right_wrist_yaw_link",
)


def gensong_unit00_sim2real_tracking_env_cfg(
  *,
  play: bool = False,
  decimation: int = 5,
  num_envs: int = 4096,
  enable_dr: bool = True,
  enable_curriculum: bool = False,
  enable_deploy_guard: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create P7 Sim2Real Unit00 V2.2 19-axis mobile-base robust tracking env cfg.

  Preserves exact 370-dim deployable Actor and 422-dim privileged Critic schemas
  (warm-start compatible with P6 ``model_3999.pt``) while aligning with real Unit00
  All-19 PT (Ti5 ``0x200F``, 1 kHz SOEM) hardware and injecting full Sim2Real DR:
    1. Substep-resolution action delay (0-10 ms) & actor sensor delay (0-6 ms);
    2. Actor-only encoder / FK / odometry+IMU Gaussian noise (Critic stays 100% clean);
    3. Per-joint servo ``kp``/``kd`` DR (x[0.85, 1.15]), wider joint friction
       (x[0.75, 1.35]) & damping (x[0.80, 1.25]), plus static cable torque bias;
    4. Consistent upper-body mass/inertia DR (~+/-10%) + unknown dual bare-flange
       payloads (0-1.0 kg each at [0.046, 0, -0.04] +/- 25 mm COM eccentricity);
    5. Wheel-ground floor friction DR (x[0.60, 1.20]) + wheel speed-loop gain DR
       (x[0.80, 1.20]), with 25% stationary-base share and 25% causal preview masking.
  """
  use_s2r = enable_dr and not play

  ##
  # Asymmetric Actor (370 dims, noisy+delayed in training) / Critic (422 dims, 100% clean)
  ##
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

  # Critic always reads 100% clean, zero-delay, zero-noise state + privileged terms.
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

  ##
  # Actions (Real Unit00 All-19 PT aligned + latency/gain/noise Sim2Real DR)
  ##
  actions: dict[str, ActionTermCfg] = {
    "body_residual": mdp.Unit00Sim2RealResidualPDActionCfg(
      entity_name="robot",
      command_name="tracking",
      enable_sim2real_dr=use_s2r,
      enable_deploy_guard=enable_deploy_guard,
    ),
  }

  ##
  # Commands (coupled 19-axis + 4-regime mobile base, 25% still + 25% causal preview)
  ##
  episode_length_s = 10.0
  commands: dict[str, CommandTermCfg] = {
    "tracking": mdp.Unit00MobileTrackingCommandCfg(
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
      init_pos_noise_std=0.0 if play else 0.015,
      init_vel_noise_std=0.0 if play else 0.03,
      horizon_s=episode_length_s + 0.5,
    ),
  }

  ##
  # Events (full Sim2Real physics DR on reset during training)
  ##
  events: dict[str, EventTermCfg | None] = {
    "reset_scene": EventTermCfg(
      func=mdp.reset_scene_to_default,
      mode="reset",
    ),
  }
  if use_s2r:
    body_joint_cfg = SceneEntityCfg("robot", joint_names=BODY_JOINTS)
    upper_body_cfg = SceneEntityCfg("robot", body_names=_SIM2REAL_UPPER_LINK_BODIES)
    flange_wrist_cfg = SceneEntityCfg(
      "robot", body_names=("left_wrist_pitch_link", "right_wrist_pitch_link")
    )
    events["joint_friction_dr"] = EventTermCfg(
      func=dr.joint_friction,
      mode="reset",
      params={
        "asset_cfg": body_joint_cfg,
        "ranges": (0.75, 1.35),
        "operation": "scale",
      },
    )
    events["joint_damping_dr"] = EventTermCfg(
      func=dr.joint_damping,
      mode="reset",
      params={
        "asset_cfg": body_joint_cfg,
        "ranges": (0.80, 1.25),
        "operation": "scale",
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
    events["flange_payload_dr"] = EventTermCfg(
      func=mdp.unit00_flange_payload_dr,
      mode="reset",
      params={
        "asset_cfg": flange_wrist_cfg,
        "mass_range": (0.0, 1.0),
        "com_jitter_m": 0.025,
      },
    )
    events["floor_friction_dr"] = EventTermCfg(
      func=mdp.unit00_floor_friction_dr,
      mode="reset",
      params={
        "friction_scale_range": (0.60, 1.20),
      },
    )

  ##
  # Rewards (P6 proven 25-term multi-scale + worst-axis + smoothness/anti-jitter)
  ##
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

  scene = get_unit00_scene_cfg(mjwarp=True, fixed_base=False)
  scene.num_envs = 1 if play else num_envs
  scene.env_spacing = 3.0

  sim = get_unit00_sim_cfg()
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


def gensong_unit00_sim2real_p71_tracking_env_cfg(
  *,
  play: bool = False,
  decimation: int = 5,
  num_envs: int = 4096,
  enable_dr: bool = True,
  enable_curriculum: bool = False,
  enable_deploy_guard: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Create P7.1 Real2Sim Unit00 V2.2 19-axis robust tracking env cfg.

  Builds cleanly on the untouched P7 Sim2Real schema (exact 370-dim Actor /
  422-dim Critic / 19-dim Action contract, warm-startable from P7 ``model_2499.pt``)
  while closing the real Unit-00 (``bot001``) harmonic-drive dynamics gap found in
  the 190.5 s Real2Sim audit:
    1. Per-joint 3-regime Real2Sim friction & viscous damping DR spanning nominal
       (0.75x) through real sysid (~1.6-3.6x friction, ~2.0-5.7x damping) with
       ~1.20x upper safety margin (20% nominal / 50% log-uniform bridge / 30% real
       neighborhood);
    2. Deployment-aligned ``enable_deploy_guard=True`` (100 Hz residual slew-rate
       clamp + 500 Hz legal soft limits + ``tau_ff`` overflow spill + 98% torque
       projection) plus soft peak-torque envelope penalty above 78% effort;
    3. Full P7 Sim2Real DR retained with sensor delay expanded to 0-8 ms (action
       delay 0-10 ms), Mid-360 IMU noise, +/-15% servo gain DR, +/-2% static torque
       bias, upper-body inertia DR, 0-1 kg dual bare-flange payload DR, and wheel/floor
       friction DR across fixed/locked-leg and mobile 11A regimes.
  """
  cfg = gensong_unit00_sim2real_tracking_env_cfg(
    play=play,
    decimation=decimation,
    num_envs=num_envs,
    enable_dr=enable_dr,
    enable_curriculum=enable_curriculum,
    enable_deploy_guard=enable_deploy_guard,
  )

  use_s2r = enable_dr and not play

  # Align sensor latency (0-8 ms = 0..4 substeps @ 500 Hz) & static gravity bias margin.
  body_action = cfg.actions["body_residual"]
  assert isinstance(body_action, mdp.Unit00Sim2RealResidualPDActionCfg)
  body_action.obs_delay_substeps_range = (0, 4)
  body_action.action_delay_substeps_range = (0, 5)
  body_action.tau_bias_frac = 0.02

  # Replace scalar P7 friction/damping DR with per-joint 3-regime Real2Sim DR.
  if use_s2r:
    cfg.events.pop("joint_friction_dr", None)
    cfg.events.pop("joint_damping_dr", None)
    body_joint_cfg = SceneEntityCfg("robot", joint_names=BODY_JOINTS)
    cfg.events["real2sim_joint_dynamics_dr"] = EventTermCfg(
      func=mdp.unit00_real2sim_joint_dynamics_dr,
      mode="reset",
      params={
        "asset_cfg": body_joint_cfg,
        "friction_scale_ranges": mdp.UNIT00_P71_FRICTION_SCALE_RANGES,
        "damping_scale_ranges": mdp.UNIT00_P71_DAMPING_SCALE_RANGES,
        "real_friction_ratios": mdp.UNIT00_REAL_SYSID_FRICTION_RATIOS,
        "real_damping_ratios": mdp.UNIT00_REAL_SYSID_DAMPING_RATIOS,
        "nominal_regime_prob": 0.20,
        "real_neighborhood_prob": 0.30,
        "nominal_friction_range": (0.75, 1.35),
        "nominal_damping_range": (0.80, 1.25),
        "real_neighborhood_margin": 0.20,
      },
    )

  # Soft peak-torque envelope penalty aligned with deployed operational_torque_ratio=0.78
  # so the policy naturally stays below 85% effort even under 2-5.7x real friction/damping.
  cfg.rewards["torque_envelope_78"] = RewardTermCfg(
    func=mdp.torque_saturation_penalty,
    weight=-8.0,
    params={"threshold": 0.78, "action_name": "body_residual"},
  )

  return cfg


def gensong_unit00_sim2real_p72_tracking_env_cfg(
  *,
  play: bool = False,
  decimation: int = 5,
  num_envs: int = 4096,
  enable_dr: bool = True,
  enable_curriculum: bool = False,
  enable_deploy_guard: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Create P7.2 self-collision-aware Unit00 V2.2 19-axis tracking env cfg.

  Builds on the untouched P7.1 schema and adds upper-body self-collision
  detection mirroring the OCS2 ``gensong/task_v3.info`` collision pairs
  (waist/head vs arms and arm vs arm; plate -> wrist_pitch, plus wrist cameras):
    1. Enables collision on the 10 ``SELF_COLLISION_LINK_GEOMS`` link hulls in
       the scene while leaving inertia untouched;
    2. Adds a ``self_collision`` contact sensor over the robot subtree with
       5-substep force history (one policy step at 100 Hz);
    3. Penalizes self-collision contacts above 10 N via
       ``mdp.self_collision_cost`` (weight -8.0).
  """
  cfg = gensong_unit00_sim2real_p71_tracking_env_cfg(
    play=play,
    decimation=decimation,
    num_envs=num_envs,
    enable_dr=enable_dr,
    enable_curriculum=enable_curriculum,
    enable_deploy_guard=enable_deploy_guard,
  )

  scene = get_unit00_scene_cfg(mjwarp=True, fixed_base=False, self_collision=True)
  scene.num_envs = 1 if play else num_envs
  scene.env_spacing = 3.0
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
  cfg.scene = scene
  cfg.sim.nconmax = 40
  cfg.sim.njmax = 160
  cfg.rewards["self_collision"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-8.0,
    params={"sensor_name": "self_collision", "force_threshold": 10.0},
  )

  return cfg


# Upper-body links for P7.3 link inertia DR (excludes waist_link & left/right_elbow_link
# which receive explicit two-tier rigid-body payload DR via unit00_p73_payload_dr).
_P73_UPPER_LINK_BODIES: tuple[str, ...] = (
  "ankle_link",
  "knee_link",
  "hip_pitch_link",
  "hip_roll_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "left_wrist_roll_link",
  "left_wrist_yaw_link",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "right_wrist_roll_link",
  "right_wrist_yaw_link",
)


def gensong_unit00_sim2real_p73_tracking_env_cfg(
  *,
  play: bool = False,
  decimation: int = 5,
  num_envs: int = 4096,
  enable_dr: bool = True,
  enable_curriculum: bool = True,
  enable_deploy_guard: bool = True,
) -> ManagerBasedRlEnvCfg:
  """Create P7.3 full-workspace & two-tier carrying-payload Unit-00 tracking env cfg.

  Preserves 100% drop-in obs_dim=370 Actor ABI (identical obs_layout & 19-axis action
  contract, zero C++ changes in gsrobot_cerebellum) while expanding:
    1. Workspace to full MPC+WBC parity (dz -520..0 mm, dx 0..+250 mm, pitch 0..30 deg,
       yaw +/-30 deg + full URDF yaw) via 3-stage curriculum (0 / 250 / 700 iters)
       with GPU capsule/hull self-collision reference screening;
    2. Leg torque envelope aligned to real HAL PT ([300, 360, 240, 70, 70] Nm) while
       keeping arms strictly at rated continuous ([84, 84, 30, 50, 9.6] Nm);
    3. Two-tier rigid-body payload DR (Tier A 0-4.0 kg/side cantilevered flange w/ box
       inertia & wrist feasibility clamp; Tier B 0-15.0 kg/side 30 kg forearm-braced &
       vertical-hang load-path DR + 0-12 kg torso DR) + GPU-native xfrc_applied dynamic
       wrench DR (pickup/release ramp, slosh, impact impulse);
    4. Expanded 446-dim Privileged Critic (+24 dims: payload, dynamic wrench, squat, ZMP)
       for zero-init warm-start from P7.2-1000.
  """
  cfg = gensong_unit00_sim2real_p72_tracking_env_cfg(
    play=play,
    decimation=decimation,
    num_envs=num_envs,
    enable_dr=enable_dr,
    enable_curriculum=False,
    enable_deploy_guard=enable_deploy_guard,
  )

  use_s2r = enable_dr and not play

  # 1. Scene: keep P7.2 10-hull self-collision + align leg actuators to real HAL PT limits.
  scene = get_unit00_scene_cfg(
    mjwarp=True,
    fixed_base=False,
    self_collision=True,
    hal_leg_limits=True,
  )
  scene.num_envs = 1 if play else num_envs
  scene.env_spacing = 3.0
  scene.sensors = cfg.scene.sensors
  cfg.scene = scene

  # 2. Action: align leg effort_limit to REAL_UNIT00_PT_TAU_MAX (arms stay rated).
  body_action = cfg.actions["body_residual"]
  assert isinstance(body_action, mdp.Unit00Sim2RealResidualPDActionCfg)
  body_action.effort_limit = mdp.REAL_UNIT00_PT_TAU_MAX

  # 3. Command: P7.3 full-workspace closed-form sagittal IK + GPU self-collision screener.
  episode_length_s = cfg.episode_length_s
  use_curr = enable_curriculum and not play
  cfg.commands["tracking"] = mdp.Unit00P73TrackingCommandCfg(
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

  # 4. Privileged Critic expansion (+24 dims -> 446 dims); Actor stays 100% 370 dims!
  cfg.observations["critic"].terms["p73_payload_privileged"] = ObservationTermCfg(
    func=mdp.p73_payload_privileged,
    params={"command_name": "tracking"},
  )
  cfg.observations["critic"].terms["p73_squat_zmp_privileged"] = ObservationTermCfg(
    func=mdp.p73_squat_zmp_privileged,
    params={"command_name": "tracking"},
  )

  # 5. Events: replace P7.2 0-1 kg flange point payload with P7.3 two-tier rigid-body
  #    payload DR + GPU-native dynamic xfrc_applied wrench DR.
  if use_s2r:
    cfg.events.pop("flange_payload_dr", None)
    cfg.events["upper_body_inertia_dr"] = EventTermCfg(
      func=dr.pseudo_inertia,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=_P73_UPPER_LINK_BODIES),
        "alpha_range": (-0.05, 0.05),
        "t_range": (-0.01, 0.01),
      },
    )
    cfg.events["p73_payload_dr"] = EventTermCfg(
      func=mdp.unit00_p73_payload_dr,
      mode="reset",
      params={
        "command_name": "tracking",
        "unloaded_prob": 0.25,
        "tier_a_prob": 0.45,
        "tier_b_forearm_prob": 0.12,
        "tier_b_hang_prob": 0.10,
        "tier_a_max_kg": 4.0,
        "tier_a_max_static_wrist_nm": 6.2,
        "tier_b_max_kg": 15.0,
        "torso_max_kg": 12.0,
        "torso_prob": 0.35,
      },
    )
    cfg.events["p73_dynamic_wrench"] = EventTermCfg(
      func=mdp.unit00_p73_dynamic_wrench,
      mode="step",
      params={
        "command_name": "tracking",
        "pickup_prob": 0.25,
        "slosh_prob": 0.15,
        "impulse_prob": 0.10,
        "pickup_max_kg": 2.5,
        "slosh_max_n": 8.0,
        "impulse_max_n": 25.0,
      },
    )

  # 6. Curriculum: 3-stage workspace & two-tier payload progression (0 / 250 / 700 iters).
  cfg.curriculum = {
    "p73_workspace_payload": CurriculumTermCfg(
      func=mdp.p73_workspace_payload_curriculum,
      params={
        "command_name": "tracking",
        "stages": mdp.CURRICULUM_STAGES_P73_100HZ,
        "enabled": use_curr,
      },
    ),
  }

  return cfg
