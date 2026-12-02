"""Universal 17-DoF upper-body causal RL tracking environment for gensong_handv2."""

from __future__ import annotations

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  HANDV2_UPPER_RL_JOINTS,
  get_gensong_handv2_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.gensong_handv2_mimic import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig


def gensong_handv2_upper_mimic_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create universal 17-DoF causal upper-body RL tracking environment config."""
  ##
  # Observations (91-dim causal actor; matches live Handv2MuJoCoRunner 1:1)
  ##
  actor_terms = {
    "upper_q_err": ObservationTermCfg(
      func=mdp.upper_q_obs_error,
      params={"command_name": "upper_mimic"},
    ),
    "upper_qd_ref": ObservationTermCfg(
      func=mdp.upper_qd_obs_target,
      params={"command_name": "upper_mimic"},
    ),
    "upper_q_rel": ObservationTermCfg(
      func=mdp.upper_q_rel,
      params={"command_name": "upper_mimic"},
      noise=Unoise(n_min=-0.008, n_max=0.008),
    ),
    "upper_qd": ObservationTermCfg(
      func=mdp.upper_qd_scaled,
      params={"command_name": "upper_mimic"},
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.base_ang_vel,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.02, n_max=0.02),
    ),
    "last_action": ObservationTermCfg(func=mdp.last_action),
  }

  critic_terms = {
    "upper_q_err": ObservationTermCfg(
      func=mdp.upper_q_obs_error,
      params={"command_name": "upper_mimic"},
    ),
    "upper_q_clean_err": ObservationTermCfg(
      func=mdp.upper_q_clean_error,
      params={"command_name": "upper_mimic"},
    ),
    "upper_qd_clean": ObservationTermCfg(
      func=mdp.upper_qd_clean_target,
      params={"command_name": "upper_mimic"},
    ),
    "upper_q_rel": ObservationTermCfg(
      func=mdp.upper_q_rel,
      params={"command_name": "upper_mimic"},
    ),
    "upper_qd": ObservationTermCfg(
      func=mdp.upper_qd_scaled,
      params={"command_name": "upper_mimic"},
    ),
    "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel),
    "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "last_action": ObservationTermCfg(func=mdp.last_action),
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
  # Actions (17-DoF residual on waist/chest + dual arms; wheels & legs locked)
  ##
  actions: dict[str, ActionTermCfg] = {
    "upper_residual": mdp.ResidualUpperMimicActionCfg(
      entity_name="robot",
      command_name="upper_mimic",
    )
  }

  ##
  # Commands (universal procedural 17-DoF reference + camera noise/glitch sim)
  ##
  commands: dict[str, CommandTermCfg] = {
    "upper_mimic": mdp.UpperMimicCommandCfg(
      entity_name="robot",
      resampling_time_range=(2.5, 5.5),
      motion_lib_path="data/multisource/handv2_multisource_mink_upper17.npz",
      motion_lib_fraction=0.80,
      noisy_env_fraction=0.0 if play else 0.75,
    )
  }

  ##
  # Events (reset + domain randomization for real/sim robustness)
  ##
  events: dict[str, EventTermCfg] = {
    "reset_scene": EventTermCfg(
      func=mdp.reset_scene_to_default,
      mode="reset",
    ),
    "reset_upper_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=HANDV2_UPPER_RL_JOINTS, preserve_order=True
        ),
        "position_range": (-0.25, 0.25),
        "velocity_range": (-0.2, 0.2),
      },
    ),
  }
  if not play:
    events["arm_pd_gains"] = EventTermCfg(
      mode="startup",
      func=dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=("arm.*", "wrist.*", "waist.*", "chest.*")),
        "kp_range": (0.85, 1.15),
        "kd_range": (0.85, 1.15),
        "operation": "scale",
      },
    )

  ##
  # Rewards (tuned for high tracking precision + low jitter under camera noise)
  ##
  rewards: dict[str, RewardTermCfg] = {
    "track_q_coarse": RewardTermCfg(
      func=mdp.track_upper_q_exp,
      weight=4.0,
      params={"command_name": "upper_mimic", "std": 0.22},
    ),
    "track_q_fine": RewardTermCfg(
      func=mdp.track_upper_q_exp,
      weight=4.0,
      params={"command_name": "upper_mimic", "std": 0.045},
    ),
    "track_qd": RewardTermCfg(
      func=mdp.track_upper_qd_exp,
      weight=1.5,
      params={"command_name": "upper_mimic", "std": 1.2},
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.action_rate_l2,
      weight=-0.14,
    ),
    "action_l2": RewardTermCfg(
      func=mdp.action_l2,
      weight=-0.02,
    ),
    "joint_acc_l2": RewardTermCfg(
      func=mdp.upper_joint_acc_l2,
      weight=-8.0e-5,
      params={"command_name": "upper_mimic"},
    ),
    "joint_torques_l2": RewardTermCfg(
      func=mdp.upper_joint_torques_l2,
      weight=-3.0e-6,
      params={"command_name": "upper_mimic"},
    ),
    "base_tilt_l2": RewardTermCfg(
      func=mdp.base_tilt_l2,
      weight=-8.0,
    ),
    "self_collision_margin": RewardTermCfg(
      func=mdp.SelfCollisionMarginReward,
      weight=-12.0,
    ),
  }

  ##
  # Terminations
  ##
  terminations: dict[str, TerminationTermCfg] = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "base_tip": TerminationTermCfg(
      func=mdp.bad_orientation,
      params={"limit_angle": 0.50},
    ),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_gensong_handv2_robot_cfg()},
      num_envs=4096,
      env_spacing=2.5,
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
      body_name="chest_link",
      distance=2.6,
      fovy=50.0,
      elevation=-10.0,
      azimuth=180.0,
    ),
    sim=SimulationCfg(
      nconmax=48,
      njmax=240,
      mujoco=MujocoCfg(
        timestep=0.002,
        solver="cg",
        iterations=25,
        ls_iterations=20,
      ),
    ),
    decimation=10,  # 50 Hz RL control rate (matches standalone 0.002s physics)
    episode_length_s=12.0,
  )
