"""Unit-00 P7.5 force-control experiment."""

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import get_unit00_sim_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.gensong_unit00_tracking.config.rl_cfg import (
  gensong_unit00_tracking_ppo_runner_cfg,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.rewards import self_collision_cost
from mjlab.tasks.registry import register_mjlab_task

from . import control
from .physics import BARE, TCP
from .scene import scene_cfg

TASK = "Mjlab-ClampForce-Gensong-Unit00-100Hz"
EXPERIMENT = "gensong_unit00_clamp_force_100hz"


def env_cfg(*, use_wrist_ft_obs: bool = False, tcp: TCP = BARE, num_envs: int = 2048):
  scene = scene_cfg(tcp)
  scene.num_envs = num_envs
  sim = get_unit00_sim_cfg()
  sim.nconmax = 20
  sim.njmax = 96
  sim.mujoco.iterations = 10
  sim.mujoco.ls_iterations = 10
  actor = ObservationTermCfg(func=control.actor)
  return ManagerBasedRlEnvCfg(
    scene=scene,
    sim=sim,
    decimation=5,
    episode_length_s=3.25,
    actions={"clamp": control.ClampCfg(tcp=tcp, use_wrist_ft_obs=use_wrist_ft_obs)},
    observations={
      "actor": ObservationGroupCfg(terms={"state": actor}),
      "critic": ObservationGroupCfg(
        terms={
          "state": actor,
          "privileged": ObservationTermCfg(func=control.privileged),
        }
      ),
    },
    events={"reset": EventTermCfg(func=control.randomize, mode="reset")},
    rewards={
      "force": RewardTermCfg(func=control.score, weight=1.0),
      "self_collision": RewardTermCfg(
        func=self_collision_cost,
        weight=-8.0,
        params={"sensor_name": "self_collision", "force_threshold": 10.0},
      ),
    },
    terminations={
      "timeout": TerminationTermCfg(func=time_out, time_out=True),
      "drop": TerminationTermCfg(func=control.dropped),
    },
  )


def runner_cfg():
  cfg = gensong_unit00_tracking_ppo_runner_cfg(
    experiment_name=EXPERIMENT, max_iterations=400, save_interval=100
  )
  cfg.actor.hidden_dims = (128, 64)
  cfg.actor.obs_normalization = False
  cfg.critic.hidden_dims = (128, 64)
  cfg.num_steps_per_env = 32
  cfg.algorithm.num_learning_epochs = 4
  cfg.algorithm.desired_kl = 0.012
  return cfg


register_mjlab_task(TASK, env_cfg(), env_cfg(num_envs=1), runner_cfg())
