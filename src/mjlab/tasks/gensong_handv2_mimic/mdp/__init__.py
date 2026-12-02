"""MDP components for gensong_handv2 universal upper-body imitation."""

from mjlab.envs.mdp import *  # noqa: F401, F403
from mjlab.tasks.gensong_handv2_mimic.mdp.actions import (
  ResidualUpperMimicAction as ResidualUpperMimicAction,
  ResidualUpperMimicActionCfg as ResidualUpperMimicActionCfg,
)
from mjlab.tasks.gensong_handv2_mimic.mdp.commands import (
  UpperMimicCommand as UpperMimicCommand,
  UpperMimicCommandCfg as UpperMimicCommandCfg,
)
from mjlab.tasks.gensong_handv2_mimic.mdp.observations import (
  upper_q_clean_error as upper_q_clean_error,
  upper_q_obs_error as upper_q_obs_error,
  upper_q_rel as upper_q_rel,
  upper_qd_clean_target as upper_qd_clean_target,
  upper_qd_obs_target as upper_qd_obs_target,
  upper_qd_scaled as upper_qd_scaled,
)
from mjlab.tasks.gensong_handv2_mimic.mdp.rewards import (
  SelfCollisionMarginReward as SelfCollisionMarginReward,
  action_l2 as action_l2,
  base_tilt_l2 as base_tilt_l2,
  track_upper_q_exp as track_upper_q_exp,
  track_upper_qd_exp as track_upper_qd_exp,
  upper_joint_acc_l2 as upper_joint_acc_l2,
  upper_joint_torques_l2 as upper_joint_torques_l2,
)
