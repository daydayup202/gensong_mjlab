"""MDP terms for Gensong Sim2Real tasks."""

from mjlab.tasks.gensong_sim2real.mdp.actions import (
  LegPositionWithLockedUpperAction as LegPositionWithLockedUpperAction,
)
from mjlab.tasks.gensong_sim2real.mdp.actions import (
  LegPositionWithLockedUpperActionCfg as LegPositionWithLockedUpperActionCfg,
)
from mjlab.tasks.gensong_sim2real.mdp.commands import (
  SIM2REAL_MODE_2W as SIM2REAL_MODE_2W,
)
from mjlab.tasks.gensong_sim2real.mdp.commands import (
  SIM2REAL_MODE_4W as SIM2REAL_MODE_4W,
)
from mjlab.tasks.gensong_sim2real.mdp.commands import (
  Sim2RealCommand as Sim2RealCommand,
)
from mjlab.tasks.gensong_sim2real.mdp.commands import (
  Sim2RealCommandCfg as Sim2RealCommandCfg,
)
from mjlab.tasks.gensong_sim2real.mdp.observations import (
  imu_ang_vel as imu_ang_vel,
)
from mjlab.tasks.gensong_sim2real.mdp.observations import (
  imu_projected_gravity as imu_projected_gravity,
)
from mjlab.tasks.gensong_sim2real.mdp.observations import (
  last_action_24d_padded as last_action_24d_padded,
)
from mjlab.tasks.gensong_sim2real.mdp.observations import (
  privileged_wheel_contact_forces as privileged_wheel_contact_forces,
)
from mjlab.tasks.gensong_sim2real.mdp.observations import (
  privileged_wheel_slip as privileged_wheel_slip,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  ActionAccelL2 as ActionAccelL2,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  action_rate_l2 as action_rate_l2,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  base_ang_vel_xy_l2 as base_ang_vel_xy_l2,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  base_height_l2 as base_height_l2,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  four_wheel_grounded_reward as four_wheel_grounded_reward,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  harmonic_vel_limit_l2 as harmonic_vel_limit_l2,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  joint_pos_deviation_l2 as joint_pos_deviation_l2,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  leg5_torque_redline_l2 as leg5_torque_redline_l2,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  standstill_wheel_vel_l2 as standstill_wheel_vel_l2,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  track_ang_vel_z_exp as track_ang_vel_z_exp,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  track_lin_vel_x_exp as track_lin_vel_x_exp,
)
from mjlab.tasks.gensong_sim2real.mdp.rewards import (
  upright_orientation_l2 as upright_orientation_l2,
)
from mjlab.tasks.gensong_sim2real.mdp.terminations import (
  bad_orientation_angle as bad_orientation_angle,
)
from mjlab.tasks.gensong_sim2real.mdp.terminations import (
  illegal_contact as illegal_contact,
)
