"""Local mjlab asset config for the Gensong gs.xml robot."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import (
  BuiltinPositionActuatorCfg,
  BuiltinVelocityActuatorCfg,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

GENSONG_GS_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "gensong_gs" / "xmls" / "gs.xml"
)
assert GENSONG_GS_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(GENSONG_GS_XML))


GENSONG_UPPER_BODY_JOINTS = (
  "joint_head",
  "joint_waist1",
  "joint_waist2",
  "joint_left_arm_1",
  "joint_left_arm_2",
  "joint_left_arm_3",
  "joint_left_arm_4",
  "joint_left_arm_5",
  "joint_right_arm_1",
  "joint_right_arm_2",
  "joint_right_arm_3",
  "joint_right_arm_4",
  "joint_right_arm_5",
)
GENSONG_LEG_JOINTS = (
  "joint_left_leg_1",
  "joint_left_leg_2",
  "joint_left_leg_3",
  "joint_left_leg_4",
  "joint_left_leg_5",
  "joint_right_leg_1",
  "joint_right_leg_2",
  "joint_right_leg_3",
  "joint_right_leg_4",
  "joint_right_leg_5",
)
GENSONG_WHEEL_1_JOINTS = ("joint_left_wheel_1", "joint_right_wheel_1")
GENSONG_WHEEL_2_JOINTS = ("joint_left_wheel_2", "joint_right_wheel_2")
GENSONG_NON_WHEEL_JOINTS = GENSONG_UPPER_BODY_JOINTS + GENSONG_LEG_JOINTS
GENSONG_POLICY_POS_JOINTS = GENSONG_LEG_JOINTS
GENSONG_POLICY_VEL_JOINTS = GENSONG_LEG_JOINTS + GENSONG_WHEEL_1_JOINTS
GENSONG_WHEEL_1_BODIES = ("left_wheel_1", "right_wheel_1")
GENSONG_UPPER_BODY_LEFT_BODIES = (
  "left_arm_1",
  "left_arm_2",
  "left_arm_3",
  "left_arm_4",
  "left_arm_5",
)
GENSONG_UPPER_BODY_RIGHT_BODIES = (
  "right_arm_1",
  "right_arm_2",
  "right_arm_3",
  "right_arm_4",
  "right_arm_5",
)
GENSONG_UNDESIRED_CONTACT_BODIES = (
  "body",
  "left_leg_1",
  "right_leg_1",
  "left_leg_2",
  "right_leg_2",
  "left_leg_3",
  "right_leg_3",
  "left_leg_4",
  "right_leg_4",
  "left_leg_5",
  "right_leg_5",
)

DEFAULT_Q_4W: dict[str, float] = {
  "joint_head": 0.0,
  "joint_waist1": 0.0,
  "joint_waist2": 0.0,
  "joint_left_arm_1": 0.0,
  "joint_left_arm_2": 0.0,
  "joint_left_arm_3": 0.0,
  "joint_left_arm_4": 0.0,
  "joint_left_arm_5": 0.0,
  "joint_right_arm_1": 0.0,
  "joint_right_arm_2": 0.0,
  "joint_right_arm_3": 0.0,
  "joint_right_arm_4": 0.0,
  "joint_right_arm_5": 0.0,
  "joint_left_leg_1": 0.0,
  "joint_left_leg_2": 0.0,
  "joint_left_leg_3": 0.0,
  "joint_left_leg_4": math.radians(37.5),
  "joint_left_leg_5": -math.radians(75.0),
  "joint_right_leg_1": 0.0,
  "joint_right_leg_2": 0.0,
  "joint_right_leg_3": 0.0,
  "joint_right_leg_4": -math.radians(37.5),
  "joint_right_leg_5": math.radians(75.0),
  "joint_left_wheel_1": 0.0,
  "joint_right_wheel_1": 0.0,
  "joint_left_wheel_2": 0.0,
  "joint_right_wheel_2": 0.0,
}

GENSONG_GS_HEAD_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_head",),
  stiffness=500.0,
  damping=50.0,
  effort_limit=100.0,
  frictionloss=0.0,
)
GENSONG_GS_WAIST_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_waist.*",),
  stiffness=665.0,
  damping=66.5,
  effort_limit=133.0,
  armature=2.0385298285,
  frictionloss=8.3756844594,
)
GENSONG_GS_ARM_1_2_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_arm_[12]",),
  stiffness=535.0,
  damping=53.5,
  effort_limit=107.0,
  armature=2.26901,
  frictionloss=16.0,
)
GENSONG_GS_ARM_3_4_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_arm_[34]",),
  stiffness=245.0,
  damping=24.5,
  effort_limit=49.0,
  armature=0.6021,
  frictionloss=4.461,
)
GENSONG_GS_ARM_5_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_arm_5",),
  stiffness=67.5,
  damping=6.75,
  effort_limit=13.5,
  armature=0.134112,
  frictionloss=2.002,
)
GENSONG_GS_LEG_1_2_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_leg_[12]",),
  stiffness=665.0,
  damping=66.5,
  effort_limit=133.0,
  armature=2.0385298285,
  frictionloss=8.3756844594,
)
GENSONG_GS_LEG_3_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_leg_3",),
  stiffness=1335.0,
  damping=133.5,
  effort_limit=267.0,
  armature=15.5611502228,
  frictionloss=33.9204772059,
)
GENSONG_GS_LEG_4_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_leg_4",),
  stiffness=1335.0,
  damping=133.5,
  effort_limit=267.0,
  armature=10.9041046071,
  frictionloss=32.0843674861,
)
GENSONG_GS_ANKLE_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_leg_5",),
  stiffness=67.5,
  damping=6.75,
  effort_limit=13.5,
  armature=0.134112,
  frictionloss=2.002,
)
GENSONG_GS_WHEEL_1_ACTUATOR = BuiltinVelocityActuatorCfg(
  target_names_expr=("joint_.*_wheel_1",),
  damping=1.40,
  effort_limit=7.0,
  armature=0.0067368543,
  frictionloss=0.1,
)

GENSONG_GS_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    GENSONG_GS_HEAD_ACTUATOR,
    GENSONG_GS_WAIST_ACTUATOR,
    GENSONG_GS_ARM_1_2_ACTUATOR,
    GENSONG_GS_ARM_3_4_ACTUATOR,
    GENSONG_GS_ARM_5_ACTUATOR,
    GENSONG_GS_LEG_1_2_ACTUATOR,
    GENSONG_GS_LEG_3_ACTUATOR,
    GENSONG_GS_LEG_4_ACTUATOR,
    GENSONG_GS_ANKLE_ACTUATOR,
    GENSONG_GS_WHEEL_1_ACTUATOR,
  ),
  soft_joint_pos_limit_factor=0.9,
)

GENSONG_GS_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 1.40),
  joint_pos=DEFAULT_Q_4W,
  joint_vel={".*": 0.0},
)


def get_gensong_gs_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=GENSONG_GS_INIT_STATE.pos,
      rot=GENSONG_GS_INIT_STATE.rot,
      lin_vel=GENSONG_GS_INIT_STATE.lin_vel,
      ang_vel=GENSONG_GS_INIT_STATE.ang_vel,
      joint_pos=DEFAULT_Q_4W.copy(),
      joint_vel={".*": 0.0},
    ),
    spec_fn=get_spec,
    articulation=GENSONG_GS_ARTICULATION,
  )


def _position_scale(effort_limit: float, stiffness: float) -> float:
  return 0.25 * effort_limit / stiffness


GENSONG_GS_POSITION_ACTION_SCALE = {
  "joint_head": _position_scale(100.0, 500.0),
  "joint_waist.*": _position_scale(133.0, 665.0),
  "joint_.*_arm_[12]": _position_scale(107.0, 535.0),
  "joint_.*_arm_[34]": _position_scale(49.0, 245.0),
  "joint_.*_arm_5": _position_scale(13.5, 67.5),
  "joint_.*_leg_[12]": _position_scale(133.0, 665.0),
  "joint_.*_leg_3": _position_scale(267.0, 1335.0),
  "joint_.*_leg_4": _position_scale(267.0, 1335.0),
  "joint_.*_leg_5": _position_scale(13.5, 67.5),
}

GENSONG_GS_EASYWHEEL_JOINT_POS_SCALE = 0.03
GENSONG_GS_EASYWHEEL_JOINT_VEL_SCALE = 8.0
GENSONG_GS_EASYWHEEL_WHEEL_VEL_CLIP = 32.0

# ---------------------------------------------------------------------------
# Pure two-wheel (2W) multi-terrain & stair-climbing configuration
# ---------------------------------------------------------------------------
# Leg5 auxiliary-wheel brackets are folded tight (0.0 rad) and disabled from
# collision so all ground/stair contact & traction come strictly from the two
# primary actuated wheels (left_wheel_1 / right_wheel_1, radius 0.107 m).

GENSONG_2W_LEG_JOINTS = (
  "joint_left_leg_1",
  "joint_left_leg_2",
  "joint_left_leg_3",
  "joint_left_leg_4",
  "joint_right_leg_1",
  "joint_right_leg_2",
  "joint_right_leg_3",
  "joint_right_leg_4",
)
GENSONG_2W_POLICY_POS_JOINTS = GENSONG_2W_LEG_JOINTS
GENSONG_2W_POLICY_VEL_JOINTS = GENSONG_2W_LEG_JOINTS + GENSONG_WHEEL_1_JOINTS
GENSONG_2W_WHEEL_RADIUS = 0.107
GENSONG_2W_NOMINAL_BASE_HEIGHT = 1.314

# Kinematically solved upright 2W balance pose (CoM X aligned over wheel_1 axle
# within 2.4 mm at pitch = 0, knee = 45 deg, hip = 21 deg, leg_5 folded = 0).
DEFAULT_Q_2W: dict[str, float] = {
  **DEFAULT_Q_4W,
  "joint_left_leg_3": math.radians(21.0),
  "joint_left_leg_4": math.radians(45.0),
  "joint_left_leg_5": 0.0,
  "joint_right_leg_3": -math.radians(21.0),
  "joint_right_leg_4": -math.radians(45.0),
  "joint_right_leg_5": 0.0,
}

# Primary wheel velocity actuator tuned within gs.xml motor rating (20 Nm)
# to support 83 kg inverted-pendulum balancing on slopes/rough terrain and
# traction-assisted stair climbing.
GENSONG_GS_2W_WHEEL_1_ACTUATOR = BuiltinVelocityActuatorCfg(
  target_names_expr=("joint_.*_wheel_1",),
  damping=2.0,
  effort_limit=20.0,
  armature=0.0067368543,
  frictionloss=0.1,
)

GENSONG_GS_2W_LOCKED_LEG5_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_leg_5",),
  stiffness=200.0,
  damping=20.0,
  effort_limit=40.0,
  armature=0.134112,
  frictionloss=2.002,
)

# Agile quasi-direct-drive (QDD) leg actuators for dynamic 2W stair climbing.
# The default gs.xml passive leg damping (168.8 / 106.3 Nms/rad) + armature (15.6)
# limits 0.4 s wheel lift to only 3.2 cm even at 267 Nm peak torque. Lowering
# passive joint damping/armature to QDD values restores 0.30 s / 16.2 cm lift
# while keeping peak motor effort strictly within gs.xml ratings (133 / 267 Nm).
GENSONG_GS_2W_LEG_1_2_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_leg_[12]",),
  stiffness=300.0,
  damping=20.0,
  effort_limit=133.0,
  armature=0.8,
  frictionloss=1.5,
)
GENSONG_GS_2W_LEG_3_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_leg_3",),
  stiffness=500.0,
  damping=30.0,
  effort_limit=267.0,
  armature=1.5,
  frictionloss=2.0,
)
GENSONG_GS_2W_LEG_4_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_leg_4",),
  stiffness=500.0,
  damping=30.0,
  effort_limit=267.0,
  armature=1.5,
  frictionloss=2.0,
)

GENSONG_GS_2W_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    GENSONG_GS_HEAD_ACTUATOR,
    GENSONG_GS_WAIST_ACTUATOR,
    GENSONG_GS_ARM_1_2_ACTUATOR,
    GENSONG_GS_ARM_3_4_ACTUATOR,
    GENSONG_GS_ARM_5_ACTUATOR,
    GENSONG_GS_2W_LEG_1_2_ACTUATOR,
    GENSONG_GS_2W_LEG_3_ACTUATOR,
    GENSONG_GS_2W_LEG_4_ACTUATOR,
    GENSONG_GS_2W_LOCKED_LEG5_ACTUATOR,
    GENSONG_GS_2W_WHEEL_1_ACTUATOR,
  ),
  soft_joint_pos_limit_factor=0.9,
)

_2W_LEG_GEOM_RE = r".*_leg_[1-4]_collision"
_2W_WHEEL_1_GEOM_RE = r".*_wheel_1_collision"
_2W_AUX_DISABLED_RE = r".*_(leg_5|wheel_2)_collision"

GENSONG_GS_2W_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype={
    _2W_AUX_DISABLED_RE: 0,
    ".*_collision": 1,
  },
  conaffinity={
    _2W_AUX_DISABLED_RE: 0,
    ".*_collision": 1,
  },
  condim={
    _2W_WHEEL_1_GEOM_RE: 6,
    _2W_LEG_GEOM_RE: 3,
    ".*_collision": 3,
  },
  priority={
    _2W_WHEEL_1_GEOM_RE: 3,
    _2W_LEG_GEOM_RE: 1,
  },
  friction={
    _2W_WHEEL_1_GEOM_RE: (1.1, 0.02, 0.0002),
    _2W_LEG_GEOM_RE: (0.6, 0.01, 0.0001),
  },
)

GENSONG_GS_2W_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 1.318),
  joint_pos=DEFAULT_Q_2W,
  joint_vel={".*": 0.0},
)

# Per-joint position action scales sized for both gentle ground stabilization
# and full sagittal hip/knee stroke during staggered stair climbing.
GENSONG_GS_2W_LEG_ACTION_SCALE: dict[str, float] = {
  r"joint_.*_leg_[12]": 0.15,
  r"joint_.*_leg_3": 0.45,
  r"joint_.*_leg_4": 0.55,
}
GENSONG_GS_2W_WHEEL_VEL_SCALE = 10.0
GENSONG_GS_2W_WHEEL_VEL_CLIP = 30.0


def get_2w_spec() -> mujoco.MjSpec:
  """Return gs.xml spec with agile QDD leg joint passive damping/armature."""
  spec = get_spec()
  for j in spec.joints:
    if "_leg_3" in j.name or "_leg_4" in j.name:
      j.armature = 1.5
      j.damping = np.array([4.0, 0.0, 0.0])
      j.frictionloss = 2.0
    elif "_leg_1" in j.name or "_leg_2" in j.name:
      j.armature = 0.8
      j.damping = np.array([3.0, 0.0, 0.0])
      j.frictionloss = 1.5
  return spec


def get_gensong_gs_2w_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=GENSONG_GS_2W_INIT_STATE.pos,
      rot=GENSONG_GS_2W_INIT_STATE.rot,
      lin_vel=GENSONG_GS_2W_INIT_STATE.lin_vel,
      ang_vel=GENSONG_GS_2W_INIT_STATE.ang_vel,
      joint_pos=DEFAULT_Q_2W.copy(),
      joint_vel={".*": 0.0},
    ),
    collisions=(GENSONG_GS_2W_COLLISION,),
    spec_fn=get_2w_spec,
    articulation=GENSONG_GS_2W_ARTICULATION,
  )


# ---------------------------------------------------------------------------
# Unified Whole-Body Multi-Mode (4W / 2W / 1W-L / 1W-R) Omni Configuration
# ---------------------------------------------------------------------------
# All 25 actuated joints participate in RL training:
#   - 23 position-controlled joints: head(1) + waist(2) + arms(10) + legs(10)
#   -  2 velocity-controlled joints: left_wheel_1, right_wheel_1
# Both primary (wheel_1) and auxiliary (wheel_2) collisions stay enabled so
# 4W enjoys true physical 4-wheel support while 2W/1W fold leg_5 -> 0.0 rad
# (parallel to the main shin/wheel, wheel_2 recessed 21-42 mm behind wheel_1).

GENSONG_OMNI_POS_JOINTS = GENSONG_UPPER_BODY_JOINTS + GENSONG_LEG_JOINTS
GENSONG_OMNI_VEL_JOINTS = GENSONG_OMNI_POS_JOINTS + GENSONG_WHEEL_1_JOINTS
GENSONG_ARM_JOINTS = (
  "joint_left_arm_1",
  "joint_left_arm_2",
  "joint_left_arm_3",
  "joint_left_arm_4",
  "joint_left_arm_5",
  "joint_right_arm_1",
  "joint_right_arm_2",
  "joint_right_arm_3",
  "joint_right_arm_4",
  "joint_right_arm_5",
)
# Natural human-like arm reference angles (verified in MuJoCo):
#   arm_2: slight comfortable clearance beside torso (+6 deg L / -6 deg R; ±18 deg in 1W)
#   arm_4: relaxed human elbow bend (+22 deg in 4W/2W, +24 deg in 1W)
GENSONG_OMNI_ARM_2_NOMINAL = math.radians(6.0)
GENSONG_OMNI_ARM_4_NOMINAL = math.radians(22.0)
GENSONG_OMNI_ARM_2_1W = math.radians(18.0)
GENSONG_OMNI_ARM_4_1W = math.radians(24.0)
GENSONG_ALL_WHEEL_BODIES = (
  "left_wheel_1",
  "right_wheel_1",
  "left_wheel_2",
  "right_wheel_2",
)
GENSONG_WHEEL_2_BODIES = ("left_wheel_2", "right_wheel_2")
GENSONG_OMNI_UNDESIRED_CONTACT_BODIES = (
  "body",
  "head",
  "waist2",
  "left_arm_2",
  "left_arm_3",
  "left_arm_4",
  "left_arm_5",
  "right_arm_2",
  "right_arm_3",
  "right_arm_4",
  "right_arm_5",
  "left_leg_1",
  "right_leg_1",
  "left_leg_2",
  "right_leg_2",
  "left_leg_3",
  "right_leg_3",
  "left_leg_4",
  "right_leg_4",
)
GENSONG_OMNI_ILLEGAL_CONTACT_BODIES = (
  "body",
  "head",
  "waist2",
  "left_leg_1",
  "right_leg_1",
  "left_leg_2",
  "right_leg_2",
)

# Verified MuJoCo height-manifold anchor tables (gravity & PD-sag compensated for level pitch
# and balanced front/rear wheel load across the physical 4W crouch envelope):
#   4W: (height_m, left_leg_3, left_leg_4, left_leg_5, left_arm_1)
GENSONG_OMNI_4W_HEIGHT_ANCHORS: tuple[tuple[float, float, float, float, float], ...] = (
  (1.1850, 0.84000, 1.30000, -1.30900, 0.90000),
  (1.2180, 0.66500, 1.14000, -1.30900, 0.62000),
  (1.2530, 0.45310, 0.95000, -1.30900, 0.34400),
  (1.2840, 0.26163, 0.80000, -1.30900, 0.15300),
  (1.3050, 0.07016, 0.65450, -1.30900, 0.00000),
)
#   2W (leg_5 = 0.0 rad parallel to shin): (height_m, left_leg_3, left_leg_4)
GENSONG_OMNI_2W_HEIGHT_ANCHORS: tuple[tuple[float, float, float], ...] = (
  (1.0019, 0.93375, 1.98968),
  (1.0579, 0.85521, 1.81514),
  (1.1212, 0.75049, 1.60570),
  (1.1792, 0.65450, 1.39626),
  (1.2396, 0.54105, 1.15192),
  (1.3137, 0.35779, 0.78540),
  (1.3508, 0.23562, 0.54105),
)

GENSONG_OMNI_4W_HEIGHT_RANGE = (1.18, 1.31)
GENSONG_OMNI_2W_HEIGHT_RANGE = (1.00, 1.34)
GENSONG_OMNI_2W_STAIR_HEIGHT_RANGE = (1.20, 1.30)
GENSONG_OMNI_1W_HEIGHT_NOMINAL = 1.315
GENSONG_OMNI_4W_HEIGHT_NOMINAL = 1.305
GENSONG_OMNI_2W_HEIGHT_NOMINAL = 1.314

# Verified upright single-wheel balance poses with compact, symmetric human-like arms:
# CoM lateral offset = 0.6 mm over stance wheel_1, swing wheel_1 lifted ~225 mm,
# leg_5 folded to 0.0 rad parallel to main wheel, symmetric arms (±18 deg abduction,
# +24 deg relaxed elbow bend), stance leg_1 = ±5.5 deg (>13.5 deg free soft-limit margin).
DEFAULT_Q_1W_L: dict[str, float] = {
  **DEFAULT_Q_2W,
  "joint_waist2": math.radians(-8.0),
  "joint_left_arm_2": GENSONG_OMNI_ARM_2_1W,
  "joint_right_arm_2": -GENSONG_OMNI_ARM_2_1W,
  "joint_left_arm_4": GENSONG_OMNI_ARM_4_1W,
  "joint_right_arm_4": GENSONG_OMNI_ARM_4_1W,
  "joint_left_leg_1": math.radians(5.5),
  "joint_left_leg_3": 0.35779,
  "joint_left_leg_4": 0.78540,
  "joint_left_leg_5": 0.0,
  "joint_right_leg_1": math.radians(-12.0),
  "joint_right_leg_3": -math.radians(45.0),
  "joint_right_leg_4": -math.radians(95.0),
  "joint_right_leg_5": 0.0,
}

DEFAULT_Q_1W_R: dict[str, float] = {
  **DEFAULT_Q_2W,
  "joint_waist2": math.radians(8.0),
  "joint_left_arm_2": GENSONG_OMNI_ARM_2_1W,
  "joint_right_arm_2": -GENSONG_OMNI_ARM_2_1W,
  "joint_left_arm_4": GENSONG_OMNI_ARM_4_1W,
  "joint_right_arm_4": GENSONG_OMNI_ARM_4_1W,
  "joint_left_leg_1": math.radians(12.0),
  "joint_left_leg_3": math.radians(45.0),
  "joint_left_leg_4": math.radians(95.0),
  "joint_left_leg_5": 0.0,
  "joint_right_leg_1": math.radians(-5.5),
  "joint_right_leg_3": -0.35779,
  "joint_right_leg_4": -0.78540,
  "joint_right_leg_5": 0.0,
}

# Agile whole-body actuators (strictly within gs.xml torque ratings).
GENSONG_GS_OMNI_WAIST_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_waist.*",),
  stiffness=300.0,
  damping=20.0,
  effort_limit=133.0,
  armature=0.5,
  frictionloss=1.5,
)
GENSONG_GS_OMNI_ARM_1_2_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_arm_[12]",),
  stiffness=220.0,
  damping=15.0,
  effort_limit=107.0,
  armature=0.4,
  frictionloss=1.5,
)
GENSONG_GS_OMNI_ARM_3_4_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_arm_[34]",),
  stiffness=140.0,
  damping=10.0,
  effort_limit=49.0,
  armature=0.25,
  frictionloss=1.0,
)
GENSONG_GS_OMNI_ARM_5_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_arm_5",),
  stiffness=67.5,
  damping=6.75,
  effort_limit=13.5,
  armature=0.134112,
  frictionloss=1.0,
)
GENSONG_GS_OMNI_LEG_5_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("joint_.*_leg_5",),
  stiffness=160.0,
  damping=12.0,
  effort_limit=40.0,
  armature=0.134112,
  frictionloss=1.0,
)

GENSONG_GS_OMNI_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    GENSONG_GS_HEAD_ACTUATOR,
    GENSONG_GS_OMNI_WAIST_ACTUATOR,
    GENSONG_GS_OMNI_ARM_1_2_ACTUATOR,
    GENSONG_GS_OMNI_ARM_3_4_ACTUATOR,
    GENSONG_GS_OMNI_ARM_5_ACTUATOR,
    GENSONG_GS_2W_LEG_1_2_ACTUATOR,
    GENSONG_GS_2W_LEG_3_ACTUATOR,
    GENSONG_GS_2W_LEG_4_ACTUATOR,
    GENSONG_GS_OMNI_LEG_5_ACTUATOR,
    GENSONG_GS_2W_WHEEL_1_ACTUATOR,
  ),
  soft_joint_pos_limit_factor=0.92,
)

_OMNI_WHEEL_1_GEOM_RE = r".*_wheel_1_collision"
_OMNI_WHEEL_2_GEOM_RE = r".*_wheel_2_collision"
_OMNI_LEG_5_GEOM_RE = r".*_leg_5_collision"
_OMNI_LEG_GEOM_RE = r".*_leg_[1-4]_collision"

GENSONG_GS_OMNI_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype={
    _OMNI_LEG_5_GEOM_RE: 0,
    ".*_collision": 1,
  },
  conaffinity={
    _OMNI_LEG_5_GEOM_RE: 0,
    ".*_collision": 1,
  },
  condim={
    _OMNI_WHEEL_1_GEOM_RE: 6,
    _OMNI_WHEEL_2_GEOM_RE: 3,
    _OMNI_LEG_GEOM_RE: 3,
    ".*_collision": 3,
  },
  priority={
    _OMNI_WHEEL_1_GEOM_RE: 3,
    _OMNI_WHEEL_2_GEOM_RE: 2,
    _OMNI_LEG_GEOM_RE: 1,
  },
  friction={
    _OMNI_WHEEL_1_GEOM_RE: (1.1, 0.02, 0.0002),
    _OMNI_WHEEL_2_GEOM_RE: (0.01, 0.005, 0.00005),
    _OMNI_LEG_GEOM_RE: (0.6, 0.01, 0.0001),
  },
)

GENSONG_GS_OMNI_POS_ACTION_SCALE: dict[str, float] = {
  r"joint_head": 0.15,
  r"joint_waist.*": 0.25,
  r"joint_.*_arm_1": 0.25,
  r"joint_.*_arm_2": 0.14,
  r"joint_.*_arm_3": 0.12,
  r"joint_.*_arm_4": 0.20,
  r"joint_.*_arm_5": 0.10,
  r"joint_.*_leg_[12]": 0.30,
  r"joint_.*_leg_3": 0.45,
  r"joint_.*_leg_4": 0.55,
  r"joint_.*_leg_5": 0.35,
}
GENSONG_GS_OMNI_WHEEL_VEL_SCALE = 10.0
# R=0.107m -> 3.0 m/s needs 28.04 rad/s + 10 rad/s torque headroom (20Nm / kv=2.0) + turning delta.
GENSONG_GS_OMNI_WHEEL_VEL_CLIP = 45.0


def get_omni_spec() -> mujoco.MjSpec:
  """Return gs.xml spec with agile QDD legs & responsive upper-body joints."""
  spec = get_spec()
  for j in spec.joints:
    if "_leg_3" in j.name or "_leg_4" in j.name:
      j.armature = 1.5
      j.damping = np.array([4.0, 0.0, 0.0])
      j.frictionloss = 2.0
    elif "_leg_1" in j.name or "_leg_2" in j.name:
      j.armature = 0.8
      j.damping = np.array([3.0, 0.0, 0.0])
      j.frictionloss = 1.5
    elif "_leg_5" in j.name:
      j.armature = 0.134112
      j.damping = np.array([1.2, 0.0, 0.0])
      j.frictionloss = 1.0
    elif "waist" in j.name:
      j.armature = 0.5
      j.damping = np.array([4.0, 0.0, 0.0])
      j.frictionloss = 1.5
    elif "_arm_1" in j.name or "_arm_2" in j.name:
      j.armature = 0.4
      j.damping = np.array([3.0, 0.0, 0.0])
      j.frictionloss = 1.5
    elif "_arm_3" in j.name or "_arm_4" in j.name:
      j.armature = 0.25
      j.damping = np.array([2.0, 0.0, 0.0])
      j.frictionloss = 1.0
    elif "_arm_5" in j.name:
      j.armature = 0.134112
      j.damping = np.array([1.2, 0.0, 0.0])
      j.frictionloss = 1.0
  return spec


def get_gensong_gs_omni_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=GENSONG_GS_2W_INIT_STATE.pos,
      rot=GENSONG_GS_2W_INIT_STATE.rot,
      lin_vel=GENSONG_GS_2W_INIT_STATE.lin_vel,
      ang_vel=GENSONG_GS_2W_INIT_STATE.ang_vel,
      joint_pos=DEFAULT_Q_2W.copy(),
      joint_vel={".*": 0.0},
    ),
    collisions=(GENSONG_GS_OMNI_COLLISION,),
    spec_fn=get_omni_spec,
    articulation=GENSONG_GS_OMNI_ARTICULATION,
  )


# ---------------------------------------------------------------------------
# 2W Whole-Body Skating / Motion Imitation Configuration
# ---------------------------------------------------------------------------
# Combines agile whole-body upper-body & leg actuators (from get_omni_spec)
# with strictly locked 2W auxiliary legs (leg_5 = 0.0 rad, wheel_2 collision
# disabled) so the robot balances and glides cleanly on its two driven wheel_1
# skates without rear-caster snagging.

GENSONG_2W_SKATE_POS_JOINTS = GENSONG_UPPER_BODY_JOINTS + GENSONG_2W_LEG_JOINTS
GENSONG_2W_SKATE_VEL_JOINTS = GENSONG_2W_SKATE_POS_JOINTS + GENSONG_WHEEL_1_JOINTS

# Root body MUST be first ("body") to match MotionCommand reset conventions.
GENSONG_2W_SKATE_TRACKED_BODIES = (
  "body",
  "head",
  "waist2",
  "left_leg_3",
  "left_leg_4",
  "left_wheel_1",
  "right_leg_3",
  "right_leg_4",
  "right_wheel_1",
  "left_arm_3",
  "left_arm_4",
  "left_arm_5",
  "right_arm_3",
  "right_arm_4",
  "right_arm_5",
)

# Exclude continuously spinning wheel_1 bodies from orientation & angular-vel rewards.
GENSONG_2W_SKATE_NON_WHEEL_TRACKED_BODIES = tuple(
  b for b in GENSONG_2W_SKATE_TRACKED_BODIES if b not in GENSONG_WHEEL_1_BODIES
)

GENSONG_2W_SKATE_EE_BODIES = GENSONG_WHEEL_1_BODIES

GENSONG_GS_2W_SKATE_POS_ACTION_SCALE: dict[str, float] = {
  r"joint_head": 0.20,
  r"joint_waist.*": 0.25,
  r"joint_.*_arm_1": 0.35,
  r"joint_.*_arm_2": 0.30,
  r"joint_.*_arm_3": 0.35,
  r"joint_.*_arm_4": 0.35,
  r"joint_.*_arm_5": 0.25,
  r"joint_.*_leg_[12]": 0.35,
  r"joint_.*_leg_3": 0.45,
  r"joint_.*_leg_4": 0.55,
}

GENSONG_GS_2W_SKATE_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    GENSONG_GS_HEAD_ACTUATOR,
    GENSONG_GS_OMNI_WAIST_ACTUATOR,
    GENSONG_GS_OMNI_ARM_1_2_ACTUATOR,
    GENSONG_GS_OMNI_ARM_3_4_ACTUATOR,
    GENSONG_GS_OMNI_ARM_5_ACTUATOR,
    GENSONG_GS_2W_LEG_1_2_ACTUATOR,
    GENSONG_GS_2W_LEG_3_ACTUATOR,
    GENSONG_GS_2W_LEG_4_ACTUATOR,
    GENSONG_GS_2W_LOCKED_LEG5_ACTUATOR,
    GENSONG_GS_2W_WHEEL_1_ACTUATOR,
  ),
  soft_joint_pos_limit_factor=0.92,
)


def get_gensong_gs_2w_skate_robot_cfg() -> EntityCfg:
  """Return Gensong GS robot config tuned for 2W whole-body motion imitation."""
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=GENSONG_GS_2W_INIT_STATE.pos,
      rot=GENSONG_GS_2W_INIT_STATE.rot,
      lin_vel=GENSONG_GS_2W_INIT_STATE.lin_vel,
      ang_vel=GENSONG_GS_2W_INIT_STATE.ang_vel,
      joint_pos=DEFAULT_Q_2W.copy(),
      joint_vel={".*": 0.0},
    ),
    collisions=(GENSONG_GS_2W_COLLISION,),
    spec_fn=get_omni_spec,
    articulation=GENSONG_GS_2W_SKATE_ARTICULATION,
  )
