"""Local mjlab asset configuration for the Gensong handv2 robot.

Joint partitioning for the 31-DoF upper-body + waist/chest imitation pipeline:
- Locked (4 actuated): 2 drive wheels + ``leg_low_joint`` + ``leg_up_joint``.
- Mapped (31 actuated):
  - 3-DoF waist/chest: ``waist_low_joint`` (pitch), ``waist_up_joint`` (roll),
    ``chest_joint`` (yaw)
  - 14-DoF dual arms: left/right ``arm1..4`` + ``wrist1..3``
  - 12-DoF active dexterous hands: 6 active per hand (+10 equality-coupled DIP/IP)
  - 2-DoF head: ``head_yaw_joint``, ``head_pitch_joint``
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import (
  BuiltinPositionActuatorCfg,
  BuiltinVelocityActuatorCfg,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

GENSONG_HANDV2_XML: Path = (
  MJLAB_SRC_PATH
  / "asset_zoo"
  / "robots"
  / "gensong_handv2"
  / "xmls"
  / "gensong_handv2_mjlab.xml"
)
GENSONG_HANDV2_SCENE_XML: Path = (
  MJLAB_SRC_PATH
  / "asset_zoo"
  / "robots"
  / "gensong_handv2"
  / "xmls"
  / "gensong_handv2_standalone_scene.xml"
)


def get_spec() -> mujoco.MjSpec:
  assert GENSONG_HANDV2_XML.exists(), (
    f"Missing {GENSONG_HANDV2_XML}. Run scripts/gensong_handv2/build_mjlab_asset.py"
  )
  return mujoco.MjSpec.from_file(str(GENSONG_HANDV2_XML))


# ---------------------------------------------------------------------------
# Joint groupings
# ---------------------------------------------------------------------------

HANDV2_LOCKED_WHEEL_JOINTS = (
  "wheel_drive_left_joint",
  "wheel_drive_right_joint",
)
HANDV2_LOCKED_LEG_JOINTS = (
  "leg_low_joint",
  "leg_up_joint",
)
HANDV2_WAIST_CHEST_JOINTS = (
  "waist_low_joint",
  "waist_up_joint",
  "chest_joint",
)
HANDV2_HEAD_JOINTS = (
  "head_yaw_joint",
  "head_pitch_joint",
)
HANDV2_LEFT_ARM_JOINTS = (
  "arm1_left_joint",
  "arm2_left_joint",
  "arm3_left_joint",
  "arm4_left_joint",
  "wrist1_left_joint",
  "wrist2_left_joint",
  "wrist3_left_joint",
)
HANDV2_RIGHT_ARM_JOINTS = (
  "arm1_right_joint",
  "arm2_right_joint",
  "arm3_right_joint",
  "arm4_right_joint",
  "wrist1_right_joint",
  "wrist2_right_joint",
  "wrist3_right_joint",
)
HANDV2_ARM_JOINTS = HANDV2_LEFT_ARM_JOINTS + HANDV2_RIGHT_ARM_JOINTS

# 17-DoF universal RL tracking action space (waist/chest + dual arms)
HANDV2_UPPER_RL_JOINTS = HANDV2_WAIST_CHEST_JOINTS + HANDV2_ARM_JOINTS

HANDV2_LEFT_HAND_JOINTS = (
  "thumb_cmc_yaw",
  "thumb_cmc_pitch",
  "index_mcp_pitch",
  "middle_mcp_pitch",
  "ring_mcp_pitch",
  "pinky_mcp_pitch",
)
HANDV2_RIGHT_HAND_JOINTS = (
  "thumb_cmc_yaw_right",
  "thumb_cmc_pitch_right",
  "index_mcp_pitch_right",
  "middle_mcp_pitch_right",
  "ring_mcp_pitch_right",
  "pinky_mcp_pitch_right",
)
HANDV2_HAND_JOINTS = HANDV2_LEFT_HAND_JOINTS + HANDV2_RIGHT_HAND_JOINTS

# All 31 mapped joints (everything except leg_low, leg_up, and drive wheels)
HANDV2_MAPPED_JOINTS = (
  HANDV2_UPPER_RL_JOINTS + HANDV2_HAND_JOINTS + HANDV2_HEAD_JOINTS
)
HANDV2_ALL_ACTUATED_JOINTS = (
  HANDV2_LOCKED_WHEEL_JOINTS
  + HANDV2_LOCKED_LEG_JOINTS
  + HANDV2_MAPPED_JOINTS
)

# Safe soft limits for waist pitch (updated after static stability sweep).
# Positive waist_low_joint tilts chest backward; negative tilts forward
# (axis = 0 -1 0 in gensong_handv2.xml). Verified quantitatively in Phase 1.
HANDV2_WAIST_PITCH_SAFE_RANGE = (-0.55, 0.25)  # rad (~31.5 deg forward, ~14.3 deg back)
HANDV2_WAIST_ROLL_SAFE_RANGE = (-0.16, 0.16)
HANDV2_CHEST_YAW_SAFE_RANGE = (-1.15, 1.15)

# Canonical physiological human-like safe joint limits for all 17 upper-body RL joints.
# Verified in MuJoCo FK with exact XZ-plane L/R mirror symmetry (q_right = -q_left):
# - arm1_left  < 0 raises forward/overhead (-135 deg), > 0 extends back (+49 deg)
# - arm1_right > 0 raises forward/overhead (+135 deg), < 0 extends back (-49 deg)
# - arm2_left  > 0 abducts outward (+2.3 deg .. +135 deg), arm2_right mirrored
# - arm3_*     humeral internal/external roll capped at +/-83 deg (prevents 180/360 spin!)
# - arm4_left  -86 deg straight to +41 deg tightly curled, arm4_right mirrored
# - wrist1_*   +/-80 deg pronation/supination; wrist2/3_* +/-33 deg bend
HANDV2_UPPER_SAFE_LIMITS: dict[str, tuple[float, float]] = {
  "waist_low_joint": HANDV2_WAIST_PITCH_SAFE_RANGE,
  "waist_up_joint": HANDV2_WAIST_ROLL_SAFE_RANGE,
  "chest_joint": HANDV2_CHEST_YAW_SAFE_RANGE,
  # Left arm
  "arm1_left_joint": (-2.35, 0.85),
  "arm2_left_joint": (0.04, 2.35),
  "arm3_left_joint": (-1.45, 1.45),
  "arm4_left_joint": (-1.50, 0.72),
  "wrist1_left_joint": (-1.54, 1.54),
  "wrist2_left_joint": (-0.58, 0.58),
  "wrist3_left_joint": (-0.58, 0.58),
  # Right arm (exact mirror [-hi_l, -lo_l])
  "arm1_right_joint": (-0.85, 2.35),
  "arm2_right_joint": (-2.35, -0.04),
  "arm3_right_joint": (-1.45, 1.45),
  "arm4_right_joint": (-0.72, 1.50),
  "wrist1_right_joint": (-1.54, 1.54),
  "wrist2_right_joint": (-0.58, 0.58),
  "wrist3_right_joint": (-0.58, 0.58),
}
HANDV2_UPPER_SAFE_LO: tuple[float, ...] = tuple(
  HANDV2_UPPER_SAFE_LIMITS[j][0] for j in HANDV2_UPPER_RL_JOINTS
)
HANDV2_UPPER_SAFE_HI: tuple[float, ...] = tuple(
  HANDV2_UPPER_SAFE_LIMITS[j][1] for j in HANDV2_UPPER_RL_JOINTS
)

# Natural standing default pose:
# - Legs & waist upright at 0.0 rad (chest_link is vertical at q=0)
# - Arms relaxed downward with slight elbow bend (q_arm4=0 is 90 deg bent;
#   -1.35 left / +1.35 right straightens arms cleanly down alongside torso)
DEFAULT_Q_HANDV2: dict[str, float] = {
  "wheel_drive_left_joint": 0.0,
  "wheel_drive_right_joint": 0.0,
  "leg_low_joint": 0.0,
  "leg_up_joint": 0.0,
  "waist_low_joint": 0.0,
  "waist_up_joint": 0.0,
  "chest_joint": 0.0,
  "head_yaw_joint": 0.0,
  "head_pitch_joint": 0.05,
  # Left arm: relaxed natural hang
  "arm1_left_joint": 0.0,
  "arm2_left_joint": 0.15,
  "arm3_left_joint": 0.0,
  "arm4_left_joint": -1.35,
  "wrist1_left_joint": 0.0,
  "wrist2_left_joint": 0.0,
  "wrist3_left_joint": 0.0,
  # Right arm: exact mirror
  "arm1_right_joint": 0.0,
  "arm2_right_joint": -0.15,
  "arm3_right_joint": 0.0,
  "arm4_right_joint": 1.35,
  "wrist1_right_joint": 0.0,
  "wrist2_right_joint": 0.0,
  "wrist3_right_joint": 0.0,
  # Hands open / relaxed
  "thumb_cmc_yaw": 0.25,
  "thumb_cmc_pitch": 0.05,
  "index_mcp_pitch": 0.10,
  "middle_mcp_pitch": 0.10,
  "ring_mcp_pitch": 0.10,
  "pinky_mcp_pitch": 0.10,
  "thumb_cmc_yaw_right": 0.25,
  "thumb_cmc_pitch_right": 0.05,
  "index_mcp_pitch_right": 0.10,
  "middle_mcp_pitch_right": 0.10,
  "ring_mcp_pitch_right": 0.10,
  "pinky_mcp_pitch_right": 0.10,
}

# ---------------------------------------------------------------------------
# Actuators matching gensong_handv2.xml hardware specs
# ---------------------------------------------------------------------------

HANDV2_WHEEL_ACTUATOR = BuiltinVelocityActuatorCfg(
  target_names_expr=("wheel_drive_.*_joint",),
  damping=20.0,
  effort_limit=10.0,
  armature=0.00681686,
  frictionloss=0.09598,
)
HANDV2_LEG_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("leg_(low|up)_joint",),
  stiffness=1200.0,
  damping=120.0,
  effort_limit=267.0,
  armature=4.44817,
  frictionloss=11.2555,
)
HANDV2_WAIST_LOW_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_low_joint",),
  stiffness=900.0,
  damping=90.0,
  effort_limit=267.0,
  armature=4.44817,
  frictionloss=11.2555,
)
HANDV2_WAIST_UPPER_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_up_joint", "chest_joint"),
  stiffness=300.0,
  damping=30.0,
  effort_limit=61.0,
  armature=0.52164,
  frictionloss=4.036,
)
HANDV2_HEAD_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("head_(yaw|pitch)_joint",),
  stiffness=25.0,
  damping=2.5,
  effort_limit=5.0,
  armature=0.0005,
  frictionloss=0.015,
)
HANDV2_SHOULDER_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("arm[12]_(left|right)_joint",),
  stiffness=350.0,
  damping=35.0,
  effort_limit=133.0,
  armature=1.42947,
  frictionloss=10.08,
)
HANDV2_UPPER_ARM_YAW_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("arm3_(left|right)_joint",),
  stiffness=180.0,
  damping=18.0,
  effort_limit=49.0,
  armature=0.379323,
  frictionloss=2.81043,
)
HANDV2_ELBOW_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("arm4_(left|right)_joint",),
  stiffness=220.0,
  damping=22.0,
  effort_limit=61.0,
  armature=0.52164,
  frictionloss=4.036,
)
HANDV2_WRIST_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=("wrist[123]_(left|right)_joint",),
  stiffness=60.0,
  damping=6.0,
  effort_limit=13.5,
  armature=0.08449156,
  frictionloss=1.26126,
)
HANDV2_FINGER_ACTUATOR = BuiltinPositionActuatorCfg(
  target_names_expr=(
    "thumb_cmc_(yaw|pitch)(_right)?",
    "(index|middle|ring|pinky)_mcp_pitch(_right)?",
  ),
  stiffness=8.0,
  damping=0.8,
  effort_limit=5.0,
  armature=0.0005,
  frictionloss=0.015,
)

GENSONG_HANDV2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    HANDV2_WHEEL_ACTUATOR,
    HANDV2_LEG_ACTUATOR,
    HANDV2_WAIST_LOW_ACTUATOR,
    HANDV2_WAIST_UPPER_ACTUATOR,
    HANDV2_HEAD_ACTUATOR,
    HANDV2_SHOULDER_ACTUATOR,
    HANDV2_UPPER_ARM_YAW_ACTUATOR,
    HANDV2_ELBOW_ACTUATOR,
    HANDV2_WRIST_ACTUATOR,
    HANDV2_FINGER_ACTUATOR,
  ),
  soft_joint_pos_limit_factor=0.95,
)

GENSONG_HANDV2_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.002),
  joint_pos=DEFAULT_Q_HANDV2,
  joint_vel={".*": 0.0},
)


def get_gensong_handv2_robot_cfg() -> EntityCfg:
  """Return mjlab EntityCfg for gensong_handv2."""
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=GENSONG_HANDV2_INIT_STATE.pos,
      rot=GENSONG_HANDV2_INIT_STATE.rot,
      lin_vel=GENSONG_HANDV2_INIT_STATE.lin_vel,
      ang_vel=GENSONG_HANDV2_INIT_STATE.ang_vel,
      joint_pos=DEFAULT_Q_HANDV2.copy(),
      joint_vel={".*": 0.0},
    ),
    spec_fn=get_spec,
    articulation=GENSONG_HANDV2_ARTICULATION,
  )


# Reference action scales for Phase 3 RL training (17-DoF upper-body).
HANDV2_UPPER_RL_ACTION_SCALE: dict[str, float] = {
  "waist_low_joint": 0.25,
  "waist_up_joint": 0.15,
  "chest_joint": 0.40,
  "arm[12]_(left|right)_joint": 0.50,
  "arm[34]_(left|right)_joint": 0.50,
  "wrist[123]_(left|right)_joint": 0.50,
}

# Expected body names used for self-collision checks and palm tracking.
HANDV2_PALM_SITES = ("hand_base_link", "hand_base_right_link")
HANDV2_HEAD_CAMERA_NAME = "head_rgb_cam"
HANDV2_HEAD_CAMERA_BODY = "camera_head_opposite_Link"

# Canonical self-collision geom groups shared across:
# 1. gensong_handv2_mjlab.xml physical MuJoCo <contact><pair> definitions
# 2. mink_ik.py CollisionAvoidanceLimit QP constraints
# 3. retargeter.py post-filter safety gate & sim_runner.py RL residual guard
HANDV2_LEFT_ARM_COL_GEOMS = (
  "arm3_left_link_collision",
  "arm4_left_link_collision",
  "wrist2_left_link_collision",
  "hand_palm_left_collision",
)
HANDV2_RIGHT_ARM_COL_GEOMS = (
  "arm3_right_link_collision",
  "arm4_right_link_collision",
  "wrist2_right_link_collision",
  "hand_palm_right_collision",
)
HANDV2_TORSO_HEAD_COL_GEOMS = (
  "chest_link_collision",
  "head_collision",
  "waist_up_link_collision",
  "waist_low_link_collision",
  "leg_up_link_collision",
  "leg_low_link_collision",
  "base_upper_collision",
)
HANDV2_SELF_COLLISION_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
  # Left arm vs Right arm (clapping / crossing arms / opposite shoulder)
  (
    ("arm2_left_link_collision",) + HANDV2_LEFT_ARM_COL_GEOMS,
    ("arm2_right_link_collision",) + HANDV2_RIGHT_ARM_COL_GEOMS,
  ),
  # Left arm vs chest, head, waist, legs, base
  (HANDV2_LEFT_ARM_COL_GEOMS, HANDV2_TORSO_HEAD_COL_GEOMS),
  # Right arm vs chest, head, waist, legs, base
  (HANDV2_RIGHT_ARM_COL_GEOMS, HANDV2_TORSO_HEAD_COL_GEOMS),
  # Same-arm palm vs shoulder housing (prevents folding hand into own shoulder)
  (
    ("hand_palm_left_collision",),
    ("arm1_left_link_collision", "arm2_left_link_collision"),
  ),
  (
    ("hand_palm_right_collision",),
    ("arm1_right_link_collision", "arm2_right_link_collision"),
  ),
)
HANDV2_SELF_COLLISION_PAIRS: tuple[tuple[str, str], ...] = tuple(
  (ga, gb)
  for grp_a, grp_b in HANDV2_SELF_COLLISION_GROUPS
  for ga in grp_a
  for gb in grp_b
)

# Sanity check helper for joint counts.
assert len(HANDV2_UPPER_RL_JOINTS) == 17
assert len(HANDV2_HAND_JOINTS) == 12
assert len(HANDV2_HEAD_JOINTS) == 2
assert len(HANDV2_MAPPED_JOINTS) == 31
assert len(HANDV2_ALL_ACTUATED_JOINTS) == 35
assert len(HANDV2_SELF_COLLISION_PAIRS) == 85
assert math.isfinite(DEFAULT_Q_HANDV2["arm4_left_joint"])
