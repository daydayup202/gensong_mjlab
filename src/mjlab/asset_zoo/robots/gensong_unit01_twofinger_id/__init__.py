"""Calibrated Unit-01 V3 (twofinger_id, 1.65 kg/hand), torque motors, 19 body + 2 wheels."""

from functools import partial
from pathlib import Path

import mujoco

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg

SCENE_XML = Path(__file__).with_name("scene_friction.xml")
BASE_JOINTS = ("base_x", "base_y", "base_yaw")
DRIVE_JOINTS = ("left_wheel_drive_joint", "right_wheel_drive_joint")
PASSIVE_WHEELS = ("left_wheel_driven_joint", "right_wheel_driven_joint")
WHEEL_COLLISION_GEOMS = (
  "left_wheel_drive_link_collision_0",
  "right_wheel_drive_link_collision_0",
  "left_wheel_driven_link_collision_0",
  "right_wheel_driven_link_collision_0",
)

# Upper-body + twofinger_id self-collision set mirroring OCS2 task_template.info
# collisionLinkPairs (waist/head vs arms and arm vs arm) plus the mounted
# twofinger_id gripper body, fingers, and wrist cameras (intra-hand rigid pairs
# are excluded via <contact><exclude> in scene_friction.xml).
SELF_COLLISION_LINK_GEOMS = (
  "waist_link_hull",
  "camera_head_link_hull",
  "left_shoulder_pitch_link_hull",
  "right_shoulder_pitch_link_hull",
  "left_elbow_link_hull",
  "right_elbow_link_hull",
  "wrist3_left_link_hull",
  "wrist3_right_link_hull",
  "left_gripper_body_link_hull",
  "right_gripper_body_link_hull",
  "left_camera_wrist_link_hull",
  "right_camera_wrist_link_hull",
  "left_gripper_finger1_link_hull",
  "left_gripper_finger2_link_hull",
  "right_gripper_finger1_link_hull",
  "right_gripper_finger2_link_hull",
)

FLANGES = ("left_tool_flange", "right_tool_flange")
TCP_BODIES = ("left_gripper_tcp", "right_gripper_tcp")

# Canonical 19-joint wire order matching Unit-01 hardware.yaml / controllers.yaml.
BODY_JOINTS = (
  "ankle_joint",
  "knee_joint",
  "hip_pitch_joint",
  "hip_roll_joint",
  "waist_joint",
  *(
    f"{side}_{name}_joint"
    for side in ("left", "right")
    for name in (
      "shoulder_pitch",
      "shoulder_roll",
      "shoulder_yaw",
      "elbow",
      "wrist_roll",
      "wrist_yaw",
      "wrist_pitch",
    )
  ),
)
BODY_EFFORT_LIMITS = (169, 260, 169, 50, 50) + (84, 84, 30, 50, 9.6, 9.6, 9.6) * 2
# Real Unit-01 HAL PT leg limits (robots/unit-01/hardware.yaml) paired with
# conservative 9.6 Nm continuous wrist & rated continuous arm limits.
BODY_EFFORT_LIMITS_HAL_LEGS = (
  300.0,
  360.0,
  240.0,
  70.0,
  70.0,
) + (84.0, 84.0, 30.0, 50.0, 9.6, 9.6, 9.6) * 2
TIMESTEP = 0.002

# Calibrated Unit-01 startup home posture from robot_model/body/home_pose.json.
UNIT01_HOME_Q19: tuple[float, ...] = (
  0.034907,
  -0.034865,
  0.001246,
  0.017908,
  0.002022,
  0.937445,
  -0.366292,
  -0.02831,
  -0.028959,
  -0.357943,
  0.028431,
  -0.914511,
  -0.968126,
  0.360707,
  0.044192,
  -0.052141,
  0.342055,
  -0.009849,
  0.938877,
)


def fix_base_spec(spec: mujoco.MjSpec, *, disable_wheel_contacts: bool = True) -> None:
  """Lock base_link to its parent and disable over-constrained wheel-ground geoms."""
  for name in BASE_JOINTS:
    spec.delete(spec.joint(name))
  if disable_wheel_contacts:
    for name in WHEEL_COLLISION_GEOMS:
      geom = spec.geom(name)
      geom.contype = 0
      geom.conaffinity = 0


def _robot_spec(*, fixed_base: bool = False) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(SCENE_XML))
  spec.delete(spec.geom("floor"))
  if fixed_base:
    fix_base_spec(spec)
  return spec


def get_unit01_robot_cfg(*, fixed_base: bool = False) -> EntityCfg:
  """19 body torque targets plus two independent wheel motor inputs."""
  return EntityCfg(
    spec_fn=partial(_robot_spec, fixed_base=fixed_base) if fixed_base else _robot_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=(
        XmlActuatorCfg(target_names_expr=BODY_JOINTS, command_field="effort"),
        XmlActuatorCfg(target_names_expr=DRIVE_JOINTS, command_field="effort"),
      ),
    ),
  )


def _enable_self_collision_geoms(spec: mujoco.MjSpec) -> None:
  wanted = set(SELF_COLLISION_LINK_GEOMS) | {
    f"robot/{name}" for name in SELF_COLLISION_LINK_GEOMS
  }
  enabled: set[str] = set()
  for geom in spec.geoms:
    if geom.name in wanted:
      geom.contype = 1
      geom.conaffinity = 1
      geom.group = 5
      geom.margin = 0.001
      enabled.add(geom.name.rsplit("/", 1)[-1])
  missing = set(map(str, SELF_COLLISION_LINK_GEOMS)) - enabled
  if missing:
    raise ValueError(f"Missing self-collision geoms: {sorted(missing)}")


def _apply_hal_leg_torque_limits(spec: mujoco.MjSpec) -> None:
  """Align the 5 leg/waist actuators to real Unit-01 HAL PT torque limits."""
  leg_limits = dict(zip(BODY_JOINTS[:5], BODY_EFFORT_LIMITS_HAL_LEGS[:5], strict=True))
  for j in spec.joints:
    short = j.name.rsplit("/", 1)[-1]
    if short in leg_limits:
      lim = float(leg_limits[short])
      j.actfrcrange = [-lim, lim]
  for act in spec.actuators:
    short = act.name.rsplit("/", 1)[-1]
    for jname, lim in leg_limits.items():
      if short == f"{jname}_motor":
        act.ctrlrange = [-float(lim), float(lim)]


def _configure_world(
  spec: mujoco.MjSpec,
  *,
  mjwarp: bool,
  self_collision: bool = False,
  hal_leg_limits: bool = False,
) -> None:
  spec.option.timestep = TIMESTEP
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.noslip_iterations = 0 if mjwarp else 1
  spec.option.noslip_tolerance = 1e-6
  spec.worldbody.add_geom(
    name="floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[0, 0, 0.01],
    material="robot/grid",
    priority=1,
    friction=[2, 0.3, 0.01],
    condim=3,
  )
  if self_collision:
    _enable_self_collision_geoms(spec)
  if hal_leg_limits:
    _apply_hal_leg_torque_limits(spec)


def get_unit01_scene_cfg(
  *,
  mjwarp: bool = False,
  fixed_base: bool = False,
  self_collision: bool = False,
  hal_leg_limits: bool = False,
) -> SceneCfg:
  """Use mjwarp=True for mjlab Simulation, which lacks the NoSlip solver."""
  return SceneCfg(
    entities={"robot": get_unit01_robot_cfg(fixed_base=fixed_base)},
    spec_fn=partial(
      _configure_world,
      mjwarp=mjwarp,
      self_collision=self_collision,
      hal_leg_limits=hal_leg_limits,
    ),
  )


def get_unit01_sim_cfg() -> SimulationCfg:
  return SimulationCfg(mujoco=MujocoCfg(timestep=TIMESTEP, ccd_iterations=35))
