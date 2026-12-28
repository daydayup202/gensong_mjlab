"""Unit-01 bare-flange scene with massless spherical contact patches and free workpiece."""

from functools import partial

import mujoco as mj
import numpy as np

from mjlab.actuator import XmlActuatorCfg
from mjlab.asset_zoo.robots.gensong_unit01_twofinger_id import (
  BODY_EFFORT_LIMITS_HAL_LEGS,
  BODY_JOINTS,
  DRIVE_JOINTS,
  FLANGES,
  TIMESTEP,
  fix_base_spec,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .physics import BARE, BARE_FLANGE_SCENE_XML, CENTER, TCP

RADIUS = 0.024

# Bare-flange upper-body self-collision hulls (8 hulls after stripping the 8
# twofinger_id gripper/finger/wrist-camera hulls).
BARE_FLANGE_SELF_COLLISION_GEOMS = (
  "waist_link_hull",
  "camera_head_link_hull",
  "left_shoulder_pitch_link_hull",
  "right_shoulder_pitch_link_hull",
  "left_elbow_link_hull",
  "right_elbow_link_hull",
  "wrist3_left_link_hull",
  "wrist3_right_link_hull",
)


def robot_spec(tcp: TCP, mobile: bool):
  spec = mj.MjSpec.from_file(str(BARE_FLANGE_SCENE_XML))
  spec.delete(spec.geom("floor"))
  if not mobile:
    fix_base_spec(spec)
  for i, name in enumerate(FLANGES):
    p, r = tcp.frame(i)
    # On Unit-01, local +Z of both left/right tool flanges points outward from
    # the object (+Y world on left, -Y world on right) at R_NOMINAL.
    spec.body(name).add_geom(
      name=f"pad{i}",
      type=mj.mjtGeom.mjGEOM_SPHERE,
      pos=(p + r @ np.array([0.0, 0.0, RADIUS])).tolist(),
      size=[RADIUS, 0, 0],
      mass=0.0,
      contype=2,
      conaffinity=4,
      rgba=[0.0, 0.5, 0.8, 1.0],
    )
  return spec


def payload_spec(center: tuple[float, float, float] = CENTER):
  spec = mj.MjSpec()
  body = spec.worldbody.add_body(name="box", pos=center)
  body.add_freejoint()
  body.add_geom(
    name="surface",
    type=mj.mjtGeom.mjGEOM_BOX,
    size=[0.10, 0.2, 0.08],
    mass=2.0,
    friction=[0.6, 0.005, 0.0001],
    solref=[0.012, 1.0],
    priority=2,
    contype=4,
    conaffinity=10,
    rgba=[0.8, 0.6, 0.2, 1.0],
  )
  return spec


def _enable_bare_self_collision_geoms(spec: mj.MjSpec) -> None:
  wanted = set(BARE_FLANGE_SELF_COLLISION_GEOMS) | {
    f"robot/{name}" for name in BARE_FLANGE_SELF_COLLISION_GEOMS
  }
  enabled: set[str] = set()
  for geom in spec.geoms:
    if geom.name in wanted:
      geom.contype = 1
      geom.conaffinity = 1
      geom.group = 5
      geom.margin = 0.001
      enabled.add(geom.name.rsplit("/", 1)[-1])
  missing = set(map(str, BARE_FLANGE_SELF_COLLISION_GEOMS)) - enabled
  if missing:
    raise ValueError(f"Missing bare-flange self-collision geoms: {sorted(missing)}")


def _apply_hal_leg_torque_limits(spec: mj.MjSpec) -> None:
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


def world(
  spec: mj.MjSpec,
  *,
  mjwarp: bool,
  center: tuple[float, float, float] = CENTER,
) -> None:
  spec.option.timestep = TIMESTEP
  spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.noslip_iterations = 0 if mjwarp else 1
  spec.option.noslip_tolerance = 1e-6
  spec.worldbody.add_geom(
    name="floor",
    type=mj.mjtGeom.mjGEOM_PLANE,
    size=[0, 0, 0.01],
    material="robot/grid",
    priority=1,
    friction=[2, 0.3, 0.01],
    condim=3,
  )
  _enable_bare_self_collision_geoms(spec)
  _apply_hal_leg_torque_limits(spec)
  spec.worldbody.add_geom(
    name="pedestal",
    type=mj.mjtGeom.mjGEOM_BOX,
    pos=[center[0], 0, center[2] - 0.10],
    size=[0.11, 0.105, 0.02],
    priority=3,
    solref=[0.005, 1.0],
    contype=8,
    conaffinity=4,
  )


def scene_cfg(
  tcp: TCP = BARE,
  mobile: bool = False,
  center: tuple[float, float, float] = CENTER,
) -> SceneCfg:
  robot_cfg = EntityCfg(
    spec_fn=partial(robot_spec, tcp, mobile),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        XmlActuatorCfg(target_names_expr=BODY_JOINTS, command_field="effort"),
        XmlActuatorCfg(target_names_expr=DRIVE_JOINTS, command_field="effort"),
      ),
    ),
  )
  subtree = ContactMatch("subtree", "base_link", "robot")
  return SceneCfg(
    entities={
      "robot": robot_cfg,
      "payload": EntityCfg(
        spec_fn=partial(payload_spec, center),
        init_state=EntityCfg.InitialStateCfg(pos=center),
      ),
    },
    spec_fn=partial(world, mjwarp=not mobile, center=center),
    sensors=(
      ContactSensorCfg(
        name="pads",
        primary=ContactMatch("geom", ("pad0", "pad1"), "robot"),
        secondary=ContactMatch("geom", "surface", "payload"),
        fields=("found", "force"),
        reduce="netforce",
      ),
      ContactSensorCfg(
        name="self_collision",
        primary=subtree,
        secondary=subtree,
        fields=("found", "force"),
        reduce="maxforce",
        history_length=5,
      ),
    ),
  )
