"""Two massless spherical contact patches and a free, supported workpiece."""

from functools import partial

import mujoco as mj
import numpy as np

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  FLANGES,
  _robot_spec,
  get_unit00_scene_cfg,
)
from mjlab.entity import EntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .physics import BARE, CENTER, SIGNS, TCP

RADIUS = 0.024


def robot_spec(tcp: TCP, mobile: bool):
  spec = _robot_spec(fixed_base=not mobile)
  for i, name in enumerate(FLANGES):
    p, r = tcp.frame(i)
    spec.body(name).add_geom(
      name=f"pad{i}",
      type=mj.mjtGeom.mjGEOM_SPHERE,
      pos=(p + r @ np.array([0, SIGNS[i] * RADIUS, 0])).tolist(),
      size=[RADIUS, 0, 0],
      mass=0.0,
      contype=2,
      conaffinity=4,
      rgba=[0.0, 0.5, 0.8, 1.0],
    )
  return spec


def payload_spec():
  spec = mj.MjSpec()
  body = spec.worldbody.add_body(name="box", pos=CENTER)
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


def world(spec: mj.MjSpec, setup):
  setup(spec)
  spec.worldbody.add_geom(
    name="pedestal",
    type=mj.mjtGeom.mjGEOM_BOX,
    pos=[CENTER[0], 0, CENTER[2] - 0.10],
    size=[0.11, 0.105, 0.02],
    priority=3,
    solref=[0.005, 1.0],
    contype=8,
    conaffinity=4,
  )


def scene_cfg(tcp: TCP = BARE, mobile: bool = False):
  cfg = get_unit00_scene_cfg(
    mjwarp=not mobile, fixed_base=not mobile, self_collision=True, hal_leg_limits=True
  )
  cfg.entities["robot"].spec_fn = partial(robot_spec, tcp, mobile)
  cfg.entities["payload"] = EntityCfg(
    spec_fn=payload_spec, init_state=EntityCfg.InitialStateCfg(pos=CENTER)
  )
  cfg.spec_fn = partial(world, setup=cfg.spec_fn)
  subtree = ContactMatch("subtree", "base_link", "robot")
  cfg.sensors = (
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
  )
  return cfg
