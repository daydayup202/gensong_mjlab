#!/usr/bin/env python3
"""Build clean mjlab and standalone MuJoCo XML assets for gensong_handv2.

Reads the source MJCF and URDF under ``gensong_asseets/gsrobot_description/``
without duplicating any STL meshes and emits:
1. ``src/mjlab/asset_zoo/robots/gensong_handv2/xmls/gensong_handv2_mjlab.xml``
   Clean robot-only MJCF for mjlab EntityCfg (no floor/mocap/skybox/actuators).
2. ``src/mjlab/asset_zoo/robots/gensong_handv2/xmls/gensong_handv2_standalone_scene.xml``
   Studio scene + matched position/velocity PD actuators for standalone MuJoCo
   video/webcam imitation and static-stability verification.
"""

from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_MJCF = (
  REPO_ROOT
  / "gensong_asseets"
  / "gsrobot_description"
  / "mjcf"
  / "gensong_handv2.xml"
)
SRC_URDF = (
  REPO_ROOT
  / "gensong_asseets"
  / "gsrobot_description"
  / "urdf"
  / "gensong_handv2.urdf"
)
SRC_MESHES = REPO_ROOT / "gensong_asseets" / "gsrobot_description" / "meshes"

OUT_DIR = (
  REPO_ROOT
  / "src"
  / "mjlab"
  / "asset_zoo"
  / "robots"
  / "gensong_handv2"
  / "xmls"
)
OUT_MJLAB_XML = OUT_DIR / "gensong_handv2_mjlab.xml"
OUT_SCENE_XML = OUT_DIR / "gensong_handv2_standalone_scene.xml"


# Matched PD actuator definitions shared with handv2_constants.py.
# Format: (joint_name, kind, kp, kv, effort_limit, ctrl_range_or_None)
# kind in {"position", "velocity"}
STANDALONE_ACTUATORS: list[tuple[str, str, float, float, float]] = [
  # Wheels: velocity-damped brake (ctrl=0 holds wheels stationary)
  ("wheel_drive_left_joint", "velocity", 0.0, 20.0, 10.0),
  ("wheel_drive_right_joint", "velocity", 0.0, 20.0, 10.0),
  # Locked lower-leg column (high stiffness holds upright posture)
  ("leg_low_joint", "position", 1200.0, 120.0, 267.0),
  ("leg_up_joint", "position", 1200.0, 120.0, 267.0),
  # Waist & chest (3-DoF)
  ("waist_low_joint", "position", 900.0, 90.0, 267.0),
  ("waist_up_joint", "position", 300.0, 30.0, 61.0),
  ("chest_joint", "position", 300.0, 30.0, 61.0),
  # Head (2-DoF)
  ("head_yaw_joint", "position", 25.0, 2.5, 5.0),
  ("head_pitch_joint", "position", 25.0, 2.5, 5.0),
  # Left 7-DoF arm
  ("arm1_left_joint", "position", 350.0, 35.0, 133.0),
  ("arm2_left_joint", "position", 350.0, 35.0, 133.0),
  ("arm3_left_joint", "position", 180.0, 18.0, 49.0),
  ("arm4_left_joint", "position", 220.0, 22.0, 61.0),
  ("wrist1_left_joint", "position", 60.0, 6.0, 13.5),
  ("wrist2_left_joint", "position", 60.0, 6.0, 13.5),
  ("wrist3_left_joint", "position", 60.0, 6.0, 13.5),
  # Left 6-DoF active dexterous hand
  ("thumb_cmc_yaw", "position", 8.0, 0.8, 5.0),
  ("thumb_cmc_pitch", "position", 8.0, 0.8, 5.0),
  ("index_mcp_pitch", "position", 8.0, 0.8, 5.0),
  ("middle_mcp_pitch", "position", 8.0, 0.8, 5.0),
  ("ring_mcp_pitch", "position", 8.0, 0.8, 5.0),
  ("pinky_mcp_pitch", "position", 8.0, 0.8, 5.0),
  # Right 7-DoF arm
  ("arm1_right_joint", "position", 350.0, 35.0, 133.0),
  ("arm2_right_joint", "position", 350.0, 35.0, 133.0),
  ("arm3_right_joint", "position", 180.0, 18.0, 49.0),
  ("arm4_right_joint", "position", 220.0, 22.0, 61.0),
  ("wrist1_right_joint", "position", 60.0, 6.0, 13.5),
  ("wrist2_right_joint", "position", 60.0, 6.0, 13.5),
  ("wrist3_right_joint", "position", 60.0, 6.0, 13.5),
  # Right 6-DoF active dexterous hand
  ("thumb_cmc_yaw_right", "position", 8.0, 0.8, 5.0),
  ("thumb_cmc_pitch_right", "position", 8.0, 0.8, 5.0),
  ("index_mcp_pitch_right", "position", 8.0, 0.8, 5.0),
  ("middle_mcp_pitch_right", "position", 8.0, 0.8, 5.0),
  ("ring_mcp_pitch_right", "position", 8.0, 0.8, 5.0),
  ("pinky_mcp_pitch_right", "position", 8.0, 0.8, 5.0),
]


def _parse_urdf_base_inertial(urdf_path: Path) -> ET.Element:
  urdf_root = ET.parse(urdf_path).getroot()
  base_link = next(
    link for link in urdf_root.findall("link") if link.get("name") == "base_link"
  )
  iner = base_link.find("inertial")
  assert iner is not None, "base_link inertial missing in URDF"
  origin = iner.find("origin")
  mass = iner.find("mass")
  inertia = iner.find("inertia")
  assert origin is not None and mass is not None and inertia is not None
  fullinertia = " ".join(
    inertia.get(k, "0") for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
  )
  return ET.Element(
    "inertial",
    {
      "pos": origin.get("xyz", "0 0 0"),
      "mass": mass.get("value", "92.357"),
      "fullinertia": fullinertia,
    },
  )


def build_mjlab_xml() -> dict[str, tuple[float, float]]:
  """Generate clean robot-only MJCF and return {joint_name: (low, high)} ranges."""
  assert SRC_MJCF.exists(), f"Missing source MJCF: {SRC_MJCF}"
  assert SRC_URDF.exists(), f"Missing source URDF: {SRC_URDF}"
  OUT_DIR.mkdir(parents=True, exist_ok=True)

  root = ET.parse(SRC_MJCF).getroot()
  root.set("model", "gensong_handv2")

  # 1. Remove external scene includes (skybox/visual/materials) & actuators.
  for tag in ("include", "actuator"):
    for el in list(root.findall(tag)):
      root.remove(el)

  # 2. Point compiler meshdir to the shared gensong_asseets meshes directory.
  compiler = root.find("compiler")
  assert compiler is not None
  rel_meshdir = os.path.relpath(SRC_MESHES, OUT_DIR)
  compiler.set("meshdir", rel_meshdir)

  # 3. Clean worldbody: remove floor and mocap bodies.
  worldbody = root.find("worldbody")
  assert worldbody is not None
  for el in list(worldbody):
    if el.tag == "geom" and el.get("name") == "floor":
      worldbody.remove(el)
    elif el.tag == "body" and el.get("name") == "mocap":
      worldbody.remove(el)

  # 4. Sync exact base_link inertial from URDF into <body name="robot">.
  robot_body = next(
    b for b in worldbody.findall("body") if b.get("name") == "robot"
  )
  if robot_body.find("inertial") is None:
    base_inertial = _parse_urdf_base_inertial(SRC_URDF)
    # Insert immediately after freejoint if present.
    insert_idx = 0
    for idx, child in enumerate(list(robot_body)):
      if child.tag == "freejoint":
        insert_idx = idx + 1
        break
    robot_body.insert(insert_idx, base_inertial)

  # 5. Add explicit head RGB-D camera inside camera_head_opposite_Link.
  # In MuJoCo cameras look along -Z with +X right and +Y up.
  # Robot forward is +X, left is +Y, up is +Z => right=(0,-1,0), up=(0,0,1).
  cam_body = next(
    b
    for b in robot_body.iter("body")
    if b.get("name") == "camera_head_opposite_Link"
  )
  if cam_body.find("./camera[@name='head_rgb_cam']") is None:
    cam_body.append(
      ET.Element(
        "camera",
        {
          "name": "head_rgb_cam",
          "pos": "0.02 0 0",
          "xyaxes": "0 -1 0 0 0 1",
          "fovy": "58",
        },
      )
    )

  # 6. Upgrade collision hulls to accurately wrap STL visual meshes, add missing
  # head / wrist / base-housing geoms, and enable explicit physical self-collision
  # <contact><pair> entries in MuJoCo.
  body_by_name = {
    b.get("name"): b for b in robot_body.iter("body") if b.get("name")
  }
  geom_by_name = {
    g.get("name"): g for g in robot_body.iter("geom") if g.get("name")
  }

  # Fit existing torso/arm collision primitives to actual visual mesh envelopes
  # (source MJCF chest_link_collision was 0.053m half-X vs 0.119m visual shell,
  # and arm2/arm4 capsules were offset by 3.1cm).
  geom_updates: dict[str, dict[str, str]] = {
    "chest_link_collision": {"pos": "0.0 0.0 0.070", "size": "0.116 0.128 0.165"},
    "waist_up_link_collision": {"pos": "-0.030 0.0 0.078", "size": "0.122 0.052 0.123"},
    "waist_low_link_collision": {"pos": "0.004 0.0 0.020", "size": "0.104 0.120 0.095"},
    "leg_up_link_collision": {"pos": "0.190 0.0 0.041", "size": "0.252 0.142 0.106"},
    "arm1_left_link_collision": {"pos": "0.0 0.059 0.001", "size": "0.068 0.020"},
    "arm1_right_link_collision": {"pos": "0.0 -0.059 0.001", "size": "0.068 0.020"},
    "arm2_left_link_collision": {"pos": "0.0 0.0 -0.048", "size": "0.050 0.048"},
    "arm2_right_link_collision": {"pos": "0.0 0.0 -0.048", "size": "0.050 0.048"},
    "arm4_left_link_collision": {"pos": "0.045 0.0 0.0", "size": "0.046 0.045"},
    "arm4_right_link_collision": {"pos": "0.045 0.0 0.0", "size": "0.046 0.045"},
  }
  for gname, attrs in geom_updates.items():
    g = geom_by_name.get(gname)
    if g is not None:
      for k, v in attrs.items():
        g.set(k, v)

  # Add missing collision geoms: head + neck, wrists, palms+fingers, upper base chassis.
  extra_geoms: list[tuple[str, dict[str, str]]] = [
    (
      "head_pitch_Link",
      {
        "name": "head_collision",
        "class": "collision_capsule",
        "pos": "0.010 0.0 -0.030",
        "size": "0.085 0.065",
      },
    ),
    (
      "wrist2_left_link",
      {
        "name": "wrist2_left_link_collision",
        "class": "collision_capsule",
        "pos": "0.032 -0.038 -0.002",
        "size": "0.044 0.034",
        "quat": "0.707107 0 0.707107 0",
      },
    ),
    (
      "wrist2_right_link",
      {
        "name": "wrist2_right_link_collision",
        "class": "collision_capsule",
        "pos": "0.032 0.038 -0.002",
        "size": "0.044 0.034",
        "quat": "0.707107 0 0.707107 0",
      },
    ),
    (
      "wrist3_left_link",
      {
        "name": "hand_palm_left_collision",
        "class": "collision_capsule",
        "pos": "0.118 0.0 -0.038",
        "size": "0.044 0.060",
        "quat": "0.707107 0 0.707107 0",
      },
    ),
    (
      "wrist3_right_link",
      {
        "name": "hand_palm_right_collision",
        "class": "collision_capsule",
        "pos": "0.118 0.0 -0.038",
        "size": "0.044 0.060",
        "quat": "0.707107 0 0.707107 0",
      },
    ),
    (
      "robot",
      {
        "name": "base_upper_collision",
        "class": "collision_box",
        "pos": "0.0 0.0 0.165",
        "size": "0.365 0.250 0.105",
        "contype": "0",
        "conaffinity": "0",
      },
    ),
  ]
  for bname, attrs in extra_geoms:
    body_el = body_by_name[bname]
    gname = attrs["name"]
    existing = body_el.find(f"./geom[@name='{gname}']")
    if existing is not None:
      for k, v in attrs.items():
        existing.set(k, v)
    else:
      body_el.append(ET.Element("geom", attrs))

  # 6b. Add explicit MuJoCo <contact><pair> self-collision constraints so physics
  # strictly prevents arm-arm, arm-chest, arm-head, arm-waist, and arm-leg clipping.
  from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
    HANDV2_SELF_COLLISION_PAIRS,
  )

  contact = root.find("contact")
  if contact is not None:
    root.remove(contact)
  contact = ET.SubElement(root, "contact")
  for g1, g2 in HANDV2_SELF_COLLISION_PAIRS:
    ET.SubElement(
      contact,
      "pair",
      {
        "geom1": g1,
        "geom2": g2,
        "solref": "0.010 1.0",
        "solimp": "0.95 0.99 0.001",
        "margin": "0.005",
        "friction": "0.2 0.2 0.01",
      },
    )

  # 7. Normalize IMU sensors for mjlab compatibility.
  sensor = root.find("sensor")
  if sensor is not None:
    root.remove(sensor)
  sensor = ET.SubElement(root, "sensor")
  ET.SubElement(
    sensor, "framequat", {"name": "imu_quat", "objtype": "site", "objname": "imu"}
  )
  ET.SubElement(sensor, "gyro", {"name": "imu_ang_vel", "site": "imu"})
  ET.SubElement(sensor, "velocimeter", {"name": "imu_lin_vel", "site": "imu"})
  ET.SubElement(sensor, "accelerometer", {"name": "imu_lin_acc", "site": "imu"})

  # Collect joint limits for standalone scene actuators.
  joint_ranges: dict[str, tuple[float, float]] = {}
  for j in robot_body.iter("joint"):
    jname = j.get("name")
    jrange = j.get("range")
    if jname and jrange:
      lo, hi = (float(x) for x in jrange.split())
      joint_ranges[jname] = (lo, hi)

  ET.indent(root, space="  ")
  ET.ElementTree(root).write(
    OUT_MJLAB_XML, encoding="utf-8", xml_declaration=True
  )
  with OUT_MJLAB_XML.open("a", encoding="utf-8") as f:
    f.write("\n")

  return joint_ranges


def build_standalone_scene_xml(joint_ranges: dict[str, tuple[float, float]]) -> None:
  """Generate studio scene XML including gensong_handv2_mjlab.xml + PD actuators."""
  scene = ET.Element("mujoco", {"model": "gensong_handv2_standalone_scene"})
  ET.SubElement(scene, "include", {"file": OUT_MJLAB_XML.name})

  visual = ET.SubElement(scene, "visual")
  ET.SubElement(
    visual,
    "headlight",
    {"diffuse": "0.65 0.65 0.65", "ambient": "0.35 0.35 0.35", "specular": "0.1 0.1 0.1"},
  )
  ET.SubElement(visual, "rgba", {"haze": "0.15 0.25 0.35 1"})
  ET.SubElement(visual, "global", {"azimuth": "155", "elevation": "-18", "offwidth": "1280", "offheight": "720"})

  asset = ET.SubElement(scene, "asset")
  ET.SubElement(
    asset,
    "texture",
    {
      "type": "skybox",
      "builtin": "gradient",
      "rgb1": "0.35 0.52 0.72",
      "rgb2": "0.08 0.10 0.14",
      "width": "512",
      "height": "3072",
    },
  )
  ET.SubElement(
    asset,
    "texture",
    {
      "type": "2d",
      "name": "groundplane",
      "builtin": "checker",
      "mark": "edge",
      "rgb1": "0.24 0.31 0.40",
      "rgb2": "0.17 0.23 0.31",
      "markrgb": "0.8 0.8 0.8",
      "width": "300",
      "height": "300",
    },
  )
  ET.SubElement(
    asset,
    "material",
    {
      "name": "groundplane",
      "texture": "groundplane",
      "texuniform": "true",
      "texrepeat": "4 4",
      "reflectance": "0.15",
    },
  )

  worldbody = ET.SubElement(scene, "worldbody")
  ET.SubElement(
    worldbody,
    "light",
    {"pos": "2.0 -1.5 3.5", "dir": "-0.5 0.3 -1.0", "directional": "true"},
  )
  ET.SubElement(
    worldbody,
    "geom",
    {
      "name": "floor",
      "type": "plane",
      "size": "0 0 0.05",
      "material": "groundplane",
      "contype": "1",
      "conaffinity": "2",
      "friction": "1.0 0.005 0.0001",
    },
  )
  # Front studio camera facing the robot (great for mirror imitation demos).
  ET.SubElement(
    worldbody,
    "camera",
    {
      "name": "front_view",
      "pos": "2.15 0.0 1.25",
      "xyaxes": "0 1 0 -0.10 0 0.995",
      "fovy": "46",
    },
  )
  ET.SubElement(
    worldbody,
    "camera",
    {
      "name": "three_quarter_view",
      "pos": "1.85 -1.15 1.35",
      "xyaxes": "0.52 0.85 0 -0.14 0.08 0.986",
      "fovy": "48",
    },
  )

  actuator = ET.SubElement(scene, "actuator")
  for jname, kind, kp, kv, effort in STANDALONE_ACTUATORS:
    if kind == "velocity":
      ET.SubElement(
        actuator,
        "velocity",
        {
          "name": f"{jname}_act",
          "joint": jname,
          "kv": f"{kv:g}",
          "forcelimited": "true",
          "forcerange": f"{-effort:g} {effort:g}",
          "ctrllimited": "true",
          "ctrlrange": "-20 20",
        },
      )
    else:
      attrs = {
        "name": f"{jname}_act",
        "joint": jname,
        "kp": f"{kp:g}",
        "kv": f"{kv:g}",
        "forcelimited": "true",
        "forcerange": f"{-effort:g} {effort:g}",
      }
      if jname in joint_ranges:
        lo, hi = joint_ranges[jname]
        attrs["ctrllimited"] = "true"
        attrs["ctrlrange"] = f"{lo:g} {hi:g}"
      ET.SubElement(actuator, "position", attrs)

  ET.indent(scene, space="  ")
  ET.ElementTree(scene).write(
    OUT_SCENE_XML, encoding="utf-8", xml_declaration=True
  )
  with OUT_SCENE_XML.open("a", encoding="utf-8") as f:
    f.write("\n")


def main() -> None:
  joint_ranges = build_mjlab_xml()
  build_standalone_scene_xml(joint_ranges)
  print(f"Wrote {OUT_MJLAB_XML}")
  print(f"Wrote {OUT_SCENE_XML}")


if __name__ == "__main__":
  main()
