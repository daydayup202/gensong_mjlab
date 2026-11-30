#!/usr/bin/env python3
"""Create a v2 control-ready MJCF from the v2 URDF handboard definitions.

The existing robot MJCF is used as the control template so its motor mapping,
joint hierarchy, sensors and collision proxies remain identical. The fixed
handboard transforms, mesh names and inertias are sourced from the v2 URDF.
"""
from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
MJCF = PACKAGE / "mjcf"
URDF = PACKAGE / "urdf/gensong_wheel_v2.urdf"
BASE_LATERAL_FRICTION_LOSS_N = 250


def _rpy_x_quat(roll: float) -> str:
    return f"{math.cos(roll / 2):.8f} {math.sin(roll / 2):.8f} 0 0"


def _add_tool_contents(body: ET.Element, urdf_link: ET.Element, side: str, visual_mode: bool) -> None:
    for child in list(body):
        if child.tag in {"inertial", "geom", "site"}:
            body.remove(child)

    inertial = urdf_link.find("./inertial")
    origin = inertial.find("./origin")
    mass = inertial.find("./mass")
    inertia = inertial.find("./inertia")
    ixx, iyy, izz = inertia.attrib["ixx"], inertia.attrib["iyy"], inertia.attrib["izz"]
    ixy, ixz, iyz = inertia.attrib["ixy"], inertia.attrib["ixz"], inertia.attrib["iyz"]
    physical_inertial = ET.Element("inertial", {
        "pos": origin.attrib["xyz"],
        "mass": mass.attrib["value"],
        "fullinertia": f"{ixx} {iyy} {izz} {ixy} {ixz} {iyz}",
    })
    body.insert(0, physical_inertial)

    mesh_name = f"{side}_handboard_v1"
    mesh_geom_class = "visual_mesh" if visual_mode else "visual"
    collision_class = None if visual_mode else "collision"
    body.append(ET.Element("geom", {
        "name": f"{mesh_name}_visual", "type": "mesh", "mesh": mesh_name,
        "class": mesh_geom_class, "rgba": "0.90 0.90 0.92 1", "contype": "0", "conaffinity": "0",
    }))
    collision_attributes = {
        "name": f"{mesh_name}_mesh_collision", "type": "mesh", "mesh": mesh_name,
        "contype": "0", "conaffinity": "0", "group": "5", "rgba": "0 1 0 0.12",
    }
    if collision_class is not None:
        collision_attributes["class"] = collision_class
    body.append(ET.Element("geom", collision_attributes))

    # The STL contains the suction cup at local x=-12 mm and z=-93 mm.
    # Its 52 mm diameter and 26 mm projection follow the supplied CAD drawing.
    # The local -Z face points into the box after the selected wrist rolls 90 deg.
    side_sign = 1.0 if side == "left" else -1.0
    body.append(ET.Element("geom", {
        "name": f"suction_{side}_collision", "type": "cylinder", "pos": "-0.012 0 -0.080",
        "quat": "1 0 0 0", "size": "0.026 0.013", "contype": "4", "conaffinity": "1", "group": "5",
        "friction": "1.4 0.1 0.01", "condim": "3", "margin": "0.001",
        "solref": "0.001 1", "solimp": "0.98 0.995 0.001", "rgba": "0.95 0.83 0.10 1",
    }))
    body.append(ET.Element("site", {
        "name": f"suction_{side}_site", "pos": "-0.012 0 -0.093", "quat": "0 1 0 0", "size": "0.007",
        "rgba": "1 0.85 0 1",
    }))

    # CAD's 87 mm side span gives a 43.5 mm half-width from tool0 to the
    # handboard side face. Place the synthetic clamp pad on that STL boundary.
    body.append(ET.Element("geom", {
        "name": f"{side}_flat_pad_collision", "type": "box",
        "pos": f"0 {side_sign * 0.0395:.4f} 0.026", "size": "0.045 0.004 0.035",
        "contype": "4", "conaffinity": "1", "group": "5", "friction": "1.8 0.1 0.01",
        # Keep the physical margin small: a larger margin makes the pad hit
        # the table during the suction-side grasp approach.
        "condim": "3", "margin": "0.001", "rgba": "0.08 0.75 0.25 0.75",
    }))

    # The STL's lower flange protrudes 24 mm past the 87 mm side span.
    # Model it as a horizontal shelf: local Y is the thin vertical axis after
    # the +/-90 degree handboard rotation, while local Z spans the 24 mm
    # underlap from the box side face toward its center. Keep its top aligned
    # with the tray site at 43.5 mm below tool0.
    tray_y = -side_sign * 0.0445
    body.append(ET.Element("geom", {
        "name": f"{side}_tray_support_collision", "type": "box",
        "pos": f"0 {tray_y:.4f} -0.053", "size": "0.055 0.001 0.012",
        "contype": "4", "conaffinity": "1", "group": "5", "friction": "2.2 0.1 0.01",
        "condim": "3", "margin": "0.001", "rgba": "0.12 0.48 0.96 0.75",
    }))
    body.append(ET.Element("site", {
        # Align the tray's inner edge with the 43.5 mm side face. The CAD lip
        # extends another 24 mm inward under the box.
        "name": f"tray_{side}_site", "pos": f"0 {-side_sign * 0.0435:.4f} -0.065",
        "size": "0.009", "rgba": "0.1 0.35 1 1",
    }))

    body.append(ET.Element("site", {
        "name": f"{side}_tool0", "pos": "0 0 0", "size": "0.009", "type": "sphere",
        "rgba": "1 1 1 1",
    }))
    for name, end, color in (("x", "0.080 0 0", "1 0 0 1"),
                             ("y", "0 0.080 0", "0 1 0 1"),
                             ("z", "0 0 0.080", "0 0.4 1 1")):
        body.append(ET.Element("site", {
            "name": f"{side}_tool0_axis_{name}", "type": "capsule",
            "fromto": f"0 0 0 {end}", "size": "0.0025", "rgba": color,
        }))
    for name, end, color in (("x", "0.080 0 0", "1 0.05 0.05 1"),
                             ("y", "0 0.080 0", "0.05 1 0.05 1"),
                             ("z", "0 0 0.080", "0.05 0.25 1 1")):
        body.append(ET.Element("geom", {
            "name": f"{side}_tool0_axis_geom_{name}", "type": "capsule",
            "fromto": f"0 0 0 {end}", "size": "0.0035", "rgba": color,
            "contype": "0", "conaffinity": "0", "group": "1", "mass": "0",
        }))


def _remove_wrist_cameras(root: ET.Element) -> None:
    # The current v2 URDF has no wrist-camera links. The legacy MJCF template
    # still contains decorative camera bodies and mesh assets, so drop every
    # wrist-camera element before the generated robot/scene is written.
    for parent in root.iter():
        for child in list(parent):
            name = child.attrib.get("name", "")
            if child.tag in {"body", "mesh", "camera"} and name.startswith("camera_wrist_"):
                parent.remove(child)


def _replace_handboards(root: ET.Element, urdf_root: ET.Element, visual_mode: bool) -> None:
    bodies = {body.attrib.get("name"): body for body in root.findall(".//body")}
    for side in ("left", "right"):
        old = bodies.get(f"handboard_{side}")
        if old is None:
            raise RuntimeError(f"Template MJCF has no handboard_{side} body")
        old.attrib["name"] = f"{side}_handboard_v1"
        old.attrib["pos"] = "0.1 0 -0.04"
        old.attrib["quat"] = _rpy_x_quat(math.pi / 2 if side == "left" else -math.pi / 2)
        link = urdf_root.find(f"./link[@name='{side}_handboard_v1']")
        if link is None:
            raise RuntimeError(f"URDF has no {side}_handboard_v1 link")
        _add_tool_contents(old, link, side, visual_mode)


def _add_mesh_asset(root: ET.Element, name: str, file: str, scale: str | None = None) -> None:
    assets = root.find("./asset")
    if assets is None:
        raise RuntimeError("Template MJCF has no asset section")
    for mesh in list(assets.findall("./mesh")):
        if mesh.attrib.get("name") == name:
            assets.remove(mesh)
    attributes = {"name": name, "file": file}
    if scale:
        attributes["scale"] = scale
    assets.append(ET.Element("mesh", attributes))


def _constrain_diff_drive_lateral_slide(root: ET.Element) -> None:
    base_y = root.find("./worldbody/body[@name='base_link']/joint[@name='base_y']")
    if base_y is None:
        raise RuntimeError("Gensong MJCF has no base_y joint for lateral tire resistance")
    # The differential wheels cannot command body-lateral motion. The free
    # MuJoCo slide therefore needs static tire resistance or hand/box contact
    # can push the chassis sideways as if it had omni wheels.
    base_y.set("frictionloss", str(BASE_LATERAL_FRICTION_LOSS_N))


def _replace_scene_props(root: ET.Element) -> None:
    assets = root.find("./asset")
    world = root.find("./worldbody")
    if assets is None or world is None:
        raise RuntimeError("Template scene is missing asset/worldbody")
    if root.find("./statistic") is None:
        compiler = root.find("./compiler")
        statistic = ET.Element("statistic", {"center": "0.8 0 0.95", "extent": "2.2"})
        insertion_index = list(root).index(compiler) + 1 if compiler is not None else 0
        root.insert(insertion_index, statistic)
    _add_mesh_asset(root, "transport_table", "../table-2000x1000x750.obj", "1 1.152 1")
    _add_mesh_asset(root, "transport_box_visual", "../box-399x298x230.obj")
    for body in list(world.findall("./body")):
        if body.attrib.get("name") in {"transport_box_static_body", "transport_box_body", "adjacent_box_body", "transport_table_body"}:
            world.remove(body)

    # The table mesh's source +Y is height. Its in-plane yaw is reversed by
    # 180 degrees from the previous scene; the legs now reach z=0. Keep the
    # original table edge: moving it outward blocks the tray's insertion path.
    table = ET.Element("body", {
        "name": "transport_table_body", "pos": "0.825 0.2095 0.864",
        "quat": "0.70710678 0 0 -0.70710678",
    })
    table.append(ET.Element("geom", {
        "name": "transport_table_visual", "type": "mesh", "mesh": "transport_table",
        "pos": "0 -0.125 -0.864", "quat": "0.70710678 0.70710678 0 0",
        "contype": "0", "conaffinity": "0", "rgba": "0.28 0.31 0.34 1",
    }))
    table.append(ET.Element("geom", {
        "name": "transport_table_collision", "type": "box",
        "pos": "1 0.375 -0.029", "size": "0.99 0.5 0.029",
        "contype": "1", "conaffinity": "1", "group": "5", "friction": "1.1 0.1 0.01",
        "condim": "3", "margin": "0.001", "rgba": "0.20 0.22 0.24 0.18",
    }))
    world.insert(0, table)

    box = ET.Element("body", {
        # Keep a 151 mm start gap from the fixed blue placement reference so
        # the suction approach cannot wedge the source box into its neighbor.
        "name": "transport_box_body", "pos": "0.8 0 0.979",
    })
    box.append(ET.Element("freejoint", {"name": "transport_box_free"}))
    box.append(ET.Element("inertial", {
        "pos": "0 0 0", "mass": "1.4",
        "fullinertia": "0.026 0.025 0.018 0 0 0",
    }))
    box.append(ET.Element("geom", {
        "name": "transport_box_visual", "type": "mesh", "mesh": "transport_box_visual",
        "quat": "0.70710678 0.70710678 0 0",
        "rgba": "0.78 0.34 0.08 1", "contype": "0", "conaffinity": "0",
    }))
    box.append(ET.Element("geom", {
        "name": "transport_box_collision", "type": "box", "size": "0.149 0.115 0.1995",
        "quat": "0.70710678 0.70710678 0 0",
        "contype": "1", "conaffinity": "1", "group": "5", "friction": "1.2 0.15 0.02",
        "condim": "3", "margin": "0", "solref": "0.003 1",
        "solimp": "0.95 0.99 0.001", "rgba": "0.78 0.34 0.08 0.10",
    }))
    box.append(ET.Element("site", {
        "name": "transport_box_suction_site", "pos": "0 0 0", "size": "0.008",
        "rgba": "1 0.2 0.1 1",
    }))
    # Keep all robot joint qpos addresses first; robot_init_state_param and
    # existing sensor/controller mappings are ordered before scene free bodies.
    world.append(box)

    adjacent = ET.Element("body", {
        "name": "adjacent_box_body", "pos": "0.8 -0.399 0.979",
    })
    # This is the fixed placement reference. Only the transported box gets a
    # free joint; otherwise pulling the touching boxes apart drags the target
    # box away and invalidates the requested placement pose.
    adjacent.append(ET.Element("geom", {
        "name": "adjacent_box_visual", "type": "mesh", "mesh": "transport_box_visual",
        "quat": "0.70710678 0.70710678 0 0",
        "rgba": "0.20 0.48 0.78 1", "contype": "0", "conaffinity": "0",
    }))
    adjacent.append(ET.Element("geom", {
        "name": "adjacent_box_collision", "type": "box", "size": "0.149 0.115 0.1995",
        "quat": "0.70710678 0.70710678 0 0",
        "contype": "1", "conaffinity": "1", "group": "5", "friction": "1.2 0.15 0.02",
        "condim": "3", "margin": "0", "solref": "0.003 1",
        "solimp": "0.95 0.99 0.001", "rgba": "0.20 0.48 0.78 0.10",
    }))
    world.append(adjacent)

    equality = root.find("./equality")
    if equality is None:
        equality = ET.Element("equality")
        root.append(equality)
    for side in ("left", "right"):
        name = f"suction_{side}_weld"
        for old in list(equality):
            if old.attrib.get("name") == name:
                equality.remove(old)
        equality.append(ET.Element("weld", {
            "name": name, "body1": f"{side}_handboard_v1", "body2": "transport_box_body",
            "active": "false", "solref": "0.001 1", "solimp": "0.98 0.995 0.001",
            "torquescale": "0.052",
        }))
        connect_name = f"transport_box_{side}_grasp_connect"
        for old in list(equality):
            if old.attrib.get("name") == connect_name:
                equality.remove(old)
        equality.append(ET.Element("connect", {
            "name": connect_name, "body1": f"{side}_handboard_v1", "body2": "transport_box_body",
            "anchor": "0 0 0", "active": "false", "solref": "0.001 1", "solimp": "0.98 0.995 0.001",
        }))


def _write(root: ET.Element, path: Path) -> None:
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n")


def generate() -> None:
    urdf_root = ET.parse(URDF).getroot()
    robot = ET.parse(MJCF / "gensong_wheel_save.xml").getroot()
    robot.attrib["model"] = "gensong_wheel_v2"
    _constrain_diff_drive_lateral_slide(robot)
    _remove_wrist_cameras(robot)
    _replace_handboards(robot, urdf_root, visual_mode=False)
    assets = robot.find("./asset")
    if assets.find("./material[@name='visualgeom']") is None:
        assets.append(ET.Element("material", {"name": "visualgeom", "rgba": "0.90 0.90 0.92 1"}))
    for side in ("left", "right"):
        _add_mesh_asset(robot, f"{side}_handboard_v1", f"../meshes/{side}_handboard_v1.STL")
    _write(robot, MJCF / "gensong_wheel_v2.xml")

    scene = ET.parse(MJCF / "gensong_wheel_save_scene.xml").getroot()
    scene.attrib["model"] = "gensong_wheel_v2_scene"
    _constrain_diff_drive_lateral_slide(scene)
    _remove_wrist_cameras(scene)
    _replace_handboards(scene, urdf_root, visual_mode=True)
    for side in ("left", "right"):
        _add_mesh_asset(scene, f"{side}_handboard_v1", f"{side}_handboard_v1.STL")
    _replace_scene_props(scene)
    _write(scene, MJCF / "gensong_wheel_v2_scene.xml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    generate()
