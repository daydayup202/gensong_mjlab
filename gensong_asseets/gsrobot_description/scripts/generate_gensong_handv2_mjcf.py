#!/usr/bin/env python3
"""Generate the handv2 MuJoCo robot model and simulation scene.

The existing hybrid mobile model supplies the Gensong chassis, arms, and
coupled fingers. This generator binds those assets to the handv2 URDF and adds
its two-axis head, palm task sites, and position actuators.
"""
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = ROOT / "urdf" / "gensong_handv2.urdf"
MJCF_DIR = ROOT / "mjcf"
TEMPLATE_PATH = MJCF_DIR / "hybridMobileRobot.xml"


def _float_vector(value, default="0 0 0"):
    return " ".join(str(float(component)) for component in (value or default).split())


def _origin_attributes(origin):
    if origin is None:
        return {}
    attrs = {}
    if origin.get("xyz"):
        attrs["pos"] = _float_vector(origin.get("xyz"))
    if origin.get("rpy") and any(float(v) != 0.0 for v in origin.get("rpy").split()):
        attrs["euler"] = _float_vector(origin.get("rpy"))
    return attrs


def _add_link_inertial(body, link):
    inertial = link.find("inertial")
    if inertial is None:
        return
    mass = inertial.find("mass")
    inertia = inertial.find("inertia")
    attrs = _origin_attributes(inertial.find("origin"))
    if mass is not None:
        attrs["mass"] = mass.get("value")
    if inertia is not None:
        attrs["fullinertia"] = " ".join(
            inertia.get(axis, "0") for axis in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
    if "mass" in attrs and "fullinertia" in attrs:
        body.append(ET.Element("inertial", attrs))


def _add_link_visual(body, link, mesh_name, color="0.82 0.82 0.84 1"):
    visual = link.find("visual")
    if visual is None:
        return
    mesh = visual.find("./geometry/mesh")
    if mesh is None:
        return
    rgba = visual.find("material/color")
    if rgba is not None:
        color = rgba.get("rgba", color)
    attrs = _origin_attributes(visual.find("origin"))
    attrs.update({"type": "mesh", "mesh": mesh_name, "rgba": color,
                  "class": "visual_mesh", "density": "0"})
    body.append(ET.Element("geom", attrs))


def _add_head_chain(root, urdf_root):
    links = {link.get("name"): link for link in urdf_root.findall("link")}
    joints = {joint.get("name"): joint for joint in urdf_root.findall("joint")}
    assets = root.find("asset")
    for link_name in ("head_yaw_Link", "head_pitch_Link", "camera_head_opposite_Link"):
        link = links[link_name]
        mesh = link.find("./visual/geometry/mesh")
        if mesh is None:
            continue
        filename = Path(mesh.get("filename")).name
        if assets.find(f"./mesh[@name='{link_name}']") is None:
            assets.append(ET.Element("mesh", {"name": link_name, "file": filename}))

    chest = next(body for body in root.findall(".//body")
                 if body.get("name") == "chest_link")
    head_yaw = joints["head_yaw_joint"]
    head_yaw_link = links["head_yaw_Link"]
    yaw_body = ET.Element("body", {
        "name": "head_yaw_Link",
        **_origin_attributes(head_yaw.find("origin")),
    })
    _add_link_inertial(yaw_body, head_yaw_link)
    yaw_limit = head_yaw.find("limit")
    yaw_axis = head_yaw.find("axis")
    yaw_body.append(ET.Element("joint", {
        "class": "hand_joint", "name": "head_yaw_joint", "pos": "0 0 0",
        "axis": yaw_axis.get("xyz"),
        "range": f"{yaw_limit.get('lower')} {yaw_limit.get('upper')}",
        "actuatorfrcrange": "-5 5",
    }))
    _add_link_visual(yaw_body, head_yaw_link, "head_yaw_Link")

    head_pitch = joints["head_pitch_joint"]
    head_pitch_link = links["head_pitch_Link"]
    pitch_body = ET.SubElement(yaw_body, "body", {
        "name": "head_pitch_Link",
        **_origin_attributes(head_pitch.find("origin")),
    })
    _add_link_inertial(pitch_body, head_pitch_link)
    pitch_limit = head_pitch.find("limit")
    pitch_axis = head_pitch.find("axis")
    pitch_body.append(ET.Element("joint", {
        "class": "hand_joint", "name": "head_pitch_joint", "pos": "0 0 0",
        "axis": pitch_axis.get("xyz"),
        "range": f"{pitch_limit.get('lower')} {pitch_limit.get('upper')}",
        "actuatorfrcrange": "-5 5",
    }))
    _add_link_visual(pitch_body, head_pitch_link, "head_pitch_Link")

    camera_joint = joints["camera_head_joint"]
    camera_link = links["camera_head_opposite_Link"]
    camera_body = ET.SubElement(pitch_body, "body", {
        "name": "camera_head_opposite_Link",
        **_origin_attributes(camera_joint.find("origin")),
    })
    _add_link_inertial(camera_body, camera_link)
    _add_link_visual(camera_body, camera_link, "camera_head_opposite_Link")

    left_arm = next(body for body in chest.findall("body")
                    if body.get("name") == "arm1_left_link")
    chest.insert(list(chest).index(left_arm), yaw_body)


def _add_palm_sites(root):
    for body_name, site_name, quat in (
            ("wrist3_left_link", "hand_base_link", "0.5 -0.5 0.5 -0.5"),
            ("wrist3_right_link", "hand_base_right_link", "0.5 0.5 0.5 0.5")):
        body = next(body for body in root.findall(".//body")
                    if body.get("name") == body_name)
        if any(site.get("name") == site_name for site in body.findall("site")):
            continue
        body.append(ET.Element("site", {
            "name": site_name, "pos": "0.046 0 -0.04", "quat": quat,
            "size": "0.006", "rgba": "1 1 1 0.6",
        }))


def _normalize_actuator_names(root):
    actuators = root.find("actuator")
    for actuator in list(actuators):
        joint_name = actuator.get("joint")
        if joint_name:
            actuator.set("name", f"{joint_name}_motor")
    actuators.append(ET.Element("motor", {
        "name": "head_yaw_joint_motor", "joint": "head_yaw_joint",
        "ctrllimited": "true", "ctrlrange": "-5 5", "gear": "1",
    }))
    actuators.append(ET.Element("motor", {
        "name": "head_pitch_joint_motor", "joint": "head_pitch_joint",
        "ctrllimited": "true", "ctrlrange": "-5 5", "gear": "1",
    }))


def generate():
    urdf_root = ET.parse(URDF_PATH).getroot()
    for name in ("gensong_handv2", "gensong_handv2_scene"):
        root = ET.parse(TEMPLATE_PATH).getroot()
        root.set("model", name)
        _add_head_chain(root, urdf_root)
        _add_palm_sites(root)
        _normalize_actuator_names(root)
        ET.indent(root, space="  ")
        output = MJCF_DIR / f"{name}.xml"
        ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
        with output.open("a", encoding="utf-8") as stream:
            stream.write("\n")


if __name__ == "__main__":
    generate()
