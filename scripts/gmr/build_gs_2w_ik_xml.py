#!/usr/bin/env python3
"""Build a clean 2W-locked MuJoCo XML for GMR IK from canonical gs.xml.

Freezes wheel_1, leg_5, and wheel_2 joints at 0.0 rad (2W skating/balance mode)
and adds zero-mass virtual tracking bodies (left_hand_ik, right_hand_ik) at the
true wrist/palm center (-0.125 m along arm_5) so GMR IK solves the exact 21
non-wheel articulated DoFs without spinning wheels or flapping auxiliary legs.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_GS_XML = (
    REPO_ROOT
    / "src"
    / "mjlab"
    / "asset_zoo"
    / "robots"
    / "gensong_gs"
    / "xmls"
    / "gs.xml"
)
OUT_IK_XML = Path(__file__).resolve().parent / "assets" / "gs_2w_ik.xml"

FROZEN_2W_JOINTS = {
    "joint_left_wheel_1",
    "joint_right_wheel_1",
    "joint_left_leg_5",
    "joint_right_leg_5",
    "joint_left_wheel_2",
    "joint_right_wheel_2",
}

VIRTUAL_HAND_OFFSETS = {
    "left_arm_5": ("left_hand_ik", "0 0 -0.125"),
    "right_arm_5": ("right_hand_ik", "0 0 -0.125"),
}


def build_ik_xml(src_xml: Path = SRC_GS_XML, out_xml: Path = OUT_IK_XML) -> Path:
    tree = ET.parse(src_xml)
    root = tree.getroot()

    # Point meshdir to canonical gs.xml meshes via relative path.
    compiler = root.find("compiler")
    assert compiler is not None, "gs.xml missing <compiler> element"
    meshes_abs = (src_xml.parent / "meshes").resolve()
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    rel_meshdir = os.path.relpath(meshes_abs, out_xml.parent.resolve())
    compiler.set("meshdir", rel_meshdir.replace("\\", "/") + "/")

    # Add a clean floor & skybox for offscreen comparison rendering.
    asset = root.find("asset")
    if asset is not None and asset.find("texture[@name='grid_tex']") is None:
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "grid_tex",
                "type": "2d",
                "builtin": "checker",
                "rgb1": "0.93 0.95 0.98",
                "rgb2": "0.82 0.86 0.91",
                "width": "512",
                "height": "512",
            },
        )
        ET.SubElement(
            asset,
            "material",
            {
                "name": "floor_mat",
                "texture": "grid_tex",
                "texrepeat": "20 20",
                "reflectance": "0.0",
            },
        )
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "sky_tex",
                "type": "skybox",
                "builtin": "gradient",
                "rgb1": "0.95 0.97 1.0",
                "rgb2": "0.75 0.83 0.92",
                "width": "256",
                "height": "256",
            },
        )

    worldbody = root.find("worldbody")
    assert worldbody is not None
    light = ET.Element(
        "light",
        {
            "name": "top_light",
            "pos": "0 0 4.5",
            "dir": "0 0 -1",
            "diffuse": "0.85 0.85 0.85",
            "specular": "0.25 0.25 0.25",
            "directional": "true",
            "castshadow": "false",
        },
    )
    floor = ET.Element(
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "size": "40 40 0.1",
            "material": "floor_mat",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    worldbody.insert(0, floor)
    worldbody.insert(0, light)

    # Remove frozen 2W wheel / leg_5 joints and attach virtual hand IK bodies.
    removed: list[str] = []
    added: list[str] = []
    for body in root.iter("body"):
        for j in list(body.findall("joint")):
            jname = j.get("name", "")
            if jname in FROZEN_2W_JOINTS:
                body.remove(j)
                removed.append(jname)
        bname = body.get("name", "")
        if bname in VIRTUAL_HAND_OFFSETS:
            child_name, child_pos = VIRTUAL_HAND_OFFSETS[bname]
            if body.find(f"body[@name='{child_name}']") is None:
                vbody = ET.SubElement(
                    body, "body", {"name": child_name, "pos": child_pos}
                )
                ET.SubElement(
                    vbody,
                    "inertial",
                    {"pos": "0 0 0", "mass": "0.001", "diaginertia": "1e-6 1e-6 1e-6"},
                )
                added.append(child_name)

    if root.find("visual") is None:
        vis = ET.SubElement(root, "visual")
        ET.SubElement(vis, "global", {"offwidth": "1280", "offheight": "960"})
        ET.SubElement(vis, "quality", {"shadowsize": "2048"})

    ET.indent(tree, space="  ")
    tree.write(out_xml, encoding="utf-8", xml_declaration=False)
    print(f"Wrote {out_xml}")
    print(f"  Frozen joints removed ({len(removed)}): {removed}")
    print(f"  Virtual IK bodies added ({len(added)}): {added}")
    return out_xml


if __name__ == "__main__":
    out = build_ik_xml()
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(out))
    print(f"MuJoCo verify OK: nq={m.nq}, nv={m.nv}, nbody={m.nbody}, njnt={m.njnt}")
    jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
    print("  Active IK joints:", jnames)
