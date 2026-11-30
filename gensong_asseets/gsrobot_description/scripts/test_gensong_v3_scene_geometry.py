#!/usr/bin/env python3
"""Regression checks for v3 pallet dimensions and displayed box orientation."""

import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


REPO = Path(__file__).resolve().parents[3]
SCENE = REPO / "gensong_asseets/gensong_wheel_v3/gensong_wheel_v3_scene.xml"
EXPECTED_BOX_EXTENTS = np.array([0.456, 0.554, 0.360])
BOX_TOLERANCE = 0.003


def _named_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise AssertionError(f"MuJoCo object {name!r} was not found")
    return object_id


def _visual_box_names(model):
    names = []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name == "transport_box_visual" or (
            name.startswith(("source_box_", "destination_box_")) and name.endswith("_visual")
        ):
            names.append(name)
    return names


def _mesh_world_extents(model, data, geom_name):
    geom_id = _named_id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    mesh_id = int(model.geom_dataid[geom_id])
    start = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    vertices = model.mesh_vert[start : start + count]
    local_min = vertices.min(axis=0)
    local_max = vertices.max(axis=0)
    local_center = (local_min + local_max) / 2.0
    local_half_extents = (local_max - local_min) / 2.0
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    world_center = data.geom_xpos[geom_id] + rotation @ local_center
    world_half_extents = np.abs(rotation) @ local_half_extents
    return world_center, 2.0 * world_half_extents


class GensongV3SceneGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE))
        cls.data = mujoco.MjData(cls.model)
        mujoco.mj_forward(cls.model, cls.data)

    def test_visual_box_extents_match_collision_extents_for_all_twelve_boxes(self):
        visual_names = _visual_box_names(self.model)
        self.assertEqual(len(visual_names), 12)
        for visual_name in visual_names:
            with self.subTest(box=visual_name):
                _, visual_extents = _mesh_world_extents(self.model, self.data, visual_name)
                body_prefix = visual_name[:-len("_visual")]
                collision_name = (
                    "transport_box_collision" if body_prefix == "transport_box" else f"{body_prefix}_collision"
                )
                collision_id = _named_id(self.model, mujoco.mjtObj.mjOBJ_GEOM, collision_name)
                collision_extents = 2.0 * self.model.geom_size[collision_id]
                np.testing.assert_allclose(
                    visual_extents,
                    EXPECTED_BOX_EXTENTS,
                    atol=BOX_TOLERANCE,
                    err_msg=f"{visual_name} is not oriented like the v3 collision box",
                )
                np.testing.assert_allclose(visual_extents, collision_extents, atol=BOX_TOLERANCE)

    def test_scene_keeps_pallets_and_three_centimeter_horizontal_box_gaps(self):
        scene = ET.parse(SCENE).getroot()
        worldbody = scene.find("./worldbody")
        bodies = {body.attrib["name"]: body for body in worldbody.findall("./body") if "name" in body.attrib}

        source_pallet = bodies["source_pallet_body"]
        destination_pallet = bodies["destination_pallet_body"]
        source_position = np.fromstring(source_pallet.attrib["pos"], sep=" ")
        destination_position = np.fromstring(destination_pallet.attrib["pos"], sep=" ")
        np.testing.assert_allclose(np.abs(destination_position[:2] - source_position[:2]), [0.0, 3.0], atol=1e-6)
        for body, label in ((source_pallet, "source"), (destination_pallet, "destination")):
            deck = next(geom for geom in body.findall("./geom") if geom.attrib.get("name", "").endswith("_deck_collision"))
            position = np.fromstring(body.attrib["pos"], sep=" ")
            deck_position = np.fromstring(deck.attrib.get("pos", "0 0 0"), sep=" ")
            deck_half_size = np.fromstring(deck.attrib["size"], sep=" ")
            self.assertAlmostEqual(position[2] + deck_position[2] + deck_half_size[2], 0.163, places=6, msg=label)

        source_boxes = [
            body for body in bodies.values()
            if body.attrib["name"] == "transport_box_body" or body.attrib["name"].startswith("source_box_")
        ]
        destination_boxes = [body for body in bodies.values() if body.attrib["name"].startswith("destination_box_")]
        self.assertEqual(len(source_boxes), 8)
        self.assertEqual(len(destination_boxes), 4)

        for boxes, label in ((source_boxes, "source"), (destination_boxes, "destination")):
            centers = np.array([np.fromstring(body.attrib["pos"], sep=" ") for body in boxes])
            x_levels = np.unique(np.round(centers[:, 0], 6))
            y_levels = np.unique(np.round(centers[:, 1], 6))
            z_levels = np.unique(np.round(centers[:, 2], 6))
            self.assertEqual(len(x_levels), 2, msg=label)
            self.assertEqual(len(y_levels), 2, msg=label)
            self.assertAlmostEqual(float(np.diff(x_levels)[0]), 0.456 + 0.030, places=6, msg=label)
            self.assertAlmostEqual(float(np.diff(y_levels)[0]), 0.554 + 0.030, places=6, msg=label)
            if label == "source":
                self.assertEqual(len(z_levels), 2)
                self.assertAlmostEqual(float(np.diff(z_levels)[0]), 0.360 + 0.020, places=6, msg=label)
            else:
                self.assertEqual(len(z_levels), 1)


if __name__ == "__main__":
    unittest.main()
