import importlib.util
import csv
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import mujoco


PACKAGE = Path(__file__).parents[1]
SCRIPT = PACKAGE / "scripts/record_gensong_box_transport.py"
SCENE = PACKAGE / "mjcf/gensong_wheel_v2_scene.xml"
SPEC = importlib.util.spec_from_file_location("record_gensong_box_transport", SCRIPT)
REPLAY = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(REPLAY)


class IkReplayExportTest(unittest.TestCase):
    def test_reference_endpoints_and_neighbor_match_live_scene(self):
        scene = ET.parse(SCENE).getroot()
        source = scene.find(".//body[@name='transport_box_body']")
        neighbor = scene.find(".//body[@name='adjacent_box_body']")
        self.assertIsNotNone(source)
        self.assertIsNotNone(neighbor)

        source_xyz = np.asarray([float(x) for x in source.attrib["pos"].split()])
        neighbor_xyz = np.asarray([float(x) for x in neighbor.attrib["pos"].split()])
        np.testing.assert_allclose(source_xyz, REPLAY.BOX_START, atol=1e-7)
        np.testing.assert_allclose(neighbor_xyz, REPLAY.ADJACENT_BOX_START, atol=1e-7)

        gap = abs(float(REPLAY.BOX_GOAL[1] - neighbor_xyz[1])) - 2.0 * float(REPLAY.BOX_HALF[1])
        self.assertAlmostEqual(gap, 0.0, places=3)

        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertTrue(REPLAY.adjacent_box_table_supported(model, data))

    def test_joint_replay_export_contains_robot_box_state_and_suction_events(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        data.qpos[:] = model.qpos0
        q0 = data.qpos.copy()
        q1 = q0.copy()
        box_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "transport_box_free")
        box_adr = model.jnt_qposadr[box_joint]
        q1[box_adr + 1] += 0.12
        base_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_y")
        q1[model.jnt_qposadr[base_joint]] += 0.10

        frames = [
            {"qpos": q0, "time_sec": 0.0, "segment_id": 0, "event": 0, "suction": False,
             "required_table_clearance_m": 0.030},
            {"qpos": q1, "time_sec": 1.0, "segment_id": 1, "event": 1, "suction": True,
             "required_table_clearance_m": 0.015},
        ]
        rows = REPLAY.trajectory_rows(model, frames)

        self.assertEqual(len(rows), 2)
        self.assertEqual(len(rows[0]), 34)
        self.assertAlmostEqual(rows[0][-1], 0.030)
        self.assertAlmostEqual(rows[1][-1], 0.015)
        self.assertEqual(rows[1][1], 1.0)  # suction_on event
        self.assertEqual(rows[1][2], 1.0)  # suction state
        self.assertAlmostEqual(rows[1][27], q1[box_adr + 1])
        self.assertAlmostEqual(rows[1][4 + 5 + 14 + 1], q1[model.jnt_qposadr[base_joint]])

    def test_recorded_replay_marks_the_airborne_carry_hold_pose(self):
        trajectory = PACKAGE / "mjcf/trajectory_review_v9/robot_joint_trajectory.csv"
        with trajectory.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))

        checkpoints = [row for row in rows if int(float(row["event"])) == 3]
        self.assertEqual(len(checkpoints), 1, "replay must identify its airborne hold checkpoint")
        source_z = float(rows[0]["box_z"])
        self.assertGreater(float(checkpoints[0]["box_z"]), source_z + 0.1)
        self.assertLess(float(checkpoints[0]["time_sec"]), float(rows[-1]["time_sec"]))

    def test_recorded_replay_exports_the_clearance_required_by_each_segment(self):
        trajectory = PACKAGE / "mjcf/trajectory_review_v9/robot_joint_trajectory.csv"
        with trajectory.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            self.assertIn("required_table_clearance_m", reader.fieldnames)
            rows = list(reader)

        close_approach = [row for row in rows if int(float(row["segment_id"])) == 54]
        clamp_approach = [row for row in rows if int(float(row["segment_id"])) in (57, 59)]
        lift = [row for row in rows if int(float(row["segment_id"])) == 61]
        self.assertTrue(close_approach)
        self.assertTrue(clamp_approach)
        self.assertTrue(lift)
        self.assertTrue(all(float(row["required_table_clearance_m"]) == 0.020
                            for row in close_approach))
        self.assertTrue(all(float(row["required_table_clearance_m"]) == 0.005
                            for row in clamp_approach))
        self.assertTrue(all(float(row["required_table_clearance_m"]) == 0.005
                            for row in lift))

    def test_export_rejects_non_monotonic_timestamps(self):
        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        frames = [
            {"qpos": model.qpos0.copy(), "time_sec": 1.0, "segment_id": 0, "event": 0, "suction": False},
            {"qpos": model.qpos0.copy(), "time_sec": 0.5, "segment_id": 1, "event": 0, "suction": False},
        ]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            REPLAY.trajectory_rows(model, frames)


if __name__ == "__main__":
    unittest.main()
