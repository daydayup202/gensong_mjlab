import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).parents[1]
URDF = ROOT / "urdf/gensong_wheel_save.urdf"
ROS1_PACKAGE = ROOT.parents[1] / "src/gsrobot_description"


class ManipulationModelContractTest(unittest.TestCase):
    def test_live_verifier_waits_for_fresh_clearance_before_starting_transport(self):
        verifier = (ROOT / "scripts/verify_gensong_live_transport.py").read_text()
        readiness_gate = verifier[verifier.index("while not initial_data_ready():"):
                                  verifier.index("initial=status()")]
        self.assertIn("latest['clearance'] is not None", verifier)
        self.assertIn("math.isfinite(latest['clearance'])", verifier)
        self.assertIn("initial_data_ready()", readiness_gate)

    def test_mujoco_clearance_watchdog_has_bounded_startup_grace(self):
        planner_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp"
        planner = planner_path.read_text()
        safety = planner[planner.index("void evaluateMujocoSafetyUnlocked"):
                         planner.index("void tableClearanceCallback")]
        launch = (ROOT.parents[1] / "src/humanoid-control/humanoid_controllers/launch/load_gensong_mujoco_sim.launch").read_text()
        self.assertIn("mujocoSafetyActiveStartTime_", safety)
        self.assertIn("tableClearanceStartupGraceSec_", safety)
        self.assertIn('name="table_clearance_startup_grace_sec" default="1.0"', launch)

    def test_cartesian_waypoints_keep_wbc_arm_control_external(self):
        planner_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp"
        planner = planner_path.read_text()
        waypoint_control = planner[planner.index("void publishWaypointUnlocked"):
                                   planner.index("void publishWaypointCommandUnlocked")]
        self.assertIn("setWbcArmControlModeUnlocked(2)", waypoint_control)
        self.assertNotIn("setWbcArmControlModeUnlocked(1)", waypoint_control)

    def test_cartesian_waypoint_waits_for_fresh_mode_feedback(self):
        planner_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp"
        planner = planner_path.read_text()
        await_mode_start = planner.index("if (commandAwaitingEeMode_)")
        await_mode = planner[await_mode_start:
                             planner.index("// Move to high clearance first", await_mode_start)]
        self.assertIn("hasConstraintUsage_", await_mode)
        self.assertIn("modeSwitchHoldSec_", await_mode)

    def test_measured_suction_and_pad_support_anchors_the_carry_handoff(self):
        planner_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp"
        planner = planner_path.read_text()
        normalized_planner = " ".join(planner.split())
        self.assertIn("isGensongSuctionPadCarrySupportValid(", planner)
        self.assertIn("suctionAttached_", planner)
        self.assertIn("oppositeFlatPadContact_", planner)
        self.assertIn("supportHandoffAnchoredFromMeasuredPads", planner)
        self.assertIn("DualPose anchoredTools = measuredEndEffectorPoses", planner)
        self.assertIn("makeGensongSupportHandoffCompressedPadPose(", planner)
        self.assertIn("execution_.waypoints[execution_.targetIndex] = anchoredTools", planner)
        self.assertIn("isGensongSuctionPadCarrySupportValid(true, suctionAttached_, oppositeFlatPadContact_, boxTableContact_, false)", normalized_planner)
        self.assertIn("useSimulatorBoxFeedback_, suctionAttached_, oppositeFlatPadContact_, boxTableContact_, false)", normalized_planner)

    def test_opposite_flat_pad_rotates_at_clamp_clearance_height(self):
        planner_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp"
        planner = " ".join(planner_path.read_text().split())
        self.assertIn(
            "supportEntry[supportArm].position.z() = std::max( current[supportArm].position.z(), oppositeClamp.position.z() + 0.12);",
            planner,
            "keep the rotating flat pad well above the table while its wrist catches up",
        )

    def test_support_hand_must_settle_high_before_flat_pad_rotation(self):
        planner_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp"
        planner = " ".join(planner_path.read_text().split())
        self.assertIn("const std::size_t supportEntryIndex = waypoints.size();", planner)
        self.assertIn("execution_.supportEntryIndex = supportEntryIndex;", planner)
        self.assertIn("execution_.supportEntryRotatedIndex = supportEntryRotatedIndex;", planner)
        self.assertIn(
            "execution_.targetIndex == execution_.supportEntryIndex || execution_.targetIndex == execution_.supportEntryRotatedIndex",
            planner,
        )

    def test_flat_pad_approach_rebases_to_the_box_pose_after_suction_pull(self):
        planner_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp"
        planner = " ".join(planner_path.read_text().split())
        self.assertIn("rebaseGensongPoseFromMeasuredBoxPose(", planner)
        self.assertIn("execution_.supportAlignYIndex = supportAlignYIndex;", planner)
        self.assertIn("execution_.supportApproachIndex = supportApproachIndex;", planner)
        self.assertIn("execution_.supportClampIndex = supportClampIndex;", planner)
        self.assertIn("execution_.supportPreInsertOffsetInBox", planner)
        self.assertIn("latestMujocoBoxPoseWorld_", planner)
        self.assertIn("rebaseGensongSupportWaypointsFromMeasuredBoxUnlocked(nextIndex, now);", planner)
        self.assertIn("const bool enteringMeasuredBoxSupportApproach", planner)
        self.assertIn("execution_.supportHeightClearanceIndex", planner)
        self.assertIn("execution_.supportApproachHighIndex", planner)
        self.assertIn("nextIndex == execution_.supportClampIndex", planner)
        self.assertIn("measuredClamp.orientation = execution_.supportClampPoseAtPlannedBox.orientation;", planner)
        self.assertIn(
            "supportOrientationStagingWaypoint ? supportOrientationStagingPositionTolerance",
            planner,
        )

    def test_touching_box_sequence_pulls_then_clamps_and_lifts_without_tray_flip(self):
        replay = (ROOT / "scripts/record_gensong_box_transport.py").read_text()
        planner = (ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp").read_text()

        suction_contact = replay.index('replay.arm_segment("10  Suction cup touches the box side center"')
        suction_pull = replay.index('f"11  Pull box in 20 mm step')
        suction_release = replay.index('replay.frame("12  Suction OFF')
        support_clear_pose = replay.index('replay.arm_segment("13a  Suction hand retreats along +Y after release"')
        flat_pad_turn = replay.index('"14a  Flat-pad wrist rotates at the X-safe entry pose after the pull"')
        support_align_y = replay.index('replay.arm_segment("14b  Opposite arm aligns with the opened slot while X-clear')
        support_enter = replay.index('replay.arm_segment("14d  Opposite arm advances along X through the opened inter-box slot')
        support_descend = replay.index('replay.arm_segment("15a  Flat pad descends vertically at fixed X/Y')
        self.assertIn("PULL = 0.120", replay)
        self.assertLess(suction_contact, suction_pull)
        self.assertLess(suction_pull, suction_release)
        self.assertLess(suction_release, support_clear_pose)
        self.assertLess(support_clear_pose, flat_pad_turn)
        self.assertLess(flat_pad_turn, support_align_y)
        self.assertLess(flat_pad_turn, support_enter)
        self.assertLess(flat_pad_turn, support_descend)

        pre_release_segment = replay[:suction_release]
        self.assertNotIn('"right": (right_preorientation', pre_release_segment)
        self.assertIn('opened_slot = ADJACENT_BOX_GAP + PULL', replay)
        self.assertIn('support_insertion_margin = opened_slot - 0.0435 - ADJACENT_ARM_LATERAL_ENVELOPE - MIN_ADJACENT_BOX_CLEARANCE', replay)
        self.assertIn('self.last_segment_motion[label] =', replay)
        self.assertIn('if step_deg > 45.0:', replay)

        waypoints = planner[planner.index("std::vector<DualPose> waypoints{"):]
        self.assertLess(waypoints.index("orientationClearance"), waypoints.index("workOrientationClearance"))
        self.assertLess(waypoints.index("workOrientationClearance"), waypoints.index("workYAlignedHigh"))
        self.assertLess(waypoints.index("workYAlignedHigh"), waypoints.index("xAlignedExpanded"))
        pull_loop = waypoints.index("for (const Eigen::Vector3d& pullPosition : suctionPullPositions)")
        support_entry = waypoints.index("const std::size_t supportEntryIndex = waypoints.size();")
        support_rotated = waypoints.index("const std::size_t supportEntryRotatedIndex = waypoints.size();")
        self.assertLess(pull_loop, support_entry)
        self.assertLess(support_entry, support_rotated)
        self.assertLess(support_rotated, waypoints.index("waypoints.push_back(supportEntryRotated);"))
        support_align = waypoints.index("const std::size_t supportAlignYIndex = waypoints.size();")
        support_height = waypoints.index("const std::size_t supportHeightClearanceIndex = waypoints.size();")
        support_approach = waypoints.index("const std::size_t supportApproachIndex = waypoints.size();")
        support_approach_high = waypoints.index(
            "const std::size_t supportApproachHighIndex = waypoints.size() - 1u;"
        )
        support_clamp = waypoints.index("const std::size_t supportClampIndex = waypoints.size();")
        self.assertLess(support_rotated, support_align)
        self.assertLess(support_rotated, support_height)
        self.assertLess(support_height, support_align)
        support_approach_high_start = waypoints.index(
            "const std::size_t supportApproachHighStartWaypointIndex = waypoints.size();"
        )
        self.assertLess(support_height, support_approach_high_start)
        self.assertLess(support_approach_high_start, support_approach_high)
        self.assertLess(support_approach_high, support_align)
        self.assertLess(support_align, support_approach)
        self.assertLess(support_approach_high, support_approach)
        self.assertLess(support_approach, support_clamp)
        self.assertIn("supportHeightClearance[supportArm].position.z() = oppositeClamp.position.z() + 0.12;", planner)
        self.assertIn("supportApproachHigh[supportArm].position.x() = oppositeClamp.position.x();", planner)
        self.assertIn("makeGensongPlaceXAlignmentWaypointPositions(\n          supportHeightClearance[supportArm].position.x(), supportApproachHigh[supportArm].position.x(), 0.040)", waypoints)
        self.assertIn("supportApproachHigh[supportArm].position.x() = oppositeClamp.position.x();", planner)
        self.assertIn("nextIndex >= execution_.supportApproachHighStartIndex", planner)
        self.assertIn("waypoints.push_back(supportClamp);", waypoints)
        self.assertIn("const std::size_t carrySupportHandoffIndex = supportClampIndex;", waypoints)
        self.assertIn("pendingSuctionReleaseIndex_ = std::numeric_limits<std::size_t>::max()", planner)
        self.assertIn("execution_.targetIndex == execution_.placeSetDownIndex", planner)
        self.assertIn("isGensongSupportHandoffWaypoint(execution_.targetIndex", planner)
        self.assertNotIn("isGensongStrictGraspWaypoint(execution_.targetIndex)", planner)
        reached_expression = planner[
            planner.index("bool reached = lateralOnlyStaging"):
            planner.index("    if (execution_.kind == ExecutionKind::PLACE &&\n        execution_.targetIndex >= execution_.placeSetDownIndex")
        ]
        post_flip_orientation_gate = reached_expression[
            reached_expression.index(": placePostFlipOrientationStep"):
            reached_expression.index(": placeSideDescentStep")
        ]
        normalized_orientation_gate = " ".join(post_flip_orientation_gate.split())
        self.assertIn("isGensongPlaceClearanceLiftWaypointReached(", normalized_orientation_gate)
        self.assertIn("gensongPlacePostFlipClearanceHorizontalPositionTolerance( graspPositionTolerance_)",
                      normalized_orientation_gate)
        self.assertIn("canReleaseGensongSuctionAtSupportHandoff(", planner)
        self.assertIn("const double openedInterBoxGap = adjacentBoxGapY_ + tableEdgePullDistance_", planner)
        self.assertIn("DualPose supportAlignY = supportApproachHigh;", planner)

    def test_package_is_ros1_catkin(self):
        package = ET.parse(ROOT / "package.xml").getroot()
        self.assertEqual(package.findtext("./buildtool_depend"), "catkin")
        self.assertEqual(package.findtext("./export/build_type"), "catkin")

    def test_ros1_package_exposes_runtime_assets(self):
        for relative_path in (
            "urdf/gensong_wheel_save.urdf",
            "meshes/base_link.STL",
            "mjcf/gensong_wheel_save_scene.xml",
            "box-399x298x230.obj",
            "table-2000x1000x750.obj",
        ):
            self.assertTrue((ROS1_PACKAGE / relative_path).is_file(), relative_path)

    def test_urdf_has_ros1_controlled_joint_order(self):
        root = ET.parse(URDF).getroot()
        self.assertIsNone(root.find("./ros2_control"))
        names = [joint.attrib["name"] for joint in root.findall("./joint")]
        expected = [
            "leg_low_joint", "leg_up_joint", "waist_low_joint", "waist_up_joint",
            "chest_joint",
            "arm1_left_joint", "arm2_left_joint", "arm3_left_joint", "arm4_left_joint",
            "wrist1_left_joint", "wrist2_left_joint", "wrist3_left_joint",
            "arm1_right_joint", "arm2_right_joint", "arm3_right_joint", "arm4_right_joint",
            "wrist1_right_joint", "wrist2_right_joint", "wrist3_right_joint",
        ]
        self.assertEqual([name for name in names if name in expected], expected)
        self.assertIn("chest_joint", expected)

    def test_mujoco_arm2_actuators_match_urdf_effort_limit(self):
        scene = ROOT / "mjcf/gensong_wheel_v2_scene.xml"
        root = ET.parse(scene).getroot()
        for side in ("left", "right"):
            motor = root.find('.//motor[@name="arm2_%s_joint_motor"]' % side)
            self.assertIsNotNone(motor)
            self.assertEqual(motor.attrib["ctrlrange"], "-133 133")
            joint = root.find('.//joint[@name="arm2_%s_joint"]' % side)
            self.assertIsNotNone(joint)
            self.assertEqual(joint.attrib["actuatorfrcrange"], "-133 133")

    def test_mujoco_scene_uses_ros1_actuator_names_and_chest_actuator(self):
        scene = ROOT / "mjcf/gensong_wheel_v2_scene.xml"
        root = ET.parse(scene).getroot()
        actuators = root.findall(".//actuator/*")
        actuator_names = [motor.attrib["name"] for motor in actuators]
        self.assertEqual(len(actuator_names), 21)
        self.assertIn("chest_joint_motor", actuator_names)
        self.assertIn("wheel_drive_left_joint_motor", actuator_names)
        self.assertIn("wheel_drive_right_joint_motor", actuator_names)
        self.assertIn("arm1_left_joint_motor", actuator_names)

    def test_differential_drive_geometry_contract(self):
        scene = ROOT / "mjcf/gensong_wheel_v2_scene.xml"
        root = ET.parse(scene).getroot()
        left = root.find(".//body[@name='wheel_drive_left_link']")
        right = root.find(".//body[@name='wheel_drive_right_link']")
        self.assertEqual(left.attrib["pos"], "-0.225 0.2917 0.1")
        self.assertEqual(right.attrib["pos"], "-0.225 -0.2917 0.1")
        self.assertEqual(left.find("./geom[@name='wheel_drive_left_link_collision']").attrib["size"], "0.10 0.0345")

    def test_gensong_task_contract(self):
        task = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface/config/gensong/task.info"
        text = task.read_text()
        self.assertIn("manipulatorModelType     1", text)
        self.assertIn('baseFrame                       "base_link"', text)
        self.assertIn('torsoFrame                      "chest_link"', text)
        self.assertIn('[0] "left_handboard_v1"', text)
        self.assertIn('[1] "right_handboard_v1"', text)
        self.assertIn('[0] "wheel_drive_left_joint"', text)
        self.assertIn('[3] "wheel_driven_right_joint"', text)
        self.assertIn("modelDof                    19", text)
        self.assertIn("mpcArmsDof                  14", text)
        self.assertIn("selfDistanceConstraint\n{\n  ; Gensong link-pair distances will be calibrated after the first stable run.\n  activate  false", text)

    def test_gensong_19_joint_position_and_torque_limits_are_defined(self):
        root = ET.parse(URDF).getroot()
        joint_names = [
            "leg_low_joint", "leg_up_joint", "waist_low_joint", "waist_up_joint", "chest_joint",
            "arm1_left_joint", "arm2_left_joint", "arm3_left_joint", "arm4_left_joint",
            "wrist1_left_joint", "wrist2_left_joint", "wrist3_left_joint",
            "arm1_right_joint", "arm2_right_joint", "arm3_right_joint", "arm4_right_joint",
            "wrist1_right_joint", "wrist2_right_joint", "wrist3_right_joint",
        ]
        self.assertEqual(len(joint_names), 19)
        for name in joint_names:
            joint = root.find("./joint[@name='%s']" % name)
            self.assertIsNotNone(joint, name)
            limit = joint.find("./limit")
            self.assertIsNotNone(limit, name)
            self.assertIn("lower", limit.attrib)
            self.assertIn("upper", limit.attrib)

        task = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface/config/gensong/task.info"
        text = task.read_text()
        self.assertIn("(0,0)  267.0      ; leg_low_joint", text)
        self.assertIn("(4,0)  61.0       ; chest_joint", text)
        self.assertIn("(18,0)  13.5       ; right wrist3", text)

    def test_urdf_limits_are_the_canonical_logical_joint_limits(self):
        root = ET.parse(URDF).getroot()
        expected = {
            "leg_low_joint": (0.0, 1.1429),
            "leg_up_joint": (0.0, 2.4871),
            "waist_low_joint": (-1.5707, 1.344),
            "waist_up_joint": (-0.17453, 0.17453),
            "chest_joint": (-2.618, 2.618),
            "arm1_left_joint": (-3.1416, 3.1416),
            "arm2_left_joint": (-0.10, 3.39),
            "arm3_left_joint": (-3.1416, 3.1416),
            "arm4_left_joint": (-1.5708, 0.7854),
            "wrist1_left_joint": (-1.5708, 1.5708),
            "wrist2_left_joint": (-1.5708, 1.5708),
            "wrist3_left_joint": (-1.5708, 1.5708),
            "arm1_right_joint": (-3.1416, 3.1416),
            "arm2_right_joint": (-3.39, 0.10),
            "arm3_right_joint": (-3.1416, 3.1416),
            "arm4_right_joint": (-0.7854, 1.5708),
            "wrist1_right_joint": (-1.5708, 1.5708),
            "wrist2_right_joint": (-1.5708, 1.5708),
            "wrist3_right_joint": (-1.5708, 1.5708),
        }
        for name, (lower, upper) in expected.items():
            limit = root.find("./joint[@name='%s']/limit" % name)
            self.assertAlmostEqual(float(limit.attrib["lower"]), lower, places=4, msg=name)
            self.assertAlmostEqual(float(limit.attrib["upper"]), upper, places=4, msg=name)

    def test_fixed_parallel_plate_tool_frames_exist(self):
        root = ET.parse(URDF).getroot()
        for tool, parent in (("left_tool0", "handboard_left"), ("right_tool0", "handboard_right")):
            link = root.find("./link[@name='%s']" % tool)
            self.assertIsNotNone(link, tool)
            joint = root.find("./joint[@name='%s_joint']" % tool)
            self.assertIsNotNone(joint, tool)
            self.assertEqual(joint.attrib["type"], "fixed")
            self.assertEqual(joint.find("./parent").attrib["link"], parent)
            self.assertEqual(joint.find("./child").attrib["link"], tool)

    def test_tool_frames_are_centred_on_calibrated_collision_plates(self):
        root = ET.parse(URDF).getroot()
        expected = {
            "left_tool0_joint": ("0 -0.006 0", "1.570796 0 0"),
            "right_tool0_joint": ("0 0.006 0", "-1.570796 0 0"),
        }
        for name, (xyz, rpy) in expected.items():
            origin = root.find("./joint[@name='%s']/origin" % name)
            self.assertIsNotNone(origin, name)
            self.assertEqual(origin.attrib["xyz"], xyz)
            self.assertEqual(origin.attrib["rpy"], rpy)

    def test_handboard_collision_geometry_matches_the_thin_mujoco_plate(self):
        root = ET.parse(URDF).getroot()
        for handboard in ("handboard_left", "handboard_right"):
            collision = root.find("./link[@name='%s']/collision" % handboard)
            self.assertIsNotNone(collision, handboard)
            self.assertEqual(collision.find("./origin").attrib["xyz"], "0 0 0")
            box = collision.find("./geometry/box")
            self.assertIsNotNone(box, handboard)
            self.assertEqual(box.attrib["size"], "0.080 0.006 0.046")

    def test_operation_joint_contract_excludes_wheels_and_fingers(self):
        root = ET.parse(URDF).getroot()
        names = [j.attrib["name"] for j in root.findall("./joint")]
        expected = [
            "leg_low_joint", "leg_up_joint", "waist_low_joint", "waist_up_joint", "chest_joint",
            "arm1_left_joint", "arm2_left_joint", "arm3_left_joint", "arm4_left_joint",
            "wrist1_left_joint", "wrist2_left_joint", "wrist3_left_joint",
            "arm1_right_joint", "arm2_right_joint", "arm3_right_joint", "arm4_right_joint",
            "wrist1_right_joint", "wrist2_right_joint", "wrist3_right_joint",
            "waist_low_joint", "waist_up_joint", "leg_low_joint", "leg_up_joint",
        ]
        self.assertEqual(set(name for name in names if name in expected), set(expected))
        self.assertEqual(len([name for name in names if name in expected]), 19)
        self.assertIn("chest_joint", expected)
        self.assertNotIn("wheel_drive_left_joint", expected)
        self.assertNotIn("wheel_drive_right_joint", expected)


    def test_wheel_v2_urdf_exposes_replacement_end_effector_frames(self):
        root = ET.parse(ROOT / "urdf/gensong_wheel_v2.urdf").getroot()
        for side in ("left", "right"):
            link_name = "%s_handboard_v1" % side
            joint = root.find("./joint[@name='%s_joint']" % link_name)
            self.assertIsNotNone(root.find("./link[@name='%s']" % link_name))
            self.assertIsNotNone(joint)
            self.assertEqual(joint.attrib["type"], "fixed")
            self.assertEqual(joint.find("./parent").attrib["link"], "wrist3_%s_link" % side)
            self.assertEqual(joint.find("./child").attrib["link"], link_name)
            origin = joint.find("./origin")
            self.assertEqual(origin.attrib["xyz"], "0.1 0 -0.04")
            self.assertAlmostEqual(float(origin.attrib["rpy"].split()[0]), 1.570796 if side == "left" else -1.570796, places=5)
            mesh = root.find("./link[@name='%s']/visual/geometry/mesh" % link_name)
            self.assertTrue(mesh.attrib["filename"].endswith("%s_handboard_v1.STL" % side))

    def test_mujoco_v2_scene_has_suction_and_dynamic_box_contract(self):
        scene = ET.parse(ROOT / "mjcf/gensong_wheel_v2_scene.xml").getroot()
        meshes = {mesh.attrib["name"] for mesh in scene.findall("./asset/mesh")}
        self.assertIn("left_handboard_v1", meshes)
        self.assertIn("right_handboard_v1", meshes)

        table_mesh = next(mesh for mesh in scene.findall("./asset/mesh")
                          if mesh.attrib.get("name") == "transport_table")
        self.assertTrue(table_mesh.attrib["file"].endswith("table-2000x1000x750.obj"))
        self.assertEqual(table_mesh.attrib["scale"], "1 1.152 1")
        table = scene.find(".//body[@name='transport_table_body']")
        self.assertIsNotNone(table)
        self.assertEqual(table.attrib["pos"], "0.825 0.2095 0.864")
        self.assertEqual(table.attrib["quat"], "0.70710678 0 0 -0.70710678")
        table_visual = table.find("./geom[@name='transport_table_visual']")
        self.assertIsNotNone(table_visual)
        self.assertEqual(table_visual.attrib["pos"], "0 -0.125 -0.864")
        self.assertEqual(table_visual.attrib["quat"], "0.70710678 0.70710678 0 0")
        tabletop = table.find("./geom[@name='transport_table_collision']")
        self.assertIsNotNone(tabletop)
        self.assertEqual(tabletop.attrib["pos"], "1 0.375 -0.029")
        self.assertEqual(tabletop.attrib["size"], "0.99 0.5 0.029")

        world_bodies = list(scene.findall("./worldbody/body"))
        base_index = next(i for i, body in enumerate(world_bodies) if body.attrib.get("name") == "base_link")
        box_index = next(i for i, body in enumerate(world_bodies) if body.attrib.get("name") == "transport_box_body")
        self.assertGreater(box_index, base_index, "the box freejoint must not shift robot qpos addresses")
        for side in ("left", "right"):
            cup = scene.find(".//geom[@name='suction_%s_collision']" % side)
            site = scene.find(".//site[@name='suction_%s_site']" % side)
            geom_pos = [float(value) for value in cup.attrib["pos"].split()]
            site_pos = [float(value) for value in site.attrib["pos"].split()]
            self.assertEqual(site_pos, [-0.012, 0.0, -0.093])
            qw, qx, qy, qz = [float(value) for value in cup.attrib["quat"].split()]
            local_axis = [2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)]
            delta = [site_pos[i] - geom_pos[i] for i in range(3)]
            half_length = float(cup.attrib["size"].split()[1])
            projection = sum(delta[i] * local_axis[i] for i in range(3))
            residual = sum((delta[i] - projection * local_axis[i]) ** 2 for i in range(3)) ** 0.5
            # The site is at the center of the cylindrical cup's contact face.
            self.assertAlmostEqual(projection, -half_length, places=5, msg=side)
            self.assertLess(residual, 1e-5, side)

        box = scene.find(".//body[@name='transport_box_body']")
        self.assertIsNotNone(box)
        self.assertIsNotNone(box.find("./freejoint[@name='transport_box_free']"))
        self.assertIsNotNone(box.find("./geom[@name='transport_box_collision']"))
        self.assertIsNotNone(box.find("./site[@name='transport_box_suction_site']"))

        equalities = {eq.attrib.get("name"): eq for eq in scene.findall("./equality/weld")}
        for side in ("left", "right"):
            self.assertIsNotNone(scene.find(".//site[@name='suction_%s_site']" % side))
            weld = equalities.get("suction_%s_weld" % side)
            self.assertIsNotNone(weld)
            self.assertEqual(weld.attrib["body1"], "%s_handboard_v1" % side)
            self.assertEqual(weld.attrib["body2"], "transport_box_body")
            self.assertNotIn("site1", weld.attrib)
            self.assertNotIn("site2", weld.attrib)
            self.assertEqual(weld.attrib["active"], "false")
        mujoco_source = (ROOT.parents[1] / "src/mujoco/src/mujoco_node.cc").read_text()
        self.assertIn("eq_data + mjNEQDATA * selected_weld", mujoco_source)
        self.assertIn("relative_box_quat", mujoco_source)


    def test_final_selected_tray_and_opposite_flat_pad_face_opposite_directions(self):
        helpers = (ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/include/"
                   "humanoid_wheel_interface_ros/GensongBoxTransportHelpers.h").read_text()
        planner = (ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        self.assertIn("makeGensongOppositeSuctionUpFlatPadOrientation", helpers)
        self.assertIn("oppositeClamp.orientation = makeGensongOppositeSuctionUpFlatPadOrientation", planner)
        self.assertIn("makeGensongOppositeFlatPadContactOffsetY", helpers)
        self.assertIn("handboardSideContactOffsetY_, kGensongFlatPadContactInsertionDepthM", planner)
        self.assertIn("prepareBaseRetreatExtraDistance_", planner)
        self.assertIn("makeGensongTransportPrepareArmTarget()", planner)
        self.assertIn("makeGensongTransportWorkingToolOrientation", helpers)
        self.assertIn("workOrientationClearance[suctionArm].orientation", planner)
        self.assertIn("const Pose& supportPose = arm == suctionArm ? suctionPulled : oppositeClamp", planner)
        self.assertNotIn("rotateAtSideSafety[suctionArm].orientation = trayInsertion.orientation", planner)
        self.assertIn("isGensongSuctionPadCarrySupportValid(", planner)

    def test_planner_suctions_selected_lateral_box_face(self):
        planner_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp"
        planner = planner_path.read_text()
        self.assertIn("makeGensongSuctionSideContactPoint", planner)
        self.assertIn("initialBoxPose, boxSizeY_, suctionArm, 0.002)", planner)
        self.assertIn("makeGensongSuctionContactPose", planner)
        self.assertIn("execution_.targetIndex + 1 == execution_.suctionEngageIndex", planner)
        self.assertIn("suctionSiteOffset(-0.012, 0.0, -0.093)", planner)
        self.assertIn("Eigen::Vector3d(suctionContactXOffset_, 0.0, suctionContactZOffset_)", planner)
        self.assertIn('nodeHandle_.param("suction_contact_x_offset", suctionContactXOffset_, 0.0)', planner)
        self.assertIn('nodeHandle_.param("suction_contact_z_offset", suctionContactZOffset_, 0.0)', planner)
        self.assertIn('nodeHandle_.param("suction_contact_position_tolerance", suctionContactPositionTolerance_, 0.008)', planner)
        self.assertIn('nodeHandle_.param("suction_contact_orientation_tolerance_rad", suctionContactOrientationToleranceRad_, 0.03)', planner)
        self.assertIn(": suctionContactWaypoint ? suctionContactPositionTolerance_", planner)
        self.assertIn(": suctionPullWaypoint ? suctionContactPositionTolerance_", planner)
        self.assertIn("orientationTolerance = suctionContactWaypoint ? suctionContactOrientationToleranceRad_", planner)
        self.assertIn(": suctionPullWaypoint ? suctionContactOrientationToleranceRad_", planner)
        self.assertIn('execution_.targetIndex == 5 || execution_.targetIndex == 6', planner)
        self.assertIn('gensongSuctionApproachPositionTolerance(graspPositionTolerance_)', planner)
        self.assertIn('std::max(graspOrientationToleranceRad_, 0.09)', planner)
        self.assertNotIn('? 0.045', planner)
        self.assertNotIn('? 0.020', planner)
        self.assertNotIn('std::min(graspPositionTolerance_, 0.020)', planner)
        self.assertIn('nodeHandle_.param("table_edge_pull_distance", tableEdgePullDistance_, 0.120)', planner)
        self.assertIn('makeGensongMinimumTrayEdgePullDistance(trayUnderlapDepth_, trayEdgeSafetyGap_, trayCollisionMargin_)', planner)
        self.assertNotIn("makeGensongTraySupportToolPose(", planner)
        self.assertIn("pendingSuctionPullEndIndex_ = waypoints.size() - 1u", planner)
        self.assertIn("carrySession_.suctionHeldUntilSupportHandoff = true", planner)
        self.assertIn('suctionApproachAbove.position.z() = suctionPreContact.position.z()', planner)
        self.assertIn('orientationClearance[suctionArm].position.z() = orientationClearanceHeight', planner)
        self.assertIn('supportHeightClearance[supportArm].position.z() = oppositeClamp.position.z() + 0.12', planner)
        self.assertIn('supportApproach[supportArm].position.z() = oppositeClamp.position.z() + 0.04', planner)
        self.assertIn("translateGensongPoseAlongBaseY(initialBoxPose, tableEdgePullDistance_)", planner)
        self.assertIn("suctionPreContact.position += boxOrientation * Eigen::Vector3d", planner)
        self.assertNotIn("suctionPreContact.position.z() += 0.05", planner)
        self.assertIn("makeGensongDifferentiallyReachableApproachBaseTargetWorld", planner)
        self.assertIn("makeGensongPreparationRetreatTargetWorld", planner)
        self.assertIn("gensongGraspSupportApproachPositionTolerance", planner)
        self.assertIn("gensongGraspSupportApproachOrientationTolerance", planner)
        self.assertIn("gensongGraspSupportHighClearancePositionTolerance", planner)
        mujoco_node = (ROOT.parents[1] / "src/mujoco/src/mujoco_node.cc").read_text()
        self.assertIn('mjOBJ_SITE, "suction_left_site"', mujoco_node)
        self.assertIn('mjOBJ_SITE, "suction_right_site"', mujoco_node)
        self.assertNotIn('mjOBJ_SITE, "left_suction_site"', mujoco_node)
        self.assertNotIn('mjOBJ_SITE, "right_suction_site"', mujoco_node)

    def test_mujoco_launch_defaults_to_wheel_v2_suction_transport(self):
        launch_path = ROOT.parents[1] / "src/humanoid-control/humanoid_controllers/launch/load_gensong_mujoco_sim.launch"
        launch = ET.parse(launch_path).getroot()
        args = {arg.attrib["name"]: arg.attrib.get("default") for arg in launch.findall("./arg")}
        self.assertTrue(args["urdfFile"].endswith("gensong_wheel_v2.urdf"))
        self.assertTrue(args["sceneFile"].endswith("gensong_wheel_v2_scene.xml"))
        self.assertEqual(args["suction_arm_side"], "left")
        self.assertEqual(args["rotate_wrist1_for_suction"], "true")
        self.assertEqual(args["table_edge_pull_distance"], "0.120")
        self.assertEqual(args["table_clearance_min"], "0.03")
        self.assertEqual(args["base_box_safe_distance"], "0.66")
        self.assertEqual(args["prepare_base_retreat_extra_distance"], "0.40")
        self.assertEqual(args["base_approach_lateral_offset_y"], "0.205")
        self.assertEqual(args["base_approach_yaw_offset_rad"], "0.0")
        self.assertEqual(args["base_approach_position_tolerance"], "0.005")
        self.assertEqual(args["place_base_approach_position_tolerance"], "0.05")
        init_state = launch.find("./param[@name='robot_init_state_param']").attrib["value"]
        init_state_values = [value.strip() for value in init_state.strip().strip("[]").split(",")]
        self.assertEqual(init_state_values[:3], ["$(arg gensong_initial_base_x)",
                                                 "$(arg gensong_initial_base_y)",
                                                 "$(arg gensong_initial_base_yaw)"])
        self.assertEqual(args["gensong_initial_base_x"], "0.20")
        self.assertEqual(args["gensong_initial_base_y"], "0.12")
        self.assertEqual(args["gensong_initial_base_yaw"], "0.0")
        self.assertEqual(args["suction_contact_x_offset"], "0.0")
        self.assertEqual(args["suction_contact_z_offset"], "0.0")
        self.assertEqual(args["suction_contact_position_tolerance"], "0.008")
        self.assertEqual(args["suction_contact_settle_shift_tolerance"], "0.012")
        self.assertEqual(args["suction_contact_orientation_tolerance_rad"], "0.03")
        self.assertEqual(args["grasp_support_position_tolerance"], "0.025")
        planner = launch.find("./node[@type='gensong_box_transport_planner']")
        self.assertEqual(planner.find("./param[@name='prepare_low_joint_target_rad']").attrib["value"],
                         "[0.60, 1.20, 0.60, 0.0, 0.0]")
        self.assertEqual(planner.find("./param[@name='place_base_approach_position_tolerance']").attrib["value"],
                         "$(arg place_base_approach_position_tolerance)")
        self.assertEqual(planner.find("./param[@name='suction_contact_settle_shift_tolerance']").attrib["value"],
                         "$(arg suction_contact_settle_shift_tolerance)")
        prepare_arm_target = "[0.3000, 0.2500, -0.2500, 0.5400, -0.22226124, -1.07439654, -0.41908401, -0.6151, -0.5001, -0.0959, -0.4039, 0.46450654, -0.44242463, 0.59494655]"
        self.assertEqual(planner.find("./param[@name='prepare_arm_joint_target_rad']").attrib["value"],
                         prepare_arm_target)
        self.assertEqual(args["handboard_side_contact_offset_y"], "0.0435")
        self.assertEqual(args["suction_command_topic"], "/suction_controller/command")
        transport_launch_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/launch/gensong_box_transport.launch"
        transport_launch = ET.parse(transport_launch_path).getroot()
        transport_args = {arg.attrib["name"]: arg.attrib.get("default") for arg in transport_launch.findall("./arg")}
        transport_node = transport_launch.find("./node[@type='gensong_box_transport_planner']")
        self.assertEqual(transport_args["place_base_approach_position_tolerance"], "0.05")
        self.assertEqual(transport_node.find("./param[@name='place_base_approach_position_tolerance']").attrib["value"],
                         "$(arg place_base_approach_position_tolerance)")
        self.assertEqual(transport_args["rotate_wrist1_for_suction"], "true")
        self.assertEqual(transport_args["prepare_arm_joint_target_rad"], prepare_arm_target)
        self.assertTrue(transport_args["urdf_file"].endswith("gensong_wheel_v2.urdf"))
        self.assertEqual(transport_args["suction_contact_position_tolerance"], "0.008")
        self.assertEqual(transport_args["suction_contact_settle_shift_tolerance"], "0.012")
        self.assertEqual(transport_args["suction_contact_orientation_tolerance_rad"], "0.03")
        self.assertEqual(transport_node.find("./param[@name='suction_contact_settle_shift_tolerance']").attrib["value"],
                         "$(arg suction_contact_settle_shift_tolerance)")
        self.assertEqual(transport_args["grasp_support_position_tolerance"], "0.025")
        planner_source = (ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp").read_text()
        self.assertIn('nodeHandle_.param("grasp_support_position_tolerance", graspSupportPositionTolerance_, 0.025)', planner_source)
        self.assertIn("execution_.targetIndex >= execution_.carryHalfLiftIndex", planner_source)
        self.assertIn("gensongGraspWaypointTableClearanceMinimum(", planner_source)
        self.assertIn("execution_.active && execution_.kind == ExecutionKind::GRASP", planner_source)
        planner = launch.find("./node[@type='gensong_box_transport_planner']")
        self.assertIsNotNone(planner)
        self.assertEqual(planner.find("./param[@name='require_suction_attachment']").attrib["value"], "true")

    def test_gensong_controller_preserves_configured_planar_spawn_pose(self):
        controller_path = ROOT.parents[1] / "src/humanoid-control/humanoid_controllers/src/humanoidController_wheel_wbc.cpp"
        controller = controller_path.read_text()
        gensong_init = controller.split("if (robot_type_param == 3)", 1)[1].split("else if", 1)[0]
        self.assertIn('ros::param::get("/robot_init_state_param"', gensong_init)
        self.assertIn("configuredInitialState.size() == static_cast<std::size_t>(mujoco_q.size())", gensong_init)
        self.assertIn("mujoco_q[index] = configuredInitialState[static_cast<std::size_t>(index)]", gensong_init)

    def test_box_transport_launch_defaults_to_wheel_v2_and_suction_topic(self):
        launch_path = ROOT.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/launch/gensong_box_transport.launch"
        launch = ET.parse(launch_path).getroot()
        args = {arg.attrib["name"]: arg.attrib.get("default") for arg in launch.findall("./arg")}
        self.assertTrue(args["urdf_file"].endswith("gensong_wheel_v2.urdf"))
        self.assertEqual(args.get("suction_command_topic"), "/suction_controller/command")
        self.assertEqual(args["base_box_safe_distance"], "0.66")
        self.assertEqual(args["base_approach_lateral_offset_y"], "0.205")
        self.assertEqual(args["base_approach_yaw_offset_rad"], "0.0")
        self.assertEqual(args["place_base_approach_lateral_offset_y"], "0.10")
        self.assertEqual(args["place_base_approach_yaw_offset_rad"], "-0.373")
        self.assertEqual(args["base_approach_position_tolerance"], "0.005")


if __name__ == "__main__":
    unittest.main()
