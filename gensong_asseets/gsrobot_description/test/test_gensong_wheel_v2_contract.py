import csv
import math
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

try:
    import mujoco
except ImportError:
    mujoco = None


PACKAGE = Path(__file__).parents[1]
REPO = PACKAGE.parents[1]
URDF = PACKAGE / "urdf/gensong_wheel_v2.urdf"
ROBOT = PACKAGE / "mjcf/gensong_wheel_v2.xml"
SCENE = PACKAGE / "mjcf/gensong_wheel_v2_scene.xml"
SIM_LAUNCH = REPO / "src/humanoid-control/humanoid_controllers/launch/load_gensong_mujoco_sim.launch"
TRANSPORT_LAUNCH = PACKAGE.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/launch/gensong_box_transport.launch"
TRANSPORT_PLANNER = PACKAGE.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp"
TASK_FILE = PACKAGE.parents[1] / "src/humanoid-wheel-control/humanoid_wheel_interface/config/gensong/task.info"
MUJOCO_NODE = PACKAGE.parents[1] / "src/mujoco/src/mujoco_node.cc"
IK_REPLAY_CSV = PACKAGE / "mjcf/trajectory_review_v9/robot_joint_trajectory.csv"


def launch_argument_defaults(root):
    return {arg.attrib["name"]: arg.attrib.get("default") for arg in root.findall("./arg")}


def resolve_launch_args(value, args):
    return re.sub(r"\$\(arg ([^)]+)\)", lambda match: args[match.group(1)], value)


class GensongWheelV2ContractTest(unittest.TestCase):
    def test_physical_ik_replay_holds_the_grasp_until_supported_placement(self):
        for launch_path in (TRANSPORT_LAUNCH, SIM_LAUNCH):
            launch = ET.parse(launch_path).getroot()
            grasp_hold_topic = launch.find("./arg[@name='transport_box_grasp_hold_topic']")
            self.assertIsNotNone(grasp_hold_topic, launch_path)
            self.assertEqual(grasp_hold_topic.attrib["default"], "/transport_box/grasp_hold")
            grasp_pose_topic = launch.find("./arg[@name='transport_box_grasp_hold_pose_topic']")
            self.assertIsNotNone(grasp_pose_topic, launch_path)
            self.assertEqual(grasp_pose_topic.attrib["default"], "/transport_box/grasp_hold_pose")

        planner = TRANSPORT_PLANNER.read_text()
        suction_callback = planner.split("void suctionStatusCallback(", 1)[1].split(
            "void tableClearanceCallback(", 1)[0]
        self.assertIn("publishIkReplayGraspHoldUnlocked(true)", suction_callback)

        replay_update = planner.split("void updateIkReplayUnlocked(", 1)[1].split(
            "void loadZeroJointTargetUnlocked(", 1)[0]
        self.assertIn("ikReplayPlacementCompleteTimeSec_", replay_update)
        self.assertIn("boxTableContact_", replay_update)
        self.assertIn("placeSetDownSupportDwellSec_", replay_update)
        self.assertIn("publishIkReplayGraspHoldPoseUnlocked", replay_update)
        self.assertIn("publishIkReplayGraspHoldUnlocked(false)", replay_update)

        mujoco_node = MUJOCO_NODE.read_text()
        self.assertIn("grasp_hold_command_enabled.load()", mujoco_node)
        self.assertIn("if (grasp_hold_enabled)", mujoco_node)
        self.assertIn("transport_box_left_grasp_connect", mujoco_node)
        self.assertIn("transport_box_grasp_hold_pose_topic", mujoco_node)
        self.assertIn("replay_box_qposadr + 3", mujoco_node)
        self.assertIn("grasp_hold_collision_suppressed", mujoco_node)
        self.assertIn("grasp_hold_box_original_contype", mujoco_node)
        self.assertIn("grasp_hold_table_original_conaffinity", mujoco_node)
        self.assertIn("m->geom_conaffinity[table_collision_geom] = grasp_hold_table_original_conaffinity | 2", mujoco_node)
        self.assertIn("target_position.x", mujoco_node)
        self.assertIn("target_position.y", mujoco_node)
        self.assertIn("target_position.z", mujoco_node)
        self.assertIn("for (int axis = 0; axis < 6; ++axis) d->qvel[replay_box_dofadr + axis] = 0.0", mujoco_node)
        scene = ET.parse(SCENE).getroot()
        for side in ("left", "right"):
            connect = scene.find(f"./equality/connect[@name='transport_box_{side}_grasp_connect']")
            self.assertIsNotNone(connect, side)
            self.assertEqual(connect.attrib["body1"], f"{side}_handboard_v1")
            self.assertEqual(connect.attrib["body2"], "transport_box_body")

    def test_base_approach_timeout_allows_slow_but_safe_place_alignment(self):
        for launch_path in (TRANSPORT_LAUNCH, SIM_LAUNCH):
            launch = ET.parse(launch_path).getroot()
            timeout = launch.find("./arg[@name='base_approach_timeout_sec']")
            self.assertIsNotNone(timeout, launch_path)
            self.assertEqual(timeout.attrib["default"], "180.0")

        planner = TRANSPORT_PLANNER.read_text()
        self.assertIn('nodeHandle_.param("base_approach_timeout_sec", baseApproachTimeoutSec_, 180.0);', planner)

    def test_live_box_pose_skips_base_motion_when_aligned_with_ik_replay_start(self):
        planner = TRANSPORT_PLANNER.read_text()
        self.assertTrue(
            "else if (!ikReplayCsvPath_.empty())" in planner,
            "live mode must load the configured IK CSV as an optional start-pose reference",
        )

        live_grasp = planner.split("bool startGraspUnlocked(", 1)[1].split(
            "bool buildAndStartGraspUnlocked(", 1)[0]
        self.assertIn("isReplayStartBaseAlignedUnlocked(", live_grasp)
        self.assertIn("skipBaseApproachForIkReplayStart_", live_grasp)
        self.assertLess(
            live_grasp.index("isReplayStartBaseAlignedUnlocked("),
            live_grasp.index("makeGensongPreparationRetreatTargetWorld("),
            "the live /box_pose path must check the recorded base pose before scheduling a retreat",
        )

        torso_preparation = planner.split("void updateTorsoPreparationUnlocked(", 1)[1].split(
            "void updateReturnBaseRetreatUnlocked(", 1
        )[0]
        self.assertIn("skipBaseApproachForIkReplayStart_", torso_preparation)
        self.assertIn("buildAndStartGraspUnlocked(", torso_preparation)
        aligned_start = torso_preparation.split("if (skipBaseApproachForIkReplayStart_)", 1)[1].split(
            "const Pose boxInCurrentBase", 1
        )[0]
        self.assertIn(
            "const Eigen::Vector3d currentBase = feedbackBasePoseUnlocked();",
            aligned_start,
            "the aligned branch must keep the lock and box transform in MuJoCo world coordinates",
        )
        self.assertLess(
            torso_preparation.index("skipBaseApproachForIkReplayStart_"),
            torso_preparation.index("makeGensongDifferentiallyReachableApproachBaseTargetWorld("),
            "an aligned live start must skip the post-preparation base approach too",
        )

        execution_update = planner.split("void updateExecutionUnlocked(", 1)[1].split(
            "void finishExecutionUnlocked(", 1
        )[0]
        self.assertLess(
            execution_update.index("if (baseLocked_"),
            execution_update.index("if (state_ == State::PREPARING_TORSO_UPRIGHT)"),
            "the base hold must refresh during arm/torso preparation, before its early return",
        )

    def test_gensong_box_pose_transport_uses_the_ik_replay_joint_actions(self):
        for launch_path in (TRANSPORT_LAUNCH, SIM_LAUNCH):
            launch = ET.parse(launch_path).getroot()
            replay_enabled = launch.find("./arg[@name='ik_replay_enabled']")
            topic_mode = launch.find("./arg[@name='ik_replay_topic_mode']")
            self.assertIsNotNone(replay_enabled, launch_path)
            self.assertIsNotNone(topic_mode, launch_path)
            self.assertEqual(replay_enabled.attrib["default"], "true", launch_path)
            self.assertEqual(topic_mode.attrib["default"], "true", launch_path)

        planner = TRANSPORT_PLANNER.read_text()
        box_callback = planner.split("void boxPoseCallback(", 1)[1].split(
            "void placePoseCallback(", 1)[0]
        self.assertIn("if (ikReplayTopicMode_)", box_callback)
        self.assertIn("tryStartTopicIkReplayUnlocked()", box_callback)
        self.assertIn("publishIkReplayJointCommandUnlocked(sample)", planner)

    def test_ik_replay_uses_the_recorded_table_clearance_policy(self):
        planner = TRANSPORT_PLANNER.read_text()
        loader = planner.split("void loadIkReplayTrajectoryOrThrow()", 1)[1].split(
            "if (ikReplayTrajectory_.size() < 2", 1
        )[0]
        self.assertIn("values.size() != 33 && values.size() != 34", loader)
        self.assertIn("sample.requiredTableClearanceM = values.size() == 34 ? values[33] : tableClearanceMin_",
                      loader)

        safety = planner.split("void evaluateMujocoSafetyUnlocked(", 1)[1].split(
            "void update", 1
        )[0]
        self.assertIn("State::REPLAYING_IK_TRAJECTORY", safety)
        self.assertIn("State::WAITING_FOR_PLACE_POSE", safety)
        self.assertIn("interpolateIkReplaySample(ikReplayElapsedSec_).requiredTableClearanceM", safety)

    def test_arm_ee_base_hold_keeps_mpc_correction_for_contact_drift(self):
        controller = (REPO / "src/humanoid-control/humanoid_controllers/src/"
                      "humanoidController_wheel_wbc.cpp").read_text()
        arm_ee_hold = controller.split(
            "} else if (gensongSimArmEeHoldSupportBody) {", 1
        )[1].split("} else {\n      gensongArmEeBaseHoldValid_ = false;", 1)[0]

        self.assertIn("optimizedState_mrt_limit_.head<3>() = gensongArmEeBaseHoldPose_;", arm_ee_hold)
        self.assertNotIn(
            "optimizedInput_mrt_limit_.head(baseDim_).setZero();", arm_ee_hold,
            "ArmEeOnly must retain MPC base correction so wheel feedback can recover contact-induced drift",
        )

    def test_gensong_diff_drive_model_resists_uncommanded_lateral_sliding(self):
        for model_path in (ROBOT, SCENE):
            model = ET.parse(model_path).getroot()
            lateral_joint = model.find("./worldbody/body[@name='base_link']/joint[@name='base_y']")
            self.assertIsNotNone(lateral_joint, model_path)
            self.assertEqual(
                lateral_joint.attrib.get("frictionloss"), "250",
                "the differential-drive chassis must model static tire resistance on its lateral slide",
            )

        generator = (REPO / "gensong_asseets/gsrobot_description/scripts/"
                     "generate_gensong_wheel_v2_mjcf.py").read_text()
        self.assertIn("BASE_LATERAL_FRICTION_LOSS_N = 250", generator)
        self.assertIn('base_y.set("frictionloss"', generator)

    def test_opposite_support_pad_keeps_forward_x_approach_during_y_alignment(self):
        planner = TRANSPORT_PLANNER.read_text()
        self.assertIn(
            "DualPose supportAlignY = supportApproachHigh;",
            planner,
            "aligning the support hand laterally must not undo the forward extension that makes the pose reachable",
        )
        self.assertNotIn("DualPose supportAlignY = supportHeightClearance;", planner)

    def test_gensong_base_hold_cost_is_strong_enough_during_arm_ee_tracking(self):
        base_cost = TASK_FILE.read_text().split("baseCost", 1)[1]
        wheel_based_cost = re.search(
            r"wheelBasedMobileManipulator\s*\{(.*?)\n\s*}", base_cost, re.DOTALL
        )
        self.assertIsNotNone(wheel_based_cost)
        weights = [
            float(value)
            for value in re.findall(r"\(\s*\d+\s*,\s*\d+\s*\)\s*([0-9.]+)", wheel_based_cost.group(1))
        ]
        self.assertEqual(len(weights), 3, "base hold must penalize x, y, and yaw drift")
        self.assertGreaterEqual(
            min(weights),
            10000.0,
            "Gensong ArmEeOnly must prioritize the fixed chassis pose over small EE tracking gains",
        )

    def test_simulator_arm_reach_offset_is_separate_from_spawn_lane(self):
        launch = ET.parse(SIM_LAUNCH).getroot()
        args = launch_argument_defaults(launch)
        init_state = launch.find("./param[@name='robot_init_state_param']").attrib["value"]
        initial_base_y = float(resolve_launch_args(init_state, args).strip().strip("[]").split(",")[1])
        source_box = ET.parse(SCENE).getroot().find(".//body[@name='transport_box_body']")
        self.assertIsNotNone(source_box)
        source_box_y = float(source_box.attrib["pos"].split()[1])
        self.assertAlmostEqual(initial_base_y, 0.12, places=6)
        self.assertGreater(
            float(args["base_approach_lateral_offset_y"]), initial_base_y - source_box_y,
            "the arm-reach approach offset is configured separately from the simulator spawn lane",
        )
        planner_node = launch.find(".//node[@type='gensong_box_transport_planner']")
        self.assertEqual(
            planner_node.find("./param[@name='base_approach_lateral_offset_y']").attrib["value"],
            "$(arg base_approach_lateral_offset_y)",
        )

    def test_clear_suction_approach_uses_separate_position_tolerance(self):
        planner = TRANSPORT_PLANNER.read_text()
        self.assertIn("gensongSuctionApproachPositionTolerance(graspPositionTolerance_)", planner)
        self.assertIn("suctionContactWaypoint ? suctionContactPositionTolerance_", planner)

    def test_opposite_flat_pad_target_keeps_table_clearance_margin(self):
        for launch_path in (TRANSPORT_LAUNCH, SIM_LAUNCH):
            launch = ET.parse(launch_path).getroot()
            args = {arg.attrib["name"]: arg.attrib.get("default") for arg in launch.findall("./arg")}
            self.assertEqual(args["flat_pad_bottom_clearance"], "0.050")
            planner_node = launch.find(".//node[@type='gensong_box_transport_planner']")
            self.assertEqual(
                planner_node.find("./param[@name='flat_pad_bottom_clearance']").attrib["value"],
                "$(arg flat_pad_bottom_clearance)",
            )
        planner_source = TRANSPORT_PLANNER.read_text()
        self.assertIn(
            'nodeHandle_.param("flat_pad_bottom_clearance", flatPadBottomClearance_, 0.05);',
            planner_source,
        )

    def test_place_base_approach_uses_a_separate_reach_offset(self):
        for launch_path in (TRANSPORT_LAUNCH, SIM_LAUNCH):
            launch = ET.parse(launch_path).getroot()
            place_safe_arg = launch.find("./arg[@name='place_base_safe_distance']")
            self.assertIsNotNone(place_safe_arg, launch_path)
            self.assertEqual(place_safe_arg.attrib["default"], "0.66")
            offset_arg = launch.find("./arg[@name='place_base_approach_lateral_offset_y']")
            self.assertIsNotNone(offset_arg, launch_path)
            self.assertAlmostEqual(float(offset_arg.attrib["default"]), 0.10)
            yaw_arg = launch.find("./arg[@name='place_base_approach_yaw_offset_rad']")
            self.assertIsNotNone(yaw_arg, launch_path)
            self.assertAlmostEqual(float(yaw_arg.attrib["default"]), -0.373)

            planner_node = launch.find(".//node[@type='gensong_box_transport_planner']")
            self.assertIsNotNone(planner_node, launch_path)
            place_safe_param = planner_node.find("./param[@name='place_base_safe_distance']")
            self.assertIsNotNone(place_safe_param, launch_path)
            self.assertEqual(place_safe_param.attrib["value"], "$(arg place_base_safe_distance)")
            offset_param = planner_node.find("./param[@name='place_base_approach_lateral_offset_y']")
            self.assertIsNotNone(offset_param, launch_path)
            self.assertEqual(offset_param.attrib["value"], "$(arg place_base_approach_lateral_offset_y)")
            yaw_param = planner_node.find("./param[@name='place_base_approach_yaw_offset_rad']")
            self.assertIsNotNone(yaw_param, launch_path)
            self.assertEqual(yaw_param.attrib["value"], "$(arg place_base_approach_yaw_offset_rad)")

        planner = TRANSPORT_PLANNER.read_text()
        self.assertIn('nodeHandle_.param("place_base_safe_distance", placeBaseSafeDistance_, baseBoxSafeDistance_);', planner)
        self.assertIn('nodeHandle_.param("place_base_approach_lateral_offset_y", placeBaseApproachLateralOffsetY_, 0.10);', planner)
        self.assertIn('nodeHandle_.param("place_base_approach_yaw_offset_rad", placeBaseApproachYawOffsetRad_, -0.373);', planner)
        place_start = planner.split("bool startPlaceUnlocked(", 1)[1].split(
            "void updatePlaceBaseApproachUnlocked(", 1)[0]
        self.assertLess(
            place_start.index("isGensongBaseSafelyPositionedForPlace("),
            place_start.index("placeBaseApproachTargetWorld_ ="),
            "already-safe base pose should bypass optional differential reach station planning",
        )
        self.assertRegex(
            planner,
            r'makeGensongPlacePusherApproachBaseTargetWorld\s*\(\s*currentBase,\s*placeBoxPose_,'
            r'\s*placeBaseSafeDistance_,\s*placeBaseApproachLateralOffsetY_,\s*tableEdgePullDistance_,'
            r'\s*placeBaseApproachYawOffsetRad_\s*\)',
        )
        self.assertRegex(
            planner,
            r'isGensongBaseSafelyPositionedForPlace\s*\(\s*currentBase,\s*stagedPlacePoseInBase,'
            r'\s*placeBaseSafeDistance_,\s*placeBaseApproachLateralOffsetY_,'
            r'\s*placeBaseApproachPositionTolerance_,\s*baseApproachYawToleranceRad_,'
            r'\s*placeBaseApproachYawOffsetRad_\s*\)',
        )
        self.assertRegex(planner, r'makeGensongDifferentiallyReachableApproachBaseTargetWorld\s*\(\s*currentBase,\s*boxInCurrentBase,\s*baseBoxSafeDistance_,\s*baseApproachLateralOffsetY_,\s*baseApproachYawOffsetRad_\s*\)')

    def test_place_base_approach_skips_redundant_lift_when_clearance_is_safe(self):
        helpers = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/include/"
                   "humanoid_wheel_interface_ros/GensongBoxTransportHelpers.h").read_text()
        self.assertIn("canSkipGensongPlaceApproachLift", helpers)

        planner = TRANSPORT_PLANNER.read_text()
        place_start = planner.split("bool startPlaceUnlocked(", 1)[1].split(
            "void rebuildPlacePusherOutsideLateralWaypointsUnlocked(", 1)[0]
        self.assertIn("canSkipGensongPlaceApproachLift(", place_start)
        self.assertIn("beginPlaceBaseApproachUnlocked();", place_start)
        self.assertIn("tableClearanceTimeoutSec_", place_start)

    def test_place_base_turn_holds_measured_tool_poses_in_world(self):
        planner = TRANSPORT_PLANNER.read_text()
        base_approach = planner.split("void publishPlaceBaseApproachCommandUnlocked(", 1)[1].split(
            "void publishMeasuredArmJointHoldUnlocked(", 1)[0]
        self.assertIn("publishMeasuredArmJointHoldUnlocked();", base_approach)
        self.assertLess(base_approach.index("control_mode = 3"),
                        base_approach.index("publishMeasuredArmJointHoldUnlocked();"))
        self.assertIn("publishPlaceArmWorldHoldUnlocked();", base_approach)

        place_approach = planner.split("void beginPlaceBaseApproachUnlocked(", 1)[1].split(
            "bool startPlaceUnlocked(", 1)[0]
        self.assertIn("transformGensongDualPoseToWorldFrame", place_approach)
        self.assertIn("lastPlaceArmWorldHoldCommandTime_ = ros::Time(0)", place_approach)

        world_hold = planner.split("void publishPlaceArmWorldHoldUnlocked(", 1)[1].split(
            "void publishMeasuredArmJointHoldUnlocked(", 1)[0]
        self.assertIn(
            "transformGensongDualPoseToBaseFrame(placeApproachToolWorldTargets_,feedbackBasePoseUnlocked())",
            "".join(world_hold.split()),
        )
        self.assertIn("publishWaypointCommandUnlocked(toolTargetsInCurrentBase,2)", "".join(world_hold.split()))
        self.assertNotIn("publishWaypointCommandUnlocked(placeApproachToolWorldTargets_, 1)", world_hold)
        self.assertIn("lastPlaceArmWorldHoldCommandTime_ = ros::Time::now()", world_hold)

        measured_hold = planner.split("void publishMeasuredArmJointHoldUnlocked(", 1)[1].split(
            "void publishMujocoMeasuredHoldUnlocked(", 1)[0]
        self.assertIn("makeMeasuredRobotStateUnlocked", measured_hold)
        self.assertIn("jointHandCommand.frame = 5", measured_hold)
        self.assertIn("armJointCommandPublisher_.publish", measured_hold)
        self.assertIn("handCommandPublisher_.publish", measured_hold)

    @unittest.skipIf(mujoco is None, "MuJoCo Python bindings are required for mesh clearance checks")
    def test_preparation_pose_keeps_left_handboard_clear_of_chest(self):
        def read_prepare_targets(path):
            launch = ET.parse(path).getroot()
            value_node = launch.find(".//arg[@name='prepare_arm_joint_target_rad']")
            value_attr = "default"
            if value_node is None:
                value_node = launch.find(".//param[@name='prepare_arm_joint_target_rad']")
                value_attr = "value"
            self.assertIsNotNone(value_node, path)
            return [float(value.strip()) for value in value_node.attrib[value_attr].strip("[]").split(",")]

        targets = read_prepare_targets(SIM_LAUNCH)
        self.assertEqual(len(targets), 14)
        self.assertEqual(targets, read_prepare_targets(TRANSPORT_LAUNCH))

        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        for name, value in (("base_x", 0.0), ("base_y", 0.15), ("base_yaw", 0.0)):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[joint]] = value

        for side, arm_targets in (("left", targets[:7]), ("right", targets[7:])):
            for index, value in enumerate(arm_targets, 1):
                joint_name = f"arm{index}_{side}_joint" if index <= 4 else f"wrist{index - 4}_{side}_joint"
                joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                data.qpos[model.jnt_qposadr[joint]] = value
        mujoco.mj_forward(model, data)

        handboard = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_handboard_v1_visual")
        chest_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chest_link")
        chest_geoms = [geom for geom in range(model.ngeom)
                       if model.geom_bodyid[geom] == chest_body and
                       model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH]
        self.assertTrue(chest_geoms)
        visual_chest_clearance = min(mujoco.mj_geomDistance(model, data, handboard, geom, 1.0, None)
                                     for geom in chest_geoms)
        self.assertGreater(
            visual_chest_clearance, 0.150,
            "the recorded IK start keeps at least 150 mm between the handboard mesh and chest mesh",
        )
        with IK_REPLAY_CSV.open(newline="") as replay_file:
            first_replay_sample = next(csv.DictReader(replay_file))
        recorded_arm_start = [float(first_replay_sample[f"arm_joint_{index}"]) for index in range(1, 15)]
        self.assertEqual(
            targets, recorded_arm_start,
            "the preparation seed must stay identical to the recorded IK replay start",
        )

        support_pad = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_tray_support_collision")
        chest_collision = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "chest_link_collision")
        self.assertGreater(model.geom_contype[support_pad], 0)
        self.assertGreater(model.geom_contype[chest_collision], 0)
        collision_clearance = mujoco.mj_geomDistance(model, data, support_pad, chest_collision, 1.0, None)
        self.assertGreater(
            collision_clearance, 0.240,
            "the active handboard support pad must retain at least 240 mm clearance from the chest collider",
        )

        arm_body_names = {
            side: {f"arm{index}_{side}_link" for index in range(1, 5)} |
                  {f"wrist{index}_{side}_link" for index in range(1, 4)} |
                  {f"{side}_handboard_v1"}
            for side in ("left", "right")
        }
        arm_geoms = {
            side: [geom for geom in range(model.ngeom)
                   if model.geom_contype[geom] > 0 and
                   mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                     model.geom_bodyid[geom]) in body_names]
            for side, body_names in arm_body_names.items()
        }
        inter_arm_clearance = min(
            mujoco.mj_geomDistance(model, data, left_geom, right_geom, 1.0, None)
            for left_geom in arm_geoms["left"]
            for right_geom in arm_geoms["right"]
        )
        self.assertGreater(inter_arm_clearance, 0.100,
                           "left and right arm collision geometry must keep a 100 mm gap")

    @unittest.skipIf(mujoco is None, "MuJoCo Python bindings are required for collision clearance checks")
    def test_safe_startup_arm_seed_and_approach_keep_collision_clearance(self):
        launch = ET.parse(SIM_LAUNCH).getroot()
        init_state = launch.find("./param[@name='robot_init_state_param']").attrib["value"]
        args = launch_argument_defaults(launch)
        init_values = [float(value.strip()) for value in
                       resolve_launch_args(init_state, args).strip().strip("[]").split(",")]
        self.assertEqual(len(init_values), 26)

        planner = launch.find("./node[@type='gensong_box_transport_planner']")
        prepare_arms = [float(value.strip()) for value in
                        planner.find("./param[@name='prepare_arm_joint_target_rad']").attrib["value"].strip("[]").split(",")]
        self.assertEqual(init_values[12:], prepare_arms)
        safe_distance = float(launch.find("./arg[@name='base_box_safe_distance']").attrib["default"])
        self.assertAlmostEqual(safe_distance, 0.66)

        model = mujoco.MjModel.from_xml_path(str(SCENE))
        data = mujoco.MjData(model)
        inactive_tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_tray_support_collision")
        model.geom_contype[inactive_tray] = 0
        model.geom_conaffinity[inactive_tray] = 0
        base_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

        for name, value in (("base_x", init_values[0]), ("base_y", init_values[1]),
                            ("base_yaw", init_values[2])):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[joint]] = value
        for index, value in enumerate(init_values[7:12]):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                      ("leg_low_joint", "leg_up_joint", "waist_low_joint",
                                       "waist_up_joint", "chest_joint")[index])
            data.qpos[model.jnt_qposadr[joint]] = value
        for side, targets in (("left", prepare_arms[:7]), ("right", prepare_arms[7:])):
            for index, value in enumerate(targets, 1):
                joint_name = f"arm{index}_{side}_joint" if index <= 4 else f"wrist{index - 4}_{side}_joint"
                joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                data.qpos[model.jnt_qposadr[joint]] = value
        mujoco.mj_forward(model, data)

        def is_robot_geom(geom):
            body = int(model.geom_bodyid[geom])
            while body > 0 and body != base_body:
                body = int(model.body_parentid[body])
            return body == base_body

        for index in range(data.ncon):
            contact = data.contact[index]
            if is_robot_geom(contact.geom1) and is_robot_geom(contact.geom2):
                self.fail("safe startup arm angles must not self-collide")

        low_targets = [0.60, 1.20, 0.60, 0.0, 0.0]
        for name, value in zip(("leg_low_joint", "leg_up_joint", "waist_low_joint", "waist_up_joint", "chest_joint"), low_targets):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[joint]] = value
        base_x = 0.8 - safe_distance
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_x")
        data.qpos[model.jnt_qposadr[joint]] = base_x
        table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_table_collision")
        mujoco.mj_forward(model, data)

        def world_half_extent(geom):
            rotation = data.geom_xmat[geom].reshape(3, 3)
            size = model.geom_size[geom]
            kind = int(model.geom_type[geom])
            if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
                return np.abs(rotation) @ size
            if kind == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                return np.full(3, size[0])
            if kind in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                extent = np.hypot(rotation[:, 0], rotation[:, 1]) * size[0] + np.abs(rotation[:, 2]) * size[1]
                return extent + (size[0] if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
            if kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                return np.sqrt((rotation * rotation) @ (size * size))
            return np.full(3, size[0])

        table_center = data.geom_xpos[table]
        table_extent = world_half_extent(table)
        clearances = []
        for geom in range(model.ngeom):
            if geom == table or not is_robot_geom(geom):
                continue
            if (model.geom_contype[geom] | model.geom_conaffinity[geom]) == 0:
                continue
            gaps = np.maximum(0.0, np.abs(data.geom_xpos[geom] - table_center) -
                              world_half_extent(geom) - table_extent)
            clearances.append(float(np.linalg.norm(gaps)))
        self.assertGreaterEqual(min(clearances), 0.05,
                                "the safe approach must retain at least 50 mm table clearance")

    def test_active_mjcf_wrist1_limits_match_urdf(self):
        urdf = ET.parse(URDF).getroot()
        urdf_limits = {}
        for side in ("left", "right"):
            name = f"wrist1_{side}_joint"
            limit = urdf.find(f"./joint[@name='{name}']/limit")
            self.assertIsNotNone(limit, name)
            urdf_limits[name] = (float(limit.attrib["lower"]), float(limit.attrib["upper"]))

        for path in (ROBOT, SCENE):
            mjcf = ET.parse(path).getroot()
            for name, expected in urdf_limits.items():
                joint = mjcf.find(f".//joint[@name='{name}']")
                self.assertIsNotNone(joint, f"{path}: {name}")
                actual = tuple(float(value) for value in joint.attrib["range"].split())
                self.assertEqual(len(actual), 2, f"{path}: {name}")
                for got, wanted in zip(actual, expected):
                    self.assertAlmostEqual(got, wanted, places=4, msg=f"{path}: {name}")

    def test_urdf_defines_centered_handboard_frames_at_wrist3(self):
        root = ET.parse(URDF).getroot()
        for side, roll in (("left", 1.570796), ("right", -1.570796)):
            name = f"{side}_handboard_v1"
            joint = root.find(f"./joint[@name='{name}_joint']")
            self.assertIsNotNone(joint)
            self.assertEqual(joint.find("./parent").attrib["link"], f"wrist3_{side}_link")
            self.assertEqual(joint.find("./child").attrib["link"], name)
            origin = joint.find("./origin")
            self.assertEqual(origin.attrib["xyz"], "0.1 0 -0.04")
            self.assertAlmostEqual(float(origin.attrib["rpy"].split()[0]), roll, places=5)

    def test_wrist_cameras_are_absent_from_urdf_and_generated_mjcf(self):
        urdf = URDF.read_text()
        self.assertNotIn("camera_wrist_left_link", urdf)
        self.assertNotIn("camera_wrist_right_link", urdf)
        for path in (ROBOT, SCENE):
            xml = path.read_text()
            self.assertNotIn("camera_wrist_left_link", xml)
            self.assertNotIn("camera_wrist_right_link", xml)

    def test_v2_robot_mjcf_matches_urdf_tools_and_has_centered_tool_sites(self):
        root = ET.parse(ROBOT).getroot()
        assets = {m.attrib["name"]: m.attrib["file"] for m in root.findall("./asset/mesh")}
        bodies = {b.attrib["name"]: b for b in root.findall(".//body")}
        for side in ("left", "right"):
            body = bodies[f"{side}_handboard_v1"]
            self.assertEqual(body.attrib["pos"], "0.1 0 -0.04")
            self.assertEqual(body.attrib["quat"], "0.70710678 0.70710678 0 0" if side == "left"
                             else "0.70710678 -0.70710678 0 0")
            self.assertEqual(assets[f"{side}_handboard_v1"], f"../meshes/{side}_handboard_v1.STL")
            tool = body.find(f"./site[@name='{side}_tool0']")
            self.assertIsNotNone(tool)
            self.assertEqual(tool.attrib["pos"], "0 0 0")
            cup = body.find(f"./geom[@name='suction_{side}_collision']")
            self.assertEqual(cup.attrib["pos"], "-0.012 0 -0.080")
            self.assertEqual(cup.attrib["quat"], "1 0 0 0")
            self.assertEqual(cup.attrib["size"], "0.026 0.013")
            suction_site = body.find(f"./site[@name='suction_{side}_site']")
            self.assertEqual(suction_site.attrib["pos"], "-0.012 0 -0.093")
            sign = 1 if side == "left" else -1
            pad = body.find(f"./geom[@name='{side}_flat_pad_collision']")
            self.assertEqual(pad.attrib["pos"], f"0 {sign * 0.0395:.4f} 0.026")
            self.assertEqual(pad.attrib["size"], "0.045 0.004 0.035")
            self.assertEqual(pad.attrib["margin"], "0.001")
            tray = body.find(f"./geom[@name='{side}_tray_support_collision']")
            self.assertEqual(tray.attrib["pos"], f"0 {-sign * 0.0445:.4f} -0.053")
            self.assertEqual(tray.attrib["size"], "0.055 0.001 0.012")
            tray_site = body.find(f"./site[@name='tray_{side}_site']")
            self.assertEqual(tray_site.attrib["pos"], f"0 {-sign * 0.0435:.4f} -0.065")
            self.assertAlmostEqual(0.0675 - abs(float(tray_site.attrib["pos"].split()[1])), 0.024, places=6)
            # With the handboard's +/-90 degree X rotation, the support must
            # be a thin horizontal shelf. Its outer edge aligns with the box
            # side at 65 mm, and its 24 mm span reaches inward under the box.
            pos = [float(value) for value in tray.attrib["pos"].split()]
            size = [float(value) for value in tray.attrib["size"].split()]
            center_y = sign * -pos[2]
            half_y = size[2]
            center_z = -abs(pos[1])
            half_z = size[1]
            outer_y = center_y + sign * half_y
            inner_y = center_y - sign * half_y
            self.assertAlmostEqual(outer_y, sign * 0.065, places=6)
            self.assertAlmostEqual(abs(outer_y - inner_y), 0.024, places=6)
            self.assertAlmostEqual(center_z + half_z, -0.0435, places=6)
            self.assertAlmostEqual(2.0 * half_z, 0.002, places=6)
        self.assertTrue(root.findall("./actuator/*"), "v2 must retain the robot actuators")

    def test_planner_uses_tool_side_extent_for_suction_and_pad_carry(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp").read_text()
        self.assertIn('nodeHandle_.param("handboard_side_contact_offset_y", handboardSideContactOffsetY_, 0.0435)', planner)
        self.assertIn("makeGensongOppositeFlatPadContactOffsetY", planner)
        self.assertIn("suctionContactXOffset_, makeGensongOppositeFlatPadContactOffsetY", planner)
        self.assertIn("sideSign * 0.05", planner)
        self.assertIn("startupRetreatForPreparation_", planner)
        self.assertIn("-0.5 * boxSizeZ_ + 0.061", planner)
        self.assertIn("const Pose& supportPose = arm == suctionArm ? suctionPulled : oppositeClamp", planner)
        self.assertIn("isGensongSuctionPadCarrySupportValid(", planner)
        helpers = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/include/"
                   "humanoid_wheel_interface_ros/GensongBoxTransportHelpers.h").read_text()
        self.assertIn("const Eigen::Vector3d boxBottomEdge", helpers)
        self.assertIn("Eigen::Vector3d(0.0, sideSign * trayToolOutsideOffset, 0.0)", helpers)
        self.assertIn("result.position.z() += insertionDepth + 0.0435", helpers)

    def test_live_verifier_counts_each_real_contact_as_box_support_and_checks_neighbor_in_world_frame(self):
        verifier = (PACKAGE / "scripts/verify_gensong_live_transport.py").read_text()
        self.assertIn(
            "any_tool_support=any(latest[key] is True for key in (",
            verifier,
        )
        self.assertIn(
            "box_supported=latest['table_contact'] is True or any_tool_support",
            verifier,
        )
        self.assertIn(
            "unsupported=carrying and not box_supported and latest['suction'] is not True",
            verifier,
        )
        self.assertNotIn("abs(latest['neighbor_gap'])>.003", verifier)
        self.assertIn("Simultaneous MuJoCo neighbor contact", verifier)

    def test_neighbor_gap_feedback_uses_world_y_for_world_aligned_place_targets(self):
        mujoco_node = (REPO / "src/mujoco/src/mujoco_node.cc").read_text()
        start = mujoco_node.index("if (box_collision_geom >= 0 && adjacent_box_geom >= 0)")
        end = mujoco_node.index("box_neighbor_gap_pub.publish(gap);", start)
        gap_calculation = mujoco_node[start:end]
        self.assertIn("const double world_y[3] = {0.0, 1.0, 0.0};", gap_calculation)
        self.assertIn("world_y[axis]", gap_calculation)
        self.assertNotIn("robot_root_body", gap_calculation)
        self.assertNotIn("base_y[axis]", gap_calculation)

    def test_grasp_orients_tools_at_wide_clearance_then_lifts_from_the_side_clamp(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp").read_text()
        self.assertIn('nodeHandle_.param("preorientation_y_clearance_extra", preorientationYClearanceExtra_, 0.0)', planner)
        self.assertIn("suctionRequestedClearanceY = orientationClearanceY + preorientationYClearanceExtra_", planner)
        self.assertIn("workYAlignedHigh", planner)
        self.assertIn("supportEntryRotated", planner)
        self.assertIn("supportAlignY", planner)
        self.assertIn("supportApproach", planner)
        self.assertIn("openedInterBoxGap = adjacentBoxGapY_ + tableEdgePullDistance_", planner)
        self.assertIn("pendingSuctionEngageIndex_ = waypoints.size()", planner)
        self.assertIn("pendingSuctionReleaseIndex_ = std::numeric_limits<std::size_t>::max()", planner)
        self.assertIn("DualPose supportClamp = supportApproach", planner)
        self.assertIn("supportClamp[supportArm] = oppositeClamp", planner)
        self.assertIn("const std::size_t carrySupportHandoffIndex = supportClampIndex;", planner)
        self.assertIn("supportHandoffAnchoredFromMeasuredPads", planner)
        self.assertNotIn("rotateAtSideSafety", planner)
        self.assertIn("canReleaseGensongSuctionAtSupportHandoff(", planner)
        self.assertIn("makeGensongSuctionPullWaypointPositions", planner)
        self.assertIn("makeGensongSuctionPullTargetNeighborGap(", planner)
        self.assertIn("initialNeighborGap = selectGensongPlanningNeighborGap(", planner)
        self.assertIn("remainingPull = execution_.suctionPullTargetNeighborGapY - contactNeighborGap", planner)
        self.assertIn("Suction pull gap correction", planner)

        recorder = (PACKAGE / "scripts/record_gensong_box_transport.py").read_text()
        self.assertIn("opened_slot = ADJACENT_BOX_GAP + PULL", recorder)
        self.assertIn("if step_deg > 45.0:", recorder)
        self.assertIn("Halfway lower-side insertion", recorder)

    def test_suction_release_waits_until_table_supported_place(self):
        planner = TRANSPORT_PLANNER.read_text()
        release_start = planner.index(
            "if (execution_.kind == ExecutionKind::PLACE &&\n"
            "          execution_.targetIndex == execution_.placeSetDownIndex &&\n"
            "          carrySession_.suctionHeldUntilSupportHandoff)"
        )
        release_end = planner.index(
            "if (execution_.kind == ExecutionKind::GRASP &&\n"
            "          execution_.targetIndex == execution_.suctionEngageIndex",
            release_start,
        )
        release_block = planner[release_start:release_end]
        self.assertIn("placeSetDownSupportConsistent", release_block)
        self.assertIn("supportDwellComplete", release_block)
        self.assertIn("canReleaseGensongSuctionAtStableTableSupport(", release_block)
        self.assertIn("hasStableGensongPlaceSetDownSupport(", release_block)
        self.assertIn("publishSuctionCommandUnlocked(false);", release_block)
        self.assertIn("bool placeSetDownSupportConsistent = !useSimulatorBoxFeedback_ || boxTableContact_;", planner)

    def test_suction_pull_rebases_remaining_waypoints_before_pad_entry(self):
        planner = TRANSPORT_PLANNER.read_text()
        self.assertIn("pendingSuctionPullEndIndex_ = waypoints.size() - 1u", planner)
        self.assertIn("safetyIndex = execution_.suctionPullEndIndex + 1u", planner)
        self.assertIn("measuredPullEnd = translateGensongPoseAlongBaseY(measuredContact, remainingPull)", planner)
        self.assertIn("execution_.suctionPullWaypointsPrepared = true", planner)

    def test_suction_and_opposite_pad_stay_engaged_for_carry(self):
        planner = TRANSPORT_PLANNER.read_text()
        grasp_start = planner.index("bool buildAndStartGraspUnlocked(")
        grasp_end = planner.index("bool startPlaceUnlocked(", grasp_start)
        grasp = planner[grasp_start:grasp_end]
        self.assertIn("DualPose supportClamp = supportApproach", grasp)
        self.assertIn("supportClamp[supportArm] = oppositeClamp", grasp)
        self.assertIn("supportPose = arm == suctionArm ? suctionPulled : oppositeClamp", grasp)
        self.assertIn("const std::size_t carrySupportHandoffIndex = supportClampIndex;", grasp)
        self.assertNotIn("suctionReleaseRetreat", grasp)
        self.assertNotIn("rotateAtSideSafety", grasp)

    def test_scene_starts_boxes_inboard_and_pull_exposes_bottom(self):
        root = ET.parse(SCENE).getroot()
        table = root.find(".//body[@name='transport_table_body']")
        box = root.find(".//body[@name='transport_box_body']")
        self.assertIsNotNone(table)
        self.assertIsNotNone(box)
        box_x, box_y = map(float, box.attrib["pos"].split()[:2])
        box_half_x, box_half_y_local, box_half_z_local = map(float, box.find("./geom[@name='transport_box_collision']").attrib["size"].split())
        box_half_y = box_half_z_local
        table_x, table_y = map(float, table.attrib["pos"].split()[:2])
        table_edge_y = table_y - 0.010
        table_edge_x_min = table_x - 0.125
        expected_release_margin = table_edge_y - (box_y + 0.120)
        self.assertGreaterEqual(expected_release_margin, 0.075)
        self.assertAlmostEqual((box_x - box_half_x) - table_edge_x_min, -0.049, places=4)
        self.assertEqual((table_x, table_y), (0.825, 0.2095))
        self.assertEqual((box_x, box_y), (0.8, 0.0))
        self.assertAlmostEqual(float(box.attrib["pos"].split()[2]) - 0.115, 0.864, places=4)
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp").read_text()
        self.assertIn('nodeHandle_.param("table_edge_pull_distance", tableEdgePullDistance_, 0.120)', planner)
        self.assertIn('makeGensongMinimumTrayEdgePullDistance(trayUnderlapDepth_, trayEdgeSafetyGap_, trayCollisionMargin_)', planner)
        self.assertIn("const Pose& supportPose = arm == suctionArm ? suctionPulled : oppositeClamp", planner)
        self.assertIn('orientationClearance[suctionArm].position.z() = orientationClearanceHeight', planner)
        self.assertIn('suctionApproachAbove.position.z() = suctionPreContact.position.z()', planner)
        self.assertIn("translateGensongPoseAlongBaseY(initialBoxPose, tableEdgePullDistance_)", planner)
        self.assertIn("carrySupportHandoffIndex", planner)
        helpers = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/include/"
                   "humanoid_wheel_interface_ros/GensongBoxTransportHelpers.h").read_text()
        self.assertIn("const Eigen::Vector3d boxBottomEdge", helpers)
        self.assertIn("result.position.z() += insertionDepth + 0.0435", helpers)
        renderer = (PACKAGE / "scripts/render_gensong_wheel_v2_review.py").read_text()
        self.assertIn("BOX_START = np.array([0.8, 0.0, 0.979])", renderer)
        self.assertIn("TABLE_EDGE_Y = 0.1995", renderer)
        self.assertIn('("base_y", y)', renderer)
        self.assertIn("box[1] += PULL", renderer)
        recorder = (PACKAGE / "scripts/record_gensong_box_transport.py").read_text()
        self.assertIn("PULL = 0.120", recorder)
        self.assertIn('"suction_left_collision"', recorder)
        self.assertIn('"left_tray_support_collision", "right_flat_pad_collision"', recorder)
        self.assertIn("tray_top = box + np.array([0.0, 0.0, -BOX_HALF[2]])", renderer)

    def test_start_box_is_separated_from_fixed_placement_neighbor(self):
        root = ET.parse(SCENE).getroot()
        target = root.find(".//body[@name='transport_box_body']")
        adjacent = root.find(".//body[@name='adjacent_box_body']")
        self.assertIsNotNone(target)
        self.assertIsNotNone(adjacent)
        self.assertIsNone(adjacent.find("./freejoint"))
        self.assertIsNone(adjacent.find("./inertial"))
        target_y = float(target.attrib["pos"].split()[1])
        adjacent_y = float(adjacent.attrib["pos"].split()[1])
        half_y = float(target.find("./geom[@name='transport_box_collision']").attrib["size"].split()[2])
        self.assertAlmostEqual(target_y - adjacent_y - 2.0 * half_y, 0.0, places=6)
        self.assertEqual(target.attrib["pos"].split()[0], "0.8")
        self.assertEqual(adjacent.attrib["pos"].split()[0], "0.8")
        generator = (PACKAGE / "scripts/generate_gensong_wheel_v2_mjcf.py").read_text()
        self.assertIn('"name": "transport_box_body", "pos": "0.8 0 0.979"', generator)
        self.assertIn('"name": "adjacent_box_body", "pos": "0.8 -0.399 0.979"', generator)
        self.assertNotIn('adjacent.append(ET.Element("freejoint"', generator)
        verifier = (PACKAGE / "scripts/verify_gensong_ik_replay.py").read_text()
        self.assertRegex(verifier, r'parser\.add_argument\("--start-x", type=float, default=0\.800\)')
        self.assertRegex(verifier, r'parser\.add_argument\("--start-y", type=float, default=0\.000\)')
        self.assertRegex(verifier, r'parser\.add_argument\("--start-z", type=float, default=0\.979\)')
        self.assertIn("publish_box_pose(box_pub, args.start_x, args.start_y, args.start_z, args.start_yaw)", verifier)
        self.assertIn("publish_box_pose(place_pub, args.goal_x, args.goal_y, args.goal_z, args.goal_yaw)", verifier)
        self.assertIn("target = (args.goal_x, args.goal_y, args.goal_z)", verifier)
        for body in (target, adjacent):
            collision = body.find("./geom[@name='%s']" % (
                "transport_box_collision" if body is target else "adjacent_box_collision"))
            self.assertEqual(collision.attrib["margin"], "0")

        recorder = (PACKAGE / "scripts/record_gensong_box_transport.py").read_text()
        self.assertIn("PULL = 0.120", recorder)
        suction_pull = recorder.index("for pull_index in range(1, 7):")
        suction_release = recorder.index('replay.frame("12  Suction OFF')
        outside_pose = recorder.index('replay.arm_segment("13a  Suction hand retreats along +Y after release"')
        pad_rotation = recorder.index('"14a  Flat-pad wrist rotates at the X-safe entry pose after the pull"')
        pad_alignment = recorder.index('"14b  Opposite arm aligns with the opened slot while X-clear"')
        slot_entry = recorder.index('replay.arm_segment("14d  Opposite arm advances along X through the opened inter-box slot')
        self.assertLess(suction_pull, suction_release)
        self.assertLess(suction_release, outside_pose)
        self.assertLess(outside_pose, pad_rotation)
        self.assertLess(pad_rotation, pad_alignment)
        self.assertLess(pad_alignment, slot_entry)

    def test_box_freejoint_uses_planner_semantic_xyz_axes(self):
        root = ET.parse(SCENE).getroot()
        box = root.find(".//body[@name='transport_box_body']")
        self.assertNotIn("quat", box.attrib)
        for geom_name in ("transport_box_visual", "transport_box_collision"):
            geom = box.find(f"./geom[@name='{geom_name}']")
            self.assertEqual(geom.attrib["quat"], "0.70710678 0.70710678 0 0")

        renderer = (PACKAGE / "scripts/render_gensong_wheel_v2_review.py").read_text()
        self.assertIn("[1.0, 0.0, 0.0, 0.0]", renderer)

    def test_mujoco_gensong_startup_preserves_scene_freejoint_qpos(self):
        mujoco_source = (REPO / "src/mujoco/src/mujoco_node.cc").read_text()
        scene_qpos_seed = "qpos_init.assign(m->qpos0, m->qpos0 + m->nq);"
        self.assertGreaterEqual(
            mujoco_source.count(scene_qpos_seed), 3,
            "Gensong startup, robot-state loading, and fallback must retain freejoint scene poses",
        )

    def test_startup_retreat_skips_preparation_height_hold_until_prepared(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        update = planner.split("void updateBaseApproachUnlocked(", 1)[1].split(
            "void updatePlaceBaseApproachUnlocked(", 1)[0]
        first_command_branch = update.split("if (!baseApproachCommandSent_) {", 1)[1].split("return;", 1)[0]
        self.assertIn(
            "if (!startupRetreatForPreparation_)", first_command_branch,
            "the startup retreat must hold the measured robot state before the preparation target exists",
        )

    def test_place_unloads_tray_down_and_flat_pad_up_before_withdrawing(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        place = planner.split("bool buildAndStartPlaceExecutionUnlocked(", 1)[1].split(
            "void publishReturnTorsoCommandUnlocked(", 1)[0]
        right_targets = place.split("const auto rightUnloadTargets", 1)[1].split(
            "DualPose rightRelief", 1)[0]
        self.assertRegex(
            right_targets,
            r'suctionArmSide_ == "right"\s*\?\s*makeGensongTraySupportUnloadTargets\([\s\S]*?\)\s*:\s*makeGensongFlatPadSupportUnloadTargets\([\s\S]*?\)',
        )
        right_drop = place.index("rightRelief[1].position = rightUnloadTargets[0]")
        right_slide = place.index("rightUnload[1].position = rightUnloadTargets[1]")
        right_withdraw = place.index("rightClearX[1].position.x() =")
        right_lift = place.index("rightLift[1].position.z() += 0.02")
        self.assertLess(right_drop, right_slide)
        self.assertLess(right_slide, right_withdraw)
        self.assertLess(right_slide, right_lift)
        self.assertLess(right_lift, right_withdraw)

        left_targets = place.split("const auto leftUnloadTargets", 1)[1].split(
            "DualPose leftRelief", 1)[0]
        self.assertRegex(
            left_targets,
            r'suctionArmSide_ == "left"\s*\?\s*makeGensongTraySupportUnloadTargets\([\s\S]*?\)\s*:\s*makeGensongFlatPadSupportUnloadTargets\([\s\S]*?\)',
        )
        left_drop = place.index("DualPose leftRelief = makeGensongPlaceLeftTrayUnloadWaypoint(")
        left_slide = place.index("leftUnload[0].position = leftUnloadTargets[1]")
        left_lift = place.index("leftLift[0].position.z() += 0.02")
        left_withdraw = place.index("leftClearX[0].position.x() =")
        self.assertLess(left_drop, left_slide)
        self.assertLess(left_slide, left_lift)
        self.assertLess(left_lift, left_withdraw)
        self.assertIn(
            "const double trayUnloadLateralRetreat = makeGensongMinimumTrayEdgePullDistance(", place,
            "both tools should move only far enough to clear the physical support lip",
        )
        self.assertIn("place[1].position, 0.010, trayUnloadLateralRetreat, -1.0", right_targets)
        self.assertIn("rightLift[0].position, 0.010, trayUnloadLateralRetreat, 1.0", left_targets)

        for launch in (
            REPO / "src/humanoid-control/humanoid_controllers/launch/load_gensong_mujoco_sim.launch",
            REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/launch/gensong_box_transport.launch",
        ):
            root = ET.parse(launch).getroot()
            clearance = root.find("./arg[@name='place_table_clearance_min']")
            self.assertIsNotNone(clearance)
            self.assertEqual(clearance.attrib["default"], "0.005")

        staging = planner.split("void updatePlacePusherTargetsFromMeasuredGapUnlocked(", 1)[1].split(
            "bool buildAndStartPlaceExecutionUnlocked(", 1)[0]
        self.assertIn(
            "position.x() = measuredTools[0].position.x()", staging,
            "post-flip side staging must retain measured reachable X before the separate box-center alignment",
        )

    def test_place_x_alignment_rebases_at_start_and_waits_for_each_small_step(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        transition = planner.split("const std::size_t nextIndex = execution_.targetIndex + 1u;", 1)[1].split(
            "if (enteringOutsideFace", 1)[0]
        self.assertIn(
            "nextIndex == execution_.placePusherXAlignmentStartIndex", transition,
            "the measured X correction must be inserted before the first X-alignment waypoint",
        )
        self.assertIn("makeGensongPlaceXAlignmentWaypointPositions(", planner)

        gates = planner.split("const bool placeNearBox =", 1)[1].split("const auto& target =", 1)[0]
        self.assertIn("placeXAlignmentStep", gates)
        self.assertIn("placeXAlignmentPositionTolerance", gates)
        self.assertIn(
            ": placeXAlignmentStep ? placeXAlignmentPositionTolerance", gates,
            "each X step needs a tight arrival gate before the next step is published",
        )

    def test_place_side_descent_uses_confirmed_short_vertical_steps(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        place = planner.split("bool buildAndStartPlaceExecutionUnlocked(", 1)[1].split(
            "void publishReturnTorsoCommandUnlocked(", 1)[0]
        self.assertIn(
            "makeGensongPlaceDescentWaypointPositions(", place,
            "the outside-face drop after wrist rotation must not command a single 70+ mm jump",
        )
        self.assertIn("for (const double descentZ : descentZPositions)", place)

    def test_place_lifts_above_the_box_in_short_steps_before_wrist_flip(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        place = planner.split("bool buildAndStartPlaceExecutionUnlocked(", 1)[1].split(
            "void publishReturnTorsoCommandUnlocked(", 1)[0]
        self.assertIn("makeGensongPlaceVerticalWaypointPositions(", place)
        self.assertIn(
            "leftClearX[0].position.z(), clearHighTargetZ, kGensongPlacePreFlipLiftMaxWaypointStepM)",
            place,
        )
        self.assertIn("for (const double clearHighZ : clearHighZPositions)", place)
        self.assertIn(
            "gensongPlacePreFlipClearanceLiftPositionTolerance(graspPositionTolerance_)", planner
        )
        self.assertIn(
            ": placeWristClearanceLiftStep ? placeWristClearanceLiftPositionTolerance", planner
        )

    def test_place_preflip_lift_gate_is_not_capped_by_grasp_contact_tolerance(self):
        helpers = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/include/"
                   "humanoid_wheel_interface_ros/GensongBoxTransportHelpers.h").read_text()
        helper = helpers.split("inline double gensongPlacePreFlipClearanceLiftPositionTolerance(", 1)[1].split(
            "\n}", 1)[0]
        self.assertIn("std::max(graspPositionTolerance, clearanceLiftTolerance)", helper)

    def test_place_rebuilds_high_clearance_after_wrist_origin_shift(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        reorientation = planner.split("const DualPose measuredWristFlipPose", 1)[1].split(
            "++execution_.targetIndex", 1)[0]
        self.assertIn(
            "makeGensongPlaceVerticalWaypointPositions(", reorientation,
            "a wrist turn can lower the measured tool origin; recover height before lateral staging",
        )
        self.assertIn("placePusherOutsideLiftStartIndex", reorientation)
        self.assertIn("flatPadOrientationStage", reorientation)

    def test_post_flip_measured_anchor_uses_the_small_recovery_gate(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        reorientation = planner.split("const DualPose measuredWristFlipPose", 1)[1].split(
            "++execution_.targetIndex", 1)[0]
        self.assertIn(
            "execution_.placePusherOutsideLiftStartIndex = flatHighIndex;", reorientation,
            "the first measured post-flip anchor also needs the 10 mm settle gate after control-mode switching",
        )

    def test_postflip_ik_uses_box_envelope_clearance_after_the_lateral_stage(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        solver = planner.split("void publishPlaceJointSpaceWaypointUnlocked(", 1)[1].split(
            "void publishWaypointUnlocked(", 1)[0]
        self.assertIn(
            "isGensongPlacePreFlipLiftToolSeparatedFromBox(", solver,
            "high-clearance IK must remain available during the first descent steps while the tool envelope is above the box",
        )
        self.assertIn("placePreFlipClearanceBoxPose", solver)
        self.assertIn("kGensongPlacePreFlipLiftBoxClearanceM", solver)
        self.assertIn("gensongPlaceJointWaypointIkPositionTolerance(true)", solver)

    def test_place_wrist_turn_has_a_motion_timeout_longer_than_cartesian_waypoints(self):
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/"
                   "GensongBoxTransportPlanner.cpp").read_text()
        wrist_stage = planner.split(
            "if (execution_.kind == ExecutionKind::PLACE &&\n        execution_.targetIndex == execution_.placeArmReorientationIndex)",
            1,
        )[1].split("const std::size_t flatHighIndex", 1)[0]
        self.assertIn(
            "gensongPlaceWristReorientationTimeoutSec(waypointTimeoutSec_)", wrist_stage,
            "the joint-space half-turn needs its own motion timeout; 30 s expired just before the measured wrist settled",
        )

    def test_scene_uses_legacy_compatible_body_welds_for_suction(self):
        root = ET.parse(SCENE).getroot()
        for side in ("left", "right"):
            weld = root.find(f"./equality/weld[@name='suction_{side}_weld']")
            self.assertIsNotNone(weld)
            self.assertEqual(weld.attrib.get("body1"), f"{side}_handboard_v1")
            self.assertEqual(weld.attrib.get("body2"), "transport_box_body")
            self.assertNotIn("site1", weld.attrib)
            self.assertNotIn("site2", weld.attrib)
        mujoco_source = (REPO / "src/mujoco/src/mujoco_node.cc").read_text()
        self.assertIn("eq_data + mjNEQDATA * selected_weld", mujoco_source)
        self.assertIn("mju_rotVecMatT", mujoco_source)

    def test_scene_keeps_table_level_feet_down_and_robot_clearance(self):
        root = ET.parse(SCENE).getroot()
        table = root.find(".//body[@name='transport_table_body']")
        visual = table.find("./geom[@name='transport_table_visual']")
        collision = table.find("./geom[@name='transport_table_collision']")
        self.assertEqual(table.attrib["quat"], "0.70710678 0 0 -0.70710678")
        self.assertEqual(visual.attrib["quat"], "0.70710678 0.70710678 0 0")
        self.assertEqual(visual.attrib["pos"], "0 -0.125 -0.864")
        self.assertEqual(collision.attrib["size"], "0.99 0.5 0.029")
        self.assertEqual(collision.attrib["pos"], "1 0.375 -0.029")
        node = (REPO / "src/mujoco/src/mujoco_node.cc").read_text()
        self.assertIn("mj_geomDistance", node)
        self.assertIn("/table_clearance", node)
        planner = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp").read_text()
        self.assertIn("tableClearance", planner)
        self.assertIn("0.03", planner)

    def test_scene_default_camera_frames_robot_and_box_work_area(self):
        scene = ET.parse(REPO / "gensong_asseets/gsrobot_description/mjcf/gensong_wheel_v2_scene.xml").getroot()
        statistic = scene.find("./statistic")
        self.assertIsNotNone(statistic)
        self.assertEqual(statistic.attrib["center"], "0.8 0 0.95")
        self.assertEqual(statistic.attrib["extent"], "2.2")

    def test_launch_uses_v2_model_and_preserves_suction_topic(self):
        launch = ET.parse(REPO / "src/humanoid-control/humanoid_controllers/launch/load_gensong_mujoco_sim.launch").getroot()
        args = {a.attrib["name"]: a.attrib.get("default") for a in launch.findall("./arg")}
        self.assertTrue(args["urdfFile"].endswith("gensong_wheel_v2.urdf"))
        self.assertTrue(args["sceneFile"].endswith("gensong_wheel_v2_scene.xml"))
        self.assertEqual(args["suction_command_topic"], "/suction_controller/command")
        self.assertEqual(args["suction_contact_x_offset"], "0.0")
        self.assertEqual(args["suction_contact_z_offset"], "0.0")
        self.assertEqual(args["table_edge_pull_distance"], "0.120")
        self.assertEqual(args["adjacent_box_gap_y"], "0.0")
        planner = launch.find("./node[@type='gensong_box_transport_planner']")
        self.assertEqual(planner.find("./param[@name='prepare_low_joint_target_rad']").attrib["value"],
                         "[0.60, 1.20, 0.60, 0.0, 0.0]")
        self.assertEqual(args["suction_contact_position_tolerance"], "0.008")
        self.assertEqual(args["suction_contact_orientation_tolerance_rad"], "0.03")
        self.assertEqual(args["grasp_support_position_tolerance"], "0.025")
        self.assertEqual(args["handboard_side_contact_offset_y"], "0.0435")
        self.assertEqual(args["table_clearance_min"], "0.03")
        self.assertEqual(args["base_box_safe_distance"], "0.66")
        self.assertEqual(args["base_approach_lateral_offset_y"], "0.205")
        self.assertEqual(args["base_approach_position_tolerance"], "0.005")
        init_state = launch.find("./param[@name='robot_init_state_param']").attrib["value"]
        init_state_values = [value.strip() for value in init_state.strip().strip("[]").split(",")]
        self.assertEqual(init_state_values[:3], ["$(arg gensong_initial_base_x)",
                                                 "$(arg gensong_initial_base_y)",
                                                 "$(arg gensong_initial_base_yaw)"])
        self.assertEqual(args["gensong_initial_base_x"], "0.20")
        self.assertEqual(args["gensong_initial_base_y"], "0.12")
        self.assertEqual(args["gensong_initial_base_yaw"], "0.0")
        transport_launch = ET.parse(REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/launch/gensong_box_transport.launch").getroot()
        transport_args = {a.attrib["name"]: a.attrib.get("default") for a in transport_launch.findall("./arg")}
        self.assertEqual(transport_args["base_box_safe_distance"], "0.66")
        self.assertEqual(transport_args["grasp_support_position_tolerance"], "0.025")
        self.assertEqual(transport_args["base_approach_lateral_offset_y"], "0.205")
        self.assertEqual(transport_args["base_approach_position_tolerance"], "0.005")
        renderer = (REPO / "gensong_asseets/gsrobot_description/scripts/render_gensong_wheel_v2_review.py").read_text()
        self.assertIn("BASE_LATERAL_OFFSET_Y = 0.05", renderer)
        self.assertIn("set_base(model, data, 0.0, BASE_LATERAL_OFFSET_Y)", renderer)
        self.assertIn("BOX_START[0] - 0.66", renderer)
        planner_source = (REPO / "src/humanoid-wheel-control/humanoid_wheel_interface_ros/src/GensongBoxTransportPlanner.cpp").read_text()
        self.assertIn('nodeHandle_.param("base_approach_lateral_offset_y", baseApproachLateralOffsetY_, 0.205)', planner_source)
        prepared_arms = [float(value.strip()) for value in
                         planner.find("./param[@name='prepare_arm_joint_target_rad']").attrib["value"].strip("[]").split(",")]
        self.assertEqual([float(value) for value in init_state_values[12:]], prepared_arms)
        self.assertEqual(args["base_box_safe_distance"], "0.66")
        self.assertEqual(transport_args["base_box_safe_distance"], "0.66")


if __name__ == "__main__":
    unittest.main()
