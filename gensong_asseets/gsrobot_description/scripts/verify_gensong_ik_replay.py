#!/usr/bin/env python3
"""Run and verify the offline IK trajectory through the live ROS controller."""
import math
import argparse
import re
import sys
import time

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float64, String
from std_srvs.srv import Trigger


latest = {"odom": None, "box": None, "status": "", "suction": None, "gap": None, "clearance": None}
base_reference = None
max_base_position_drift = 0.0
max_base_yaw_drift = 0.0


def odom_cb(msg):
    global max_base_position_drift, max_base_yaw_drift
    latest["odom"] = msg
    if base_reference is not None:
        pose = msg.pose.pose
        max_base_position_drift = max(
            max_base_position_drift,
            math.hypot(pose.position.x - base_reference[0], pose.position.y - base_reference[1]))
        max_base_yaw_drift = max(
            max_base_yaw_drift, abs(math.atan2(math.sin(yaw_of(pose.orientation) - base_reference[2]),
                                               math.cos(yaw_of(pose.orientation) - base_reference[2]))))


def box_cb(msg):
    latest["box"] = msg


def status_cb(msg):
    latest["status"] = msg.data


def bool_cb(msg):
    latest["suction"] = bool(msg.data)


def gap_cb(msg):
    latest["gap"] = float(msg.data)


def clearance_cb(msg):
    latest["clearance"] = float(msg.data)


def state_of(message):
    match = re.search(r"\bstate=([A-Z_]+)", message)
    return match.group(1) if match else "UNKNOWN"


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def target_from_world(odom, wx, wy):
    p, q = odom.pose.pose.position, odom.pose.pose.orientation
    yaw = yaw_of(q)
    dx, dy = wx - p.x, wy - p.y
    return math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy


def publish_box_pose(pub, wx, wy, z, yaw):
    x, y = target_from_world(latest["odom"], wx, wy)
    msg = PoseStamped()
    msg.header.frame_id = "base_link"
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = x, y, z
    msg.pose.orientation.w = math.cos(yaw * 0.5)
    msg.pose.orientation.z = math.sin(yaw * 0.5)
    for _ in range(8):
        msg.header.stamp = rospy.Time.now()
        pub.publish(msg)
        rospy.sleep(0.05)


def main():
    global base_reference
    rospy.init_node("gensong_ik_replay_verifier", anonymous=True)
    parser = argparse.ArgumentParser(description="Verify an endpoint-retargeted IK replay")
    parser.add_argument("--start-x", type=float, default=0.800)
    parser.add_argument("--start-y", type=float, default=0.000)
    parser.add_argument("--start-z", type=float, default=0.979)
    parser.add_argument("--start-yaw", type=float, default=0.0)
    parser.add_argument("--goal-x", type=float, default=0.800)
    parser.add_argument("--goal-y", type=float, default=0.000)
    parser.add_argument("--goal-z", type=float, default=0.979)
    parser.add_argument("--goal-yaw", type=float, default=0.0)
    parser.add_argument("--topic-driven", action="store_true",
                        help="start on /box_pose and resume from the airborne hold on /place_box_pose")
    parser.add_argument("--expect-base-alignment", action="store_true",
                        help="require a retreat and approach before the IK replay starts")
    parser.add_argument("--expected-final-base-x", type=float)
    parser.add_argument("--expected-final-base-y", type=float)
    parser.add_argument("--expected-final-base-yaw", type=float)
    parser.add_argument("--expect-base-stationary", action="store_true",
                        help="require the base to stay within 20 mm and 0.03 rad of its starting pose")
    args, _unknown = parser.parse_known_args(rospy.myargv()[1:])
    rospy.Subscriber("/odom", Odometry, odom_cb, queue_size=1)
    rospy.Subscriber("/transport_box/ground_truth_pose", PoseStamped, box_cb, queue_size=1)
    rospy.Subscriber("/gensong_box_transport/status", String, status_cb, queue_size=1)
    rospy.Subscriber("/suction_controller/attached", Bool, bool_cb, queue_size=1)
    rospy.Subscriber("/transport_box/neighbor_gap_y", Float64, gap_cb, queue_size=1)
    rospy.Subscriber("/table_clearance", Float64, clearance_cb, queue_size=1)
    box_pub = rospy.Publisher("/box_pose", PoseStamped, queue_size=1)
    place_pub = rospy.Publisher("/place_box_pose", PoseStamped, queue_size=1)

    rospy.loginfo("Waiting for MuJoCo, planner status, and a fresh table-clearance reading")
    rospy.wait_for_service("/gensong_box_transport_status", timeout=180.0)
    status = rospy.ServiceProxy("/gensong_box_transport_status", Trigger)
    replay = None
    if not args.topic_driven:
        rospy.wait_for_service("/replay_gensong_ik_trajectory", timeout=180.0)
        replay = rospy.ServiceProxy("/replay_gensong_ik_trajectory", Trigger)
    deadline = time.monotonic() + 180.0
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        if (latest["odom"] is not None and latest["box"] is not None and latest["status"] and
                latest["clearance"] is not None and math.isfinite(latest["clearance"])):
            break
        rospy.sleep(0.2)
    else:
        raise RuntimeError("Timed out waiting for simulator data and clearance")

    initial = status()
    print("INITIAL", initial.message, flush=True)
    if state_of(initial.message) != "IDLE":
        raise RuntimeError("Planner did not start in IDLE: " + initial.message)
    initial_odom = latest["odom"]
    initial_x = initial_odom.pose.pose.position.x
    initial_y = initial_odom.pose.pose.position.y
    initial_yaw = yaw_of(initial_odom.pose.pose.orientation)
    base_reference = (initial_x, initial_y, initial_yaw)

    # The initial and placement poses are separate planning inputs. The default
    # keeps the reference pair; pass --goal-x 0.830 to check endpoint retargeting.
    publish_box_pose(box_pub, args.start_x, args.start_y, args.start_z, args.start_yaw)
    if args.topic_driven:
        if args.expect_base_alignment:
            alignment_deadline = time.monotonic() + 180.0
            observed_phases = set()
            last_alignment_report = 0.0
            while not rospy.is_shutdown():
                current = status().message
                state = state_of(current)
                phase_match = re.search(r"\bbase_alignment_phase=([A-Z_]+)", current)
                if phase_match and phase_match.group(1) in ("RETREAT", "APPROACH"):
                    observed_phases.add(phase_match.group(1))
                if state == "FAULT":
                    raise RuntimeError("Base alignment entered FAULT: " + current)
                if state == "IDLE" and "Robot base is outside the IK replay start pose" in current:
                    raise RuntimeError("Base alignment was rejected instead of retreating and approaching: " +
                                       current)
                if state == "REPLAYING_IK_TRAJECTORY":
                    if observed_phases != {"RETREAT", "APPROACH"}:
                        raise RuntimeError("Replay started without completing both base alignment phases: " +
                                           repr(observed_phases))
                    print("BASE_ALIGNMENT_COMPLETED", current, flush=True)
                    break
                if "failure=none" not in current:
                    raise RuntimeError("Controller failed before base alignment completed: " + current)
                if time.monotonic() >= alignment_deadline:
                    raise RuntimeError("Base alignment did not complete: " + current)
                now = time.monotonic()
                if now - last_alignment_report > 5.0:
                    print("STATUS_DURING_BASE_ALIGNMENT", current, flush=True)
                    last_alignment_report = now
                rospy.sleep(0.1)
        hold_deadline = time.monotonic() + 180.0
        last_hold_report = 0.0
        while not rospy.is_shutdown():
            current = status().message
            state = state_of(current)
            if state == "FAULT" or "failure=none" not in current:
                raise RuntimeError("Controller entered FAULT before airborne hold: " + current)
            if state == "WAITING_FOR_PLACE_POSE":
                break
            if time.monotonic() >= hold_deadline:
                raise RuntimeError("Replay did not reach its airborne carry hold: " + current)
            now = time.monotonic()
            if now - last_hold_report > 5.0:
                print("STATUS_BEFORE_HOLD", current, flush=True)
                last_hold_report = now
            rospy.sleep(0.1)

        if latest["box"] is None:
            raise RuntimeError("No kinematic box pose was published at the airborne hold")
        held_pose = latest["box"].pose
        held_clearance = held_pose.position.z - args.start_z
        if held_clearance < 0.10:
            raise RuntimeError("Airborne checkpoint is not sufficiently above the source pose: " +
                               repr((held_pose.position.z, args.start_z, held_clearance)))
        rospy.sleep(0.5)
        held_pose_after = latest["box"].pose
        hold_drift = math.sqrt((held_pose_after.position.x - held_pose.position.x) ** 2 +
                               (held_pose_after.position.y - held_pose.position.y) ** 2 +
                               (held_pose_after.position.z - held_pose.position.z) ** 2)
        if hold_drift > 0.005:
            raise RuntimeError("Box drifted more than 5 mm while waiting for place_box_pose: " +
                               repr(hold_drift))
        print("AIRBORNE_HOLD", {"z_m": held_pose.position.z,
                                "lift_from_source_m": held_clearance,
                                "drift_over_0.5s_m": hold_drift}, flush=True)
        publish_box_pose(place_pub, args.goal_x, args.goal_y, args.goal_z, args.goal_yaw)
        print("PLACE_POSE_SENT: resumed from the recorded airborne checkpoint", flush=True)
    else:
        publish_box_pose(place_pub, args.goal_x, args.goal_y, args.goal_z, args.goal_yaw)
        started = replay()
        print("REPLAY_START", started.message, flush=True)
        if not started.success:
            raise RuntimeError("Controller rejected IK replay: " + started.message)

    started_at = time.monotonic()
    last_report = 0.0
    while not rospy.is_shutdown():
        if time.monotonic() - started_at > 180.0:
            raise RuntimeError("IK replay did not complete; " + status().message)
        current = status().message
        state = state_of(current)
        if state == "FAULT" or "failure=none" not in current:
            raise RuntimeError("Controller entered FAULT: " + current)
        now = time.monotonic()
        if now - last_report > 5.0:
            print("STATUS", current, flush=True)
            last_report = now
        if state == "IK_REPLAY_COMPLETE":
            break
        rospy.sleep(0.1)

    # Let the simulator restore box contacts after kinematic playback ends.
    rospy.sleep(1.0)
    final_box = latest["box"].pose
    final_odom = latest["odom"].pose.pose
    target = (args.goal_x, args.goal_y, args.goal_z)
    position_error = math.sqrt((final_box.position.x - target[0]) ** 2 +
                               (final_box.position.y - target[1]) ** 2 +
                               (final_box.position.z - target[2]) ** 2)
    orientation_error = abs(math.atan2(math.sin(yaw_of(final_box.orientation) - args.goal_yaw),
                                       math.cos(yaw_of(final_box.orientation) - args.goal_yaw)))
    expected_base_x = initial_x if args.expected_final_base_x is None else args.expected_final_base_x
    expected_base_y = initial_y if args.expected_final_base_y is None else args.expected_final_base_y
    expected_base_yaw = initial_yaw if args.expected_final_base_yaw is None else args.expected_final_base_yaw
    base_error = math.hypot(final_odom.position.x - expected_base_x, final_odom.position.y - expected_base_y)
    base_yaw_error = abs(math.atan2(math.sin(yaw_of(final_odom.orientation) - expected_base_yaw),
                                    math.cos(yaw_of(final_odom.orientation) - expected_base_yaw)))
    if position_error > 0.015:
        raise RuntimeError("Final box is more than 15 mm from the replay target: " +
                           repr((final_box.position.x, final_box.position.y,
                                 final_box.position.z, position_error)))
    if orientation_error > 0.08:
        raise RuntimeError("Final box yaw differs from replay target by more than 0.08 rad")
    if base_error > 0.06 or base_yaw_error > 0.08:
        raise RuntimeError("Robot did not finish at its expected replay base pose: " +
                           repr((base_error, base_yaw_error)))
    if args.expect_base_stationary and (max_base_position_drift > 0.02 or max_base_yaw_drift > 0.03):
        raise RuntimeError("Robot base moved outside the stationary tolerance during replay: " +
                           repr((max_base_position_drift, max_base_yaw_drift)))
    if latest["gap"] is not None and abs(latest["gap"]) > 0.01:
        raise RuntimeError("Placed box does not meet the neighboring box: gap=" + repr(latest["gap"]))
    if latest["suction"] is True:
        raise RuntimeError("Suction remained attached after replay completion")

    print("FULL IK REPLAY VERIFIED: controller replay completed, the kinematic box followed the exact "
          "reference path to the "
          "requested placement, and robot base returned to start.", flush=True)
    print("FINAL", status().message, flush=True)
    print("ERRORS", {"box_position_m": position_error, "box_yaw_rad": orientation_error,
                   "base_position_m": base_error, "base_yaw_rad": base_yaw_error,
                   "base_max_drift_m": max_base_position_drift, "base_max_yaw_drift_rad": max_base_yaw_drift,
                   "neighbor_gap_m": latest["gap"], "table_clearance_min_m": latest["clearance"]}, flush=True)


if __name__ == "__main__":
    main()
