#!/usr/bin/env python3
"""Run one world-pose driven v3 pallet transfer and check its live feedback."""
import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float64, String
from std_srvs.srv import Trigger


parser = argparse.ArgumentParser()
parser.add_argument("--source", nargs=3, type=float, default=(0.762, -0.337, 0.723),
                    metavar=("X", "Y", "Z"), help="source box center in world")
parser.add_argument("--goal", nargs=3, type=float, default=(0.762, -3.337, 0.703),
                    metavar=("X", "Y", "Z"), help="placement center in world")
parser.add_argument("--timeout", type=float, default=900.0)
parser.add_argument("--status-log", type=Path,
                    default=Path(__file__).resolve().parents[3] / "output/v3_transport_review/final/status.jsonl",
                    help="write timestamped live planner and contact feedback for phase review")
args = parser.parse_args()

latest = {"odom": None, "box": None, "selected": "", "status": "", "suction": None,
          "left_tray": None, "right_tray": None, "left_pad": None, "right_pad": None,
          "table": None, "neighbor": None, "gap": None, "clearance": None}
history = {"states": set(), "ever_suction": False, "released": False,
           "min_clearance": float("inf")}


def state_of(message):
    match = re.search(r"\bstate=([A-Z_]+)", message)
    return match.group(1) if match else "UNKNOWN"


def make_callbacks():
    def odom_cb(msg): latest["odom"] = msg
    def box_cb(msg): latest["box"] = msg
    def status_cb(msg): latest["status"] = msg.data
    def selected_cb(msg): latest["selected"] = msg.data
    def bool_cb(key):
        def callback(msg):
            latest[key] = bool(msg.data)
            if key == "suction":
                if msg.data: history["ever_suction"] = True
                elif history["ever_suction"]: history["released"] = True
        return callback
    def float_cb(key):
        def callback(msg):
            latest[key] = float(msg.data)
            if key == "clearance": history["min_clearance"] = min(history["min_clearance"], float(msg.data))
        return callback
    rospy.Subscriber("/odom", Odometry, odom_cb, queue_size=1)
    rospy.Subscriber("/transport_box/ground_truth_pose", PoseStamped, box_cb, queue_size=1)
    rospy.Subscriber("/transport_box/selected_body", String, selected_cb, queue_size=1)
    rospy.Subscriber("/gensong_box_transport/status", String, status_cb, queue_size=1)
    for key, topic in (("suction", "/suction_controller/attached"),
                       ("left_tray", "/transport_box/left_tray_support_contact"),
                       ("right_tray", "/transport_box/right_tray_support_contact"),
                       ("left_pad", "/transport_box/left_flat_pad_contact"),
                       ("right_pad", "/transport_box/right_flat_pad_contact"),
                       ("table", "/transport_box/table_contact"),
                       ("neighbor", "/transport_box/neighbor_contact")):
        rospy.Subscriber(topic, Bool, bool_cb(key), queue_size=1)
    rospy.Subscriber("/transport_box/neighbor_gap_y", Float64, float_cb("gap"), queue_size=1)
    rospy.Subscriber("/table_clearance", Float64, float_cb("clearance"), queue_size=1)


def world_to_base_pose(world_xyz, world_yaw=0.0):
    odom = latest["odom"].pose.pose
    q = odom.orientation
    base_yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                          1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    dx, dy = world_xyz[0] - odom.position.x, world_xyz[1] - odom.position.y
    msg = PoseStamped()
    msg.header.frame_id = "base_link"
    msg.pose.position.x = math.cos(base_yaw) * dx + math.sin(base_yaw) * dy
    msg.pose.position.y = -math.sin(base_yaw) * dx + math.cos(base_yaw) * dy
    # The planner's base_link box convention uses world height as z.
    msg.pose.position.z = world_xyz[2]
    local_yaw = world_yaw - base_yaw
    msg.pose.orientation.z = math.sin(local_yaw * 0.5)
    msg.pose.orientation.w = math.cos(local_yaw * 0.5)
    return msg


def publish_pose(pub, world_xyz, label):
    msg = world_to_base_pose(world_xyz)
    rospy.sleep(0.2)
    for _ in range(6):
        msg.header.stamp = rospy.Time.now()
        pub.publish(msg)
        rospy.sleep(0.1)
    print("SEND", label, "world=", tuple(world_xyz), "base_link=",
          (round(msg.pose.position.x, 4), round(msg.pose.position.y, 4), round(msg.pose.position.z, 4)),
          flush=True)


def write_status_event(message):
    phase = re.search(r"\btransport_phase=([A-Z_]+)", message)
    event = {
        "wall_time": time.time(),
        "status": message,
        "state": state_of(message),
        "transport_phase": phase.group(1) if phase else "UNKNOWN",
        "selected_body": latest["selected"],
        "suction": latest["suction"],
        "table": latest["table"],
        "neighbor": latest["neighbor"],
        "left_pad": latest["left_pad"],
        "right_pad": latest["right_pad"],
        "clearance": latest["clearance"],
        "gap": latest["gap"],
    }
    if latest["odom"] is not None:
        base = latest["odom"].pose.pose
        event["base_world"] = [base.position.x, base.position.y, base.position.z]
    if latest["box"] is not None:
        pose = latest["box"].pose
        event["box_world"] = [pose.position.x, pose.position.y, pose.position.z]
        event["box_quaternion_wxyz"] = [pose.orientation.w, pose.orientation.x,
                                        pose.orientation.y, pose.orientation.z]
    with args.status_log.open("a") as status_file:
        status_file.write(json.dumps(event, separators=(",", ":")) + "\n")


def main():
    rospy.init_node("gensong_v3_pallet_transport_verifier", anonymous=True)
    args.status_log.parent.mkdir(parents=True, exist_ok=True)
    args.status_log.write_text("")
    make_callbacks()
    box_pub = rospy.Publisher("/box_pose", PoseStamped, queue_size=1)
    place_pub = rospy.Publisher("/place_box_pose", PoseStamped, queue_size=1)
    rospy.loginfo("Waiting for v3 transport status service and live MuJoCo feedback")
    rospy.wait_for_service("/gensong_box_transport_status", timeout=180.0)
    status = rospy.ServiceProxy("/gensong_box_transport_status", Trigger)
    deadline = time.monotonic() + 180.0
    while not rospy.is_shutdown() and (latest["odom"] is None or latest["box"] is None or
                                       not latest["status"] or latest["clearance"] is None):
        if time.monotonic() > deadline: raise RuntimeError("Timed out waiting for live simulator feedback")
        rospy.sleep(0.1)
    initial = status().message
    write_status_event(initial)
    print("INITIAL", initial, "selected_body=", latest["selected"], flush=True)
    if state_of(initial) != "IDLE": raise RuntimeError("Planner is not idle: " + initial)
    publish_pose(box_pub, args.source, "/box_pose")

    started = time.monotonic()
    sent_goal = False
    previous_key = None
    last_report = 0.0
    while not rospy.is_shutdown():
        if time.monotonic() - started > args.timeout:
            raise RuntimeError("Transport timed out: " + status().message)
        message = status().message
        state = state_of(message)
        write_status_event(message)
        if state not in ("UNKNOWN", "IDLE"):
            history["states"].add(state)
        if state == "FAULT" or "failure=none" not in message:
            raise RuntimeError("Planner fault: " + message)
        if state == "HOLDING_OBJECT" and not sent_goal:
            publish_pose(place_pub, args.goal, "/place_box_pose")
            sent_goal = True
        waypoint = re.search(r"waypoint_index=(\d+) waypoint_count=(\d+)", message)
        key = (state, waypoint.group(1) if waypoint else "")
        now = time.monotonic()
        if key != previous_key or now - last_report >= 10.0:
            print("STATUS", message, "selected=", latest["selected"],
                  "contacts=", {key: latest[key] for key in ("suction", "left_tray", "right_tray",
                                                               "left_pad", "right_pad", "table", "neighbor", "gap")},
                  "clearance=", latest["clearance"], flush=True)
            previous_key, last_report = key, now
        if state == "IDLE" and sent_goal and "EXECUTING_RETURN" in history["states"]:
            if not history["ever_suction"] or latest["suction"] is not False:
                raise RuntimeError("Suction was not attached then released")
            pose = latest["box"].pose
            actual = (pose.position.x, pose.position.y, pose.position.z)
            position_error = math.sqrt(sum((actual[i] - args.goal[i]) ** 2 for i in range(3)))
            dot = min(1.0, abs(pose.orientation.w))
            yaw_error = 2.0 * math.acos(dot)
            result = {"state": message, "selected_body": latest["selected"],
                      "states_seen": sorted(history["states"]), "actual_world": actual,
                      "goal_world": tuple(args.goal), "position_error_m": position_error,
                      "orientation_error_rad": yaw_error, "table_contact": latest["table"],
                      "neighbor_contact": latest["neighbor"], "min_table_clearance_m": history["min_clearance"],
                      "suction_attached_seen": history["ever_suction"], "suction_released": history["released"]}
            print("RESULT", result, flush=True)
            if position_error > 0.05: raise RuntimeError("Final box is more than 50 mm from target")
            if yaw_error > 0.15: raise RuntimeError("Final box orientation is more than 0.15 rad from target")
            if latest["table"] is not True: raise RuntimeError("No final support contact was observed")
            print("FULL V3 TRANSPORT VERIFIED", flush=True)
            return 0
        rospy.sleep(0.25)
    return 1


try:
    sys.exit(main())
except Exception as exc:
    print("VERIFICATION FAILED:", exc, file=sys.stderr, flush=True)
    sys.exit(2)
