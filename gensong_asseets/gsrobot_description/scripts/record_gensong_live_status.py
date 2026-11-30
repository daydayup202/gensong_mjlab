#!/usr/bin/env python3
"""Capture observed ROS controller status/contact feedback for a live review."""
import argparse
import json
import threading
import time

import rospy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, Float64, String

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
args = parser.parse_args()
lock = threading.Lock()
observed = {}
rospy.init_node("gensong_live_status_recorder", anonymous=True)
output = open(args.output, "w", buffering=1)

def observe(name):
    def callback(msg):
        with lock:
            observed[name] = msg.data
    return callback

def status(msg):
    with lock:
        output.write(json.dumps(dict(observed, wall_time=time.time(), status=msg.data)) + "\n")

def pose(name):
    def callback(msg):
        with lock:
            observed[name] = {
                "x": msg.pose.position.x,
                "y": msg.pose.position.y,
                "z": msg.pose.position.z,
                "qw": msg.pose.orientation.w,
                "qx": msg.pose.orientation.x,
                "qy": msg.pose.orientation.y,
                "qz": msg.pose.orientation.z,
                "frame": msg.header.frame_id,
            }
    return callback

subscribers = [rospy.Subscriber("/gensong_box_transport/status", String, status, queue_size=1)]
for name, topic, kind in [
    ("suction", "/suction_controller/attached", Bool),
    ("kinematic_replay_enabled", "/transport_box/kinematic_replay_enable", Bool),
    ("clearance", "/table_clearance", Float64),
    ("neighbor_gap", "/transport_box/neighbor_gap_y", Float64),
    ("table", "/transport_box/table_contact", Bool),
    ("neighbor", "/transport_box/neighbor_contact", Bool),
] + [(side + "_" + tool, "/transport_box/" + side + "_" + tool + "_contact", Bool)
     for side in ("left", "right") for tool in ("tray_support", "flat_pad")]:
    subscribers.append(rospy.Subscriber(topic, kind, observe(name), queue_size=1))
subscribers.append(rospy.Subscriber("/transport_box/kinematic_replay_pose", PoseStamped,
                                    pose("kinematic_replay_pose"), queue_size=1))
try:
    rospy.spin()
finally:
    output.close()
