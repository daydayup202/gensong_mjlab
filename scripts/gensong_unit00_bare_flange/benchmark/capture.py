"""Only run from run_wbc.sh inside a networkless, private-IPC simulator."""

import os
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import rclpy
from kuavo_msgs.msg import JointCmd, LbTimedOfflineTraj, SensorsData, TimedPoint
from kuavo_msgs.srv import ChangeTorsoCtrlMode, LbMultiTimedOfflineTraj, SetString
from protocol import DT, PREFIX, command_id, plant
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import SetBool


def main():
  if (
    not Path("/.dockerenv").exists()
    or set(os.listdir("/sys/class/net")) != {"lo"}
    or os.getenv("ROS_DOMAIN_ID") != "224"
    or os.getenv("ROS_LOCALHOST_ONLY") != "1"
  ):
    raise RuntimeError("requires isolated P2 container")
  m = plant("/ws/gensong_asseets/composed/unit00/bare_flange/scene_friction.xml")
  d = mj.MjData(m)
  raw = np.load("/out/command.npz")
  times, pos = raw["times"], raw["pos"]
  points = [
    TimedPoint(desire_time=float(t), cmd_vec=q.tolist())
    for t, q in zip(times, pos, strict=True)
  ]
  wire = command_id([p.desire_time for p in points], [p.cmd_vec for p in points])
  assert wire == command_id(times, pos)
  request = LbMultiTimedOfflineTraj.Request(
    offline_traj=[LbTimedOfflineTraj(planner_index=4, frame=1, timed_traj=points)]
  )
  rclpy.init()
  node = rclpy.create_node("unit00_sim")
  pub = node.create_publisher(SensorsData, "/sensors_data_raw", 10)
  cmds, debug = [], []
  node.create_subscription(JointCmd, "/joint_cmd", cmds.append, 10)
  node.create_subscription(
    Float64MultiArray,
    "/hug/body_joint_reference_debug",
    lambda msg: debug.append(list(msg.data)),
    10,
  )

  def start(req, res):
    res.success = True
    res.message = "P2 simulator"
    return res

  node.create_service(SetBool, "/sim_start", start)
  mode = node.create_client(ChangeTorsoCtrlMode, "/mobile_manipulator_mpc_control")
  stage = node.create_client(
    LbMultiTimedOfflineTraj, "/mobile_manipulator_stage_timed_joint_path"
  )
  activate = node.create_client(
    SetString, "/mobile_manipulator_activate_timed_joint_path"
  )
  sensor = SensorsData()
  sensor.imu_data.quat.w = 1.0
  sensor.imu_data.acc.z = 9.81

  def publish(ns):
    sensor.header.stamp = node.get_clock().now().to_msg()
    sensor.sensor_time.sec, sensor.sensor_time.nanosec = divmod(ns, 10**9)
    j = sensor.joint_data
    j.joint_q = d.qpos[-19:].tolist()
    j.joint_v = d.qvel[-19:].tolist()
    j.joint_vd = d.qacc[-19:].tolist()
    j.joint_torque = d.qfrc_actuator[-19:].tolist()
    pub.publish(sensor)

  def wait(test, timeout=1.0, startup=False):
    end = time.monotonic() + timeout
    while not test():
      if time.monotonic() > end:
        raise TimeoutError(str(test))
      if startup:
        publish(0)
        cmds.clear()
      rclpy.spin_once(node, timeout_sec=0.002)

  wait(Path("/tmp/ready").exists, 45, True)
  print("ready", node.get_node_names())
  allowed = {
    "unit00_sim",
    "mobile_manipulator_mpc",
    "mobile_manipulator",
    "mobile_manipulator_target",
    "humanoid_controller_manager",
    "humanoid_controller",
    "mobile_manipulator_mrt",
  }
  if set(node.get_node_names()) != allowed:
    raise RuntimeError("unexpected ROS graph")
  assert (
    node.count_publishers("/joint_cmd") == 1
    and node.count_subscribers("/joint_cmd") == 1
  )
  assert stage.service_is_ready() and activate.service_is_ready()
  for _ in range(25):
    rclpy.spin_once(node, timeout_sec=0.002)
  cmds.clear()
  rows = []
  origin = None
  for k in range(9000):
    if k == 100:
      reply = mode.call_async(ChangeTorsoCtrlMode.Request(control_mode=5))
      wait(reply.done)
      print(reply.result())
      assert reply.result().result and reply.result().mode == 5
    if k == 600:
      future = stage.call_async(request)
      wait(future.done, 3.0)
      ticket = future.result()
      print(ticket)
      assert ticket.is_success
      future = activate.call_async(SetString.Request(data=ticket.message))
      wait(future.done)
      print(future.result())
      assert future.result().success
    publish(10**9 + k * 2000000)
    wait(lambda: len(cmds) > 0)
    (cmd,) = cmds
    if k < 100:
      time.sleep(0.008)
    cmds.clear()
    if debug and origin is None:
      epoch = debug[0][1]
      origin = round((epoch + PREFIX) / DT)
      print("epoch", epoch, "release", origin, "at", k)
      assert k < origin and abs(epoch + PREFIX - origin * DT) < 1e-8
    if origin is None or k < origin:
      continue
    fields = np.array([cmd.joint_q, cmd.joint_v, cmd.tau, cmd.joint_kp, cmd.joint_kd])
    assert fields.shape == (5, 19) and list(cmd.control_modes) == [2] * 19
    q, v, ff, kp, kd = fields
    d.ctrl[2:] = np.clip(
      ff + kp * (q - d.qpos[-19:]) + kd * (v - d.qvel[-19:]),
      *m.actuator_ctrlrange[2:].T,
    )
    rows.append(np.r_[d.time, d.qpos, d.qvel, d.ctrl[2:], fields.ravel()])
    if len(rows) == 8001:
      break
    mj.mj_step(m, d)
  assert len(rows) == 8001
  wait(lambda: Path("/out/mrt.csv").read_bytes().count(b"\n") >= origin + 8001)
  loop = np.loadtxt("/out/mrt.csv", delimiter=",")[origin:]
  assert loop.shape == (8001, 27) and np.all(loop[:, 1:5] == [5, 0, 0, 1])
  assert np.all(loop[:, 25] == 1) and np.max(np.abs(loop[:, 26])) < 1e-8
  assert np.all(np.ptp(loop[:, 6:25], axis=0) > 0.02)
  trace = np.array(rows)
  np.savez_compressed(
    "/out/wbc.npz",
    t=trace[:, 0],
    state=trace[:, 1:24],
    vel=trace[:, 24:47],
    tau=trace[:, 47:66],
    drive=trace[:, 66:].reshape(-1, 5, 19),
    debug=debug,
    origin=origin,
    command=wire,
    ticket=ticket.message,
    version=mj.__version__,
    names=[m.joint(i).name for i in range(4, 23)],
  )
  print("finished", len(rows), len(debug))


if __name__ == "__main__":
  main()
