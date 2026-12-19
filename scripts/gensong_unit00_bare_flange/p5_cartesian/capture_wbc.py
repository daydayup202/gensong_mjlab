"""Capture real MPC + WBC dual bare-flange Cartesian tracking in isolated Docker.

Only run from ``run_wbc_p5.sh`` inside a networkless, private-IPC container.
Sends the exact P5 wire Cartesian trajectory via ``/mobile_manipulator_timed_offline_traj``
(``planner_index=0, 1``, ``frame=1`` = base_link local frame) in ``BodyEeOnly``
(mode 5) with ``focus_ee=True, focus_z=False``, verifies clock alignment,
constraint flags, non-frozen MRT output, and records the 9001-frame lockstep trace.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import rclpy
from kuavo_msgs.msg import JointCmd, LbTimedOfflineTraj, SensorsData, TimedPoint
from kuavo_msgs.srv import ChangeTorsoCtrlMode, LbMultiTimedOfflineTraj
from protocol import DT, DURATION, PREFIX, command_id, plant
from std_msgs.msg import Bool, Float64MultiArray, Int8MultiArray
from std_srvs.srv import SetBool


def main() -> None:
  if (
    not Path("/.dockerenv").exists()
    or set(os.listdir("/sys/class/net")) != {"lo"}
    or os.getenv("ROS_DOMAIN_ID") != "224"
    or os.getenv("ROS_LOCALHOST_ONLY") != "1"
  ):
    raise RuntimeError("requires isolated P5 container")

  m = plant("/ws/gensong_asseets/composed/unit00/bare_flange/scene_friction.xml")
  d = mj.MjData(m)
  raw = np.load("/out/command.npz")
  times, left_k, right_k = raw["times"], raw["left"], raw["right"]
  wire = command_id(times, left_k, right_k)

  left_pts = [
    TimedPoint(desire_time=float(t), cmd_vec=p.tolist())
    for t, p in zip(times, left_k, strict=True)
  ]
  right_pts = [
    TimedPoint(desire_time=float(t), cmd_vec=p.tolist())
    for t, p in zip(times, right_k, strict=True)
  ]
  assert wire == command_id(
    np.array([p.desire_time for p in left_pts], dtype=np.float64),
    np.array([p.cmd_vec for p in left_pts], dtype=np.float64),
    np.array([p.cmd_vec for p in right_pts], dtype=np.float64),
  )

  traj_req = LbMultiTimedOfflineTraj.Request(
    offline_traj=[
      LbTimedOfflineTraj(planner_index=0, frame=1, timed_traj=left_pts),
      LbTimedOfflineTraj(planner_index=1, frame=1, timed_traj=right_pts),
    ]
  )

  rclpy.init()
  node = rclpy.create_node("unit00_p5_sim")
  pub = node.create_publisher(SensorsData, "/sensors_data_raw", 10)
  focus_ee_pub = node.create_publisher(Bool, "/mobile_manipulator_focus_ee", 10)
  focus_z_pub = node.create_publisher(Bool, "/mobile_manipulator_focus_z", 10)

  cmds: list[JointCmd] = []
  ee_debug: list[list[float]] = []
  constraint_usage: list[list[int]] = []
  node.create_subscription(JointCmd, "/joint_cmd", cmds.append, 10)
  node.create_subscription(
    Float64MultiArray,
    "/hug/ee_reference_debug",
    lambda msg: ee_debug.append(list(msg.data)),
    10,
  )
  node.create_subscription(
    Int8MultiArray,
    "/mobile_manipulator/lb_mpc_constraint_usage",
    lambda msg: constraint_usage.append(list(msg.data)),
    10,
  )

  def start(req, res):
    res.success = True
    res.message = "P5 simulator"
    return res

  node.create_service(SetBool, "/sim_start", start)
  mode_cli = node.create_client(ChangeTorsoCtrlMode, "/mobile_manipulator_mpc_control")
  reset_torso_cli = node.create_client(SetBool, "/mobile_manipulator_reset_torso")
  load_cli = node.create_client(
    LbMultiTimedOfflineTraj, "/mobile_manipulator_timed_offline_traj"
  )
  enable_cli = node.create_client(
    SetBool, "/mobile_manipulator_timed_offline_traj_enable"
  )

  sensor = SensorsData()
  sensor.imu_data.quat.w = 1.0
  sensor.imu_data.acc.z = 9.81

  def publish(ns: int) -> None:
    sensor.header.stamp = node.get_clock().now().to_msg()
    sensor.sensor_time.sec, sensor.sensor_time.nanosec = divmod(ns, 10**9)
    j = sensor.joint_data
    j.joint_q = d.qpos[-19:].tolist()
    j.joint_v = d.qvel[-19:].tolist()
    j.joint_vd = d.qacc[-19:].tolist()
    j.joint_torque = d.qfrc_actuator[-19:].tolist()
    pub.publish(sensor)

  def wait(test, timeout: float = 2.0, startup: bool = False) -> None:
    end = time.monotonic() + timeout
    while not test():
      if time.monotonic() > end:
        raise TimeoutError(str(test))
      if startup:
        publish(0)
        cmds.clear()
      rclpy.spin_once(node, timeout_sec=0.002)

  wait(Path("/tmp/ready").exists, 45.0, True)
  print("ready", sorted(node.get_node_names()), flush=True)
  allowed = {
    "unit00_p5_sim",
    "mobile_manipulator_mpc",
    "mobile_manipulator",
    "mobile_manipulator_target",
    "humanoid_controller_manager",
    "humanoid_controller",
    "mobile_manipulator_mrt",
  }
  if set(node.get_node_names()) != allowed:
    raise RuntimeError(f"unexpected ROS graph: {sorted(node.get_node_names())}")
  assert (
    node.count_publishers("/joint_cmd") == 1
    and node.count_subscribers("/joint_cmd") == 1
  )
  assert load_cli.service_is_ready() and enable_cli.service_is_ready()

  for _ in range(25):
    rclpy.spin_once(node, timeout_sec=0.002)
  cmds.clear()

  n_target = int(round(DURATION / DT)) + 1  # 9001 frames
  rows = []
  active_constraints = []
  origin: int | None = None
  enable_resp_msg = ""

  for k in range(n_target + 1500):
    if k == 100:
      reply = mode_cli.call_async(ChangeTorsoCtrlMode.Request(control_mode=5))
      wait(reply.done, 3.0)
      print("mode_switch:", reply.result(), flush=True)
      assert reply.result().result and reply.result().mode == 5
      # Clear leftover ArmEeOnly(4) leg-joint lock so BodyEeOnly(5) coordinates
      # all 5 torso/leg joints freely under focus_ee=True, focus_z=False.
      rst = reset_torso_cli.call_async(SetBool.Request(data=True))
      wait(rst.done, 3.0)
      print("reset_torso:", rst.result(), flush=True)
      assert rst.result().success
      focus_ee_pub.publish(Bool(data=True))
      focus_z_pub.publish(Bool(data=False))
    if k in (200, 400, 550):
      focus_ee_pub.publish(Bool(data=True))
      focus_z_pub.publish(Bool(data=False))
    if k == 600:
      load_fut = load_cli.call_async(traj_req)
      wait(load_fut.done, 5.0)
      load_res = load_fut.result()
      print("load_traj:", load_res, flush=True)
      assert load_res.is_success
      en_fut = enable_cli.call_async(SetBool.Request(data=True))
      wait(en_fut.done, 3.0)
      en_res = en_fut.result()
      print("enable_traj:", en_res, flush=True)
      assert en_res.success
      enable_resp_msg = str(en_res.message)

    publish(10**9 + k * 2000000)
    wait(lambda: len(cmds) > 0, 2.0)
    (cmd,) = cmds
    if k < 100:
      time.sleep(0.008)
    cmds.clear()

    if ee_debug and origin is None:
      epoch = float(ee_debug[0][1])
      origin = round((epoch + PREFIX) / DT)
      print(
        f"ee_debug epoch={epoch:.6f} release={origin} at k={k} "
        f"flags={ee_debug[0][2:6]}",
        flush=True,
      )
      assert ee_debug[0][2:6] == [1.0, 1.0, 1.0, 1.0], f"bad ee flags {ee_debug[0][:6]}"
      assert k < origin and abs(epoch + PREFIX - origin * DT) < 1e-8

    if origin is None or k < origin:
      continue

    if constraint_usage:
      active_constraints.append(constraint_usage[-1])
    fields = np.array([cmd.joint_q, cmd.joint_v, cmd.tau, cmd.joint_kp, cmd.joint_kd])
    assert fields.shape == (5, 19) and list(cmd.control_modes) == [2] * 19
    q_cmd, v_cmd, ff, kp, kd = fields
    d.ctrl[:2] = 0.0
    d.ctrl[2:] = np.clip(
      ff + kp * (q_cmd - d.qpos[-19:]) + kd * (v_cmd - d.qvel[-19:]),
      *m.actuator_ctrlrange[2:].T,
    )
    rows.append(np.r_[d.time, d.qpos, d.qvel, d.ctrl[2:], fields.ravel()])
    if len(rows) == n_target:
      break
    mj.mj_step(m, d)

  assert len(rows) == n_target, f"expected {n_target} rows, got {len(rows)}"
  assert origin is not None
  wait(lambda: Path("/out/mrt.csv").read_bytes().count(b"\n") >= origin + n_target, 5.0)
  loop = np.loadtxt("/out/mrt.csv", delimiter=",")[origin : origin + n_target]
  assert loop.shape == (n_target, 27) and np.all(loop[:, 1:5] == [5, 0, 0, 1])
  assert np.all(loop[:, 25] == 1) and np.max(np.abs(loop[:, 26])) < 1e-8
  assert np.max(np.ptp(loop[:, 6:25], axis=0)) > 0.1

  trace = np.asarray(rows, dtype=np.float64)
  np.savez_compressed(
    "/out/wbc.npz",
    t=trace[:, 0],
    state=trace[:, 1:24],
    vel=trace[:, 24:47],
    tau=trace[:, 47:66],
    drive=trace[:, 66:].reshape(-1, 5, 19),
    ee_debug=np.asarray(ee_debug, dtype=np.float64),
    constraint_usage=np.asarray(active_constraints, dtype=np.int8),
    origin=origin,
    command=wire,
    enable_message=enable_resp_msg,
    version=mj.__version__,
    names=[m.joint(i).name for i in range(4, 23)],
  )
  print(
    f"finished rows={len(rows)} ee_debug={len(ee_debug)} "
    f"constraint_samples={len(active_constraints)}",
    flush=True,
  )


if __name__ == "__main__":
  main()
