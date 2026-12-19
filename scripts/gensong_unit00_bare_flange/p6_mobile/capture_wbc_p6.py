"""Capture real mobile-base MPC + WBC (BaseArm mode=3) in isolated Docker.

Runs strictly inside the networkless, private-IPC container with read-only kuavo-ros2 mount.
Sends the exact P6 wire dual bare-flange 6-DoF Cartesian trajectory (frame=1 local base_link)
via ``/mobile_manipulator_timed_offline_traj`` AND the exact P6 body-frame chassis velocity
profile ``(vx_cmd, wz_cmd)`` via ``/cmd_vel`` at 50 Hz, feeds ``/sensors_data_raw`` + ``/odom``
at 500 Hz, and drives the MuJoCo drive wheels with WBC's ``/move_base/base_cmd_vel`` through
the exact kuavo-ros2 differential wheel controller.
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from kuavo_msgs.msg import JointCmd, LbTimedOfflineTraj, SensorsData, TimedPoint
from kuavo_msgs.srv import ChangeTorsoCtrlMode, LbMultiTimedOfflineTraj
from nav_msgs.msg import Odometry
from protocol import DT, DURATION, PREFIX, command_id, plant, sample_wire, wheel_ctrl
from std_msgs.msg import Bool, Float64MultiArray, Int8MultiArray
from std_srvs.srv import SetBool


def main() -> None:
  if (
    not Path("/.dockerenv").exists()
    or set(os.listdir("/sys/class/net")) != {"lo"}
    or os.getenv("ROS_DOMAIN_ID") != "224"
    or os.getenv("ROS_LOCALHOST_ONLY") != "1"
  ):
    raise RuntimeError("requires isolated P6 container")

  m = plant(
    "/ws/gensong_asseets/composed/unit00/bare_flange/scene_friction.xml",
    fixed=False,
    noslip=1,
  )
  d = mj.MjData(m)
  mj.mj_forward(m, d)

  raw = np.load("/out/command.npz")
  times = raw["times"]
  left_k = raw["left"]
  right_k = raw["right"]
  vx_k = raw["vx_cmd"]
  wz_k = raw["wz_cmd"]
  wire = command_id(times, left_k, right_k, vx_k, wz_k)
  assert wire == str(raw["command_id"])

  n_target = int(round(DURATION / DT)) + 1  # 10,001 frames
  t_grid = np.arange(n_target, dtype=np.float64) * DT
  _, _, vx_500, wz_500 = sample_wire(times, left_k, right_k, vx_k, wz_k, t_grid)

  left_pts = [
    TimedPoint(desire_time=float(t), cmd_vec=p.tolist())
    for t, p in zip(times, left_k, strict=True)
  ]
  right_pts = [
    TimedPoint(desire_time=float(t), cmd_vec=p.tolist())
    for t, p in zip(times, right_k, strict=True)
  ]
  traj_req = LbMultiTimedOfflineTraj.Request(
    offline_traj=[
      LbTimedOfflineTraj(planner_index=0, frame=1, timed_traj=left_pts),
      LbTimedOfflineTraj(planner_index=1, frame=1, timed_traj=right_pts),
    ]
  )

  rclpy.init()
  node = rclpy.create_node("unit00_p6_mobile_sim")
  sensor_pub = node.create_publisher(SensorsData, "/sensors_data_raw", 10)
  odom_pub = node.create_publisher(Odometry, "/odom", 10)
  cmd_vel_pub = node.create_publisher(Twist, "/cmd_vel", 10)
  focus_ee_pub = node.create_publisher(Bool, "/mobile_manipulator_focus_ee", 10)
  focus_z_pub = node.create_publisher(Bool, "/mobile_manipulator_focus_z", 10)

  cmds: list[JointCmd] = []
  base_vel_cmds: list[tuple[float, float, float]] = []
  ee_debug: list[list[float]] = []
  constraint_usage: list[list[int]] = []

  node.create_subscription(JointCmd, "/joint_cmd", cmds.append, 10)
  node.create_subscription(
    Twist,
    "/move_base/base_cmd_vel",
    lambda msg: base_vel_cmds.append(
      (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
    ),
    10,
  )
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
    res.message = "P6 mobile simulator"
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
  odom = Odometry()
  odom.header.frame_id = "odom"
  odom.child_frame_id = "base_link"
  base_id = m.body("base_link").id

  def publish_feedback(ns: int) -> None:
    stamp = node.get_clock().now().to_msg()
    # 1. Odometry (exact pose + body-frame twist from planar base joints)
    yaw = float(d.qpos[2])
    c, s = math.cos(yaw), math.sin(yaw)
    vx_b = c * float(d.qvel[0]) + s * float(d.qvel[1])
    vy_b = -s * float(d.qvel[0]) + c * float(d.qvel[1])
    wz_b = float(d.qvel[2])
    odom.header.stamp = stamp
    odom.pose.pose.position.x = float(d.qpos[0])
    odom.pose.pose.position.y = float(d.qpos[1])
    odom.pose.pose.position.z = 0.0
    odom.pose.pose.orientation.x = 0.0
    odom.pose.pose.orientation.y = 0.0
    odom.pose.pose.orientation.z = math.sin(0.5 * yaw)
    odom.pose.pose.orientation.w = math.cos(0.5 * yaw)
    odom.twist.twist.linear.x = vx_b
    odom.twist.twist.linear.y = vy_b
    odom.twist.twist.linear.z = 0.0
    odom.twist.twist.angular.x = 0.0
    odom.twist.twist.angular.y = 0.0
    odom.twist.twist.angular.z = wz_b
    odom_pub.publish(odom)

    # 2. Joint & IMU sensor packet
    sensor.header.stamp = stamp
    sensor.sensor_time.sec, sensor.sensor_time.nanosec = divmod(ns, 10**9)
    sensor.imu_data.quat.x = 0.0
    sensor.imu_data.quat.y = 0.0
    sensor.imu_data.quat.z = math.sin(0.5 * yaw)
    sensor.imu_data.quat.w = math.cos(0.5 * yaw)
    sensor.imu_data.gyro.x = 0.0
    sensor.imu_data.gyro.y = 0.0
    sensor.imu_data.gyro.z = wz_b
    sensor.imu_data.acc.x = 0.0
    sensor.imu_data.acc.y = 0.0
    sensor.imu_data.acc.z = 9.81
    j = sensor.joint_data
    j.joint_q = d.qpos[-19:].tolist()
    j.joint_v = d.qvel[-19:].tolist()
    j.joint_vd = d.qacc[-19:].tolist()
    j.joint_torque = d.qfrc_actuator[-19:].tolist()
    sensor_pub.publish(sensor)

  def wait(test, timeout: float = 2.0, startup: bool = False) -> None:
    end = time.monotonic() + timeout
    while not test():
      if time.monotonic() > end:
        raise TimeoutError(str(test))
      if startup:
        publish_feedback(0)
        cmds.clear()
      rclpy.spin_once(node, timeout_sec=0.002)

  wait(Path("/tmp/ready").exists, 60.0, True)
  print("ready", sorted(node.get_node_names()), flush=True)
  assert (
    node.count_publishers("/joint_cmd") == 1
    and node.count_subscribers("/joint_cmd") == 1
  )
  assert load_cli.service_is_ready() and enable_cli.service_is_ready()

  for _ in range(30):
    publish_feedback(0)
    rclpy.spin_once(node, timeout_sec=0.002)
  cmds.clear()
  base_vel_cmds.clear()

  states = np.empty((n_target, m.nq), dtype=np.float64)
  vels = np.empty((n_target, m.nv), dtype=np.float64)
  ctrls = np.empty((n_target, m.nu), dtype=np.float64)
  wheel_torques = np.empty((n_target, 2), dtype=np.float64)
  wbc_base_cmds = np.empty((n_target, 3), dtype=np.float64)
  com_local = np.empty((n_target, 3), dtype=np.float64)
  times_phy = np.empty(n_target, dtype=np.float64)
  drive_fields = np.empty((n_target, 5, 19), dtype=np.float64)
  active_constraints: list[list[int]] = []

  origin: int | None = None
  enable_resp_msg = ""
  last_wbc_twist = (0.0, 0.0, 0.0)
  t_wall_start: float | None = None
  row_idx = 0

  for k in range(n_target + 2000):
    if k == 100:
      reply = mode_cli.call_async(ChangeTorsoCtrlMode.Request(control_mode=3))
      wait(reply.done, 5.0)
      print("mode_switch:", reply.result(), flush=True)
      assert reply.result().result and reply.result().mode == 3
      rst = reset_torso_cli.call_async(SetBool.Request(data=True))
      wait(rst.done, 5.0)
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
      wait(en_fut.done, 5.0)
      en_res = en_fut.result()
      print("enable_traj:", en_res, flush=True)
      assert en_res.success
      enable_resp_msg = str(en_res.message)

    # Stream chassis /cmd_vel at 50 Hz (every 10 physics ticks) once released.
    if origin is not None and k >= origin and row_idx < n_target:
      if row_idx % 10 == 0:
        tw = Twist()
        tw.linear.x = float(vx_500[row_idx])
        tw.angular.z = float(wz_500[row_idx])
        cmd_vel_pub.publish(tw)

    publish_feedback(10**9 + k * 2000000)
    wait(lambda: len(cmds) > 0, 2.0)
    (cmd,) = cmds
    cmds.clear()
    if base_vel_cmds:
      last_wbc_twist = base_vel_cmds[-1]
      base_vel_cmds.clear()

    if k < 100:
      time.sleep(0.008)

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
      if k >= 100:
        time.sleep(0.002)
      continue

    if row_idx == 0:
      t_wall_start = time.monotonic()

    if constraint_usage:
      active_constraints.append(constraint_usage[-1])

    fields = np.array(
      [cmd.joint_q, cmd.joint_v, cmd.tau, cmd.joint_kp, cmd.joint_kd],
      dtype=np.float64,
    )
    assert fields.shape == (5, 19) and list(cmd.control_modes) == [2] * 19
    q_cmd, v_cmd, ff, kp, kd = fields
    w_c = wheel_ctrl(last_wbc_twist[0], last_wbc_twist[2], d.qvel[3:5])
    d.ctrl[:2] = w_c
    d.ctrl[2:] = np.clip(
      ff + kp * (q_cmd - d.qpos[-19:]) + kd * (v_cmd - d.qvel[-19:]),
      *m.actuator_ctrlrange[2:].T,
    )

    times_phy[row_idx] = float(d.time)
    states[row_idx] = d.qpos
    vels[row_idx] = d.qvel
    ctrls[row_idx] = d.ctrl
    wheel_torques[row_idx] = np.clip(w_c * 5.0, -10.0, 10.0)
    wbc_base_cmds[row_idx] = last_wbc_twist
    drive_fields[row_idx] = fields
    rb = d.xmat[base_id].reshape(3, 3)
    com_local[row_idx] = rb.T @ (d.subtree_com[base_id] - d.xpos[base_id])

    row_idx += 1
    if row_idx % 2000 == 0:
      el = time.monotonic() - (t_wall_start or time.monotonic())
      print(
        f"progress {row_idx}/{n_target} (sim={row_idx * DT:.1f}s wall={el:.1f}s) "
        f"base={d.qpos[:3].round(3)} wbc_cmd={np.round(last_wbc_twist, 3)}",
        flush=True,
      )
    if row_idx == n_target:
      break

    mj.mj_step(m, d)
    # Pace to 1.0x real-time so the 100 Hz SQP MPC loop operates at true real-time rate.
    assert t_wall_start is not None
    rem = (t_wall_start + row_idx * DT) - time.monotonic()
    if rem > 0.0004:
      time.sleep(rem)

  assert row_idx == n_target, f"expected {n_target} rows, got {row_idx}"
  assert origin is not None
  wait(lambda: Path("/out/mrt.csv").read_bytes().count(b"\n") >= origin + n_target, 5.0)
  loop = np.loadtxt("/out/mrt.csv", delimiter=",")[origin : origin + n_target]
  assert loop.shape == (n_target, 30), loop.shape
  assert np.all(loop[:, 1:5] == [3, 0, 0, 1]), (
    f"unexpected mode/flags: {np.unique(loop[:, 1:5], axis=0)}"
  )
  # Note: hugMpcClockAlignment_ is only populated in BodyEeOnly(5); in BaseArm(3)
  # clock offset stays identically 0.0 and epoch alignment is verified via /hug/ee_reference_debug.
  assert np.max(np.abs(loop[:, 29])) < 1e-8
  policy_updates = int(len(np.unique(loop[:, 5])))
  age_ms = (loop[:, 0] * DT - loop[:, 5]) * 1000.0
  assert policy_updates >= 1000 and float(age_ms.max()) < 50.0, (
    f"MPC update rate degraded: updates={policy_updates}, max_age={age_ms.max():.2f}ms"
  )
  assert np.max(np.ptp(loop[:, 9:28], axis=0)) > 0.1

  # Verify deterministic replay on native MuJoCo.
  d_rep = mj.MjData(m)
  d_rep.qpos[:] = states[0]
  d_rep.qvel[:] = vels[0]
  mj.mj_forward(m, d_rep)
  replay_max = 0.0
  for i in range(n_target - 1):
    d_rep.ctrl[:] = ctrls[i]
    mj.mj_step(m, d_rep)
    err = max(
      float(np.max(np.abs(d_rep.qpos - states[i + 1]))),
      float(np.max(np.abs(d_rep.qvel - vels[i + 1]))),
    )
    if err > replay_max:
      replay_max = err
  assert replay_max <= 1e-8, f"WBC replay_max={replay_max:.3e}"

  np.savez_compressed(
    "/out/wbc_mobile.npz",
    t=times_phy,
    state=states,
    vel=vels,
    ctrl=ctrls,
    tau=ctrls[:, 2:],
    wheel_ctrl=ctrls[:, :2],
    wheel_torque=wheel_torques,
    wbc_base_cmd=wbc_base_cmds,
    com_local=com_local,
    drive=drive_fields,
    ee_debug=np.asarray(ee_debug, dtype=np.float64),
    constraint_usage=np.asarray(active_constraints, dtype=np.int8),
    origin=origin,
    command_id=wire,
    enable_message=enable_resp_msg,
    policy_updates=policy_updates,
    policy_age_mean_ms=float(age_ms.mean()),
    policy_age_p95_ms=float(np.percentile(age_ms, 95)),
    policy_age_max_ms=float(age_ms.max()),
    replay_max=replay_max,
    version=mj.__version__,
    names=[m.joint(i).name for i in range(7, 26)],
  )
  print(
    f"finished rows={row_idx} policy_updates={policy_updates} "
    f"age_ms mean={age_ms.mean():.2f} p95={np.percentile(age_ms, 95):.2f} "
    f"replay_max={replay_max:.2e} final_base={states[-1, :3].round(3)}",
    flush=True,
  )


if __name__ == "__main__":
  main()
