"""Capture real MPC + WBC on the exact kuavo-ros2 official 4-stage EE acceptance test.

Runs inside the isolated P5 Docker container (networkless, private IPC, read-only
kuavo-ros2 mount) using:
  - Official tuned ``task.info`` (``tune_task.py``, verbatim ``synthesize_tuned_task``);
  - Official ``mpc_control_mode = 1`` (``ArmOnly``);
  - Official 20 Hz ``/mm/two_arm_hand_pose_cmd`` (``frame=2`` LocalFrame, fixed
    ``quat_xyzw=[0, 0, 0, 1]``, ``lead=0.0``);
  - Exact 181.5 s 23-segment Real-Parity (``amp=0.04 m``, ``freq=0.75 Hz``) schedule;
  - Lockstep 500 Hz native MuJoCo (``scene_friction.xml``, ``NoSlip=1``) paced to
    1.0x real-time so the 100 Hz SQP MPC loop operates at its nominal real-time rate.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import rclpy
from kuavo_msgs.msg import JointCmd, SensorsData, TwoArmHandPoseCmd
from kuavo_msgs.srv import ChangeTorsoCtrlMode
from official_ee_protocol import (
  CMD_SUBSTEPS,
  QUAT_XYZW,
  build_official_stream,
)
from protocol import DT, plant
from std_srvs.srv import SetBool


def make_hand_pose_msg(
  node, l_pos: np.ndarray, r_pos: np.ndarray
) -> TwoArmHandPoseCmd:
  msg = TwoArmHandPoseCmd()
  msg.hand_poses.header.stamp = node.get_clock().now().to_msg()
  msg.hand_poses.header.frame_id = "base_link"
  msg.hand_poses.left_pose.pos_xyz = [float(l_pos[0]), float(l_pos[1]), float(l_pos[2])]
  msg.hand_poses.left_pose.quat_xyzw = QUAT_XYZW.tolist()
  msg.hand_poses.left_pose.elbow_pos_xyz = [0.0, 0.0, 0.0]
  msg.hand_poses.left_pose.joint_angles = [0.0] * 7
  msg.hand_poses.right_pose.pos_xyz = [float(r_pos[0]), float(r_pos[1]), float(r_pos[2])]
  msg.hand_poses.right_pose.quat_xyzw = QUAT_XYZW.tolist()
  msg.hand_poses.right_pose.elbow_pos_xyz = [0.0, 0.0, 0.0]
  msg.hand_poses.right_pose.joint_angles = [0.0] * 7
  msg.use_custom_ik_param = False
  msg.joint_angles_as_q0 = False
  msg.frame = 2  # LocalFrame (base_link)
  return msg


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
  stream = build_official_stream()
  cmd_l = stream["cmd_l"]
  cmd_r = stream["cmd_r"]
  n_cmd = len(cmd_l)
  n_phy = n_cmd * CMD_SUBSTEPS  # 90,750 steps = 181.5 s

  rclpy.init()
  node = rclpy.create_node("unit00_p5_official_ee_sim")
  sensor_pub = node.create_publisher(SensorsData, "/sensors_data_raw", 10)
  cmd_pub = node.create_publisher(TwoArmHandPoseCmd, "/mm/two_arm_hand_pose_cmd", 10)

  cmds: list[JointCmd] = []
  node.create_subscription(JointCmd, "/joint_cmd", cmds.append, 10)

  def start(req, res):
    res.success = True
    res.message = "P5 official EE simulator"
    return res

  node.create_service(SetBool, "/sim_start", start)
  mode_cli = node.create_client(ChangeTorsoCtrlMode, "/mobile_manipulator_mpc_control")

  sensor = SensorsData()
  sensor.imu_data.quat.w = 1.0
  sensor.imu_data.acc.z = 9.81

  def publish_sensor(ns: int) -> None:
    sensor.header.stamp = node.get_clock().now().to_msg()
    sensor.sensor_time.sec, sensor.sensor_time.nanosec = divmod(ns, 10**9)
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
        publish_sensor(0)
        cmds.clear()
      rclpy.spin_once(node, timeout_sec=0.002)

  wait(Path("/tmp/ready").exists, 60.0, True)
  print("ready", sorted(node.get_node_names()), flush=True)
  assert (
    node.count_publishers("/joint_cmd") == 1
    and node.count_subscribers("/joint_cmd") == 1
  )

  for _ in range(25):
    rclpy.spin_once(node, timeout_sec=0.002)
  cmds.clear()

  warmup = 200  # 0.4 s: ticks 0..99 at init mode, tick 100 switch to mode=1 (ArmOnly)
  states = np.empty((n_phy, m.nq), dtype=np.float64)
  vels = np.empty((n_phy, m.nv), dtype=np.float64)
  taus = np.empty((n_phy, 19), dtype=np.float64)
  times_phy = np.empty(n_phy, dtype=np.float64)
  q_cmds_20hz = np.empty((n_cmd, 19), dtype=np.float64)

  t_wall_start: float | None = None
  for k in range(warmup + n_phy):
    if k == 100:
      reply = mode_cli.call_async(ChangeTorsoCtrlMode.Request(control_mode=1))
      wait(reply.done, 5.0)
      print("mode_switch:", reply.result(), flush=True)
      assert reply.result().result and reply.result().mode == 1

    if k >= warmup:
      step_idx = k - warmup
      if step_idx == 0:
        t_wall_start = time.monotonic()
      if step_idx % CMD_SUBSTEPS == 0:
        cidx = step_idx // CMD_SUBSTEPS
        cmd_pub.publish(make_hand_pose_msg(node, cmd_l[cidx], cmd_r[cidx]))
        if cidx % 400 == 0:
          el = time.monotonic() - t_wall_start
          print(
            f"progress cidx={cidx}/{n_cmd} (sim={step_idx * DT:.1f}s wall={el:.1f}s)",
            flush=True,
          )

    publish_sensor(10**9 + k * 2000000)
    wait(lambda: len(cmds) > 0, 2.0)
    (cmd,) = cmds
    cmds.clear()

    if k < warmup:
      if k < 100:
        time.sleep(0.008)
      else:
        time.sleep(0.002)
      continue

    step_idx = k - warmup
    q_cmd = np.asarray(cmd.joint_q, dtype=np.float64)
    v_cmd = np.asarray(cmd.joint_v, dtype=np.float64)
    ff = np.asarray(cmd.tau, dtype=np.float64)
    kp = np.asarray(cmd.joint_kp, dtype=np.float64)
    kd = np.asarray(cmd.joint_kd, dtype=np.float64)
    if step_idx % CMD_SUBSTEPS == 0:
      q_cmds_20hz[step_idx // CMD_SUBSTEPS] = q_cmd

    d.ctrl[:2] = 0.0
    d.ctrl[2:] = np.clip(
      ff + kp * (q_cmd - d.qpos[-19:]) + kd * (v_cmd - d.qvel[-19:]),
      *m.actuator_ctrlrange[2:].T,
    )
    times_phy[step_idx] = float(d.time)
    states[step_idx] = d.qpos
    vels[step_idx] = d.qvel
    taus[step_idx] = d.ctrl[2:]
    mj.mj_step(m, d)

    # Pace to 1.0x real-time so the 100 Hz SQP MPC thread runs at true real-time rate.
    assert t_wall_start is not None
    target_wall = t_wall_start + (step_idx + 1) * DT
    rem = target_wall - time.monotonic()
    if rem > 0.0005:
      time.sleep(rem)

  wait(lambda: Path("/out/mrt.csv").read_bytes().count(b"\n") >= warmup + n_phy, 5.0)
  mrt = np.loadtxt("/out/mrt.csv", delimiter=",")[warmup : warmup + n_phy]
  assert mrt.shape == (n_phy, 27), mrt.shape
  assert np.all(mrt[:, 1] == 1) and np.all(mrt[:, 4] == 1), "expected ArmOnly(1) + enable_mpc=1"
  policy_updates = int(len(np.unique(mrt[:, 5])))
  age_ms = (mrt[:, 0] * DT - mrt[:, 5]) * 1000.0
  print(
    f"finished n_phy={n_phy} policy_updates={policy_updates} "
    f"(rate={policy_updates / stream['total_duration_s']:.1f} Hz) "
    f"age_ms mean={age_ms.mean():.2f} p95={np.percentile(age_ms, 95):.2f} max={age_ms.max():.2f}",
    flush=True,
  )

  np.savez_compressed(
    "/out/wbc_official.npz",
    t=times_phy,
    state=states,
    vel=vels,
    tau=taus,
    q_cmd_20hz=q_cmds_20hz,
    warmup=warmup,
    policy_updates=policy_updates,
    policy_age_mean_ms=float(age_ms.mean()),
    policy_age_p95_ms=float(np.percentile(age_ms, 95)),
    policy_age_max_ms=float(age_ms.max()),
    command=stream["command_id"],
    version=mj.__version__,
    names=[m.joint(i).name for i in range(4, 23)],
  )


if __name__ == "__main__":
  main()
