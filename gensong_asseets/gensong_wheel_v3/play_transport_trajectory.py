#!/usr/bin/env python3
"""Kinematic MuJoCo playback of the box transfer path.

The script sets robot and box qpos directly for each frame. It visualizes and
checks geometric reach/collision clearance; it does not simulate a force-closed
grasp or controller-driven transport.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SCENE = HERE / "gensong_wheel_v3_scene.xml"
WAYPOINTS = HERE / "gensong_wheel_v3_transport_trajectory.json"
BASE_X, BASE_Y = 0.0, -0.05
DRIVE_WHEEL_RADIUS, PASSIVE_WHEEL_RADIUS = 0.10, 0.075
BOX_QUAT = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
LEFT_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_yaw_joint", "left_plate_joint",
]
RIGHT_JOINTS = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_yaw_joint", "right_plate_joint",
]


def id_by_name(model: mujoco.MjModel, obj: mujoco.mjtObj, name: str) -> int:
    idx = mujoco.mj_name2id(model, obj, name)
    if idx < 0:
        raise RuntimeError(f"MuJoCo object not found: {name}")
    return idx


def qpos_address(model: mujoco.MjModel, joint_name: str) -> int:
    return int(model.jnt_qposadr[id_by_name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)])


def make_frames(model: mujoco.MjModel, path: dict) -> list[tuple[str, np.ndarray]]:
    left_ids = [qpos_address(model, n) for n in LEFT_JOINTS]
    right_ids = [qpos_address(model, n) for n in RIGHT_JOINTS]
    bx_id = qpos_address(model, "base_x")
    by_id = qpos_address(model, "base_y")
    yaw_id = qpos_address(model, "base_yaw")
    drive_left_id = qpos_address(model, "left_wheel_drive_joint")
    drive_right_id = qpos_address(model, "right_wheel_drive_joint")
    passive_left_id = qpos_address(model, "left_wheel_driven_joint")
    passive_right_id = qpos_address(model, "right_wheel_driven_joint")
    box_id = qpos_address(model, "transport_box_free")
    home = model.qpos0.copy()
    qhome = [home[left_ids].copy(), home[right_ids].copy()]

    def qpos_for(base, box, left, right):
        q = home.copy()
        q[bx_id] = float(base[0]) - BASE_X
        q[by_id] = float(base[1]) - BASE_Y
        q[yaw_id] = 0.0
        travel = float(base[0]) - BASE_X
        # Equal wheel travel drives straight; signs follow each MJCF joint axis.
        q[drive_left_id] = -travel / DRIVE_WHEEL_RADIUS
        q[drive_right_id] = travel / DRIVE_WHEEL_RADIUS
        q[passive_left_id] = travel / PASSIVE_WHEEL_RADIUS
        q[passive_right_id] = -travel / PASSIVE_WHEEL_RADIUS
        q[left_ids] = left
        q[right_ids] = right
        q[box_id:box_id + 3] = box
        q[box_id + 3:box_id + 7] = BOX_QUAT
        return q

    frames: list[tuple[str, np.ndarray]] = []

    def add(phase, base, box, left, right):
        frames.append((phase, qpos_for(base, box, left, right)))

    def blend(phase, count, base_a, base_b, box_a, box_b, left_a, left_b, right_a, right_b):
        for t in np.linspace(0.0, 1.0, count + 1)[1:]:
            add(
                phase,
                np.asarray(base_a) * (1 - t) + np.asarray(base_b) * t,
                np.asarray(box_a) * (1 - t) + np.asarray(box_b) * t,
                np.asarray(left_a) * (1 - t) + np.asarray(left_b) * t,
                np.asarray(right_a) * (1 - t) + np.asarray(right_b) * t,
            )

    base_initial = path["base_initial"]
    base_grasp = path["base_grasp"]
    base_destination = path["base_destination"]
    box_initial = path["box_initial"]
    box_destination = path["box_destination"]
    qlow = [np.asarray(q) for q in path["qlow"]]
    lift = path["lift_states"]
    box_x_initial = float(box_initial[0])
    box_y_initial = float(box_initial[1])
    box_x_destination = float(box_destination[0])
    box_y_destination = float(box_destination[1])

    add("start", base_initial, box_initial, qhome[0], qhome[1])
    blend("pre-position arms", 30, base_initial, base_initial, box_initial, box_initial,
          qhome[0], qlow[0], qhome[1], qlow[1])
    blend("approach", 40, base_initial, base_grasp, box_initial, box_initial,
          qlow[0], qlow[0], qlow[1], qlow[1])

    for a, b in zip(lift[:-1], lift[1:]):
        blend("lift", 8, base_grasp, base_grasp,
              [box_x_initial, box_y_initial, a["box_z"]], [box_x_initial, box_y_initial, b["box_z"]],
              a["left"], b["left"], a["right"], b["right"])

    qhigh = [np.asarray(q) for q in path["qhigh"]]
    blend("carry: reverse straight", 60, base_grasp, base_destination,
          [box_x_initial, box_y_initial, 1.424], [box_x_destination, box_y_destination, 1.424],
          qhigh[0], qhigh[0], qhigh[1], qhigh[1])

    for a, b in zip(reversed(lift[1:]), reversed(lift[:-1])):
        blend("lower: base stopped", 8, base_destination, base_destination,
              [box_x_destination, box_y_destination, a["box_z"]], [box_x_destination, box_y_destination, b["box_z"]],
              a["left"], b["left"], a["right"], b["right"])

    # Lift the plates clear while the chassis stays stopped and the box stays placed.
    for a, b in zip(lift[:-1], lift[1:]):
        blend("release: lift plates", 8, base_destination, base_destination,
              box_destination, box_destination, a["left"], b["left"], a["right"], b["right"])

    # Return straight to the initial chassis x after the box has been released.
    blend("return to initial base pose", 60, base_destination, base_initial,
          box_destination, box_destination, qhigh[0], qhigh[0], qhigh[1], qhigh[1])
    blend("stow arms", 30, base_initial, base_initial,
          box_destination, box_destination, qhigh[0], qhome[0], qhigh[1], qhome[1])
    return frames


def set_frame(model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray) -> None:
    data.qpos[:] = qpos
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def collision_summary(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[list[tuple[str, str, float]], float]:
    bad = []
    max_allowed_penetration = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
        pair = {n1, n2}
        if "transport_table_collision" in pair and ({"transport_box_collision", "adjacent_box_collision"} & pair):
            continue  # the boxes rest on the tabletop
        if "transport_box_collision" in pair and ({"left_plate_link_collision_0", "right_plate_link_collision_0"} & pair):
            max_allowed_penetration = max(max_allowed_penetration, max(0.0, -float(c.dist)))
            continue  # intended plate contact with the carried box
        if {"transport_box_collision", "adjacent_box_collision", "transport_table_collision"} & pair:
            bad.append((n1, n2, float(c.dist)))
    return bad, max_allowed_penetration


def verify(model, data, frames, path):
    bad_frames = []
    max_penetration = 0.0
    bx_id = qpos_address(model, "base_x")
    by_id = qpos_address(model, "base_y")
    yaw_id = qpos_address(model, "base_yaw")
    left_wheel_id = qpos_address(model, "left_wheel_drive_joint")
    right_wheel_id = qpos_address(model, "right_wheel_drive_joint")
    x_values = []
    y_values = []
    yaw_values = []
    wheel_error = 0.0
    stationary_x = []
    for i, (phase, qpos) in enumerate(frames):
        set_frame(model, data, qpos)
        bad, penetration = collision_summary(model, data)
        max_penetration = max(max_penetration, penetration)
        x_values.append(BASE_X + float(qpos[bx_id]))
        y_values.append(BASE_Y + float(qpos[by_id]))
        yaw_values.append(float(qpos[yaw_id]))
        travel = x_values[-1] - BASE_X
        left_travel = -(float(qpos[left_wheel_id]) - float(model.qpos0[left_wheel_id])) * DRIVE_WHEEL_RADIUS
        right_travel = (float(qpos[right_wheel_id]) - float(model.qpos0[right_wheel_id])) * DRIVE_WHEEL_RADIUS
        wheel_error = max(wheel_error, abs(left_travel - travel), abs(right_travel - travel))
        if phase.startswith("lower:") or phase.startswith("release:"):
            stationary_x.append(BASE_X + float(qpos[bx_id]))
        if bad:
            bad_frames.append((i, phase, bad[:3]))
    lateral_drift = max(y_values) - min(y_values)
    max_yaw = max(abs(v) for v in yaw_values)
    lower_motion = max(stationary_x) - min(stationary_x) if stationary_x else 0.0
    final_base_error = abs(x_values[-1] - float(path["base_initial"][0]))
    print(f"Collision scan: {len(frames)} playback frames; {len(bad_frames)} frames with unintended box/table collisions.")
    print(f"Differential-drive check: base x {x_values[0]:.2f} → {path['base_grasp'][0]:.2f} → {path['base_destination'][0]:.2f} → {x_values[-1]:.2f} m; lateral drift {lateral_drift:.3g} m; yaw change {max_yaw:.3g} rad.")
    print(f"Base motion while lowering/releasing: {lower_motion:.3g} m; return-to-start error: {final_base_error:.3g} m.")
    print(f"Drive-wheel travel mismatch: {wheel_error:.3g} m.")
    print(f"Maximum intended plate-to-box penetration: {max_penetration * 1000:.2f} mm.")
    if lateral_drift > 1e-8 or max_yaw > 1e-8 or lower_motion > 1e-8 or final_base_error > 1e-8 or wheel_error > 1e-8:
        bad_frames.append((-1, "differential-drive constraint", []))
    return bad_frames


def render_gif(model, data, frames, output: Path):
    from PIL import Image, ImageDraw

    renderer = mujoco.Renderer(model, height=480, width=640)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.9, -0.78, 1.0]
    camera.distance = 3.5
    camera.azimuth = 145
    camera.elevation = -22
    images = []
    for phase, qpos in frames:
        set_frame(model, data, qpos)
        renderer.update_scene(data, camera=camera)
        frame = Image.fromarray(renderer.render())
        ImageDraw.Draw(frame).text((12, 10), phase, fill=(255, 255, 255), stroke_width=2, stroke_fill=(15, 20, 28))
        images.append(frame)
    if not images:
        raise RuntimeError("No frames to render")
    output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(output, save_all=True, append_images=images[1:], duration=75, loop=0, optimize=True)
    renderer.close()
    print(f"Saved animation: {output}")


def play_live(model, data, frames):
    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for _, qpos in frames:
            if not viewer.is_running():
                break
            set_frame(model, data, qpos)
            viewer.sync()
            time.sleep(0.035)
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description="Play the verified kinematic box-transfer trajectory in MuJoCo.")
    parser.add_argument("--verify", action="store_true", help="scan every playback frame for unintended box/table collisions")
    parser.add_argument("--gif", type=Path, help="render an animated GIF instead of opening the interactive viewer")
    args = parser.parse_args()

    if not SCENE.is_file() or not WAYPOINTS.is_file():
        raise FileNotFoundError(f"Expected scene and waypoint file beside {__file__}")
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    path = json.loads(WAYPOINTS.read_text())
    frames = make_frames(model, path)
    print(f"Trajectory phases: pre-position arms → approach → lift → straight carry → stationary lower → release → return base ({len(frames)} frames).")
    if args.verify:
        bad = verify(model, data, frames, path)
        if bad:
            raise SystemExit(f"Verification found unintended collisions; first examples: {bad[:5]}")
    if args.verify and not args.gif:
        return
    if args.gif:
        render_gif(model, data, frames, args.gif)
    else:
        play_live(model, data, frames)


if __name__ == "__main__":
    main()
