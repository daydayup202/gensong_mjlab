#!/usr/bin/env python3
"""Render deterministic visual checkpoints for the flush-edge box transfer."""
from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PACKAGE = Path(__file__).resolve().parents[1]
SCENE = PACKAGE / "mjcf/gensong_wheel_v2_scene.xml"
OUT = PACKAGE / "mjcf/trajectory_review_v3"
BOX_START = np.array([0.8, 0.0, 0.979])
BOX_HALF = np.array([0.149, 0.1995, 0.115])
TABLE_EDGE_X_MIN = 0.700
TABLE_EDGE_X_MAX = 1.700
TABLE_EDGE_Y = 0.1995
TABLETOP_Z = 0.864
PULL = 0.120
BASE_LATERAL_OFFSET_Y = 0.05


def rx(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def quat_from_matrix(R):
    # MuJoCo order: w, x, y, z.
    m = R
    tr = np.trace(m)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s,
                         (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    i = int(np.argmax(np.diag(m)))
    if i == 0:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s,
                         (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if i == 1:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                         0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                     (m[1, 2] + m[2, 1]) / s, 0.25 * s])


def quat_matrix(q):
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def rotation_error(R_target, R_current):
    R = R_target @ R_current.T
    cosine = min(1.0, max(-1.0, (np.trace(R) - 1.0) * 0.5))
    angle = math.acos(cosine)
    if angle < 1e-8:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sine = math.sin(angle)
    if abs(sine) < 1e-7:
        vals, vecs = np.linalg.eigh((R + np.eye(3)) * 0.5)
        axis = vecs[:, int(np.argmax(vals))]
    else:
        axis /= 2.0 * sine
    return axis * angle


def set_box(model, data, position):
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "transport_box_free")
    qadr = model.jnt_qposadr[joint]
    data.qpos[qadr:qadr + 3] = position
    data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


def arm_joints(model, side):
    names = [f"arm{i}_{side}_joint" for i in range(1, 5)] + [f"wrist{i}_{side}_joint" for i in range(1, 4)]
    return [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in names]


def solve_arm(model, data, side, position, orientation, max_iter=700):
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tool0")
    joints = arm_joints(model, side)
    dofs = np.array([model.jnt_dofadr[j] for j in joints], dtype=int)
    qadrs = np.array([model.jnt_qposadr[j] for j in joints], dtype=int)
    limits = model.jnt_range[joints]
    jacp = np.zeros((3, model.nv)); jacr = np.zeros((3, model.nv))
    target_R = orientation
    best = (float("inf"), float("inf"))
    for _ in range(max_iter):
        mujoco.mj_forward(model, data)
        current_p = data.site_xpos[site].copy()
        current_R = data.site_xmat[site].reshape(3, 3).copy()
        dp = position - current_p
        dr = rotation_error(target_R, current_R)
        best = (np.linalg.norm(dp), np.linalg.norm(dr))
        if best[0] < 0.006 and best[1] < 0.06:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        J = np.vstack((jacp[:, dofs], 0.32 * jacr[:, dofs]))
        error = np.concatenate((dp, 0.32 * dr))
        damping = 0.025
        dq = J.T @ np.linalg.solve(J @ J.T + damping * damping * np.eye(6), error)
        peak = np.max(np.abs(dq))
        if peak > 0.10:
            dq *= 0.10 / peak
        data.qpos[qadrs] += dq
        for i, joint in enumerate(joints):
            if model.jnt_limited[joint]:
                data.qpos[qadrs[i]] = np.clip(data.qpos[qadrs[i]], limits[i, 0], limits[i, 1])
    mujoco.mj_forward(model, data)
    current_p = data.site_xpos[site].copy()
    current_R = data.site_xmat[site].reshape(3, 3).copy()
    return float(np.linalg.norm(position - current_p)), float(np.linalg.norm(rotation_error(target_R, current_R)))


def min_table_clearance(model, data):
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_table_collision")
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")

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
            if kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                extent += size[0]
            return extent
        if kind == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            return np.sqrt((rotation * rotation) @ (size * size))
        return np.full(3, size[0])

    table_center = data.geom_xpos[table]
    table_extent = world_half_extent(table)
    distances = []
    for geom in range(model.ngeom):
        if geom == table or (model.geom_contype[geom] | model.geom_conaffinity[geom]) == 0:
            continue
        body = int(model.geom_bodyid[geom])
        while body > 0 and body != base:
            body = int(model.body_parentid[body])
        if body == base:
            gaps = np.maximum(0.0, np.abs(data.geom_xpos[geom] - table_center) -
                              world_half_extent(geom) - table_extent)
            distances.append(float(np.linalg.norm(gaps)))
    return min(distances, default=10.0)


def save_stage(renderer, model, data, camera, name, title, status):
    camera.lookat[:] = np.array([0.90, 0.10, 1.00])
    camera.distance = 2.15
    camera.azimuth = 137
    camera.elevation = -18
    renderer.update_scene(data, camera=camera)
    image = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    draw.rectangle((0, 0, image.width, 91), fill=(16, 23, 31, 235))
    draw.text((14, 8), title, font=font, fill=(255, 255, 255))
    draw.text((14, 38), status, font=small, fill=(220, 230, 240))
    draw.text((14, 61), "tool0 CAD: side face +/-43.5 mm | tray lip to +/-67.5 mm (24 mm underlap) | tray top z=-65 mm",
              font=small, fill=(180, 220, 245))
    draw.text((14, 78), "OFFLINE IK GEOMETRY PREVIEW - not a live ROS controller recording",
              font=small, fill=(255, 205, 130))

    # Add a legible projected XYZ triad at each center-frame tool origin.
    gl_camera = renderer.scene.camera[0]
    camera_position = np.array(gl_camera.pos)
    forward = np.array(gl_camera.forward); forward /= np.linalg.norm(forward)
    up = np.array(gl_camera.up); up /= np.linalg.norm(up)
    right = np.cross(forward, up); right /= np.linalg.norm(right)
    up = np.cross(right, forward); up /= np.linalg.norm(up)
    fovy = math.radians(float(model.vis.global_.fovy))
    tan_half = math.tan(fovy * 0.5)

    def project(point):
        delta = np.asarray(point) - camera_position
        depth = float(np.dot(delta, forward))
        if depth <= 1e-4:
            return None
        nx = float(np.dot(delta, right)) / (depth * tan_half * image.width / image.height)
        ny = float(np.dot(delta, up)) / (depth * tan_half)
        return (int((nx + 1.0) * 0.5 * image.width), int((1.0 - ny) * 0.5 * image.height))

    axes = (("X", (1.0, 0.12, 0.12), (245, 38, 38, 1)),
            ("Y", (0.12, 1.0, 0.12), (30, 230, 60, 1)),
            ("Z", (0.12, 0.32, 1.0), (50, 100, 255, 1)))
    # Mark the robot-facing short edge (constant Y, parallel to base_link X).
    # The box sits flush against the edge and occludes its central segment.
    x0 = BOX_START[0] + BOX_HALF[0] + 0.005
    samples = [project((x, TABLE_EDGE_Y, TABLETOP_Z + 0.003))
               for x in np.linspace(x0, TABLE_EDGE_X_MAX, 41)]
    for start, end in zip(samples[::2], samples[1::2]):
        if start is not None and end is not None:
            draw.line((start, end), fill=(25, 230, 245), width=4)
    edge_label = project((1.36, TABLE_EDGE_Y, TABLETOP_Z + 0.004))
    if edge_label is not None:
        draw.text(edge_label, "short table edge y=+0.1995 (parallel to X)", font=small, fill=(25, 230, 245),
                  stroke_width=2, stroke_fill=(10, 10, 10))

    for side in ("left", "right"):
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tool0")
        origin = data.site_xpos[site].copy()
        rotation = data.site_xmat[site].reshape(3, 3).copy()
        pixel_origin = project(origin)
        if pixel_origin is None:
            continue
        for label, axis, color in axes:
            pixel_end = project(origin + rotation @ (np.asarray(axis) * 0.14))
            if pixel_end is None:
                continue
            draw.line((pixel_origin, pixel_end), fill=color[:3], width=5)
            ex, ey = pixel_end
            draw.ellipse((ex - 5, ey - 5, ex + 5, ey + 5), fill=color[:3])
            draw.text((ex + 5, ey - 8), label, font=small, fill=color[:3], stroke_width=1, stroke_fill=(10, 10, 10))
        ox, oy = pixel_origin
        draw.ellipse((ox - 6, oy - 6, ox + 6, oy + 6), fill=(255, 255, 255), outline=(10, 10, 10), width=2)
    draw.rectangle((image.width - 273, image.height - 55, image.width - 8, image.height - 8), fill=(16, 23, 31, 220))
    draw.text((image.width - 263, image.height - 46), "tool0 axes: X red | Y green | Z blue", font=small, fill=(255, 255, 255))
    image.save(OUT / name)


# Collision-free, squat-compensated preparation posture. The arm joints move
# while the torso is upright; holding these targets through the squat keeps
# both tool0 frames near the box side-center height and clears the chest.
PREPARE_LEFT = [0.3000, 0.2500, -0.2500, 0.5400, -0.22226124, -1.07439654, -0.41908401]
PREPARE_RIGHT = [-0.6151, -0.5001, -0.0959, -0.4039, 0.46450654, -0.44242463, 0.59494655]


def set_base(model, data, x, y):
    for name, value in (("base_x", x), ("base_y", y)):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(model, data)


def set_low_body_target(model, data, target):
    names = ("leg_low_joint", "leg_up_joint", "waist_low_joint", "waist_up_joint", "chest_joint")
    for name, value in zip(names, target):
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(model, data)


def set_arm_target(model, data, side, target):
    for joint, value in zip(arm_joints(model, side), target):
        data.qpos[model.jnt_qposadr[joint]] = value
    mujoco.mj_forward(model, data)


def box_contacts(model, data):
    mujoco.mj_forward(model, data)
    box_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_box_collision")
    result = []
    for index in range(data.ncon):
        contact = data.contact[index]
        if box_geom not in (contact.geom1, contact.geom2):
            continue
        geom = contact.geom2 if contact.geom1 == box_geom else contact.geom1
        name = model.geom(geom).name
        if "table" not in name and name != "adjacent_box_collision":
            result.append((name, float(contact.dist)))
    return result


def verify_scene_box_startup(model):
    box_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "transport_box_free")
    box_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_box_collision")
    table_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_table_collision")
    qpos_adr = int(model.jnt_qposadr[box_joint])

    # Mirror the MuJoCo node fix: seed all qpos from the compiled MJCF model,
    # then let robot_init_state_param replace only the robot's joints.
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.qpos[qpos_adr:qpos_adr + 7],
                               [*BOX_START, 1.0, 0.0, 0.0, 0.0],
                               atol=1e-7)

    box_rotation = data.geom_xmat[box_geom].reshape(3, 3)
    table_rotation = data.geom_xmat[table_geom].reshape(3, 3)
    box_bottom = data.geom_xpos[box_geom, 2] - float(np.abs(box_rotation[2]) @ model.geom_size[box_geom])
    tabletop = data.geom_xpos[table_geom, 2] + float(np.abs(table_rotation[2]) @ model.geom_size[table_geom])
    assert abs(box_bottom - tabletop) < 1e-6, (box_bottom, tabletop)

    # Let the actual MuJoCo contact solver settle the loaded freejoint for 0.3 s.
    for _ in range(150):
        mujoco.mj_step(model, data)
    settled_box_bottom = data.geom_xpos[box_geom, 2] - float(
        np.abs(data.geom_xmat[box_geom].reshape(3, 3)[2]) @ model.geom_size[box_geom]
    )
    assert data.qpos[qpos_adr + 2] > 0.8, f"box fell to the floor: z={data.qpos[qpos_adr + 2]:.3f}"
    assert settled_box_bottom >= tabletop - 0.005, (settled_box_bottom, tabletop)
    table_contact = any(
        {data.contact[i].geom1, data.contact[i].geom2} == {box_geom, table_geom}
        for i in range(data.ncon)
    )
    assert table_contact, "box must remain supported by the tabletop after settling"
    return box_bottom, tabletop, float(data.qpos[qpos_adr + 2])


def _legacy_main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = 0.002
    right_tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_tray_support_collision")
    model.geom_contype[right_tray] = 0
    model.geom_conaffinity[right_tray] = 0
    data = mujoco.MjData(model)
    startup_box_bottom, tabletop, settled_box_z = verify_scene_box_startup(model)
    set_arm_target(model, data, "left", PREPARE_LEFT)
    set_arm_target(model, data, "right", PREPARE_RIGHT)
    mujoco.mj_forward(model, data)
    model.vis.global_.offwidth = 1024
    model.vis.global_.offheight = 768
    renderer = mujoco.Renderer(model, height=720, width=960)
    camera = mujoco.MjvCamera()

    box = BOX_START.copy()
    set_base(model, data, 0.0, BASE_LATERAL_OFFSET_Y)
    clearance = min_table_clearance(model, data)
    save_stage(renderer, model, data, camera, "01_initial_flush.png",
               "01  Initial: box remains flush with the table edge",
               f"Safe two-arm startup seed | box bottom/tabletop z={startup_box_bottom:.3f}/{tabletop:.3f} m | after 0.3 s box z={settled_box_z:.3f} m | table gap {clearance:.3f} m")

    # Move the base away along X before changing the arms from their simulator
    # startup pose; this avoids the zero-pose tool swept volume crossing the box.
    retreat_x = BOX_START[0] - 1.02
    set_base(model, data, retreat_x, BASE_LATERAL_OFFSET_Y)
    set_box(model, data, box)
    clearance = min_table_clearance(model, data)
    save_stage(renderer, model, data, camera, "02_base_x_retreat.png",
               "02  Base retreat creates room for safe arm preparation",
               f"base-to-box center distance 1.02 m along X | arms held at startup pose | table gap {clearance:.3f} m")

    set_low_body_target(model, data, [0.60, 1.20, 0.60, 0.0, 0.0])
    set_arm_target(model, data, "left", PREPARE_LEFT)
    set_arm_target(model, data, "right", PREPARE_RIGHT)
    set_box(model, data, box)
    clearance = min_table_clearance(model, data)
    save_stage(renderer, model, data, camera, "03_x_safe_arm_pose.png",
               "03  Robot lowers with knees bent; tools move to the X-clearance posture",
               f"Lower-body target [0.60, 1.20, 0.60, 0, 0] rad | base remains 1.02 m from box | table gap {clearance:.3f} m")

    set_base(model, data, BOX_START[0] - 0.66, BASE_LATERAL_OFFSET_Y)
    set_low_body_target(model, data, [0.60, 1.20, 0.60, 0.0, 0.0])
    set_arm_target(model, data, "left", PREPARE_LEFT)
    set_arm_target(model, data, "right", PREPARE_RIGHT)
    set_box(model, data, box)
    clearance = min_table_clearance(model, data)
    left_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_tool0")
    tool0_x_gap = (box[0] - BOX_HALF[0]) - data.site_xpos[left_site][0]
    assert tool0_x_gap >= 0.09, f"X clearance too small: {tool0_x_gap:.3f} m"
    assert not box_contacts(model, data), "safe base pose must keep all robot tools outside the box"
    save_stage(renderer, model, data, camera, "04_safe_base_approach.png",
               "04  Final base pose keeps tools behind the box X face",
               f"tool0 to robot-facing box face = {tool0_x_gap * 1000:.0f} mm | both tools clear before inward motion | table gap {clearance:.3f} m")

    suction_side = "left"
    support_side = "right"
    side_sign = 1.0
    suction_calibration = quat_matrix([0.987515933, 0.015159266, -0.002893938, -0.156761298])
    suction_rotation = rx(-math.pi / 2) @ suction_calibration
    identity = np.eye(3)
    support_orientation = rx(math.pi)  # right pad faces the opposite Y wall; unused cup points up
    contact_world = box + np.array([0.0, side_sign * (BOX_HALF[1] - 0.002), 0.0])
    suction_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "suction_left_site")
    site_offset = model.site_pos[suction_site].copy()
    suction_pose = contact_world - suction_rotation @ site_offset
    pregrasp_half_separation = BOX_HALF[1] + 0.075
    for side, sign in (("left", 1.0), ("right", -1.0)):
        staging = np.array([0.55, box[1] + sign * pregrasp_half_separation, box[2]])
        solve_arm(model, data, side, staging, identity)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        staging = np.array([0.55, box[1] + sign * pregrasp_half_separation, box[2] + 0.05])
        solve_arm(model, data, side, staging, identity)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        staging_z = box[2] + BOX_HALF[2] + 0.08 - site_offset[2]
        staging = np.array([suction_pose[0], box[1] + sign * pregrasp_half_separation, staging_z])
        solve_arm(model, data, side, staging, identity)
    approach = suction_pose.copy()
    approach[1] += side_sign * 0.05
    approach[2] = box[2] + BOX_HALF[2] + 0.08 - (suction_rotation @ site_offset)[2]
    err_left = solve_arm(model, data, suction_side, approach, suction_rotation)
    set_box(model, data, box)
    clearance = min_table_clearance(model, data)
    save_stage(renderer, model, data, camera, "05_side_approach.png",
               "05  Left suction tool approaches the box +Y side",
               f"Selected wrist1 = -90 deg | approach from outside the side face | IK p={err_left[0]:.3f} m R={err_left[1]:.3f} rad | table gap {clearance:.3f} m")

    err_left = solve_arm(model, data, suction_side, suction_pose, suction_rotation)
    set_box(model, data, box)
    contacts = box_contacts(model, data)
    assert "suction_left_collision" in {name for name, _ in contacts}, "suction must physically contact the +Y wall"
    clearance = min_table_clearance(model, data)
    save_stage(renderer, model, data, camera, "06_suction_side_contact.png",
               "06  Suction face contacts the box side wall",
               f"Cup center stays at side-face X/Z center with 2 mm seal compression | contacts={','.join(sorted({name for name, _ in contacts})) or 'pending'} | IK p={err_left[0]:.3f} m")

    box = BOX_START.copy()
    box[1] += PULL
    err_left = solve_arm(model, data, suction_side, suction_pose + np.array([0, PULL, 0]), suction_rotation)
    set_box(model, data, box)
    clamp_target = box + np.array([0.0, -BOX_HALF[1] - 0.0435,
                                   -BOX_HALF[2] + 0.061])
    clamp_orientation = support_orientation
    clamp_pre = clamp_target.copy()
    clamp_pre[1] -= 0.05
    err_right = solve_arm(model, data, support_side, clamp_pre, clamp_orientation)
    err_right = solve_arm(model, data, support_side, clamp_target, clamp_orientation)
    contacts = box_contacts(model, data)
    assert "right_flat_pad_collision" in {name for name, _ in contacts}, "opposite Y-side pad must contact the box"
    clearance = min_table_clearance(model, data)
    support_margin = TABLE_EDGE_Y - box[1]
    save_stage(renderer, model, data, camera, "07_pull_and_opposite_clamp.png",
               "07  Pull +Y to open a side slot while the box center stays inboard",
               f"Box-center support margin after pull {support_margin:.3f} m | box overhang={box[1] + BOX_HALF[1] - TABLE_EDGE_Y:.3f} m | flat pad bottom = box bottom | contacts={','.join(sorted({name for name, _ in contacts}))} | IK L/R={err_left[0]:.3f}/{err_right[0]:.3f} m")

    # Release follows verified pad contact. Restore the suction hand so its tray
    # is horizontal, then insert the 24 mm CAD lip under the box bottom.
    pulled_suction = suction_pose + np.array([0, PULL, 0])
    err_left = solve_arm(model, data, suction_side, pulled_suction, identity)
    tray_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tray_left_site")
    tray_site_offset = model.site_pos[tray_site].copy()
    tray_top = box + np.array([0.0, 0.0, -BOX_HALF[2]])
    tray_tool = tray_top - identity @ tray_site_offset
    err_left = solve_arm(model, data, suction_side, tray_tool, identity)
    set_box(model, data, box)
    contacts = box_contacts(model, data)
    contact_names = {name for name, _ in contacts}
    assert "left_tray_support_collision" in contact_names, "tray must physically support the box bottom"
    assert "right_flat_pad_collision" in contact_names, "opposite flat pad must remain clamped after suction release"
    tray_table_gap = box[1] + BOX_HALF[1] - TABLE_EDGE_Y - 0.024
    assert tray_table_gap >= 0.03, f"tray/table clearance too small: {tray_table_gap:.3f} m"
    clearance = min_table_clearance(model, data)
    save_stage(renderer, model, data, camera, "08_tray_under_box.png",
               "08  Wrist1 restored; tray lip sits under the box",
               f"Suction OFF | tray contact = bottom-face center | 24 mm underlap | table-edge gap {tray_table_gap:.3f} m | contacts={','.join(sorted(contact_names))}")

    lifted_box = box + np.array([0.0, 0.0, 0.20])
    set_box(model, data, lifted_box)
    err_left = solve_arm(model, data, suction_side, tray_tool + np.array([0, 0, 0.20]), identity)
    err_right = solve_arm(model, data, support_side, clamp_target + np.array([0, 0, 0.20]), clamp_orientation)
    set_box(model, data, lifted_box)
    contacts = box_contacts(model, data)
    contact_names = {name for name, _ in contacts}
    assert "left_tray_support_collision" in contact_names, "tray contact must persist during lift"
    assert "right_flat_pad_collision" in contact_names, "opposite Y-side clamp must persist during lift"
    clearance = min_table_clearance(model, data)
    save_stage(renderer, model, data, camera, "09_tray_supported_lift.png",
               "09  Lift with tray support and the opposite side clamp",
               f"Box raised 0.20 m | tray up, unused cup up | contacts={','.join(sorted(contact_names))} | IK L/R={err_left[0]:.3f}/{err_right[0]:.3f} m | table gap {clearance:.3f} m")

    names = [
        "initial_flush", "base_x_retreat", "x_safe_arm_pose",
        "safe_base_approach", "side_approach", "suction_side_contact",
        "pull_and_opposite_clamp", "tray_under_box", "tray_supported_lift",
    ]
    images = [Image.open(OUT / f"{index:02d}_{name}.png").resize((480, 360))
              for index, name in enumerate(names, start=1)]
    sheet = Image.new("RGB", (1440, 1080), (245, 245, 245))
    for i, image in enumerate(images):
        sheet.paste(image, ((i % 3) * 480, (i // 3) * 360))
    sheet.save(OUT / "trajectory_review_contact_sheet.png")
    print(f"Wrote 9 stage images to {OUT}")


def main():
    """Run the current checked full-motion recorder."""
    from record_gensong_box_transport import main as record_full_motion

    record_full_motion()


if __name__ == "__main__":
    main()
