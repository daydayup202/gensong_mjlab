#!/usr/bin/env python3
"""Record an offline MuJoCo IK replay of the Gensong edge pull and two-hand lift.

The robot and box are rendered from the project's MuJoCo scene. End-effector
key poses are solved against the compiled MJCF, critical box contacts are
checked with MuJoCo collision geometry, and the resulting joint-space replay
is written as a review video plus stage images. This is a kinematic review,
not a recording of the live ROS controller.
"""
from __future__ import annotations

import json
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(HERE))
import render_gensong_wheel_v2_review as review  # noqa: E402

SCENE = PACKAGE / "mjcf/gensong_wheel_v2_scene.xml"
OUT = PACKAGE / "mjcf/trajectory_review_v8"
VIDEO = OUT / "gensong_box_pick_and_place.mp4"
TRAJECTORY_CSV = OUT / "robot_joint_trajectory.csv"
FPS = 24
WIDTH = 960
HEIGHT = 720
PULL = 0.120
BASE_FINAL_X = 0.20
BASE_FINAL_Y = 0.12
BASE_RETREAT_X = -0.22
BOX_START = np.array([0.800, 0.000, 0.979])
BOX_GOAL = BOX_START.copy()
BOX_HALF = np.array([0.149, 0.1995, 0.115])
# The recorded base trajectory holds yaw at zero, so this local axis remains
# aligned with the scene's world Y axis while the base translates.
BASE_LINK_YAW = 0.0
BASE_LINK_Y_AXIS = np.array([-math.sin(BASE_LINK_YAW), math.cos(BASE_LINK_YAW), 0.0])
ADJACENT_BOX_GAP = 0.000
ADJACENT_BOX_START = BOX_START - BASE_LINK_Y_AXIS * (2.0 * BOX_HALF[1] + ADJACENT_BOX_GAP)
ADJACENT_ARM_LATERAL_ENVELOPE = 0.050
MIN_ADJACENT_BOX_CLEARANCE = 0.010
DEFAULT_TABLE_CLEARANCE_M = 0.005
FLAT_PAD_SIDE_SAFETY = 0.010
TABLE_EDGE_Y = 0.1995
TABLETOP_Z = 0.864
LOW_BODY = np.array([0.60, 1.20, 0.60, 0.0, 0.0])
PREPARE_LEFT = np.array(review.PREPARE_LEFT, dtype=float)
PREPARE_RIGHT = np.array(review.PREPARE_RIGHT, dtype=float)
SUCTION_OFFSET = np.array([-0.012, 0.0, -0.093])
TRAY_SITE_OFFSET = np.array([0.0, -0.0435, -0.065])
ROTATION_SCALE = 0.32
TOOL_SIDE_SAFETY = 0.100
EVENT_AIRBORNE_CARRY_HOLD = 3


def set_scalar_joint(model, data, name: str, value: float) -> None:
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    data.qpos[model.jnt_qposadr[joint]] = value


def get_arm_q(model, data, side: str) -> np.ndarray:
    return np.array([data.qpos[model.jnt_qposadr[j]] for j in review.arm_joints(model, side)])


def set_arm_q(model, data, side: str, q: np.ndarray) -> None:
    for joint, value in zip(review.arm_joints(model, side), q):
        data.qpos[model.jnt_qposadr[joint]] = float(value)


def tool_pose(model, data, side: str) -> tuple[np.ndarray, np.ndarray]:
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tool0")
    mujoco.mj_forward(model, data)
    return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()


def robot_table_contact_names(model, data) -> list[str]:
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_table_collision")
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    result = []
    for index in range(data.ncon):
        contact = data.contact[index]
        if table not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == table else contact.geom1
        body = int(model.geom_bodyid[other])
        while body > 0 and body != base:
            body = int(model.body_parentid[body])
        if body == base:
            result.append(model.geom(other).name)
    return result


def robot_self_collision_penetrations(model, data, threshold: float = -0.001) -> list[str]:
    """Return robot self-contact pairs penetrating more than 1 mm."""
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    robot_geoms = set()
    for geom in range(model.ngeom):
        body = int(model.geom_bodyid[geom])
        while body > 0 and body != base:
            body = int(model.body_parentid[body])
        if body == base:
            robot_geoms.add(geom)
    hits = []
    for index in range(data.ncon):
        contact = data.contact[index]
        if (contact.geom1 in robot_geoms and contact.geom2 in robot_geoms and
                contact.dist < threshold):
            name1 = model.geom(contact.geom1).name or f"geom_{contact.geom1}"
            name2 = model.geom(contact.geom2).name or f"geom_{contact.geom2}"
            hits.append(f"{name1}<->{name2} ({contact.dist * 1000:.1f} mm)")
    return hits


def robot_box_contact_names(model, data, tolerance: float = 0.002) -> list[str]:
    return sorted({name for name, distance in review.box_contacts(model, data)
                   if distance <= tolerance})


def robot_adjacent_box_contact_names(model, data, tolerance: float = 0.002) -> list[str]:
    adjacent = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "adjacent_box_collision")
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    hits = set()
    for index in range(data.ncon):
        contact = data.contact[index]
        if adjacent not in (contact.geom1, contact.geom2) or contact.dist > tolerance:
            continue
        other = contact.geom2 if contact.geom1 == adjacent else contact.geom1
        body = int(model.geom_bodyid[other])
        while body > 0 and body != base:
            body = int(model.body_parentid[body])
        if body == base:
            hits.add(model.geom(other).name or f"geom_{other}")
    return sorted(hits)


def robot_adjacent_box_clearance(model, data, distmax: float = 1.0) -> float:
    """Return conservative AABB clearance from a collidable robot geom to the adjacent box."""
    adjacent = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "adjacent_box_collision")
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    adjacent_position = data.geom_xpos[adjacent]
    adjacent_rotation = data.geom_xmat[adjacent].reshape(3, 3)
    adjacent_half = np.abs(adjacent_rotation) @ model.geom_size[adjacent]

    def world_half_extent(geom: int) -> np.ndarray:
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

    distances = []
    for geom in range(model.ngeom):
        if geom == adjacent or (model.geom_contype[geom] | model.geom_conaffinity[geom]) == 0:
            continue
        body = int(model.geom_bodyid[geom])
        while body > 0 and body != base:
            body = int(model.body_parentid[body])
        if body != base:
            continue
        gaps = np.maximum(0.0, np.abs(data.geom_xpos[geom] - adjacent_position) -
                          world_half_extent(geom) - adjacent_half)
        distances.append(float(np.linalg.norm(gaps)))
    return min(distances, default=float("inf"))


def robot_adjacent_box_clearance_detail(model, data, distmax: float = 1.0) -> tuple[float, str]:
    adjacent = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "adjacent_box_collision")
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    adjacent_half = np.abs(data.geom_xmat[adjacent].reshape(3, 3)) @ model.geom_size[adjacent]

    def half_extent(geom: int) -> np.ndarray:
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

    best_distance, best_name = float("inf"), "none"
    for geom in range(model.ngeom):
        if geom == adjacent or (model.geom_contype[geom] | model.geom_conaffinity[geom]) == 0:
            continue
        body = int(model.geom_bodyid[geom])
        while body > 0 and body != base:
            body = int(model.body_parentid[body])
        if body != base:
            continue
        gaps = np.maximum(0.0, np.abs(data.geom_xpos[geom] - data.geom_xpos[adjacent]) -
                          half_extent(geom) - adjacent_half)
        distance = float(np.linalg.norm(gaps))
        if distance < best_distance:
            best_distance = distance
            best_name = model.geom(geom).name or f"geom_{geom}"
    return best_distance, best_name


def adjacent_box_table_supported(model, data) -> bool:
    adjacent = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "adjacent_box_collision")
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_table_collision")
    table_center = data.geom_xpos[table]
    table_half = np.abs(data.geom_xmat[table].reshape(3, 3)) @ model.geom_size[table]
    box_center = data.geom_xpos[adjacent]
    box_half = np.abs(data.geom_xmat[adjacent].reshape(3, 3)) @ model.geom_size[adjacent]
    bottom_error = abs(float(box_center[2] - box_half[2] - (table_center[2] + table_half[2])))
    # A small, intentional edge overhang is part of the reference scene. Check
    # that the box's center of mass stays above the tabletop, rather than
    # requiring every corner of its footprint to be supported.
    center_outside_xy = np.abs(box_center[:2] - table_center[:2]) - table_half[:2]
    return bottom_error <= 0.005 and bool(np.all(center_outside_xy <= 1.0e-6))


def verify_adjacent_box_startup(model) -> dict:
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "adjacent_box_collision")
    target_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_box_collision")
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_table_collision")
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.geom_xpos[geom], ADJACENT_BOX_START, atol=1e-7)
    table_center = data.geom_xpos[table]
    table_rotation = data.geom_xmat[table].reshape(3, 3)
    table_half = np.abs(table_rotation) @ model.geom_size[table]
    box_rotation = data.geom_xmat[geom].reshape(3, 3)
    box_half = np.abs(box_rotation) @ model.geom_size[geom]
    initial_bottom = float(data.geom_xpos[geom, 2] - box_half[2])
    tabletop = float(table_center[2] + table_half[2])
    if abs(initial_bottom - tabletop) > 1e-6:
        raise RuntimeError(f"Neighbor box bottom {initial_bottom:.4f} m does not meet table top {tabletop:.4f} m")
    center_outside = np.abs(data.geom_xpos[geom, :2] - table_center[:2]) - table_half[:2]
    if np.any(center_outside > 1e-6):
        raise RuntimeError(f"Neighbor box center of mass falls outside the tabletop: {center_outside.tolist()}")
    for _ in range(150):
        mujoco.mj_step(model, data)
    settled_bottom = float(data.geom_xpos[geom, 2] - box_half[2])
    if not adjacent_box_table_supported(model, data) or settled_bottom < tabletop - 0.005:
        raise RuntimeError("MuJoCo settling did not leave the neighboring box supported by the table")
    target_half = np.abs(data.geom_xmat[target_geom].reshape(3, 3)) @ model.geom_size[target_geom]
    settled_gap_y = float(
        data.geom_xpos[target_geom, 1] - target_half[1]
        - data.geom_xpos[geom, 1] - box_half[1]
    )
    if abs(settled_gap_y - ADJACENT_BOX_GAP) > 0.002:
        raise RuntimeError(
            f"Initial source/neighbor gap changed after MuJoCo settling: "
            f"gap={settled_gap_y:.4f} m, expected={ADJACENT_BOX_GAP:.4f} m"
        )
    return {
        "center_m": [float(x) for x in data.geom_xpos[geom]],
        "initial_bottom_m": initial_bottom,
        "tabletop_m": tabletop,
        "settled_bottom_m": settled_bottom,
        "initial_gap_y_m": ADJACENT_BOX_GAP,
        "settled_gap_y_m": settled_gap_y,
        "touching_at_start": ADJACENT_BOX_GAP <= 1.0e-9,
        "supported_after_settle": True,
    }


def solve_right_clearance_branch(replay, target_p: np.ndarray, target_R: np.ndarray) -> tuple[np.ndarray, dict]:
    """Find a collision-free positive-arm3 branch before the flat pad approaches the box."""
    model, data = replay.model, replay.data
    joints = review.arm_joints(model, "right")
    qadr = np.array([model.jnt_qposadr[joint] for joint in joints], dtype=int)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_tool0")
    limits = model.jnt_range[joints]
    lo, hi = limits[:, 0] + 1e-6, limits[:, 1] - 1e-6
    start_qpos = data.qpos.copy()
    start_q = data.qpos[qadr].copy()
    candidates = []

    def residual(q: np.ndarray) -> np.ndarray:
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        position = data.site_xpos[site].copy()
        rotation = data.site_xmat[site].reshape(3, 3).copy()
        return np.r_[target_p - position, ROTATION_SCALE * review.rotation_error(target_R, rotation)]

    rng = np.random.default_rng(8)
    for attempt in range(48):
        data.qpos[:] = start_qpos
        seed = start_q.copy() if attempt == 0 else rng.uniform(lo, hi)
        result = least_squares(residual, seed, bounds=(lo, hi), max_nfev=120,
                               ftol=1e-8, xtol=1e-8, gtol=1e-7)
        value = residual(result.x)
        position_error = float(np.linalg.norm(value[:3]))
        angle_error = float(np.linalg.norm(value[3:]) / ROTATION_SCALE)
        if position_error > 0.008 or angle_error > 0.055:
            continue
        candidates.append((float(np.linalg.norm(result.x - start_q)), result.x.copy(),
                           position_error, angle_error))

    data.qpos[:] = start_qpos
    mujoco.mj_forward(model, data)
    start_position = tool_pose(model, data, "right")[0]
    safe_candidates = []
    collision_reasons = []
    clearance_stats = []
    for _, candidate, position_error, angle_error in sorted(candidates, key=lambda item: item[0]):
        data.qpos[:] = start_qpos
        minimum_clearance = float("inf")
        minimum_neighbor_clearance = float("inf")
        max_tool_excursion = 0.0
        collision = False
        for t in np.linspace(0.0, 1.0, 41):
            eased = t * t * (3.0 - 2.0 * t)
            data.qpos[qadr] = start_q * (1.0 - eased) + candidate * eased
            mujoco.mj_forward(model, data)
            self_hits = robot_self_collision_penetrations(model, data)
            target_hits = robot_box_contact_names(model, data)
            neighbor_hits = robot_adjacent_box_contact_names(model, data)
            table_hits = robot_table_contact_names(model, data)
            if self_hits or target_hits or neighbor_hits or table_hits:
                if len(collision_reasons) < 3:
                    collision_reasons.append({"self": self_hits, "target": target_hits,
                                               "neighbor": neighbor_hits, "table": table_hits})
                collision = True
                break
            minimum_clearance = min(minimum_clearance, review.min_table_clearance(model, data))
            minimum_neighbor_clearance = min(
                minimum_neighbor_clearance, robot_adjacent_box_clearance(model, data))
            max_tool_excursion = max(max_tool_excursion,
                                     float(np.linalg.norm(data.site_xpos[site] - target_p)))
        if not collision:
            joint_margin = float(np.min(np.minimum(candidate - lo, hi - candidate)))
            clearance_stats.append((minimum_clearance, max_tool_excursion, joint_margin,
                                    minimum_neighbor_clearance))
            if minimum_clearance >= 0.030 and max_tool_excursion <= 0.190:
                safe_candidates.append((max_tool_excursion, float(np.linalg.norm(candidate - start_q)),
                                        candidate.copy(), position_error, angle_error, minimum_clearance,
                                        joint_margin, minimum_neighbor_clearance))
    if safe_candidates:
        joint_limit_safe = [item for item in safe_candidates if item[6] >= 0.05]
        if not joint_limit_safe:
            data.qpos[:] = start_qpos
            mujoco.mj_forward(model, data)
            best_margin = max(item[6] for item in safe_candidates)
            raise RuntimeError(
                "Collision-free flat-pad IK candidates are too close to a wrist/arm joint limit "
                f"(best margin={best_margin:.3f} rad, minimum allowed=0.050 rad)."
            )
        max_tool_excursion, _, candidate, position_error, angle_error, minimum_clearance, joint_margin, \
            minimum_neighbor_clearance = max(
                joint_limit_safe, key=lambda item: (item[7], -item[0], -item[1]))
        data.qpos[:] = start_qpos
        mujoco.mj_forward(model, data)
        return candidate, {
            "candidate_count": len(candidates),
            "collision_free_candidate_count": len(safe_candidates),
            "joint_limit_safe_candidate_count": len(joint_limit_safe),
            "minimum_joint_limit_margin_rad": joint_margin,
            "right_arm3_end_rad": float(candidate[2]),
            "max_joint_step_deg_at_40_samples": float(
                np.max(np.abs(np.diff(np.linspace(start_q, candidate, 41), axis=0))) * 180.0 / math.pi),
            "minimum_table_clearance_m": float(minimum_clearance),
            "minimum_adjacent_box_clearance_m": float(minimum_neighbor_clearance),
            "max_tool0_excursion_m": max_tool_excursion,
            "target_position_error_m": position_error,
            "target_orientation_error_rad": angle_error,
            "start_tool0_position_m": [float(x) for x in start_position],
        }
    data.qpos[:] = start_qpos
    mujoco.mj_forward(model, data)
    raise RuntimeError(
        "No collision-free, low-excursion right-arm branch found for flat pad "
        f"(IK candidates={len(candidates)}, collision-safe={len(safe_candidates)}, "
        f"sample collisions={collision_reasons}, best clearances={sorted(clearance_stats, key=lambda x: x[1])[:3]})."
    )


def apply_right_clearance_branch(replay, target_p: np.ndarray, target_R: np.ndarray,
                                 label: str, minimum_table_clearance: float = 0.030) -> dict:
    model, data = replay.model, replay.data
    candidate, info = solve_right_clearance_branch(replay, target_p, target_R)
    joints = review.arm_joints(model, "right")
    qadr = np.array([model.jnt_qposadr[joint] for joint in joints], dtype=int)
    start = data.qpos[qadr].copy()
    max_joint_step = 0.0
    min_table_clearance = float("inf")
    min_neighbor_clearance = float("inf")
    for t in np.linspace(0.0, 1.0, 41)[1:]:
        eased = t * t * (3.0 - 2.0 * t)
        previous = data.qpos[qadr].copy()
        data.qpos[qadr] = start * (1.0 - eased) + candidate * eased
        mujoco.mj_forward(model, data)
        max_joint_step = max(max_joint_step,
                             float(np.max(np.abs(data.qpos[qadr] - previous)) * 180.0 / math.pi))
        self_hits = robot_self_collision_penetrations(model, data)
        box_hits = robot_box_contact_names(model, data)
        neighbor_hits = robot_adjacent_box_contact_names(model, data)
        table_hits = robot_table_contact_names(model, data)
        if self_hits or box_hits or neighbor_hits or table_hits:
            raise RuntimeError(
                f"{label}: collision during right-arm branch interpolation: "
                f"self={self_hits}, target={box_hits}, neighbor={neighbor_hits}, table={table_hits}"
            )
        min_table_clearance = min(min_table_clearance, review.min_table_clearance(model, data))
        min_neighbor_clearance = min(min_neighbor_clearance, robot_adjacent_box_clearance(model, data))
        replay.frame(label, False)
    if (max_joint_step > 20.0 or min_table_clearance < minimum_table_clearance or
            min_neighbor_clearance < MIN_ADJACENT_BOX_CLEARANCE):
        raise RuntimeError(
            f"{label}: branch transition clearance/continuity failed; "
            f"joint_step={max_joint_step:.1f} deg, table={min_table_clearance:.4f} m, "
            f"neighbor={min_neighbor_clearance:.4f} m"
        )
    info.update({"max_joint_step_deg": max_joint_step,
                 "minimum_table_clearance_m": float(min_table_clearance),
                 "minimum_adjacent_box_clearance_m": float(min_neighbor_clearance)})
    replay.metrics.append({"stage": label,
                           "right_elbow_branch": "collision-checked continuous joint interpolation",
                           **info})
    return info


class Replay:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.keyframes: list[dict] = []
        self.metrics: list[dict] = []
        self.segment_metrics: list[dict] = []
        self.rng = np.random.default_rng(20260930)
        self.cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.last_segment_motion: dict[str, dict] = {}
        self.elapsed_sec = 0.0
        self.segment_id = -1
        self.last_label = None
        self.last_suction = False
        self.required_table_clearance_m = DEFAULT_TABLE_CLEARANCE_M

    def frame(self, label: str, suction: bool, box_motion: str = "table supported",
              duration_sec: float = 1.0 / FPS) -> None:
        mujoco.mj_forward(self.model, self.data)
        if label != self.last_label:
            self.segment_id += 1
            self.last_label = label
        event = 1 if suction and not self.last_suction else 2 if self.last_suction and not suction else 0
        self.last_suction = bool(suction)
        self.elapsed_sec += max(float(duration_sec), 1.0e-6)
        self.keyframes.append({
            "qpos": self.data.qpos.copy(),
            "label": label,
            "suction": bool(suction),
            "event": event,
            "segment_id": self.segment_id,
            "time_sec": self.elapsed_sec,
            "box_motion": box_motion,
            "required_table_clearance_m": self.required_table_clearance_m,
        })

    def mark_event(self, event: int) -> None:
        if not self.keyframes:
            raise ValueError("cannot mark a replay event before recording a frame")
        self.keyframes[-1]["event"] = int(event)

    def check_stage(self, name: str, expected_contacts=(), minimum_clearance: float = 0.005,
                    forbid_box_contacts: bool = False, require_no_table_touch: bool = True,
                    require_box_table_support: bool = False,
                    minimum_adjacent_clearance: float = MIN_ADJACENT_BOX_CLEARANCE) -> dict:
        self.required_table_clearance_m = float(minimum_clearance)
        mujoco.mj_forward(self.model, self.data)
        self_collisions = robot_self_collision_penetrations(self.model, self.data)
        if self_collisions:
            raise RuntimeError(f"{name}: robot self-collision: {self_collisions}")
        neighbor_hits = robot_adjacent_box_contact_names(self.model, self.data)
        if neighbor_hits:
            raise RuntimeError(f"{name}: robot contacts neighboring box: {neighbor_hits}")
        adjacent_clearance = robot_adjacent_box_clearance(self.model, self.data)
        if adjacent_clearance + 1e-6 < minimum_adjacent_clearance:
            raise RuntimeError(
                f"{name}: neighboring-box clearance {adjacent_clearance:.4f} m < "
                f"{minimum_adjacent_clearance:.4f} m"
            )
        contacts = review.box_contacts(self.model, self.data)
        names = sorted({name for name, distance in contacts if distance <= 0.002})
        missing = sorted(set(expected_contacts) - set(names))
        if missing:
            raise RuntimeError(f"{name}: expected MuJoCo box contacts missing: {missing}; got {names}")
        if forbid_box_contacts and names:
            raise RuntimeError(f"{name}: unexpected box contact: {names}")
        clearance = review.min_table_clearance(self.model, self.data)
        if clearance + 1e-6 < minimum_clearance:
            raise RuntimeError(f"{name}: table clearance {clearance:.4f} m < {minimum_clearance:.4f} m")
        robot_table = robot_table_contact_names(self.model, self.data) if require_no_table_touch else []
        if robot_table:
            raise RuntimeError(f"{name}: robot contacts table: {robot_table}")
        box_table_contact = False
        if require_box_table_support:
            box_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "transport_box_collision")
            table_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "transport_table_collision")
            box_table_contact = any(
                {self.data.contact[i].geom1, self.data.contact[i].geom2} == {box_geom, table_geom}
                for i in range(self.data.ncon)
            )
            if not box_table_contact:
                raise RuntimeError(f"{name}: the table no longer supports the box")
        if not adjacent_box_table_supported(self.model, self.data):
            raise RuntimeError(f"{name}: the table no longer supports the neighboring box")
        box_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "transport_box_free")
        box_q = self.data.qpos[self.model.jnt_qposadr[box_joint]:self.model.jnt_qposadr[box_joint] + 3]
        tool_positions = {}
        for side in ("left", "right"):
            site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tool0")
            tool_positions[side] = [float(x) for x in self.data.site_xpos[site]]
        item = {
            "stage": name,
            "box_position_m": [float(x) for x in box_q],
            "box_contacts": names,
            "adjacent_box_clearance_m": float(adjacent_clearance),
            "adjacent_box_table_supported": True,
            "table_clearance_m": float(clearance),
            "tool0_positions_m": tool_positions,
        }
        if require_box_table_support:
            item["box_table_supported"] = box_table_contact
        self.metrics.append(item)
        return item

    def solve_pose(self, side: str, target_p: np.ndarray, target_R: np.ndarray,
                   strict: bool = False, position_tolerance: float | None = None,
                   orientation_tolerance: float | None = None) -> tuple[float, float]:
        model, data = self.model, self.data
        joints = review.arm_joints(model, side)
        qadr = np.array([model.jnt_qposadr[j] for j in joints], dtype=int)
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tool0")
        limited = np.array([model.jnt_limited[j] for j in joints], dtype=bool)
        lo = np.where(limited, model.jnt_range[joints, 0] + 1e-6, -np.inf)
        hi = np.where(limited, model.jnt_range[joints, 1] - 1e-6, np.inf)
        seed = np.clip(get_arm_q(model, data, side), lo, hi)

        def residual(q):
            data.qpos[qadr] = q
            mujoco.mj_forward(model, data)
            p = data.site_xpos[site].copy()
            R = data.site_xmat[site].reshape(3, 3).copy()
            # Keep the solution close to the previous IK sample so redundant
            # arms do not jump to a different elbow branch at a nearby pose.
            return np.r_[target_p - p, ROTATION_SCALE * review.rotation_error(target_R, R)]

        def evaluate(q):
            value = residual(q)
            position_error = float(np.linalg.norm(value[:3]))
            angle_error = float(np.linalg.norm(value[3:]) / ROTATION_SCALE)
            return position_error, angle_error

        candidates = []
        starts = [seed]
        first = least_squares(residual, seed, bounds=(lo, hi), max_nfev=90,
                              ftol=1e-8, xtol=1e-8, gtol=1e-7)
        pe, re = evaluate(first.x)
        candidates.append((pe, re, first.x.copy()))
        threshold_p = position_tolerance if position_tolerance is not None else (0.006 if strict else 0.008)
        threshold_r = orientation_tolerance if orientation_tolerance is not None else (0.025 if strict else 0.055)
        if pe > threshold_p or re > threshold_r:
            spans = np.where(limited, hi - lo, 2.0)
            for _ in range(20):
                starts.append(np.clip(seed + self.rng.normal(0.0, 0.30, size=7) * spans,
                                      lo + 1e-5, hi - 1e-5))
            for q0 in starts[1:]:
                result = least_squares(residual, q0, bounds=(lo, hi), max_nfev=140,
                                       ftol=1e-8, xtol=1e-8, gtol=1e-7)
                p_error, r_error = evaluate(result.x)
                candidates.append((p_error, r_error, result.x.copy()))
                if p_error <= threshold_p and r_error <= threshold_r:
                    break
        feasible = [item for item in candidates
                    if item[0] <= threshold_p and item[1] <= threshold_r]
        if feasible:
            choice = min(feasible, key=lambda item: np.linalg.norm(item[2] - seed))
        else:
            choice = min(candidates, key=lambda item: item[0] + 0.025 * item[1])
        data.qpos[qadr] = choice[2]
        mujoco.mj_forward(model, data)
        if choice[0] > threshold_p or choice[1] > threshold_r:
            raise RuntimeError(
                f"{side} tool target unreachable: position error={choice[0]:.4f} m, "
                f"orientation error={choice[1]:.3f} rad, target={target_p.tolist()}"
            )
        return choice[0], choice[1]

    def arm_segment(self, label: str, targets: dict[str, tuple[np.ndarray, np.ndarray]],
                    box_start: np.ndarray, box_end: np.ndarray, suction: bool,
                    duration_sec: float = 1.4, strict: bool = False,
                    minimum_table_clearance: float | None = None,
                    forbid_box_contacts: bool = False,
                    position_tolerance: float | None = None,
                    orientation_tolerance: float | None = None) -> float | None:
        if minimum_table_clearance is not None and minimum_table_clearance < 0.0:
            raise ValueError("minimum_table_clearance must be non-negative")
        self.required_table_clearance_m = float(
            DEFAULT_TABLE_CLEARANCE_M if minimum_table_clearance is None else minimum_table_clearance
        )
        starts = {side: tool_pose(self.model, self.data, side) for side in targets}
        boxes = (np.asarray(box_start, dtype=float), np.asarray(box_end, dtype=float))
        max_distance = max((np.linalg.norm(targets[s][0] - starts[s][0]) for s in targets), default=0.0)
        max_angle = max((np.linalg.norm(review.rotation_error(targets[s][1], starts[s][1])) for s in targets), default=0.0)
        # Sample Cartesian paths finely enough to let seeded IK stay on the same
        # elbow branch through the wrist reorientation and lower-side insertion.
        steps = max(4, int(math.ceil(max_distance / 0.004)), int(math.ceil(max_angle / 0.04)))
        rotations = {side: Slerp([0.0, 1.0], Rotation.from_matrix([starts[side][1], targets[side][1]]))
                     for side in targets}
        path_minimum_clearance = float("inf")
        path_minimum_adjacent_clearance = float("inf")
        joint_qadrs = {side: np.array([self.model.jnt_qposadr[joint]
                                       for joint in review.arm_joints(self.model, side)], dtype=int)
                       for side in targets}
        previous_q = {side: self.data.qpos[qadr].copy() for side, qadr in joint_qadrs.items()}
        max_joint_step_deg = {side: 0.0 for side in targets}
        for index in range(1, steps + 1):
            t = index / steps
            box_position = boxes[0] * (1.0 - t) + boxes[1] * t
            review.set_box(self.model, self.data, box_position)
            for side, (end_p, _end_R) in targets.items():
                start_p = starts[side][0]
                p = start_p * (1.0 - t) + end_p * t
                R = rotations[side]([t]).as_matrix()[0]
                self.solve_pose(side, p, R, strict=strict, position_tolerance=position_tolerance,
                                orientation_tolerance=orientation_tolerance)
                current_q = self.data.qpos[joint_qadrs[side]].copy()
                step_deg = float(np.max(np.abs(current_q - previous_q[side])) * 180.0 / math.pi)
                max_joint_step_deg[side] = max(max_joint_step_deg[side], step_deg)
                if step_deg > 45.0:
                    joint_delta_deg = (current_q - previous_q[side]) * 180.0 / math.pi
                    raise RuntimeError(
                        f"{label}: {side} IK branch jumped {step_deg:.1f} deg in one sample "
                        f"({index}/{steps}); per-joint delta deg={joint_delta_deg.tolist()}; "
                        "keep the current branch or add a collision-free intermediate pose"
                    )
                previous_q[side] = current_q
            self_collisions = robot_self_collision_penetrations(self.model, self.data)
            if self_collisions:
                raise RuntimeError(f"{label}: robot self-collision: {self_collisions}")
            neighbor_hits = robot_adjacent_box_contact_names(self.model, self.data)
            if neighbor_hits:
                raise RuntimeError(f"{label}: robot contacts neighboring box: {neighbor_hits}")
            if forbid_box_contacts:
                box_contacts = robot_box_contact_names(self.model, self.data)
                if box_contacts:
                    raise RuntimeError(f"{label}: unexpected box contact during motion: {box_contacts}")
            if minimum_table_clearance is not None:
                clearance = review.min_table_clearance(self.model, self.data)
                path_minimum_clearance = min(path_minimum_clearance, clearance)
                if clearance + 1e-6 < minimum_table_clearance:
                    raise RuntimeError(
                        f"{label}: table clearance {clearance:.4f} m < "
                        f"{minimum_table_clearance:.4f} m during motion"
                    )
                table_contacts = robot_table_contact_names(self.model, self.data)
                if table_contacts:
                    raise RuntimeError(f"{label}: robot contacts table during motion: {table_contacts}")
            adjacent_clearance = robot_adjacent_box_clearance(self.model, self.data)
            path_minimum_adjacent_clearance = min(path_minimum_adjacent_clearance, adjacent_clearance)
            if adjacent_clearance < MIN_ADJACENT_BOX_CLEARANCE:
                _detail_distance, closest_geom = robot_adjacent_box_clearance_detail(self.model, self.data)
                closest_geom_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, closest_geom)
                adjacent_geom_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_GEOM, "adjacent_box_collision")
                relative_position = (self.data.geom_xpos[closest_geom_id] -
                                     self.data.geom_xpos[adjacent_geom_id]).tolist()
                raise RuntimeError(
                    f"{label}: neighboring-box clearance {adjacent_clearance:.4f} m < "
                    f"{MIN_ADJACENT_BOX_CLEARANCE:.4f} m; "
                    f"closest geom={closest_geom}, sample={index}/{steps}, "
                    f"geom-center delta={relative_position}"
                )
            self.frame(label, suction, "moves with suction" if suction else "table supported",
                       duration_sec / steps)
        self.last_segment_motion[label] = {
            "max_joint_step_deg": max_joint_step_deg,
            "samples": steps,
            "minimum_adjacent_box_clearance_m": float(path_minimum_adjacent_clearance),
            "minimum_table_clearance_m": None if math.isinf(path_minimum_clearance)
                                              else float(path_minimum_clearance),
        }
        self.segment_metrics.append({"segment": label, **self.last_segment_motion[label]})
        return None if math.isinf(path_minimum_clearance) else path_minimum_clearance

    def joint_segment(self, label: str, target: dict[str, float], duration_sec: float,
                      suction: bool = False, forbid_box_contacts: bool = False) -> None:
        self.required_table_clearance_m = DEFAULT_TABLE_CLEARANCE_M
        start = self.data.qpos.copy()
        goal = start.copy()
        for name, value in target.items():
            joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            goal[self.model.jnt_qposadr[joint]] = value
        joints = review.arm_joints(self.model, "left") + review.arm_joints(self.model, "right")
        low_names = ("leg_low_joint", "leg_up_joint", "waist_low_joint", "waist_up_joint", "chest_joint")
        base_names = ("base_x", "base_y", "base_yaw")
        qadrs = np.array([self.model.jnt_qposadr[j] for j in joints + [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in low_names + base_names]])
        steps = max(12, int(math.ceil(duration_sec * 12)))
        for index in range(1, steps + 1):
            t = index / steps
            self.data.qpos[qadrs] = start[qadrs] * (1.0 - t) + goal[qadrs] * t
            mujoco.mj_forward(self.model, self.data)
            self_collisions = robot_self_collision_penetrations(self.model, self.data)
            if self_collisions:
                raise RuntimeError(f"{label}: robot self-collision: {self_collisions}")
            if forbid_box_contacts:
                contacts = review.box_contacts(self.model, self.data)
                names = sorted({name for name, dist in contacts if dist < 0.002})
                if names:
                    raise RuntimeError(f"{label}: robot makes premature box contact: {names}")
            table_hits = robot_table_contact_names(self.model, self.data)
            if table_hits:
                raise RuntimeError(f"{label}: robot contacts table while moving: {table_hits}")
            neighbor_hits = robot_adjacent_box_contact_names(self.model, self.data)
            if neighbor_hits:
                raise RuntimeError(f"{label}: robot contacts neighboring box: {neighbor_hits}")
            adjacent_clearance = robot_adjacent_box_clearance(self.model, self.data)
            if adjacent_clearance < MIN_ADJACENT_BOX_CLEARANCE:
                raise RuntimeError(
                    f"{label}: neighboring-box clearance {adjacent_clearance:.4f} m < "
                    f"{MIN_ADJACENT_BOX_CLEARANCE:.4f} m"
                )
            self.frame(label, suction, duration_sec=duration_sec / steps)


def rotation_between(start: np.ndarray, end: np.ndarray, t: float) -> np.ndarray:
    return Slerp([0.0, 1.0], Rotation.from_matrix([start, end]))([t]).as_matrix()[0]


def set_box_by_qpos(model, data, qpos: np.ndarray) -> None:
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)


def make_font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def add_visual_overlay(image: Image.Image, renderer, model, data, label: str,
                       suction: bool, box_motion: str, clearance: float) -> None:
    draw = ImageDraw.Draw(image, "RGBA")
    title_font = make_font(18)
    small = make_font(12)
    draw.rectangle((0, 0, image.width, 104), fill=(12, 19, 27, 232))
    draw.text((14, 8), label, font=title_font, fill=(250, 252, 255, 255))
    draw.text((14, 37),
              f"Suction {'ON' if suction else 'OFF'} | box: {box_motion} | robot-table clearance: {clearance*1000:.0f} mm",
              font=small, fill=(221, 232, 243, 255))
    names = sorted({name for name, distance in review.box_contacts(model, data) if distance <= 0.002})
    contact_text = ", ".join(names) if names else "no hand contact"
    draw.text((14, 59), f"MuJoCo geom contacts: {contact_text}", font=small,
              fill=(120, 248, 177, 255) if names else (205, 215, 225, 255))
    neighbor_clearance = robot_adjacent_box_clearance(model, data)
    box_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "transport_box_free")
    box_y = float(data.qpos[model.jnt_qposadr[box_joint] + 1])
    opened_gap = ADJACENT_BOX_GAP + max(0.0, box_y - float(BOX_START[1]))
    draw.text((14, 80),
              f"base_link Y: pull +Y | initial gap {ADJACENT_BOX_GAP * 1000:.0f} mm | "
              f"opened gap {opened_gap * 1000:.0f} mm | adjacent-box clearance {neighbor_clearance * 1000:.0f} mm",
              font=small, fill=(170, 220, 255, 255))

    gl_camera = renderer.scene.camera[0]
    camera_position = np.array(gl_camera.pos)
    forward = np.array(gl_camera.forward); forward /= np.linalg.norm(forward)
    up = np.array(gl_camera.up); up /= np.linalg.norm(up)
    right = np.cross(forward, up); right /= np.linalg.norm(right)
    up = np.cross(right, forward); up /= np.linalg.norm(up)
    tan_half = math.tan(math.radians(float(model.vis.global_.fovy)) * 0.5)

    def project(point):
        delta = np.asarray(point) - camera_position
        depth = float(np.dot(delta, forward))
        if depth <= 1e-4:
            return None
        nx = float(np.dot(delta, right)) / (depth * tan_half * image.width / image.height)
        ny = float(np.dot(delta, up)) / (depth * tan_half)
        return (int((nx + 1.0) * 0.5 * image.width), int((1.0 - ny) * 0.5 * image.height))

    axes = (("X", np.array([1.0, 0.0, 0.0]), (245, 45, 48, 255)),
            ("Y", np.array([0.0, 1.0, 0.0]), (38, 235, 75, 255)),
            ("Z", np.array([0.0, 0.0, 1.0]), (62, 115, 255, 255)))
    for side in ("left", "right"):
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tool0")
        origin = data.site_xpos[site].copy()
        R = data.site_xmat[site].reshape(3, 3).copy()
        pixel_origin = project(origin)
        if pixel_origin is None:
            continue
        draw.ellipse((pixel_origin[0] - 5, pixel_origin[1] - 5,
                      pixel_origin[0] + 5, pixel_origin[1] + 5), fill=(255, 255, 255, 255),
                     outline=(10, 10, 10, 255), width=2)
        for axis_name, axis, color in axes:
            pixel_end = project(origin + R @ (axis * 0.105))
            if pixel_end:
                draw.line((pixel_origin, pixel_end), fill=color, width=4)
                draw.text((pixel_end[0] + 4, pixel_end[1] - 7), f"{side[0].upper()} {axis_name}",
                          font=small, fill=color, stroke_width=1, stroke_fill=(8, 10, 12, 255))

    # The marked edge is the short edge parallel to base_link X.
    edge = [project((x, TABLE_EDGE_Y, TABLETOP_Z + 0.003)) for x in np.linspace(0.71, 1.70, 50)]
    for a, b in zip(edge[::2], edge[1::2]):
        if a and b:
            draw.line((a, b), fill=(20, 235, 245, 255), width=3)
    edge_label = project((1.25, TABLE_EDGE_Y, TABLETOP_Z + 0.006))
    if edge_label:
        draw.text(edge_label, "short table edge (+Y), parallel to X", font=small,
                  fill=(20, 235, 245, 255), stroke_width=2, stroke_fill=(8, 10, 12, 255))
    draw.rectangle((image.width - 269, image.height - 37, image.width - 8, image.height - 8),
                   fill=(12, 19, 27, 230))
    draw.text((image.width - 259, image.height - 31), "tool0: X red | Y green | Z blue",
              font=small, fill=(255, 255, 255, 255))
    draw.text((12, image.height - 24), "OFFLINE MuJoCo IK replay | not a live ROS controller recording",
              font=small, fill=(255, 210, 136, 255), stroke_width=2, stroke_fill=(8, 10, 12, 255))


def render_and_record(model, frames: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.array([0.80, -0.12, 1.02])
    camera.distance = 3.10
    camera.azimuth = 133
    camera.elevation = -16
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(VIDEO)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    stage_paths: dict[str, Path] = {}
    last_label = ""
    try:
        for frame_index, frame in enumerate(frames):
            set_box_by_qpos(model, frame_data, frame["qpos"])
            clearance = review.min_table_clearance(model, frame_data)
            renderer.update_scene(frame_data, camera=camera)
            image = Image.fromarray(renderer.render())
            add_visual_overlay(image, renderer, model, frame_data, frame["label"],
                               frame["suction"], frame["box_motion"], clearance)
            array = np.ascontiguousarray(image.convert("RGB"))
            process.stdin.write(array.tobytes())
            if frame["label"] != last_label and frame.get("milestone"):
                filename = frame["filename"]
                path = OUT / filename
                image.save(path)
                stage_paths[frame["label"]] = path
                last_label = frame["label"]
    finally:
        if process.stdin:
            process.stdin.close()
        return_code = process.wait()
        renderer.close()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg exited with code {return_code}")
    tile_w, tile_h, columns = 480, 360, 4
    sheet = Image.new("RGB", (columns * tile_w, math.ceil(len(stage_paths) / columns) * tile_h),
                      (242, 244, 247))
    for index, path in enumerate(stage_paths.values()):
        image = Image.open(path).convert("RGB").resize((tile_w, tile_h))
        sheet.paste(image, ((index % columns) * tile_w, (index // columns) * tile_h))
    sheet.save(OUT / "trajectory_review_contact_sheet.png")


def interpolate_video_frames(keyframes: list[dict], pause_per_stage: float = 0.35) -> list[dict]:
    result: list[dict] = []
    for index, frame in enumerate(keyframes):
        result.append({**frame, "event": frame.get("event", 0),
                       "time_sec": len(result) / FPS,
                       "milestone": frame.get("milestone", False)})
        if frame.get("milestone"):
            for _ in range(int(FPS * pause_per_stage)):
                result.append({**frame, "event": 0, "time_sec": len(result) / FPS,
                               "milestone": False})
        if index + 1 >= len(keyframes):
            continue
        next_frame = keyframes[index + 1]
        q0, q1 = frame["qpos"], next_frame["qpos"]
        box_joint = mujoco.mj_name2id(active_model, mujoco.mjtObj.mjOBJ_JOINT, "transport_box_free")
        adr = active_model.jnt_qposadr[box_joint]
        # Preserve a unit quaternion while linearly blending the free box pose.
        quat0, quat1 = q0[adr + 3:adr + 7], q1[adr + 3:adr + 7]
        if np.dot(quat0, quat1) < 0:
            quat1 = -quat1
        # IK is already sampled at <=8 mm / 0.08 rad. Rendering every IK
        # sample once avoids stretching a 30-40 s path into a 193 s video.
        steps = 1
        for sub in range(1, steps):
            t = sub / steps
            q = q0 * (1.0 - t) + q1 * t
            q[adr + 3:adr + 7] = quat0 * (1.0 - t) + quat1 * t
            q[adr + 3:adr + 7] /= np.linalg.norm(q[adr + 3:adr + 7])
            result.append({"qpos": q, "label": frame["label"], "suction": frame["suction"],
                           "event": 0, "segment_id": frame.get("segment_id", 0),
                           "time_sec": len(result) / FPS,
                           "box_motion": frame["box_motion"], "milestone": False,
                           "required_table_clearance_m": frame.get(
                               "required_table_clearance_m", DEFAULT_TABLE_CLEARANCE_M)})
    return result


def trajectory_rows(model, frames: list[dict]) -> list[list[float]]:
    """Flatten rendered IK frames into the fixed controller CSV format."""
    arm_joints = review.arm_joints(model, "left") + review.arm_joints(model, "right")
    low_names = ("leg_low_joint", "leg_up_joint", "waist_low_joint", "waist_up_joint", "chest_joint")
    base_names = ("base_x", "base_y", "base_yaw")
    # The model's seven arm joints include three wrist joints after arm4.
    joint_names = low_names + tuple(model.joint(joint).name for joint in arm_joints) + base_names
    joint_adrs = [int(model.jnt_qposadr[mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name)]) for name in joint_names]
    box_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "transport_box_free")
    box_adr = int(model.jnt_qposadr[box_joint])
    rows: list[list[float]] = []
    previous_time = -float("inf")
    for index, frame in enumerate(frames):
        time_sec = float(frame.get("time_sec", index / FPS))
        if not math.isfinite(time_sec) or time_sec <= previous_time:
            raise ValueError("trajectory timestamps must be strictly increasing")
        previous_time = time_sec
        qpos = np.asarray(frame["qpos"], dtype=float)
        values = [time_sec, float(frame.get("event", 0)), float(bool(frame["suction"])),
                  float(frame.get("segment_id", 0))]
        values.extend(float(qpos[adr]) for adr in joint_adrs)
        values.extend(float(value) for value in qpos[box_adr:box_adr + 7])
        required_clearance = float(frame.get("required_table_clearance_m", DEFAULT_TABLE_CLEARANCE_M))
        if not math.isfinite(required_clearance) or required_clearance < 0.0:
            raise ValueError("required_table_clearance_m must be finite and non-negative")
        values.append(required_clearance)
        if len(values) != 34 or not all(math.isfinite(value) for value in values):
            raise ValueError("trajectory row must contain 34 finite numeric fields")
        rows.append(values)
    return rows


def write_trajectory_csv(path: Path, rows: list[list[float]]) -> None:
    header = ["time_sec", "event", "suction", "segment_id"]
    header += [f"low_joint_{index}" for index in range(1, 6)]
    header += [f"arm_joint_{index}" for index in range(1, 15)]
    header += ["base_x", "base_y", "base_yaw", "box_x", "box_y", "box_z",
               "box_quat_w", "box_quat_x", "box_quat_y", "box_quat_z",
               "required_table_clearance_m"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    global active_model, frame_data
    if not SCENE.exists():
        raise FileNotFoundError(SCENE)
    OUT.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    model.opt.timestep = 0.002
    # Match the planner's single tray-support arm configuration.
    right_tray = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_tray_support_collision")
    model.geom_contype[right_tray] = 0
    model.geom_conaffinity[right_tray] = 0
    mocap_marker = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "mocap_vis")
    model.geom_rgba[mocap_marker, 3] = 0.0
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0
    # Match the original IK replay's robot and box starting geometry.
    set_scalar_joint(model, data, "base_y", 0.0)
    # Begin from the same chest-clear, two-arm preparation posture used by
    # the live launch. This avoids an unsafe zero-angle startup sweep.
    for side, targets in (("left", PREPARE_LEFT), ("right", PREPARE_RIGHT)):
        for joint, value in zip(review.arm_joints(model, side), targets):
            data.qpos[model.jnt_qposadr[joint]] = value
    active_model = model
    frame_data = mujoco.MjData(model)
    startup_bottom, table_top, settled_box_z = review.verify_scene_box_startup(model)
    adjacent_startup = verify_adjacent_box_startup(model)
    mujoco.mj_forward(model, data)
    replay = Replay(model, data)

    replay.check_stage("Initial box-on-table pose", forbid_box_contacts=True,
                       require_box_table_support=True)
    replay.frame("01  Start: box stays flush with the short table edge", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "01_initial_flush.png"
    initial_robot_qpos = data.qpos.copy()

    replay.joint_segment("02  Base retreats along -X for arm preparation",
                         {"base_x": BASE_RETREAT_X, "base_y": BASE_FINAL_Y}, 2.0,
                         forbid_box_contacts=True)
    replay.check_stage("Base retreat", forbid_box_contacts=True)
    replay.frame("02  Base is clear; box remains on the tabletop", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "02_base_retreat.png"

    prep_arm_target = {}
    for side, values in (("left", PREPARE_LEFT), ("right", PREPARE_RIGHT)):
        for index, value in enumerate(values[:4], start=1):
            prep_arm_target[f"arm{index}_{side}_joint"] = float(value)
        for index, value in enumerate(values[4:], start=1):
            prep_arm_target[f"wrist{index}_{side}_joint"] = float(value)
    replay.joint_segment("03  Arms move to the chest-clearance, squat-compensated pose",
                         prep_arm_target, 2.4, forbid_box_contacts=True)
    replay.check_stage("Chest-clear arm preparation", forbid_box_contacts=True)
    replay.frame("03  Both arms clear the chest before the body lowers", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "03_arms_clearance.png"

    low_body_target = {"leg_low_joint": LOW_BODY[0], "leg_up_joint": LOW_BODY[1],
                       "waist_low_joint": LOW_BODY[2], "waist_up_joint": LOW_BODY[3],
                       "chest_joint": LOW_BODY[4]}
    replay.joint_segment("04  Knees bend while tool frames stay at box side-center height",
                         low_body_target, 2.2, forbid_box_contacts=True)
    replay.check_stage("Lower body with tool height held by arm posture", forbid_box_contacts=True)
    replay.frame("04  Squat finishes with both tools at the box side-center height", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "04_lower_body_tools_aligned.png"

    replay.joint_segment("05  Base approaches with X clearance", {"base_x": BASE_FINAL_X}, 2.4,
                         forbid_box_contacts=True)
    base_clearance = replay.check_stage("Safe base approach", forbid_box_contacts=True)
    replay.frame("05  Base reaches the safe X pose before either hand approaches", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "05_safe_base_approach.png"
    robot_facing_box_face_x = BOX_START[0] - BOX_HALF[0]
    safe_approach_tool_gaps = {}
    for side in ("left", "right"):
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tool0")
        gap = float(robot_facing_box_face_x - data.site_xpos[site][0])
        safe_approach_tool_gaps[side] = gap
        if gap < 0.09:
            raise RuntimeError(f"Safe base approach: {side} tool X gap {gap:.3f} m is below 0.090 m")
        height_error = abs(float(data.site_xpos[site][2]) - float(BOX_START[2]))
        if height_error > 0.025:
            raise RuntimeError(f"Safe base approach: {side} tool height differs from box center by {height_error:.3f} m")
    base_clearance["tool0_x_gap_to_box_m"] = safe_approach_tool_gaps
    left_start, left_R = tool_pose(model, data, "left")
    right_start, right_R = tool_pose(model, data, "right")
    box = BOX_START.copy()

    # The selected left hand approaches the +Y side at its geometric center.
    suction_R = review.rx(-math.pi / 2) @ review.quat_matrix(
        [0.987515933, 0.015159266, -0.002893938, -0.156761298])
    pad_R = review.rx(math.pi)
    identity = np.eye(3)
    contact = box + BASE_LINK_Y_AXIS * (BOX_HALF[1] - 0.002)
    suction_contact = contact - suction_R @ SUCTION_OFFSET
    suction_pre = suction_contact + BASE_LINK_Y_AXIS * 0.050
    high_clearance_z = BOX_START[2] + 0.120
    adjacent_clearance_z = BOX_START[2] + 0.220
    orientation_y_clearance = max(TOOL_SIDE_SAFETY, 0.150 - 0.0435)
    safe_side_y = BOX_HALF[1] + 0.0435 + orientation_y_clearance
    wide_side_clearance_y = safe_side_y + 0.100
    left_clearance = box + BASE_LINK_Y_AXIS * safe_side_y
    left_clearance[0] = suction_contact[0]
    left_clearance[2] = high_clearance_z
    left_wide_clearance = left_clearance + BASE_LINK_Y_AXIS * 0.100

    left_y_clearance = left_start + BASE_LINK_Y_AXIS * np.dot(
        left_wide_clearance - left_start, BASE_LINK_Y_AXIS)
    path_clearance = replay.arm_segment(
        "06a  Suction arm moves to base_link Y clearance; opposite arm stays back",
        {"left": (left_y_clearance, left_R)},
        box, box, False, minimum_table_clearance=0.030, forbid_box_contacts=True)
    replay.check_stage("Base-link Y clearances before reaching", minimum_clearance=0.030,
                       forbid_box_contacts=True)
    replay.metrics[-1]["path_min_table_clearance_m"] = float(path_clearance)
    replay.frame("06a  Suction hand takes a safe base_link Y position", False)

    path_clearance = replay.arm_segment(
        "06b  Suction arm rises at expanded Y clearance",
        {"left": (left_wide_clearance, left_R)}, box, box, False,
        minimum_table_clearance=0.030, forbid_box_contacts=True)
    replay.check_stage("Suction arm high clearance", minimum_clearance=0.030,
                       forbid_box_contacts=True)
    replay.metrics[-1]["path_min_table_clearance_m"] = float(path_clearance)
    replay.frame("06b  Suction arm rises while the opposite arm stays back", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "06_high_wide_clearance.png"

    path_clearance = replay.arm_segment(
        "07  Suction tool turns to the suction face at wide clearance",
        {"left": (left_wide_clearance, suction_R)}, box, box, False,
        minimum_table_clearance=0.030, forbid_box_contacts=True)
    replay.check_stage("Left suction face set at wide clearance", minimum_clearance=0.030,
                       forbid_box_contacts=True)
    replay.metrics[-1]["path_min_table_clearance_m"] = float(path_clearance)
    replay.frame("07  Suction face is set; opposite arm stays behind the boxes", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "07c_suction_face_set_wide.png"

    replay.check_stage("Flat-pad arm remains clear of the adjacent box", minimum_clearance=0.030,
                       forbid_box_contacts=True)
    replay.frame("07a  Suction orientation is fixed before approach", False)

    path_clearance = replay.arm_segment(
        "07b  Suction tool moves inward along base_link Y with orientation held fixed",
        {"left": (left_clearance, suction_R)}, box, box, False,
        minimum_table_clearance=0.030, forbid_box_contacts=True)
    replay.check_stage("Working suction face at normal side clearance", minimum_clearance=0.030,
                       forbid_box_contacts=True)
    replay.metrics[-1]["path_min_table_clearance_m"] = float(path_clearance)
    replay.frame("07b  Suction hand approaches; opposite arm waits outside the slot", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "07_suction_side_clearance.png"

    left_work_height = left_clearance.copy(); left_work_height[2] = BOX_START[2]
    path_clearance = replay.arm_segment(
        "08  Suction hand descends outside the box to side-center height",
        {"left": (left_work_height, suction_R)}, box, box, False,
        minimum_table_clearance=0.030, forbid_box_contacts=True)
    replay.check_stage("Side-face suction approach staging", minimum_clearance=0.030,
                       forbid_box_contacts=True)
    replay.metrics[-1]["path_min_table_clearance_m"] = float(path_clearance)
    replay.frame("08  Suction hand reaches box side-center height; other hand stays clear", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "08_side_staging.png"

    replay.arm_segment("09  Suction hand approaches the +Y side center",
                       {"left": (suction_pre, suction_R)}, box, box, False)
    replay.check_stage("Suction pre-contact", forbid_box_contacts=True)
    replay.frame("09  Suction center aligns with the middle of the +Y side", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "09_suction_approach.png"
    replay.arm_segment("10  Suction cup touches the box side center",
                       {"left": (suction_contact, suction_R)}, box, box, True, strict=True)
    contact_info = replay.check_stage("Suction side contact", ("suction_left_collision",),
                                      forbid_box_contacts=False)
    replay.frame("10  MuJoCo detects suction-cup contact at side center", True, "contact confirmed")
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "10_suction_contact.png"

    pulled_box = box + BASE_LINK_Y_AXIS * PULL
    pulled_contact = suction_contact + BASE_LINK_Y_AXIS * PULL
    previous_pull_box = box.copy()
    pull_info = {}
    for pull_index in range(1, 7):
        fraction = pull_index / 6.0
        step_box = box + BASE_LINK_Y_AXIS * (PULL * fraction)
        step_contact = suction_contact + BASE_LINK_Y_AXIS * (PULL * fraction)
        replay.arm_segment(
            f"11  Pull box in 20 mm step ({pull_index}/6)", {"left": (step_contact, suction_R)},
            previous_pull_box, step_box, True, strict=True)
        pull_info = replay.check_stage(f"Suction pull step {pull_index}/6", ("suction_left_collision",),
                                       require_box_table_support=True)
        replay.frame(f"11  Suction pull step {pull_index}/6", True,
                     f"{PULL * fraction * 1000:.0f} mm")
        previous_pull_box = step_box
    edge_exposure = float(np.dot(pulled_box - box, BASE_LINK_Y_AXIS))
    replay.frame(f"11  Suction opens {PULL * 1000:.0f} mm of space along base_link +Y", True,
                 f"base_link +Y {PULL * 1000:.0f} mm")
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "11_pull_open_slot.png"
    replay.metrics[-1]["edge_exposure_m"] = float(edge_exposure)

    # Suction is released at the pull endpoint while the box still rests on the table.
    release_info = replay.check_stage("Suction release while table-supported",
                                      require_box_table_support=True)
    replay.frame("12  Suction OFF while the box is still table supported", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "12_suction_release.png"

    tray_top = pulled_box + BASE_LINK_Y_AXIS * BOX_HALF[1] + np.array([0.0, 0.0, -BOX_HALF[2]])
    tray_tool = tray_top - TRAY_SITE_OFFSET
    pad_tool = pulled_box - BASE_LINK_Y_AXIS * (BOX_HALF[1] + 0.0435) + \
        np.array([0.0, 0.0, -BOX_HALF[2] + 0.061 + 0.025])
    opened_slot = ADJACENT_BOX_GAP + PULL
    support_insertion_margin = opened_slot - 0.0435 - ADJACENT_ARM_LATERAL_ENVELOPE - MIN_ADJACENT_BOX_CLEARANCE
    if support_insertion_margin < 0.0:
        raise RuntimeError(
            f"Pull opens only {opened_slot:.3f} m; the opposite arm needs more room "
            "after accounting for the side offset, collision envelope and 10 mm margin."
        )
    support_approach_offset = min(FLAT_PAD_SIDE_SAFETY, support_insertion_margin)
    right_preinsert = pad_tool - BASE_LINK_Y_AXIS * support_approach_offset
    clearance_height = BOX_START[2] + 0.320

    # Release first, move the suction hand out of the way, then route the other
    # arm through the newly opened slot. Its wrist turns only above the box tops.
    left_retreat = pulled_contact + BASE_LINK_Y_AXIS * TOOL_SIDE_SAFETY
    left_retreat[2] = pulled_contact[2]
    replay.arm_segment("13a  Suction hand retreats along +Y after release", {
        "left": (left_retreat, suction_R)}, pulled_box, pulled_box, False,
        minimum_table_clearance=0.030, forbid_box_contacts=True)
    replay.check_stage("Suction hand clears the opened slot", minimum_clearance=0.030,
                       forbid_box_contacts=True)
    replay.frame("13a  Suction is off; hand clears the opening", False)

    left_high = left_retreat.copy()
    left_high[2] = clearance_height
    replay.arm_segment("13b  Suction hand rises at its outside retreat position", {
        "left": (left_high, suction_R)}, pulled_box, pulled_box, False,
        minimum_table_clearance=0.030, forbid_box_contacts=True)
    replay.frame("13b  Suction hand rises clear of the box", False)

    left_safety = tray_tool + BASE_LINK_Y_AXIS * TOOL_SIDE_SAFETY
    left_safety[2] = clearance_height
    replay.arm_segment("13c  Suction hand moves to the tray rotation pose above the table", {
        "left": (left_safety, suction_R)}, pulled_box, pulled_box, False,
        minimum_table_clearance=0.030, forbid_box_contacts=True)
    replay.frame("13c  Suction hand moves high to its tray presentation pose", False)

    right_entry = right_start.copy()
    right_entry[0] -= 0.090
    adjacent_plus_y_edge = ADJACENT_BOX_START[1] + BOX_HALF[1]
    right_entry[1] = adjacent_plus_y_edge - 0.100
    right_entry[2] = right_start[2]
    right_branch_info = apply_right_clearance_branch(
        replay, right_entry, pad_R,
        "14a  Flat-pad wrist rotates at the X-safe entry pose after the pull")
    right_R = pad_R.copy()
    replay.check_stage("Flat-pad orientation at the X-safe approach", minimum_clearance=0.030,
                       forbid_box_contacts=True)
    replay.frame("14a  Flat pad turns outside the box X envelope after the pull", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "14_flat_pad_rotate_clear.png"

    right_y_aligned = right_entry.copy()
    right_y_aligned[1] = right_preinsert[1]
    right_y_aligned[2] = pad_tool[2] + 0.040
    replay.arm_segment("14b  Opposite arm aligns with the opened slot while X-clear", {
        "right": (right_y_aligned, pad_R)}, pulled_box, pulled_box, False,
        minimum_table_clearance=0.030, forbid_box_contacts=True,
        position_tolerance=0.030)
    replay.frame("14b  Flat pad aligns with the gap before moving toward the box", False)

    # Move the suction hand to its tray-facing high pose and rotate there, away
    # from the target and neighbor boxes.
    left_tray_high = tray_tool + BASE_LINK_Y_AXIS * TOOL_SIDE_SAFETY
    left_tray_high[2] = clearance_height
    replay.arm_segment("14c  Suction wrist rotates high outside the opened slot", {
        "left": (left_tray_high, identity)}, pulled_box, pulled_box, False,
        minimum_table_clearance=0.030, forbid_box_contacts=True)
    replay.frame("14c  Tray turns at the outside high-clearance pose", False)

    right_slot_high = right_preinsert.copy()
    right_slot_high[2] = right_y_aligned[2]
    replay.arm_segment("14d  Opposite arm advances along X through the opened inter-box slot", {
        "right": (right_slot_high, pad_R)}, pulled_box, pulled_box, False,
        minimum_table_clearance=0.020, forbid_box_contacts=True, position_tolerance=0.015)
    replay.check_stage("Flat pad reaches the opposite side through the opened slot",
                       minimum_clearance=0.010, forbid_box_contacts=True)
    replay.frame("14d  Flat pad passes through the gap created by the suction pull", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "14_flat_pad_enters_slot.png"

    right_drop = right_preinsert.copy(); right_drop[2] = pad_tool[2]
    replay.arm_segment("15a  Flat pad descends vertically at fixed X/Y", {
        "right": (right_drop, pad_R)}, pulled_box, pulled_box, False,
        minimum_table_clearance=0.020, forbid_box_contacts=True)
    replay.check_stage("Flat pad descends at the box lower side", minimum_clearance=0.010,
                       forbid_box_contacts=True)
    replay.frame("15a  Flat pad descends after passing through the opened gap", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "15_flat_pad_vertical_entry.png"

    left_drop = left_tray_high.copy(); left_drop[2] = tray_tool[2]
    replay.arm_segment("15b  Tray hand descends vertically outside the box", {
        "left": (left_drop, identity)}, pulled_box, pulled_box, False,
        minimum_table_clearance=0.020, forbid_box_contacts=True)
    replay.frame("15b  Tray aligns with the exposed lower edge", False)

    replay.check_stage("Vertical approach", minimum_clearance=0.010, forbid_box_contacts=True)
    replay.frame("15b  Both tools reach the lower-side contact height", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "15_vertical_descent.png"

    left_insert_mid = 0.5 * (left_drop + tray_tool)
    right_insert_mid = 0.5 * (right_drop + pad_tool)
    replay.arm_segment("16a  Tray starts insertion as flat pad moves inward through the gap", {
        "left": (left_insert_mid, identity), "right": (right_insert_mid, pad_R)},
        pulled_box, pulled_box, False, minimum_table_clearance=0.005,
        forbid_box_contacts=True)
    replay.check_stage("Halfway lower-side insertion", minimum_clearance=0.005,
                       require_box_table_support=True)
    replay.metrics[-1]["joint_motion"] = replay.last_segment_motion[
        "16a  Tray starts insertion as flat pad moves inward through the gap"]
    replay.metrics[-1]["right_arm3_rad"] = float(get_arm_q(model, data, "right")[2])
    replay.frame("16a  Tray and flat pad approach the lower side faces", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "16a_lower_side_approach.png"

    replay.arm_segment("16b  Tray and flat pad contact opposite lower-side centers", {
        "left": (tray_tool, identity), "right": (pad_tool, pad_R)},
        pulled_box, pulled_box, False, strict=True, minimum_table_clearance=0.005)
    clamp_info = replay.check_stage("Two-sided lower clamp", (
        "left_tray_support_collision", "right_flat_pad_collision"),
        minimum_clearance=0.005)
    replay.metrics[-1]["joint_motion"] = replay.last_segment_motion[
        "16b  Tray and flat pad contact opposite lower-side centers"]
    replay.metrics[-1]["right_arm3_rad"] = float(get_arm_q(model, data, "right")[2])
    replay.frame("16b  Tray supports one lower side; flat pad clamps the opposite side", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "16b_both_sides_contact.png"

    for lift, label, filename in ((0.100, "17  Both sides lift together by 100 mm", "17_lift_100mm.png"),
                                  (0.200, "18  Box reaches 200 mm lift with both contacts maintained", "18_lift_200mm.png")):
        target_box = pulled_box + np.array([0.0, 0.0, lift])
        replay.arm_segment(label, {
            "left": (tray_tool + np.array([0.0, 0.0, lift]), identity),
            "right": (pad_tool + np.array([0.0, 0.0, lift]), pad_R)},
            pulled_box if lift == 0.100 else pulled_box + np.array([0.0, 0.0, 0.100]),
            target_box,
            False, strict=True)
        info = replay.check_stage(f"Lift {int(lift*1000)} mm", (
            "left_tray_support_collision", "right_flat_pad_collision"), minimum_clearance=0.005)
        replay.frame(label, False, f"raised {int(lift*1000)} mm")
        replay.keyframes[-1]["milestone"] = True
        replay.keyframes[-1]["filename"] = filename
        replay.metrics[-1].update(info)

    # Carry-home default corresponds to +50 mm X and +20 mm Y in world at the
    # selected base pose. Keep the box at the already verified 200 mm lift.
    carry_offset = np.array([0.050, 0.0, 0.200]) + BASE_LINK_Y_AXIS * 0.020
    carry_box = pulled_box + carry_offset
    left_carry = tray_tool + carry_offset
    right_carry = pad_tool + carry_offset
    carry_keyframes = len(replay.keyframes)
    carry_metrics = len(replay.metrics)
    carry_qpos = replay.data.qpos.copy()
    try:
        replay.arm_segment("19  Carry pose moves a short distance clear of the table", {
            "left": (left_carry, identity), "right": (right_carry, pad_R)},
            pulled_box + np.array([0.0, 0.0, 0.200]), carry_box, False, strict=True)
        replay.check_stage("Carry pose", ("left_tray_support_collision", "right_flat_pad_collision"),
                           minimum_clearance=0.005)
        replay.frame("19  Carry pose keeps the box elevated and supported", False, "carry pose")
        replay.keyframes[-1]["milestone"] = True
        replay.keyframes[-1]["filename"] = "19_carry_pose.png"
    except RuntimeError as exc:
        # The user asked to review the lift mechanics. If the optional carry-home
        # translation has no collision-free IK solution, stop at the verified lift.
        del replay.keyframes[carry_keyframes:]
        del replay.metrics[carry_metrics:]
        replay.data.qpos[:] = carry_qpos
        mujoco.mj_forward(model, replay.data)
        print(f"Carry-home translation omitted after reachability check: {exc}")
    # The final recorded frame here is the actual stable airborne carry pose.
    # Mark it in the controller CSV so replay can pause at this exact sample.
    replay.mark_event(EVENT_AIRBORNE_CARRY_HOLD)

    # Reverse placement at the +Y short edge. The same checked IK machinery
    # validates the tool sweep; the box is prescribed rather than dynamically
    # pushed, so this is geometry review rather than a ROS controller trace.
    box_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "transport_box_free")
    box_adr = model.jnt_qposadr[box_joint]
    carried_box = data.qpos[box_adr:box_adr + 3].copy()
    edge_box = BOX_GOAL + BASE_LINK_Y_AXIS * PULL
    edge_high = edge_box + np.array([0.0, 0.0, 0.200])
    current_left, _ = tool_pose(model, data, "left")
    current_right, _ = tool_pose(model, data, "right")
    left_edge_high = current_left + (edge_high - carried_box)
    right_edge_high = current_right + (edge_high - carried_box)
    replay.arm_segment("20  Carry box above the table-supported placement area", {
        "left": (left_edge_high, identity), "right": (right_edge_high, pad_R)},
        carried_box, edge_high, False, minimum_table_clearance=0.005)
    replay.frame("20  Box aligned above the table edge", False, "held by both tools")

    left_setdown = left_edge_high - np.array([0.0, 0.0, 0.200])
    right_setdown = right_edge_high - np.array([0.0, 0.0, 0.200])
    replay.arm_segment("21  Set box down at +Y edge exposure", {
        "left": (left_setdown, identity), "right": (right_setdown, pad_R)},
        edge_high, edge_box, False, minimum_table_clearance=0.005)
    replay.check_stage("Box set down before tool release",
                       require_box_table_support=True, minimum_clearance=0.005)
    replay.frame("21  Box is table supported before either tool withdraws", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "21_box_set_down.png"

    def place_step(label, targets, box_position=edge_box, clearance=0.005,
                   no_box_contact=False, screenshot=None, position_tolerance=None):
        replay.arm_segment(label, targets, box_position, box_position, False,
                           minimum_table_clearance=clearance,
                           forbid_box_contacts=no_box_contact,
                           position_tolerance=position_tolerance)
        replay.frame(label, False)
        if screenshot:
            replay.keyframes[-1]["milestone"] = True
            replay.keyframes[-1]["filename"] = screenshot

    right_unload = right_setdown - BASE_LINK_Y_AXIS * 0.010
    place_step("22  -Y flat pad unloads inside the opened slot",
               {"right": (right_unload, pad_R)})
    right_clear = right_unload.copy(); right_clear[0] = edge_box[0] - 0.30
    place_step("23  -Y flat pad retreats toward robot along -X",
               {"right": (right_clear, pad_R)}, screenshot="23_opposite_tool_clear.png")
    left_unload = left_setdown + BASE_LINK_Y_AXIS * 0.100
    place_step("24  +Y tray withdraws fully from under the box",
               {"left": (left_unload, identity)})
    left_clear = left_unload.copy(); left_clear[0] = edge_box[0] - 0.30
    place_step("25  +Y tool retreats in -X before wrist rotation",
               {"left": (left_clear, identity)}, no_box_contact=True)
    left_high = left_clear.copy(); left_high[2] = edge_box[2] + 0.08
    place_step("26  +Y tool rises outside the box", {
        "left": (left_high, identity)},
        clearance=0.03, no_box_contact=True)
    wrist1_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wrist1_left_joint")
    wrist1_start = float(data.qpos[model.jnt_qposadr[wrist1_joint]])
    replay.joint_segment("27  +Y wrist rotates to flat-pad face outside the box",
                         {"wrist1_left_joint": wrist1_start + math.pi}, 2.0,
                         forbid_box_contacts=True)
    left_high, _ = tool_pose(model, data, "left")
    replay.frame("27  Flat pad turns only after the tool clears the box", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "27_flat_pad_rotated_clear.png"

    pusher_outside = left_high.copy()
    pusher_outside[1] = edge_box[1] + BOX_HALF[1] + 0.0435 + 0.050
    pusher_outside[2] = edge_box[2] + 0.026
    place_step("28  Flat pad aligns outside +Y side center", {
        "left": (pusher_outside, pad_R)}, clearance=0.03, no_box_contact=True)
    pusher_x = pusher_outside.copy(); pusher_x[0] = edge_box[0]
    place_step("29  Flat pad enters X-center while Y-clear", {
        "left": (pusher_x, pad_R)}, clearance=0.03, no_box_contact=True)
    pusher_contact = pusher_x.copy()
    pusher_contact[1] = edge_box[1] + BOX_HALF[1] + 0.0435 - 0.002
    place_step("30  Flat pad contacts exposed +Y side center", {
        "left": (pusher_contact, pad_R)}, clearance=0.03,
        screenshot="30_flat_pad_side_center.png")

    previous_box = edge_box.copy()
    for index in range(1, 13):
        distance = PULL * index / 12
        target_box = edge_box - BASE_LINK_Y_AXIS * distance
        target_tool = pusher_contact - BASE_LINK_Y_AXIS * distance
        replay.arm_segment(f"31  Push box -Y in 10 mm steps ({index}/12)", {
            "left": (target_tool, pad_R)},
            previous_box, target_box, False, minimum_table_clearance=0.03)
        previous_box = target_box
    replay.check_stage("Placed box touches its neighbor",
                       require_box_table_support=True, minimum_clearance=0.03,
                       minimum_adjacent_clearance=0.0)
    replay.frame("31  Two boxes meet with no Y gap", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "31_boxes_touch_after_push.png"

    pusher_release = pusher_contact - BASE_LINK_Y_AXIS * PULL + BASE_LINK_Y_AXIS * 0.130
    place_step("32  Flat pad releases along +Y", {
        "left": (pusher_release, pad_R)}, BOX_GOAL, 0.03)
    pusher_clear = pusher_release.copy(); pusher_clear[0] = BOX_GOAL[0] - 0.30
    place_step("33  Flat pad retreats along -X after placement", {
        "left": (pusher_clear, pad_R)}, BOX_GOAL, 0.03, True,
        "33_placed_and_tools_clear.png", 0.020)
    replay.check_stage("Placement complete with both tools clear",
                       forbid_box_contacts=True, require_box_table_support=True,
                       minimum_clearance=0.03, minimum_adjacent_clearance=0.0)
    # Follow the ROS return sequence: move the base clear before restoring
    # the initial lower-body, arm and base pose. The boxes remain on the table.
    retreat_base_x = float(data.qpos[model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_x")]]) - 0.30
    replay.joint_segment("34  Base retreats before restoring the arms",
                         {"base_x": retreat_base_x}, 2.0,
                         forbid_box_contacts=True)
    replay.check_stage("Return safety retreat", forbid_box_contacts=True,
                       require_box_table_support=True, minimum_clearance=0.03,
                       minimum_adjacent_clearance=0.0)
    replay.frame("34  Base is clear of the box and table", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "34_return_safety_retreat.png"

    return_joint_names = [
        "leg_low_joint", "leg_up_joint", "waist_low_joint", "waist_up_joint", "chest_joint",
        *[model.joint(j).name for side in ("left", "right") for j in review.arm_joints(model, side)],
        "base_x", "base_y", "base_yaw",
    ]
    initial_robot_target = {
        name: float(initial_robot_qpos[model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]])
        for name in return_joint_names
    }
    replay.joint_segment("35  Arms, body and base return to the initial pose",
                         initial_robot_target, 6.0, forbid_box_contacts=True)
    replay.check_stage("Robot restored to initial pose", forbid_box_contacts=True,
                       require_box_table_support=True, minimum_clearance=0.03,
                       minimum_adjacent_clearance=0.0)
    replay.frame("35  Robot returned to the initial pose; boxes remain together", False)
    replay.keyframes[-1]["milestone"] = True
    replay.keyframes[-1]["filename"] = "35_robot_initial_pose.png"
    return_pose_error = max(
        abs(float(data.qpos[model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]]) - target)
        for name, target in initial_robot_target.items()
    )
    if return_pose_error > 1e-6:
        raise RuntimeError(f"Robot did not restore its initial joint/base pose: {return_pose_error:.6f}")
    adjacent_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "adjacent_box_collision")
    box_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "transport_box_collision")
    box_half = np.abs(data.geom_xmat[box_geom].reshape(3, 3)) @ model.geom_size[box_geom]
    adjacent_half = (np.abs(data.geom_xmat[adjacent_geom].reshape(3, 3)) @
                     model.geom_size[adjacent_geom])
    final_neighbor_gap = float(data.geom_xpos[box_geom, 1] - box_half[1] -
                               data.geom_xpos[adjacent_geom, 1] - adjacent_half[1])
    if abs(final_neighbor_gap) > 0.003:
        raise RuntimeError(f"Placed boxes retain a {final_neighbor_gap:.4f} m Y gap")

    if edge_exposure < 0.024 + 0.005:
        raise RuntimeError(f"Only {edge_exposure:.4f} m of edge is exposed; tray lip cannot enter safely")
    if table_top != TABLETOP_Z or abs(startup_bottom - table_top) > 1e-5:
        raise RuntimeError("MJCF startup box/table height contract changed")
    if settled_box_z < 0.8:
        raise RuntimeError(f"Box settled on the floor instead of the tabletop: z={settled_box_z:.3f}")

    # Turn the sparse, checked IK samples into a smooth video with pauses at key stages.
    active_model, frame_data = model, mujoco.MjData(model)
    frames = interpolate_video_frames(replay.keyframes)
    trajectory = trajectory_rows(model, frames)
    write_trajectory_csv(TRAJECTORY_CSV, trajectory)
    render_and_record(model, frames)
    (OUT / "trajectory_metrics.json").write_text(json.dumps({
        "replay_type": "offline MuJoCo IK geometry preview; not live ROS control",
        "trajectory_csv": str(TRAJECTORY_CSV),
        "pull_distance_m": PULL,
        "pull_direction": "base_link +Y",
        "base_link_yaw_rad": BASE_LINK_YAW,
        "base_link_y_axis_world": [float(value) for value in BASE_LINK_Y_AXIS],
        "robot_final_base_link_y_m": BASE_FINAL_Y,
        "table_short_edge_y_m": TABLE_EDGE_Y,
        "table_top_z_m": TABLETOP_Z,
        "startup_box_z_after_settle_m": settled_box_z,
        "adjacent_box_startup": adjacent_startup,
        "adjacent_box_alignment_axis": "base_link -Y",
        "adjacent_box_offset_in_base_link_y_m": -float(2.0 * BOX_HALF[1] + ADJACENT_BOX_GAP),
        "adjacent_box_dimensions_m": [2 * float(BOX_HALF[0]), 2 * float(BOX_HALF[1]),
                                       2 * float(BOX_HALF[2])],
        "adjacent_box_gap_m": ADJACENT_BOX_GAP,
        "opened_interbox_gap_after_pull_m": opened_slot,
        "opposite_arm_insertion_margin_m": support_insertion_margin,
        "minimum_adjacent_box_clearance_m": min(
            float(item[key])
            for item in [*replay.metrics, *replay.segment_metrics]
            for key in ("adjacent_box_clearance_m", "minimum_adjacent_box_clearance_m")
            if key in item
        ),
        "edge_exposure_m_after_pull": edge_exposure,
        "place_final_neighbor_gap_m": final_neighbor_gap,
        "return_to_initial_max_joint_or_base_error": return_pose_error,
        "key_stages": replay.metrics,
        "motion_segments": replay.segment_metrics,
        "suction_contact_check": contact_info,
        "pull_contact_check": pull_info,
        "suction_release_check": release_info,
        "two_side_contact_check": clamp_info,
    }, indent=2), encoding="utf-8")
    print(f"Wrote {VIDEO}")
    print(f"Wrote controller trajectory {TRAJECTORY_CSV} ({len(trajectory)} samples)")
    print(f"Wrote stage images and contact sheet under {OUT}")
    print(f"Frame count: {len(frames)} at {FPS} fps ({len(frames)/FPS:.1f} s)")


if __name__ == "__main__":
    main()
