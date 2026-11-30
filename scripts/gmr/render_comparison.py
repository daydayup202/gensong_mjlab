#!/usr/bin/env python3
"""Render synchronized side-by-side comparison videos & keyframe contact sheets:
  Left:   Original LAFAN1 Human 3D Skeleton (in MuJoCo EGL, identical camera)
  Middle: (optional) Legacy gensong_gmr config
  Right:  Optimized gensong_gs 2W GMR retargeting

Saves both .mp4 video and multi-frame .png contact sheet.
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# LAFAN1 skeleton edges for crisp 3D human visualization
LAFAN1_EDGES = [
    ("Hips", "Spine"),
    ("Spine", "Spine1"),
    ("Spine1", "Spine2"),
    ("Spine2", "Neck"),
    ("Neck", "Head"),
    ("Hips", "LeftUpLeg"),
    ("LeftUpLeg", "LeftLeg"),
    ("LeftLeg", "LeftFoot"),
    ("LeftFoot", "LeftToe"),
    ("Hips", "RightUpLeg"),
    ("RightUpLeg", "RightLeg"),
    ("RightLeg", "RightFoot"),
    ("RightFoot", "RightToe"),
    ("Spine2", "LeftShoulder"),
    ("LeftShoulder", "LeftArm"),
    ("LeftArm", "LeftForeArm"),
    ("LeftForeArm", "LeftHand"),
    ("Spine2", "RightShoulder"),
    ("RightShoulder", "RightArm"),
    ("RightArm", "RightForeArm"),
    ("RightForeArm", "RightHand"),
]

EMPTY_ARENA_XML = """
<mujoco model="human_skeleton_arena">
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker"
             rgb1="0.93 0.95 0.98" rgb2="0.82 0.86 0.91" width="512" height="512"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="20 20" reflectance="0.0"/>
    <texture name="sky_tex" type="skybox" builtin="gradient"
             rgb1="0.95 0.97 1.0" rgb2="0.75 0.83 0.92" width="256" height="256"/>
  </asset>
  <worldbody>
    <light name="top_light" pos="0 0 4.5" dir="0 0 -1" diffuse="0.85 0.85 0.85"
           specular="0.25 0.25 0.25" directional="true" castshadow="false"/>
    <geom name="floor" type="plane" size="40 40 0.1" material="floor_mat"/>
  </worldbody>
</mujoco>
"""


def _add_sphere(scene: mj.MjvScene, pos: np.ndarray, radius: float, rgba: tuple):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        g,
        mj.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.array(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _add_capsule(
    scene: mj.MjvScene, p1: np.ndarray, p2: np.ndarray, radius: float, rgba: tuple
):
    if scene.ngeom >= scene.maxgeom:
        return
    if np.linalg.norm(p2 - p1) < 1e-4:
        return
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        g,
        mj.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.array(rgba, dtype=np.float32),
    )
    mj.mjv_connector(
        g,
        mj.mjtGeom.mjGEOM_CAPSULE,
        radius,
        np.asarray(p1, dtype=np.float64),
        np.asarray(p2, dtype=np.float64),
    )
    scene.ngeom += 1


def _ground_human_frames(raw_frames: list[dict]) -> list[dict[str, np.ndarray]]:
    """Shift raw human skeleton vertically so lowest foot/toe sits on z=0."""
    min_zs = []
    for f in raw_frames:
        zs = [f[k][0][2] for k in ("LeftFoot", "RightFoot", "LeftToe", "RightToe") if k in f]
        if zs:
            min_zs.append(min(zs))
    z_shift = float(np.percentile(min_zs, 5)) if min_zs else 0.0
    out = []
    for f in raw_frames:
        d = {}
        for k, v in f.items():
            p = np.asarray(v[0], dtype=np.float64).copy()
            p[2] -= z_shift
            d[k] = p
        out.append(d)
    return out


def _annotate_banner(img: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil, "RGBA")
    h, w = img.shape[:2]
    bar_h = 46 if subtitle else 34
    draw.rectangle([(0, 0), (w, bar_h)], fill=(18, 24, 38, 210))
    try:
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font_b = ImageFont.load_default()
        font_s = font_b
    draw.text((12, 6), title, fill=(245, 248, 255, 255), font=font_b)
    if subtitle:
        draw.text((12, 26), subtitle, fill=(180, 210, 245, 255), font=font_s)
    return np.asarray(pil)


def render_side_by_side(
    new_pkl: Path,
    out_mp4: Path,
    out_sheet: Path,
    legacy_pkl: Path | None = None,
    width: int = 480,
    height: int = 480,
    azimuth: float = 135.0,
    elevation: float = -16.0,
    distance: float = 3.1,
    sheet_frames: int = 6,
):
    with open(new_pkl, "rb") as fp:
        new_data = pickle.load(fp)
    leg_data = None
    if legacy_pkl is not None and legacy_pkl.exists():
        with open(legacy_pkl, "rb") as fp:
            leg_data = pickle.load(fp)

    fps = float(new_data["fps"])
    n_frames = len(new_data["qpos_full"])
    human_pos_frames = _ground_human_frames(new_data["raw_human_frames"])

    # Models & renderers
    h_model = mj.MjModel.from_xml_string(EMPTY_ARENA_XML)
    h_data = mj.MjData(h_model)
    h_renderer = mj.Renderer(h_model, height=height, width=width)

    r_model = mj.MjModel.from_xml_path(new_data["render_xml"])
    r_data = mj.MjData(r_model)
    r_renderer = mj.Renderer(r_model, height=height, width=width)

    # Camera setup (smoothly follows each subject's XY centroid)
    cam_h = mj.MjvCamera()
    cam_h.type = mj.mjtCamera.mjCAMERA_FREE
    cam_h.azimuth = azimuth
    cam_h.elevation = elevation
    cam_h.distance = distance

    cam_r = mj.MjvCamera()
    cam_r.type = mj.mjtCamera.mjCAMERA_FREE
    cam_r.azimuth = azimuth
    cam_r.elevation = elevation
    cam_r.distance = distance

    cam_l = mj.MjvCamera()
    cam_l.type = mj.mjtCamera.mjCAMERA_FREE
    cam_l.azimuth = azimuth
    cam_l.elevation = elevation
    cam_l.distance = distance

    # Optional visual options (hide collision boxes group 3 on robot!)
    opt_r = mj.MjvOption()
    opt_r.geomgroup[3] = 0  # hide translucent collision geoms
    opt_r.geomgroup[1] = 0

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8)

    sample_indices = np.linspace(0, n_frames - 1, sheet_frames).round().astype(int)
    sheet_tiles = []

    bvh_name = Path(new_data["bvh_file"]).stem
    m_new = new_data["metrics"]
    sub_new = (
        f"torso={m_new['torso_ori_err_deg']:.1f}deg  "
        f"L/R wheel={(m_new['rel_pos_err_left_wheel_1_cm']+m_new['rel_pos_err_right_wheel_1_cm'])/2:.1f}cm  "
        f"L/R hand={(m_new['rel_pos_err_left_arm_5_cm']+m_new['rel_pos_err_right_arm_5_cm'])/2:.1f}cm"
    )
    sub_leg = ""
    if leg_data is not None:
        m_leg = leg_data["metrics"]
        sub_leg = (
            f"torso={m_leg['torso_ori_err_deg']:.1f}deg  "
            f"L/R wheel={(m_leg['rel_pos_err_left_wheel_1_cm']+m_leg['rel_pos_err_right_wheel_1_cm'])/2:.1f}cm  "
            f"L/R hand={(m_leg['rel_pos_err_left_arm_5_cm']+m_leg['rel_pos_err_right_arm_5_cm'])/2:.1f}cm"
        )

    for i in range(n_frames):
        hf = human_pos_frames[i]
        hips = hf["Hips"]
        cam_h.lookat[:] = [hips[0], hips[1], 0.90]

        mj.mj_forward(h_model, h_data)
        h_renderer.update_scene(h_data, camera=cam_h)
        sc = h_renderer.scene

        # Draw human skeleton bones & joints (color-coded left=cyan, right=orange, torso=navy)
        for a, b in LAFAN1_EDGES:
            if a not in hf or b not in hf:
                continue
            if "Left" in b:
                rgba = (0.12, 0.58, 0.88, 1.0)
            elif "Right" in b:
                rgba = (0.95, 0.48, 0.14, 1.0)
            else:
                rgba = (0.18, 0.28, 0.50, 1.0)
            _add_capsule(sc, hf[a], hf[b], 0.026, rgba)
        for k, p in hf.items():
            if k.endswith("Mod"):
                continue
            rad = 0.058 if k == "Head" else 0.036
            rgba = (0.95, 0.82, 0.20, 1.0) if k == "Head" else (0.95, 0.95, 0.98, 1.0)
            _add_sphere(sc, p, rad, rgba)

        img_h = h_renderer.render()
        img_h = _annotate_banner(
            img_h,
            f"Original LAFAN1 Mocap ({bvh_name})",
            f"Frame {i + new_data['start_frame']}  (t={i / fps:.2f}s) | Cyan=Left  Orange=Right",
        )

        # Render new fixed 2W robot
        r_data.qpos[:] = new_data["qpos_full"][i]
        mj.mj_forward(r_model, r_data)
        r_root = r_data.qpos[:3]
        cam_r.lookat[:] = [r_root[0], r_root[1], 0.85]
        r_renderer.update_scene(r_data, camera=cam_r, scene_option=opt_r)
        img_new = r_renderer.render()
        img_new = _annotate_banner(img_new, "Fixed Gensong GS (2W GMR)", sub_new)

        panels = [img_h]
        if leg_data is not None:
            r_data.qpos[:] = leg_data["qpos_full"][i]
            mj.mj_forward(r_model, r_data)
            l_root = r_data.qpos[:3]
            cam_l.lookat[:] = [l_root[0], l_root[1], 0.85]
            r_renderer.update_scene(r_data, camera=cam_l, scene_option=opt_r)
            img_leg = r_renderer.render()
            img_leg = _annotate_banner(img_leg, "Old gensong_gmr Config (Before)", sub_leg)
            panels.append(img_leg)

        panels.append(img_new)
        frame = np.concatenate(panels, axis=1)
        writer.append_data(frame)

        if i in sample_indices:
            sheet_tiles.append(frame)

    writer.close()
    h_renderer.close()
    r_renderer.close()

    # Build a crisp multi-row contact sheet (2 frames per row or 1 per row if 3 panels)
    if sheet_tiles:
        if len(panels) == 3:
            # 3-panel wide -> stack vertically (4 or 5 keyframes)
            grid = np.concatenate(sheet_tiles, axis=0)
        else:
            # 2-panel -> 2 columns x (N/2) rows
            rows = []
            for r in range(0, len(sheet_tiles), 2):
                if r + 1 < len(sheet_tiles):
                    sep = np.full((sheet_tiles[r].shape[0], 6, 3), 30, dtype=np.uint8)
                    rows.append(np.concatenate([sheet_tiles[r], sep, sheet_tiles[r + 1]], axis=1))
                else:
                    rows.append(sheet_tiles[r])
            hsep = np.full((6, rows[0].shape[1], 3), 30, dtype=np.uint8)
            grid_parts = []
            for idx, row in enumerate(rows):
                if idx > 0:
                    grid_parts.append(hsep)
                grid_parts.append(row)
            grid = np.concatenate(grid_parts, axis=0)
        out_sheet.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(grid).save(out_sheet)
        print(f"Saved video: {out_mp4}")
        print(f"Saved sheet: {out_sheet} ({grid.shape[1]}x{grid.shape[0]})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-pkl", type=Path, required=True)
    parser.add_argument("--legacy-pkl", type=Path, default=None)
    parser.add_argument("--out-mp4", type=Path, required=True)
    parser.add_argument("--out-sheet", type=Path, required=True)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-16.0)
    parser.add_argument("--distance", type=float, default=3.1)
    parser.add_argument("--sheet-frames", type=int, default=5)
    args = parser.parse_args()

    render_side_by_side(
        new_pkl=args.new_pkl,
        legacy_pkl=args.legacy_pkl,
        out_mp4=args.out_mp4,
        out_sheet=args.out_sheet,
        width=args.width,
        height=args.height,
        azimuth=args.azimuth,
        elevation=args.elevation,
        distance=args.distance,
        sheet_frames=args.sheet_frames,
    )


if __name__ == "__main__":
    main()
