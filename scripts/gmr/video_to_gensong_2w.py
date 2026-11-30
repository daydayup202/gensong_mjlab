#!/usr/bin/env python3
"""Extract 3D human skating motion from any monocular video via MediaPipe Pose
Landmarker Heavy (SMPL-free, zero login), retarget to Gensong GS (2W) via GMR,
and render a 3-panel comparison (Original Video | 3D Skeleton | Gensong 2W).
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio.v2 as imageio
import mediapipe as mp
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from retarget_bvh_to_gensong_2w import (
    DEFAULT_2W_IK_XML,
    DEFAULT_GMR_ROOT,
    WHEEL_RADIUS,
    _build_render_gs_xml,
    _load_gmr_modules,
    map_ik_qpos_to_full_gs,
)

DEFAULT_MODEL = Path.home() / "motion_pipeline" / "models" / "pose_landmarker_heavy.task"
DEFAULT_VIDEO_CONFIG = SCRIPT_DIR / "configs" / "video3d_to_gensong_2w.json"

# MediaPipe Pose Landmark indices
LM = {
    "nose": 0,
    "l_ear": 7,
    "r_ear": 8,
    "l_shoulder": 11,
    "r_shoulder": 12,
    "l_elbow": 13,
    "r_elbow": 14,
    "l_wrist": 15,
    "r_wrist": 16,
    "l_hip": 23,
    "r_hip": 24,
    "l_knee": 25,
    "r_knee": 26,
    "l_ankle": 27,
    "r_ankle": 28,
    "l_heel": 29,
    "r_heel": 30,
    "l_foot_index": 31,
    "r_foot_index": 32,
}


def _norm(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else fallback.copy()


def _frame_from_z_x(z_dir: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    """Right-handed rotation matrix with col2=z_dir, col0 aligned to x_hint."""
    z = _norm(z_dir, np.array([0.0, 0.0, 1.0]))
    x_proj = x_hint - np.dot(x_hint, z) * z
    if np.linalg.norm(x_proj) < 1e-5:
        alt = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        x_proj = alt - np.dot(alt, z) * z
    x = _norm(x_proj, np.array([1.0, 0.0, 0.0]))
    y = np.cross(z, x)
    y = _norm(y, np.array([0.0, 1.0, 0.0]))
    return np.column_stack([x, y, z])


def _frame_from_y_z(y_hint: np.ndarray, z_dir: np.ndarray) -> np.ndarray:
    """Right-handed rotation matrix with col2=z_dir, col1 aligned to y_hint."""
    z = _norm(z_dir, np.array([0.0, 0.0, 1.0]))
    y_proj = y_hint - np.dot(y_hint, z) * z
    y = _norm(y_proj, np.array([0.0, 1.0, 0.0]))
    x = _norm(np.cross(y, z), np.array([1.0, 0.0, 0.0]))
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _rot_to_wxyz(mat: np.ndarray) -> np.ndarray:
    return R.from_matrix(mat).as_quat(scalar_first=True)


def extract_video_3d_poses(
    video_path: Path,
    model_path: Path,
    start_sec: float = 0.0,
    duration_sec: float = 10.0,
    target_fps: float = 30.0,
    glide_speed_scale: float = 1.0,
    max_foot_lift: float = 0.04,
    min_foot_sep: float = 0.24,
) -> tuple[list[dict], list[np.ndarray], float, float]:
    """Extract world-grounded 3D human bone frames + annotated RGB frames."""
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f"Cannot open video: {video_path}"
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_idx = int(start_sec * src_fps)
    end_idx = min(total_src, int((start_sec + duration_sec) * src_fps))
    step = max(1, int(round(src_fps / target_fps)))
    eff_fps = src_fps / step

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    world_lms = []  # [T, 33, 3] in Z-up GMR world
    img_hips = []  # [T, 2] normalized (u, v)
    img_heights = []  # [T] normalized 2D body height
    vis_scores = []
    rgb_frames = []
    lms_2d_list = []

    with PoseLandmarker.create_from_options(options) as landmarker:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
        frame_i = start_idx
        while frame_i < end_idx:
            ok, bgr = cap.read()
            if not ok:
                break
            if (frame_i - start_idx) % step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int((frame_i / src_fps) * 1000.0)
                res = landmarker.detect_for_video(mp_img, ts_ms)
                if res.pose_world_landmarks and res.pose_landmarks:
                    wlm = res.pose_world_landmarks[0]
                    ilm = res.pose_landmarks[0]
                    # MediaPipe world (+X right, +Y down, +Z depth) -> Z-up (+X right, +Y depth, +Z up)
                    pts = np.array([[p.x, p.z, -p.y] for p in wlm], dtype=np.float64)
                    vis = float(np.mean([p.visibility for p in wlm]))
                    uv = np.array([[p.x, p.y] for p in ilm], dtype=np.float64)
                    hip_uv = 0.5 * (uv[LM["l_hip"]] + uv[LM["r_hip"]])
                    top_v = min(uv[LM["nose"], 1], uv[LM["l_shoulder"], 1], uv[LM["r_shoulder"], 1])
                    bot_v = max(uv[LM["l_ankle"], 1], uv[LM["r_ankle"], 1])
                    body_h_2d = max(bot_v - top_v, 0.15)
                    world_lms.append(pts)
                    img_hips.append(hip_uv)
                    img_heights.append(body_h_2d)
                    vis_scores.append(vis)
                    rgb_frames.append(rgb)
                    lms_2d_list.append(uv)
                elif world_lms:
                    # Carry forward last valid frame on brief occlusion
                    world_lms.append(world_lms[-1].copy())
                    img_hips.append(img_hips[-1].copy())
                    img_heights.append(img_heights[-1])
                    vis_scores.append(0.0)
                    rgb_frames.append(rgb)
                    lms_2d_list.append(lms_2d_list[-1])
            frame_i += 1
    cap.release()

    assert len(world_lms) >= 15, f"Too few detected pose frames ({len(world_lms)}) in {video_path}"
    pts_arr = np.asarray(world_lms, dtype=np.float64)  # [T, 33, 3]
    uv_arr = np.asarray(img_hips, dtype=np.float64)  # [T, 2]
    h2d_arr = np.asarray(img_heights, dtype=np.float64)
    n_t = pts_arr.shape[0]
    print(
        f"Extracted {n_t} frames @ {eff_fps:.1f} fps from {video_path.name} "
        f"(mean landmark visibility={np.mean(vis_scores):.2f})"
    )

    # Smooth 3D keypoints & 2D trajectories to eliminate monocular jitter.
    win = min(11, n_t if n_t % 2 == 1 else n_t - 1)
    if win >= 5:
        pts_arr = savgol_filter(pts_arr, win, polyorder=2, axis=0)
        uv_arr = savgol_filter(uv_arr, win, polyorder=2, axis=0)
        h2d_arr = savgol_filter(h2d_arr, win, polyorder=2, axis=0)

    # Measure skater 3D height (head/nose to lowest ankle) and normalize to ~1.70 m.
    l_ank = pts_arr[:, LM["l_ankle"]]
    r_ank = pts_arr[:, LM["r_ankle"]]
    nose = pts_arr[:, LM["nose"]]
    h3d = float(np.median(nose[:, 2] - np.minimum(l_ank[:, 2], r_ank[:, 2]))) + 0.16
    scale_to_human = 1.70 / max(h3d, 1.0)
    pts_arr *= scale_to_human

    # Recover smooth horizontal skating glide trajectory in world XY:
    # Combine lateral image drift (scaled to meters) + smooth forward skating glide
    # along the skater's facing direction so 2W wheels glide realistically.
    med_h2d = float(np.median(h2d_arr))
    m_per_unit = 1.55 / max(med_h2d, 0.15)
    aspect = rgb_frames[0].shape[1] / max(rgb_frames[0].shape[0], 1)
    dx_img = (uv_arr[:, 0] - uv_arr[0, 0]) * aspect * m_per_unit * 0.7 * glide_speed_scale
    # Clamp max lateral velocity to realistic skating range (<= 1.8 m/s)
    dt = 1.0 / eff_fps
    vx = np.clip(np.gradient(dx_img, dt), -1.8, 1.8)
    root_x = np.cumsum(vx * dt)
    # Depth drift estimated softly from apparent scale change
    dy_raw = ((med_h2d / np.clip(h2d_arr, 0.15, 1.0)) - 1.0) * 1.2 * glide_speed_scale
    vy = np.clip(np.gradient(dy_raw, dt), -1.5, 1.5)
    root_y = np.cumsum(vy * dt)

    # Ground Z per frame so lowest ankle sits smoothly around z = 0.10 m.
    min_ank_z = np.minimum(pts_arr[:, LM["l_ankle"], 2], pts_arr[:, LM["r_ankle"], 2])
    z_ground_shift = 0.10 - min_ank_z
    if win >= 5:
        z_ground_shift = savgol_filter(z_ground_shift, win, polyorder=2)

    # For a 2-wheeled rolling humanoid (no flat foot polygon, locked leg_5),
    # extreme single-leg airborne lifts (> 0.15 m) are physically unbalanceable at
    # low glide speeds. Smoothly compress ankle-height differentials into
    # [0, max_foot_lift] while preserving full horizontal skating stride, knee
    # bend, torso lean, turns, and expressive upper-body choreography.
    if max_foot_lift >= 0.0:
        for side_keys in (
            (LM["l_ankle"], LM["l_heel"], LM["l_foot_index"], LM["l_knee"]),
            (LM["r_ankle"], LM["r_heel"], LM["r_foot_index"], LM["r_knee"]),
        ):
            ank_i, heel_i, toe_i, knee_i = side_keys
            ank_z_grounded = pts_arr[:, ank_i, 2] + z_ground_shift
            excess = np.maximum(0.0, ank_z_grounded - (0.10 + max_foot_lift))
            # Softly pull the lifted foot & 45% of its knee down toward rolling contact
            pts_arr[:, ank_i, 2] -= excess
            pts_arr[:, heel_i, 2] -= excess
            pts_arr[:, toe_i, 2] -= excess
            pts_arr[:, knee_i, 2] -= 0.45 * excess
        # Re-smooth 3D keypoints slightly after vertical compression
        if win >= 5:
            pts_arr = savgol_filter(pts_arr, win, polyorder=2, axis=0)
            min_ank_z = np.minimum(pts_arr[:, LM["l_ankle"], 2], pts_arr[:, LM["r_ankle"], 2])
            z_ground_shift = savgol_filter(0.10 - min_ank_z, win, polyorder=2)

    # Prevent wheel-to-wheel / shin-to-shin self-collision during tight crossed-leg spins:
    # enforce signed lateral separation dot(l_ankle - r_ankle, hip_left_dir) >= min_foot_sep
    # so left and right wheels never cross or interpenetrate.
    if min_foot_sep > 0.0:
        for i in range(n_t):
            la = pts_arr[i, LM["l_ankle"], :2]
            ra = pts_arr[i, LM["r_ankle"], :2]
            hip_lr = pts_arr[i, LM["l_hip"], :2] - pts_arr[i, LM["r_hip"], :2]
            h_norm = float(np.linalg.norm(hip_lr))
            u_lr = hip_lr / h_norm if h_norm > 1e-4 else np.array([0.0, 1.0])
            signed_lat = float(np.dot(la - ra, u_lr))
            if signed_lat < min_foot_sep:
                push = 0.5 * (min_foot_sep - signed_lat) * u_lr
                for k in (LM["l_ankle"], LM["l_heel"], LM["l_foot_index"]):
                    pts_arr[i, k, :2] += push
                pts_arr[i, LM["l_knee"], :2] += 0.65 * push
                for k in (LM["r_ankle"], LM["r_heel"], LM["r_foot_index"]):
                    pts_arr[i, k, :2] -= push
                pts_arr[i, LM["r_knee"], :2] -= 0.65 * push
        if win >= 5:
            pts_arr = savgol_filter(pts_arr, win, polyorder=2, axis=0)
            min_ank_z = np.minimum(pts_arr[:, LM["l_ankle"], 2], pts_arr[:, LM["r_ankle"], 2])
            z_ground_shift = savgol_filter(0.10 - min_ank_z, win, polyorder=2)

    human_frames: list[dict] = []
    annotated_rgbs: list[np.ndarray] = []

    # Skeleton edges for 2D overlay on original video
    mp_edges = [
        (11, 12), (11, 23), (12, 24), (23, 24),
        (11, 13), (13, 15), (12, 14), (14, 16),
        (23, 25), (25, 27), (24, 26), (26, 28),
    ]

    for i in range(n_t):
        p = pts_arr[i].copy()
        p[:, 0] += root_x[i]
        p[:, 1] += root_y[i]
        p[:, 2] += z_ground_shift[i]

        l_hip, r_hip = p[LM["l_hip"]], p[LM["r_hip"]]
        l_sh, r_sh = p[LM["l_shoulder"]], p[LM["r_shoulder"]]
        hips = 0.5 * (l_hip + r_hip)
        mid_sh = 0.5 * (l_sh + r_sh)
        spine2 = hips + 0.68 * (mid_sh - hips)
        head_p = 0.5 * (p[LM["l_ear"]] + p[LM["r_ear"]])

        # Build robot-aligned orthonormal frames (+X fwd, +Y left, +Z up)
        R_hips = _frame_from_y_z(l_hip - r_hip, mid_sh - hips)
        R_torso = _frame_from_y_z(l_sh - r_sh, mid_sh - hips)
        torso_fwd = R_torso[:, 0]
        hips_fwd = R_hips[:, 0]
        R_head = _frame_from_z_x(R_torso[:, 2], p[LM["nose"]] - head_p)

        # Legs: +Z up along limb, +X forward
        l_knee, r_knee = p[LM["l_knee"]], p[LM["r_knee"]]
        l_ank_p, r_ank_p = p[LM["l_ankle"]], p[LM["r_ankle"]]
        R_l_thigh = _frame_from_z_x(l_hip - l_knee, hips_fwd)
        R_r_thigh = _frame_from_z_x(r_hip - r_knee, hips_fwd)
        l_foot_dir = p[LM["l_foot_index"]] - p[LM["l_heel"]]
        r_foot_dir = p[LM["r_foot_index"]] - p[LM["r_heel"]]
        R_l_shin = _frame_from_z_x(l_knee - l_ank_p, l_foot_dir if np.linalg.norm(l_foot_dir) > 0.03 else hips_fwd)
        R_r_shin = _frame_from_z_x(r_knee - r_ank_p, r_foot_dir if np.linalg.norm(r_foot_dir) > 0.03 else hips_fwd)
        R_l_foot = _frame_from_z_x(np.array([0.0, 0.0, 1.0]), l_foot_dir if np.linalg.norm(l_foot_dir) > 0.03 else hips_fwd)
        R_r_foot = _frame_from_z_x(np.array([0.0, 0.0, 1.0]), r_foot_dir if np.linalg.norm(r_foot_dir) > 0.03 else hips_fwd)

        # Arms: in gs.xml arm_3/arm_4 frames, -Z points outward along the arm,
        # and +X points toward the elbow flexion direction (forward in T-pose).
        l_elb, r_elb = p[LM["l_elbow"]], p[LM["r_elbow"]]
        l_wri, r_wri = p[LM["l_wrist"]], p[LM["r_wrist"]]

        def _arm_frame(sh_p, elb_p, wri_p):
            u_out = _norm(elb_p - sh_p, np.array([0.0, 0.0, -1.0]))
            f_out = _norm(wri_p - elb_p, u_out)
            # Bending plane hint: component of forearm perp to upper arm
            bend = f_out - np.dot(f_out, u_out) * u_out
            x_hint = bend if np.linalg.norm(bend) > 0.18 else torso_fwd
            R_upper = _frame_from_z_x(-u_out, x_hint)
            R_fore = _frame_from_z_x(-f_out, x_hint)
            return R_upper, R_fore

        R_l_arm, R_l_fore = _arm_frame(l_sh, l_elb, l_wri)
        R_r_arm, R_r_fore = _arm_frame(r_sh, r_elb, r_wri)

        frame_dict = {
            "Hips": [hips, _rot_to_wxyz(R_hips)],
            "Spine": [hips + 0.35 * (mid_sh - hips), _rot_to_wxyz(R_torso)],
            "Spine1": [hips + 0.55 * (mid_sh - hips), _rot_to_wxyz(R_torso)],
            "Spine2": [spine2, _rot_to_wxyz(R_torso)],
            "Neck": [mid_sh, _rot_to_wxyz(R_torso)],
            "Head": [head_p, _rot_to_wxyz(R_head)],
            "LeftUpLeg": [l_hip, _rot_to_wxyz(R_l_thigh)],
            "LeftLeg": [l_knee, _rot_to_wxyz(R_l_shin)],
            "LeftFoot": [l_ank_p, _rot_to_wxyz(R_l_foot)],
            "LeftFootMod": [l_ank_p, _rot_to_wxyz(R_l_foot)],
            "LeftToe": [p[LM["l_foot_index"]], _rot_to_wxyz(R_l_foot)],
            "RightUpLeg": [r_hip, _rot_to_wxyz(R_r_thigh)],
            "RightLeg": [r_knee, _rot_to_wxyz(R_r_shin)],
            "RightFoot": [r_ank_p, _rot_to_wxyz(R_r_foot)],
            "RightFootMod": [r_ank_p, _rot_to_wxyz(R_r_foot)],
            "RightToe": [p[LM["r_foot_index"]], _rot_to_wxyz(R_r_foot)],
            "LeftShoulder": [0.5 * (mid_sh + l_sh), _rot_to_wxyz(R_torso)],
            "LeftArm": [l_sh, _rot_to_wxyz(R_l_arm)],
            "LeftForeArm": [l_elb, _rot_to_wxyz(R_l_fore)],
            "LeftHand": [l_wri, _rot_to_wxyz(R_l_fore)],
            "RightShoulder": [0.5 * (mid_sh + r_sh), _rot_to_wxyz(R_torso)],
            "RightArm": [r_sh, _rot_to_wxyz(R_r_arm)],
            "RightForeArm": [r_elb, _rot_to_wxyz(R_r_fore)],
            "RightHand": [r_wri, _rot_to_wxyz(R_r_fore)],
        }
        human_frames.append(frame_dict)

        # Draw crisp 2D skeleton overlay on center-cropped square video frame
        img = rgb_frames[i].copy()
        h, w = img.shape[:2]
        uv = lms_2d_list[i]
        for a, b in mp_edges:
            pa = (int(uv[a, 0] * w), int(uv[a, 1] * h))
            pb = (int(uv[b, 0] * w), int(uv[b, 1] * h))
            col = (40, 190, 255) if a % 2 == 1 else (255, 140, 40)
            cv2.line(img, pa, pb, col, 3, cv2.LINE_AA)
        for idx in LM.values():
            pt = (int(uv[idx, 0] * w), int(uv[idx, 1] * h))
            cv2.circle(img, pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
        # Center-crop around skater hip for crisp framing
        cx = int(np.clip(uv_arr[i, 0] * w, h // 2, max(h // 2, w - h // 2)))
        crop_s = min(h, w)
        x0 = max(0, min(w - crop_s, cx - crop_s // 2))
        y0 = max(0, (h - crop_s) // 2)
        cropped = cv2.resize(img[y0 : y0 + crop_s, x0 : x0 + crop_s], (480, 480))
        annotated_rgbs.append(cropped)

    return human_frames, annotated_rgbs, eff_fps, 1.70


def _annotate(img: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil, "RGBA")
    draw.rectangle([(0, 0), (img.shape[1], 46)], fill=(18, 24, 38, 215))
    try:
        fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except Exception:
        fb = ImageFont.load_default()
        fs = fb
    draw.text((10, 5), title, fill=(245, 248, 255, 255), font=fb)
    draw.text((10, 25), subtitle, fill=(180, 215, 250, 255), font=fs)
    return np.asarray(pil)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out-pkl", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--out-sheet", type=Path, required=True)
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--duration-sec", type=float, default=9.0)
    p.add_argument("--target-fps", type=float, default=30.0)
    p.add_argument("--glide-scale", type=float, default=1.0)
    p.add_argument(
        "--max-foot-lift",
        type=float,
        default=0.04,
        help="Max allowed ankle height above ground for 2W rolling feasibility (negative disables).",
    )
    p.add_argument(
        "--min-foot-sep",
        type=float,
        default=0.24,
        help="Min horizontal ankle separation (m) to prevent 2W wheel-to-wheel self-collision.",
    )
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = p.parse_args()

    human_frames, vid_rgbs, fps, human_h = extract_video_3d_poses(
        args.video,
        args.model,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
        target_fps=args.target_fps,
        glide_speed_scale=args.glide_scale,
        max_foot_lift=args.max_foot_lift,
        min_foot_sep=args.min_foot_sep,
    )

    gmr_params, GMR, _ = _load_gmr_modules(DEFAULT_GMR_ROOT)
    gmr_params.ROBOT_XML_DICT["gensong_2w_vid"] = DEFAULT_2W_IK_XML
    gmr_params.IK_CONFIG_DICT["bvh_lafan1"]["gensong_2w_vid"] = DEFAULT_VIDEO_CONFIG

    retarget = GMR(
        src_human="bvh_lafan1",
        tgt_robot="gensong_2w_vid",
        actual_human_height=human_h,
        solver="daqp",
        damping=5e-1,
        verbose=False,
        use_velocity_limit=False,
    )

    ik_qpos_list = []
    for f in tqdm(human_frames, desc="GMR 2W Retargeting (Video)"):
        if not ik_qpos_list:
            for _ in range(5):
                qpos = retarget.retarget(f, offset_to_ground=False)
        else:
            qpos = retarget.retarget(f, offset_to_ground=False)
        ik_qpos_list.append(qpos.copy())

    ik_qpos_arr = np.asarray(ik_qpos_list, dtype=np.float64)
    render_xml = _build_render_gs_xml(SCRIPT_DIR / "assets" / "gs_full_render.xml")
    full_model = mj.MjModel.from_xml_path(str(render_xml))
    full_qpos, wheel_omega = map_ik_qpos_to_full_gs(
        retarget.model, full_model, ik_qpos_arr, fps
    )

    args.out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_pkl, "wb") as fp:
        pickle.dump(
            {
                "video_file": str(args.video),
                "render_xml": str(render_xml),
                "fps": fps,
                "qpos_full": full_qpos,
                "root_pos": full_qpos[:, :3],
                "root_rot_wxyz": full_qpos[:, 3:7],
                "dof_pos": full_qpos[:, 7:],
                "wheel_omega": wheel_omega,
                "raw_human_frames": human_frames,
            },
            fp,
        )
    print(f"Saved video-retargeted PKL: {args.out_pkl} ({len(full_qpos)} frames @ {fps:.1f} fps)")

    # Render side-by-side Original Video (with 2D pose) vs Retargeted Gensong 2W Robot
    r_data = mj.MjData(full_model)
    renderer = mj.Renderer(full_model, height=480, width=480)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    opt.geomgroup[1] = 0
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 90.0  # Place camera at -Y looking +Y, matching video camera!
    cam.elevation = -12.0
    cam.distance = 3.1

    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(args.out_mp4), fps=fps, codec="libx264", quality=8)
    sample_idx = set(np.linspace(0, len(full_qpos) - 1, 6).round().astype(int).tolist())
    tiles = []

    for i in range(len(full_qpos)):
        r_data.qpos[:] = full_qpos[i]
        mj.mj_forward(full_model, r_data)
        cam.lookat[:] = [r_data.qpos[0], r_data.qpos[1], 0.85]
        renderer.update_scene(r_data, camera=cam, scene_option=opt)
        img_rob = _annotate(
            renderer.render(),
            "Gensong GS (2W GMR from Video)",
            f"t={i / fps:.2f}s  |  wheel_v={np.abs(wheel_omega[i]).mean()*WHEEL_RADIUS:.2f} m/s",
        )
        img_vid = _annotate(
            vid_rgbs[i],
            f"Real Skating Video ({args.video.stem})",
            f"MediaPipe Heavy 3D Pose -> GMR 2W  (t={i / fps:.2f}s)",
        )
        frame = np.concatenate([img_vid, img_rob], axis=1)
        writer.append_data(frame)
        if i in sample_idx:
            tiles.append(frame)

    writer.close()
    renderer.close()

    rows = []
    for r in range(0, len(tiles), 2):
        if r + 1 < len(tiles):
            sep = np.full((tiles[r].shape[0], 6, 3), 30, dtype=np.uint8)
            rows.append(np.concatenate([tiles[r], sep, tiles[r + 1]], axis=1))
        else:
            rows.append(tiles[r])
    hsep = np.full((6, rows[0].shape[1], 3), 30, dtype=np.uint8)
    grid = np.concatenate([x for idx, r in enumerate(rows) for x in ([hsep, r] if idx > 0 else [r])], axis=0)
    args.out_sheet.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(args.out_sheet)
    print(f"Saved video->GMR video: {args.out_mp4}")
    print(f"Saved video->GMR sheet: {args.out_sheet}")


if __name__ == "__main__":
    main()
