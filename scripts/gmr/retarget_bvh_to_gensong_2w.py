#!/usr/bin/env python3
"""Retarget LAFAN1 BVH motions to Gensong GS (2W mode) using GMR.

Supports:
  - Fixed 2W config (gs_2w_ik.xml + bvh_lafan1_to_gensong_2w.json)
  - Optional legacy config comparison (from daydayup202/gensong_gmr)

Outputs:
  - Retargeted full 27-DoF gs.xml qpos/qvel + human mocap frames in .npz/.pkl
  - Quantitative pose tracking metrics (pelvis, torso, feet/wheels, hands, knees)
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_GMR_ROOT = Path.home() / "motion_pipeline" / "GMR"
CANONICAL_GS_XML = (
    REPO_ROOT
    / "src"
    / "mjlab"
    / "asset_zoo"
    / "robots"
    / "gensong_gs"
    / "xmls"
    / "gs.xml"
)
DEFAULT_2W_IK_XML = SCRIPT_DIR / "assets" / "gs_2w_ik.xml"
DEFAULT_2W_CONFIG = SCRIPT_DIR / "configs" / "bvh_lafan1_to_gensong_2w.json"
WHEEL_RADIUS = 0.107


def _load_gmr_modules(gmr_root: Path):
    import types

    pkg_dir = gmr_root / "general_motion_retargeting"
    if str(gmr_root) not in sys.path:
        sys.path.insert(0, str(gmr_root))
    # Avoid eager `import torch` from general_motion_retargeting/__init__.py
    # when running CPU-only BVH retargeting.
    if "general_motion_retargeting" not in sys.modules:
        pkg = types.ModuleType("general_motion_retargeting")
        pkg.__path__ = [str(pkg_dir)]
        pkg.__file__ = str(pkg_dir / "__init__.py")
        sys.modules["general_motion_retargeting"] = pkg

    import general_motion_retargeting.params as gmr_params
    from general_motion_retargeting.motion_retarget import GeneralMotionRetargeting
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    return gmr_params, GeneralMotionRetargeting, load_bvh_file


def _build_render_gs_xml(dst_xml: Path) -> Path:
    """Create a full 27-DoF gs.xml copy with floor/lights for rendering/legacy."""
    import os
    import xml.etree.ElementTree as ET

    tree = ET.parse(CANONICAL_GS_XML)
    root = tree.getroot()
    compiler = root.find("compiler")
    assert compiler is not None
    meshes_abs = (CANONICAL_GS_XML.parent / "meshes").resolve()
    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    rel_meshdir = os.path.relpath(meshes_abs, dst_xml.parent.resolve())
    compiler.set("meshdir", rel_meshdir.replace("\\", "/") + "/")

    asset = root.find("asset")
    if asset is not None and asset.find("texture[@name='grid_tex']") is None:
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "grid_tex",
                "type": "2d",
                "builtin": "checker",
                "rgb1": "0.93 0.95 0.98",
                "rgb2": "0.82 0.86 0.91",
                "width": "512",
                "height": "512",
            },
        )
        ET.SubElement(
            asset,
            "material",
            {
                "name": "floor_mat",
                "texture": "grid_tex",
                "texrepeat": "20 20",
                "reflectance": "0.0",
            },
        )
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "sky_tex",
                "type": "skybox",
                "builtin": "gradient",
                "rgb1": "0.95 0.97 1.0",
                "rgb2": "0.75 0.83 0.92",
                "width": "256",
                "height": "256",
            },
        )
    worldbody = root.find("worldbody")
    assert worldbody is not None
    worldbody.insert(
        0,
        ET.Element(
            "geom",
            {
                "name": "floor",
                "type": "plane",
                "size": "40 40 0.1",
                "material": "floor_mat",
                "contype": "0",
                "conaffinity": "0",
            },
        ),
    )
    worldbody.insert(
        0,
        ET.Element(
            "light",
            {
                "name": "top_light",
                "pos": "0 0 4.5",
                "dir": "0 0 -1",
                "diffuse": "0.85 0.85 0.85",
                "specular": "0.25 0.25 0.25",
                "directional": "true",
                "castshadow": "false",
            },
        ),
    )
    if root.find("visual") is None:
        vis = ET.SubElement(root, "visual")
        ET.SubElement(vis, "global", {"offwidth": "1280", "offheight": "960"})
        ET.SubElement(vis, "quality", {"shadowsize": "2048"})

    ET.indent(tree, space="  ")
    tree.write(dst_xml, encoding="utf-8", xml_declaration=False)
    return dst_xml


def map_ik_qpos_to_full_gs(
    ik_model: mj.MjModel,
    full_model: mj.MjModel,
    ik_qpos_seq: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map solved IK qpos sequence to full 27-DoF gs.xml qpos + wheel rolling."""
    n_frames = ik_qpos_seq.shape[0]
    full_qpos = np.zeros((n_frames, full_model.nq), dtype=np.float64)
    full_qpos[:, :7] = ik_qpos_seq[:, :7]

    # Map matching hinge joints by name.
    ik_jname_to_qadr = {}
    for j in range(1, ik_model.njnt):
        jname = mj.mj_id2name(ik_model, mj.mjtObj.mjOBJ_JOINT, j)
        ik_jname_to_qadr[jname] = ik_model.jnt_qposadr[j]

    for j in range(1, full_model.njnt):
        jname = mj.mj_id2name(full_model, mj.mjtObj.mjOBJ_JOINT, j)
        if jname in ik_jname_to_qadr:
            full_qpos[:, full_model.jnt_qposadr[j]] = ik_qpos_seq[
                :, ik_jname_to_qadr[jname]
            ]

    # Align wheel_1 bottom to ground z = 0 smoothly using global minimum / per-frame clamp.
    data = mj.MjData(full_model)
    lw_bid = mj.mj_name2id(full_model, mj.mjtObj.mjOBJ_BODY, "left_wheel_1")
    rw_bid = mj.mj_name2id(full_model, mj.mjtObj.mjOBJ_BODY, "right_wheel_1")

    lw_pos = np.zeros((n_frames, 3))
    rw_pos = np.zeros((n_frames, 3))
    lw_fwd = np.zeros((n_frames, 3))
    rw_fwd = np.zeros((n_frames, 3))
    min_z = np.zeros(n_frames)

    for i in range(n_frames):
        data.qpos[:] = full_qpos[i]
        mj.mj_forward(full_model, data)
        lw_pos[i] = data.xpos[lw_bid]
        rw_pos[i] = data.xpos[rw_bid]
        # Wheel body +X is forward rolling direction (axis is +/-Y).
        lw_fwd[i] = data.xmat[lw_bid].reshape(3, 3)[:, 0]
        rw_fwd[i] = data.xmat[rw_bid].reshape(3, 3)[:, 0]
        min_z[i] = min(lw_pos[i, 2], rw_pos[i, 2]) - WHEEL_RADIUS

    # Shift global z so 5th percentile ground contact sits cleanly on z=0,
    # and gently lift any frames where wheels penetrate z < 0.
    base_shift = np.percentile(min_z, 5)
    full_qpos[:, 2] -= base_shift
    min_z -= base_shift
    pen = np.minimum(min_z, 0.0)
    full_qpos[:, 2] -= pen
    lw_pos[:, 2] -= base_shift + pen
    rw_pos[:, 2] -= base_shift + pen

    # Compute kinematically consistent wheel_1 rolling velocity & visual angle.
    dt = 1.0 / fps
    lw_vel = np.gradient(lw_pos, dt, axis=0)
    rw_vel = np.gradient(rw_pos, dt, axis=0)
    # In gs.xml: left_wheel_1 axis = (0, +1, 0), right_wheel_1 axis = (0, -1, 0).
    # Positive +Y rotation rolls forward (+X) on ground (v = omega x r_bottom, r_bottom = (0,0,-R) -> omega_y * (-R) ? wait: (0,w,0)x(0,0,-R) = (-wR, 0, 0) for contact -> body moves +wR!).
    # Indeed: right-hand rule around +Y moves top of wheel toward +X => forward roll!
    lw_omega = np.einsum("ij,ij->i", lw_vel, lw_fwd) / WHEEL_RADIUS
    rw_omega = -np.einsum("ij,ij->i", rw_vel, rw_fwd) / WHEEL_RADIUS

    lw_jid = mj.mj_name2id(full_model, mj.mjtObj.mjOBJ_JOINT, "joint_left_wheel_1")
    rw_jid = mj.mj_name2id(full_model, mj.mjtObj.mjOBJ_JOINT, "joint_right_wheel_1")
    full_qpos[:, full_model.jnt_qposadr[lw_jid]] = np.cumsum(lw_omega * dt)
    full_qpos[:, full_model.jnt_qposadr[rw_jid]] = np.cumsum(rw_omega * dt)

    wheel_omega = np.stack([lw_omega, rw_omega], axis=-1)
    return full_qpos, wheel_omega


def evaluate_retargeting(
    full_model: mj.MjModel,
    full_qpos: np.ndarray,
    scaled_human_frames: list[dict],
) -> dict[str, float]:
    """Compute interpretable retargeting accuracy metrics (in meters & degrees)."""
    data = mj.MjData(full_model)
    pairs = [
        ("waist2", "Hips"),
        ("body", "Spine2"),
        ("left_wheel_1", "LeftFootMod"),
        ("right_wheel_1", "RightFootMod"),
        ("left_leg_4", "LeftLeg"),
        ("right_leg_4", "RightLeg"),
        ("left_arm_4", "LeftForeArm"),
        ("right_arm_4", "RightForeArm"),
        ("left_arm_5", "LeftHand"),
        ("right_arm_5", "RightHand"),
    ]
    pos_errs = {k: [] for k, _ in pairs}
    body_ori_errs_deg = []
    pelvis_ori_errs_deg = []
    wheel_min_z = []

    b_ids = {rb: mj.mj_name2id(full_model, mj.mjtObj.mjOBJ_BODY, rb) for rb, _ in pairs}
    lw_id = b_ids["left_wheel_1"]
    rw_id = b_ids["right_wheel_1"]

    # Compute robot-to-human global z offset for fair shape comparison.
    # (Both are grounded around z=0, measure relative-to-pelvis errors too!)
    rel_errs = {k: [] for k, _ in pairs if k != "waist2"}

    for i, hframe in enumerate(scaled_human_frames):
        data.qpos[:] = full_qpos[i]
        mj.mj_forward(full_model, data)
        wheel_min_z.append(min(data.xpos[lw_id][2], data.xpos[rw_id][2]) - WHEEL_RADIUS)

        r_pelvis = data.xpos[b_ids["waist2"]]
        h_pelvis = hframe["Hips"][0]

        for rb, hb in pairs:
            if hb not in hframe:
                continue
            rpos = data.xpos[b_ids[rb]]
            if rb in ("left_arm_5", "right_arm_5"):
                # Evaluate virtual hand tip at -0.125 m along local Z
                rpos = rpos + data.xmat[b_ids[rb]].reshape(3, 3) @ np.array([0, 0, -0.125])
            hpos = hframe[hb][0]
            pos_errs[rb].append(float(np.linalg.norm(rpos - hpos)))
            if rb != "waist2":
                rel_errs[rb].append(float(np.linalg.norm((rpos - r_pelvis) - (hpos - h_pelvis))))

        # Torso & pelvis orientation error against offset human target
        for rb, hb, bucket in [
            ("body", "Spine2", body_ori_errs_deg),
            ("waist2", "Hips", pelvis_ori_errs_deg),
        ]:
            if hb not in hframe:
                continue
            rq = data.xquat[b_ids[rb]]  # wxyz
            hq = hframe[hb][1]  # wxyz (already offset by GMR!)
            rr = R.from_quat(rq, scalar_first=True)
            hr = R.from_quat(hq, scalar_first=True)
            ang = (rr.inv() * hr).magnitude() * 180.0 / np.pi
            bucket.append(float(ang))

    metrics = {}
    for k, vals in rel_errs.items():
        if vals:
            metrics[f"rel_pos_err_{k}_cm"] = float(np.mean(vals) * 100.0)
    metrics["torso_ori_err_deg"] = float(np.mean(body_ori_errs_deg))
    metrics["pelvis_ori_err_deg"] = float(np.mean(pelvis_ori_errs_deg))
    metrics["wheel_min_z_cm"] = float(np.min(wheel_min_z) * 100.0)
    metrics["wheel_p05_z_cm"] = float(np.percentile(wheel_min_z, 5) * 100.0)
    return metrics


def retarget_clip(
    bvh_path: Path,
    out_path: Path,
    ik_config_path: Path,
    ik_xml_path: Path,
    start_frame: int = 0,
    num_frames: int = 300,
    stride: int = 1,
    gmr_root: Path = DEFAULT_GMR_ROOT,
    robot_key: str = "gensong_2w",
    verbose: bool = False,
) -> dict:
    gmr_params, GMR, load_bvh_file = _load_gmr_modules(gmr_root)

    # Register dynamic custom robot entry in GMR params in-memory.
    gmr_params.ROBOT_XML_DICT[robot_key] = ik_xml_path
    gmr_params.IK_CONFIG_DICT["bvh_lafan1"][robot_key] = ik_config_path

    frames_all, human_height = load_bvh_file(str(bvh_path), format="lafan1")
    end_frame = min(len(frames_all), start_frame + num_frames * stride)
    frames = frames_all[start_frame:end_frame:stride]
    fps = 30.0 / stride

    retarget = GMR(
        src_human="bvh_lafan1",
        tgt_robot=robot_key,
        actual_human_height=human_height,
        solver="daqp",
        damping=5e-1,
        verbose=verbose,
        use_velocity_limit=False,
    )

    # Initialize configuration near upright 2W standing pose at frame 0 target.
    ik_qpos_list = []
    scaled_human_list = []
    raw_human_list = []

    for f in tqdm(frames, desc=f"Retargeting {bvh_path.name} ({robot_key})"):
        # Warm-start extra iterations on frame 0 so initial pose snaps cleanly.
        if len(ik_qpos_list) == 0:
            for _ in range(5):
                qpos = retarget.retarget(f, offset_to_ground=False)
        else:
            qpos = retarget.retarget(f, offset_to_ground=False)
        ik_qpos_list.append(qpos.copy())
        scaled_human_list.append(
            {k: [v[0].copy(), v[1].copy()] for k, v in retarget.scaled_human_data.items()}
        )
        raw_human_list.append({k: [np.asarray(v[0]).copy(), np.asarray(v[1]).copy()] for k, v in f.items()})

    ik_qpos_arr = np.asarray(ik_qpos_list, dtype=np.float64)

    render_xml = _build_render_gs_xml(SCRIPT_DIR / "assets" / "gs_full_render.xml")
    full_model = mj.MjModel.from_xml_path(str(render_xml))
    full_qpos, wheel_omega = map_ik_qpos_to_full_gs(
        retarget.model, full_model, ik_qpos_arr, fps
    )
    metrics = evaluate_retargeting(full_model, full_qpos, scaled_human_list)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "bvh_file": str(bvh_path),
        "ik_config": str(ik_config_path),
        "ik_xml": str(ik_xml_path),
        "render_xml": str(render_xml),
        "fps": fps,
        "start_frame": start_frame,
        "stride": stride,
        "qpos_full": full_qpos,
        "root_pos": full_qpos[:, :3],
        "root_rot_wxyz": full_qpos[:, 3:7],
        "dof_pos": full_qpos[:, 7:],
        "wheel_omega": wheel_omega,
        "raw_human_frames": raw_human_list,
        "scaled_human_frames": scaled_human_list,
        "metrics": metrics,
    }
    with open(out_path, "wb") as fp:
        pickle.dump(payload, fp)
    print(f"\nSaved retargeted clip: {out_path} ({len(full_qpos)} frames @ {fps:.1f} fps)")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k:32s}: {v:.2f}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bvh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ik-config", type=Path, default=DEFAULT_2W_CONFIG)
    parser.add_argument("--ik-xml", type=Path, default=DEFAULT_2W_IK_XML)
    parser.add_argument("--start-frame", type=int, default=120)
    parser.add_argument("--num-frames", type=int, default=240)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--gmr-root", type=Path, default=DEFAULT_GMR_ROOT)
    parser.add_argument("--robot-key", type=str, default="gensong_2w")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    retarget_clip(
        bvh_path=args.bvh,
        out_path=args.out,
        ik_config_path=args.ik_config,
        ik_xml_path=args.ik_xml,
        start_frame=args.start_frame,
        num_frames=args.num_frames,
        stride=args.stride,
        gmr_root=args.gmr_root,
        robot_key=args.robot_key,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
