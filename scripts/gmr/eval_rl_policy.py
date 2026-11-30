#!/usr/bin/env python3
"""Evaluate a trained Gensong 2W skating/imitation RL policy in closed-loop physics
and render a side-by-side comparison video + keyframe contact sheet:
  Left:  GMR Reference Target Motion (kinematic)
  Right: Trained 2W RL Policy Rollout (full MuJoCo physics)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.gensong_skate_tracking.mdp import WheeledMotionCommandCfg


def _annotate(img: np.ndarray, title: str, subtitle: str) -> np.ndarray:
  pil = Image.fromarray(img)
  draw = ImageDraw.Draw(pil, "RGBA")
  w = img.shape[1]
  draw.rectangle([(0, 0), (w, 48)], fill=(18, 24, 38, 215))
  try:
    fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
  except Exception:
    fb = ImageFont.load_default()
    fs = fb
  draw.text((12, 6), title, fill=(245, 248, 255, 255), font=fb)
  draw.text((12, 27), subtitle, fill=(180, 215, 250, 255), font=fs)
  return np.asarray(pil)


def evaluate_and_render(
  task_id: str,
  checkpoint: Path,
  motion_file: Path,
  render_xml: Path,
  out_mp4: Path,
  out_sheet: Path,
  gmr_video: Path | None = None,
  width: int = 480,
  height: int = 480,
  sheet_frames: int = 6,
) -> dict[str, float]:
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  cmd_cfg = env_cfg.commands["motion"]
  assert isinstance(cmd_cfg, WheeledMotionCommandCfg)
  cmd_cfg.motion_file = str(motion_file)

  rl_cfg = load_rl_cfg(task_id)
  runner_cls = load_runner_cls(task_id)

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
  runner = runner_cls(vec_env, asdict(rl_cfg), log_dir=None, device=device)
  runner.load(str(checkpoint), map_location=device)
  policy = runner.get_inference_policy(device=device)

  motion_cmd = raw_env.command_manager.get_term("motion")
  total_frames = int(motion_cmd.motion.time_step_total)
  robot = raw_env.scene["robot"]

  obs = vec_env.get_observations()
  sim_qpos_list = []
  ref_qpos_list = []
  anchor_pos_errs = []
  anchor_rot_errs = []
  body_pos_errs = []
  terminated_at = None

  for step in range(total_frames - 1):
    # Record current sim state and kinematic reference state
    sim_root_pos = robot.data.root_link_pos_w[0].cpu().numpy()
    sim_root_quat = robot.data.root_link_quat_w[0].cpu().numpy()
    sim_jpos = robot.data.joint_pos[0].cpu().numpy()
    sim_qpos_list.append(np.concatenate([sim_root_pos, sim_root_quat, sim_jpos]))

    ref_root_pos = motion_cmd.body_pos_w[0, 0].cpu().numpy()
    ref_root_quat = motion_cmd.body_quat_w[0, 0].cpu().numpy()
    ref_jpos = motion_cmd.joint_pos[0].cpu().numpy()
    ref_qpos_list.append(np.concatenate([ref_root_pos, ref_root_quat, ref_jpos]))

    with torch.no_grad():
      actions = policy(obs)
    obs, _, dones, _ = vec_env.step(actions)

    anchor_pos_errs.append(float(motion_cmd.metrics["error_anchor_pos"][0].item()))
    anchor_rot_errs.append(float(motion_cmd.metrics["error_anchor_rot"][0].item()))
    body_pos_errs.append(float(motion_cmd.metrics["error_body_pos"][0].item()))

    if bool(dones[0].item()):
      terminated_at = step + 1
      break

  raw_env.close()

  steps_done = len(sim_qpos_list)
  completion = steps_done / max(total_frames - 1, 1)
  metrics = {
    "steps_survived": float(steps_done),
    "total_frames": float(total_frames - 1),
    "completion_pct": float(completion * 100.0),
    "mean_anchor_pos_err_cm": float(np.mean(anchor_pos_errs) * 100.0),
    "mean_anchor_rot_err_deg": float(np.mean(anchor_rot_errs) * 180.0 / np.pi),
    "mean_body_pos_err_cm": float(np.mean(body_pos_errs) * 100.0),
  }
  print("\n=== Closed-Loop 2W Physics Evaluation ===")
  for k, v in metrics.items():
    print(f"  {k:28s}: {v:.2f}")
  if terminated_at is not None:
    print(f"  Terminated early at step {terminated_at}/{total_frames - 1}")

  # Optionally load left-half source skating video frames for 3-panel comparison.
  src_vid_frames: list[np.ndarray] = []
  if gmr_video is not None and gmr_video.exists():
    reader = imageio.get_reader(str(gmr_video))
    for vframe in reader:
      # Left half is the 480x480 annotated real video from video_to_gensong_2w.py
      left = vframe[:, : vframe.shape[1] // 2]
      if left.shape[0] != height or left.shape[1] != width:
        left = np.asarray(Image.fromarray(left).resize((width, height)))
      src_vid_frames.append(left)
    reader.close()

  # Render side-by-side (or 3-panel) Video | Reference | RL Policy Rollout in MuJoCo EGL
  r_model = mj.MjModel.from_xml_path(str(render_xml))
  r_data = mj.MjData(r_model)
  renderer = mj.Renderer(r_model, height=height, width=width)
  opt = mj.MjvOption()
  opt.geomgroup[3] = 0
  opt.geomgroup[1] = 0

  cam = mj.MjvCamera()
  cam.type = mj.mjtCamera.mjCAMERA_FREE
  cam.azimuth = 90.0 if src_vid_frames else 135.0
  cam.elevation = -14.0
  cam.distance = 3.1

  out_mp4.parent.mkdir(parents=True, exist_ok=True)
  writer = imageio.get_writer(str(out_mp4), fps=50.0, codec="libx264", quality=8)
  sample_idx = set(np.linspace(0, steps_done - 1, min(sheet_frames, steps_done)).round().astype(int).tolist())
  tiles = []

  sub_rl = (
    f"surv={metrics['completion_pct']:.0f}%  "
    f"body_err={metrics['mean_body_pos_err_cm']:.1f}cm  "
    f"ori={metrics['mean_anchor_rot_err_deg']:.1f}deg"
  )

  for i in range(steps_done):
    # Reference frame
    r_data.qpos[:] = ref_qpos_list[i]
    mj.mj_forward(r_model, r_data)
    cam.lookat[:] = [r_data.qpos[0], r_data.qpos[1], 0.85]
    renderer.update_scene(r_data, camera=cam, scene_option=opt)
    img_ref = _annotate(
      renderer.render(),
      "GMR Kinematic Reference (2W)",
      f"t={i / 50.0:.2f}s  ({motion_file.stem})",
    )

    # RL Policy physics frame
    r_data.qpos[:] = sim_qpos_list[i]
    mj.mj_forward(r_model, r_data)
    cam.lookat[:] = [r_data.qpos[0], r_data.qpos[1], 0.85]
    renderer.update_scene(r_data, camera=cam, scene_option=opt)
    img_rl = _annotate(
      renderer.render(),
      "Trained 2W RL Policy (MuJoCo Physics)",
      sub_rl,
    )

    if src_vid_frames:
      v_idx = int(
        round(i / max(total_frames - 2, 1) * (len(src_vid_frames) - 1))
      )
      v_idx = max(0, min(len(src_vid_frames) - 1, v_idx))
      frame = np.concatenate([src_vid_frames[v_idx], img_ref, img_rl], axis=1)
    else:
      frame = np.concatenate([img_ref, img_rl], axis=1)
    writer.append_data(frame)
    if i in sample_idx:
      tiles.append(frame)

  writer.close()
  renderer.close()

  if tiles:
    cols = 1 if src_vid_frames else 2
    rows = []
    for r in range(0, len(tiles), cols):
      if cols == 2 and r + 1 < len(tiles):
        sep = np.full((tiles[r].shape[0], 6, 3), 30, dtype=np.uint8)
        rows.append(np.concatenate([tiles[r], sep, tiles[r + 1]], axis=1))
      else:
        rows.append(tiles[r])
    hsep = np.full((6, rows[0].shape[1], 3), 30, dtype=np.uint8)
    parts = []
    for idx, row in enumerate(rows):
      if idx > 0:
        parts.append(hsep)
      parts.append(row)
    grid = np.concatenate(parts, axis=0)
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_sheet)
    print(f"Saved eval video: {out_mp4}")
    print(f"Saved eval sheet: {out_sheet}")

  return metrics


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--task", type=str, default="Mjlab-Tracking-Skate-Gensong-2W")
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--motion-file", type=Path, required=True)
  p.add_argument(
    "--render-xml",
    type=Path,
    default=Path("scripts/gmr/assets/gs_full_render.xml"),
  )
  p.add_argument("--out-mp4", type=Path, required=True)
  p.add_argument("--out-sheet", type=Path, required=True)
  p.add_argument("--gmr-video", type=Path, default=None)
  p.add_argument("--sheet-frames", type=int, default=6)
  args = p.parse_args()
  evaluate_and_render(
    task_id=args.task,
    checkpoint=args.checkpoint,
    motion_file=args.motion_file,
    render_xml=args.render_xml,
    out_mp4=args.out_mp4,
    out_sheet=args.out_sheet,
    gmr_video=args.gmr_video,
    sheet_frames=args.sheet_frames,
  )


if __name__ == "__main__":
  main()
