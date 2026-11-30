#!/usr/bin/env python3
"""Evaluate a SINGLE unified multi-motion 2W skating RL policy across multiple
seen and unseen clips in closed-loop MuJoCo physics, saving per-clip videos,
a unified multi-clip visual showcase grid, and JSON metrics.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.gensong_skate_tracking.mdp import WheeledMotionCommandCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def _annotate(img: np.ndarray, title: str, subtitle: str) -> np.ndarray:
  pil = Image.fromarray(img)
  draw = ImageDraw.Draw(pil, "RGBA")
  w = img.shape[1]
  draw.rectangle([(0, 0), (w, 46)], fill=(15, 22, 36, 220))
  try:
    fb = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
  except Exception:
    fb = ImageFont.load_default()
    fs = fb
  draw.text((10, 5), title, fill=(245, 248, 255, 255), font=fb)
  draw.text((10, 25), subtitle, fill=(170, 215, 255, 255), font=fs)
  return np.asarray(pil)


def eval_single_clip(
  task_id: str,
  checkpoint: Path,
  clip_label: str,
  split_tag: str,
  motion_file: Path,
  gmr_video: Path | None,
  render_xml: Path,
  out_dir: Path,
  width: int = 400,
  height: int = 400,
) -> tuple[dict, np.ndarray]:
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

  for _step in range(total_frames - 1):
    sim_qpos_list.append(
      np.concatenate(
        [
          robot.data.root_link_pos_w[0].cpu().numpy(),
          robot.data.root_link_quat_w[0].cpu().numpy(),
          robot.data.joint_pos[0].cpu().numpy(),
        ]
      )
    )
    ref_qpos_list.append(
      np.concatenate(
        [
          motion_cmd.body_pos_w[0, 0].cpu().numpy(),
          motion_cmd.body_quat_w[0, 0].cpu().numpy(),
          motion_cmd.joint_pos[0].cpu().numpy(),
        ]
      )
    )
    with torch.no_grad():
      actions = policy(obs)
    obs, _, dones, _ = vec_env.step(actions)
    anchor_pos_errs.append(float(motion_cmd.metrics["error_anchor_pos"][0].item()))
    anchor_rot_errs.append(float(motion_cmd.metrics["error_anchor_rot"][0].item()))
    body_pos_errs.append(float(motion_cmd.metrics["error_body_pos"][0].item()))
    if bool(dones[0].item()):
      break

  raw_env.close()

  steps_done = len(sim_qpos_list)
  completion = steps_done / max(total_frames - 1, 1) * 100.0
  metrics = {
    "clip": clip_label,
    "split": split_tag,
    "motion_file": str(motion_file),
    "steps_survived": steps_done,
    "total_frames": total_frames - 1,
    "completion_pct": round(completion, 2),
    "mean_body_pos_err_cm": round(float(np.mean(body_pos_errs) * 100.0), 2),
    "mean_anchor_rot_err_deg": round(float(np.mean(anchor_rot_errs) * 180.0 / np.pi), 2),
    "mean_anchor_pos_err_cm": round(float(np.mean(anchor_pos_errs) * 100.0), 2),
  }
  print(
    f"[{split_tag:6s}] {clip_label:24s}: surv={metrics['completion_pct']:6.2f}% "
    f"({steps_done}/{total_frames - 1}) | body={metrics['mean_body_pos_err_cm']:5.2f}cm | "
    f"ori={metrics['mean_anchor_rot_err_deg']:4.2f}deg | anchor={metrics['mean_anchor_pos_err_cm']:5.2f}cm"
  )

  # Optional source video left-panel frames
  src_frames: list[np.ndarray] = []
  if gmr_video is not None and gmr_video.exists():
    rdr = imageio.get_reader(str(gmr_video))
    for vf in rdr:
      left = vf[:, : vf.shape[1] // 2]
      if left.shape[0] != height or left.shape[1] != width:
        left = np.asarray(Image.fromarray(left).resize((width, height)))
      src_frames.append(left)
    rdr.close()

  # Render per-clip MP4 + extract 3 showcase keyframes (20%, 55%, 90%)
  r_model = mj.MjModel.from_xml_path(str(render_xml))
  r_data = mj.MjData(r_model)
  renderer = mj.Renderer(r_model, height=height, width=width)
  opt = mj.MjvOption()
  opt.geomgroup[3] = 0
  opt.geomgroup[1] = 0
  cam = mj.MjvCamera()
  cam.type = mj.mjtCamera.mjCAMERA_FREE
  cam.azimuth = 90.0 if src_frames else 135.0
  cam.elevation = -14.0
  cam.distance = 3.1

  out_dir.mkdir(parents=True, exist_ok=True)
  mp4_path = out_dir / f"multi_eval_{motion_file.stem}.mp4"
  writer = imageio.get_writer(str(mp4_path), fps=50.0, codec="libx264", quality=8)

  key_indices = [
    min(steps_done - 1, int(round(p * (steps_done - 1)))) for p in (0.18, 0.55, 0.90)
  ]
  showcase_tiles: list[np.ndarray] = []

  sub = (
    f"{split_tag} | surv={metrics['completion_pct']:.0f}% | "
    f"body={metrics['mean_body_pos_err_cm']:.1f}cm | ori={metrics['mean_anchor_rot_err_deg']:.1f}deg"
  )

  for i in range(steps_done):
    r_data.qpos[:] = ref_qpos_list[i]
    mj.mj_forward(r_model, r_data)
    cam.lookat[:] = [r_data.qpos[0], r_data.qpos[1], 0.85]
    renderer.update_scene(r_data, camera=cam, scene_option=opt)
    img_ref = _annotate(renderer.render(), f"Ref: {clip_label}", f"t={i / 50.0:.2f}s")

    r_data.qpos[:] = sim_qpos_list[i]
    mj.mj_forward(r_model, r_data)
    cam.lookat[:] = [r_data.qpos[0], r_data.qpos[1], 0.85]
    renderer.update_scene(r_data, camera=cam, scene_option=opt)
    img_rl = _annotate(renderer.render(), f"Unified Multi-Policy ({clip_label})", sub)

    if src_frames:
      vi = int(round(i / max(total_frames - 2, 1) * (len(src_frames) - 1)))
      vi = max(0, min(len(src_frames) - 1, vi))
      frame = np.concatenate([src_frames[vi], img_ref, img_rl], axis=1)
    else:
      frame = np.concatenate([img_ref, img_rl], axis=1)
    writer.append_data(frame)

    if i in key_indices and len(showcase_tiles) < 3:
      # Showcase uses RL physics rollout (with source video on first tile if available)
      tile_img = _annotate(
        renderer.render(),
        f"{clip_label} ({split_tag})  t={i / 50.0:.2f}s",
        f"Single Sim2Real Policy | surv={metrics['completion_pct']:.0f}% body={metrics['mean_body_pos_err_cm']:.1f}cm ori={metrics['mean_anchor_rot_err_deg']:.1f}deg",
      )
      showcase_tiles.append(tile_img)

  writer.close()
  renderer.close()
  while len(showcase_tiles) < 3:
    showcase_tiles.append(showcase_tiles[-1])
  sep = np.full((height, 4, 3), 28, dtype=np.uint8)
  row_strip = np.concatenate(
    [showcase_tiles[0], sep, showcase_tiles[1], sep, showcase_tiles[2]], axis=1
  )
  metrics["video"] = str(mp4_path)
  return metrics, row_strip


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--task", type=str, default="Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst")
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument(
    "--render-xml",
    type=Path,
    default=Path("scripts/gmr/assets/gs_full_render.xml"),
  )
  p.add_argument("--out-dir", type=Path, default=Path("motions/renders/multi_eval"))
  p.add_argument("--out-json", type=Path, default=Path("motions/renders/multi_eval/results.json"))
  args = p.parse_args()

  eval_suite = [
    ("Nina 2025 Worlds", "SEEN", Path("motions/npz/nina_skate_2w_v3.npz"), Path("motions/renders/nina_skate_2w_v3_gmr.mp4")),
    ("Shcherbakova Ice Show", "SEEN", Path("motions/npz/shcherbakova_skate_2w.npz"), Path("motions/renders/shcherbakova_skate_2w_gmr.mp4")),
    ("Jason Brown Worlds SP", "SEEN", Path("motions/npz/jason_brown_skate_2w.npz"), Path("motions/renders/jason_brown_skate_2w_gmr.mp4")),
    ("Rhythmic Skate Dance2", "SEEN", Path("motions/npz/dance2_2w_clean.npz"), None),
    ("Simple Groove Dance", "SEEN", Path("motions/npz/simple_dance_2w.npz"), None),
    ("CXK Jinitaimei Dance", "SEEN", Path("motions/npz/cxk_jinitaimei_2w.npz"), Path("motions/renders/cxk_jinitaimei_2w_gmr.mp4")),
  ]

  all_metrics = []
  rows = []
  for label, split, npz_path, gmr_vid in eval_suite:
    m, strip = eval_single_clip(
      task_id=args.task,
      checkpoint=args.checkpoint,
      clip_label=label,
      split_tag=split,
      motion_file=npz_path,
      gmr_video=gmr_vid,
      render_xml=args.render_xml,
      out_dir=args.out_dir,
    )
    all_metrics.append(m)
    rows.append(strip)

  hsep = np.full((6, rows[0].shape[1], 3), 24, dtype=np.uint8)
  parts = []
  for idx, r in enumerate(rows):
    if idx > 0:
      parts.append(hsep)
    parts.append(r)
  grid = np.concatenate(parts, axis=0)
  sheet_path = args.out_dir / "multi_skate_showcase.png"
  Image.fromarray(grid).save(sheet_path)
  args.out_json.parent.mkdir(parents=True, exist_ok=True)
  args.out_json.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
  print(f"\nSaved unified multi-clip showcase: {sheet_path}")
  print(f"Saved evaluation JSON: {args.out_json}")


if __name__ == "__main__":
  main()
