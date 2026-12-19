#!/usr/bin/env python3
"""Render offscreen MuJoCo comparison GIFs from archived Unit00 P5/P6 traces.

Uses ONLY archived native MuJoCo (NoSlip=1, replay_max=0.0) trajectories under
``docs/benchmarks/unit00_p5/`` and ``docs/benchmarks/unit00_p6/`` — no
re-simulation or synthetic data.

Outputs (in ``docs/benchmarks/unit00_gifs/`` by default):
  1. ``official_ee_wbc_vs_rl.gif`` (+ keyframe PNG):
     kuavo-ros2 official 4-stage EE test (HOLD -> P2P -> SINE z/x/y -> COMBO 3D),
     side-by-side Real MPC+WBC (tuned ArmOnly) vs Zero-Shot IK + 100 Hz RL.
  2. ``p5_6dof_wholebody_pd_wbc_rl.gif`` (+ keyframe PNG):
     P5 18 s 6-DoF whole-body benchmark (static -> single_arm -> dual_wholebody
     -> heldout_dynamic), 3-column IK+PD | Tuned MPC+WBC | IK+100 Hz RL.
  3. ``p6_mobile_wbc_vs_rl.gif`` (+ keyframe PNG):
     P6 20 s mobile-base whole-body coordination (base_still -> straight_braking
     -> yaw_turn -> mobile_heldout), side-by-side Mobile MPC+WBC (BaseArm) vs
     P6 Mobile 100 Hz RL (with live brake-reversal P4 zero-shot callout).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure headless GPU EGL rendering works without an X display.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from scripts.gensong_unit00_bare_flange.p5_cartesian.evaluate import (
  fk_flanges,
  pose_errors,
  read_trace,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.official_ee_protocol import (
  build_official_stream,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  DT as P5_DT,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  WINDOWS as P5_WINDOWS,
)
from scripts.gensong_unit00_bare_flange.p5_cartesian.protocol import (
  plant as p5_plant,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import (
  DT as P6_DT,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import (
  SUB_WINDOWS as P6_SUB_WINDOWS,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import (
  WINDOWS as P6_WINDOWS,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import (
  plant as p6_plant,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import FLANGES, SCENE_XML
from mjlab.tasks.gensong_unit00_tracking.wheel_controller import (
  world_to_body_planar_vel_np,
)

# Dark-slate HUD palette inspired by kuavo-ros2 acceptance GIFs.
BG_CANVAS = (16, 20, 28)
BG_BANNER = (22, 28, 40)
BG_PANEL = (18, 24, 35)
BG_TRACK = (30, 39, 54)
BORDER_CLR = (56, 72, 98)
TEXT_PRI = (242, 246, 255)
TEXT_SEC = (166, 184, 210)
TEXT_MUTED = (122, 140, 168)

# Controller accent colors (RGB 0..255 for HUD, RGBA 0..1 for 3D scene).
CLR_PD = (244, 96, 96)
CLR_WBC = (255, 162, 58)
CLR_RL = (46, 224, 245)
CLR_TGT = (52, 232, 132)
CLR_WARN = (255, 92, 108)

RGBA_PD = np.array([0.96, 0.34, 0.34, 0.96], dtype=np.float32)
RGBA_WBC = np.array([1.00, 0.62, 0.16, 0.96], dtype=np.float32)
RGBA_RL = np.array([0.14, 0.88, 1.00, 0.96], dtype=np.float32)
RGBA_TGT_SPHERE = np.array([0.14, 0.96, 0.44, 0.46], dtype=np.float32)
RGBA_TGT_TRAIL = np.array([0.18, 0.95, 0.48, 0.72], dtype=np.float32)
RGBA_ERR_LINE = np.array([1.00, 0.20, 0.26, 0.96], dtype=np.float32)

IDENTITY_FLAT = np.eye(3, dtype=np.float64).reshape(9)


@dataclass(frozen=True)
class FontBundle:
  title: ImageFont.FreeTypeFont | ImageFont.ImageFont
  subtitle: ImageFont.FreeTypeFont | ImageFont.ImageFont
  hdr: ImageFont.FreeTypeFont | ImageFont.ImageFont
  label: ImageFont.FreeTypeFont | ImageFont.ImageFont
  label_sm: ImageFont.FreeTypeFont | ImageFont.ImageFont
  cjk_b_sm: ImageFont.FreeTypeFont | ImageFont.ImageFont
  cjk_xs: ImageFont.FreeTypeFont | ImageFont.ImageFont
  mono: ImageFont.FreeTypeFont | ImageFont.ImageFont
  mono_b: ImageFont.FreeTypeFont | ImageFont.ImageFont
  mono_sm: ImageFont.FreeTypeFont | ImageFont.ImageFont


def _load_fonts() -> FontBundle:
  """Load crisp Simplified Chinese (Noto Sans CJK SC) + DejaVu Sans Mono fonts."""

  def _try_font(paths: list[tuple[str, int]], size: int):
    for path, index in paths:
      if os.path.isfile(path):
        try:
          return ImageFont.truetype(path, size, index=index)
        except OSError:
          continue
    return ImageFont.load_default()

  cjk_bold = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
  ]
  cjk_reg = [
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 2),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
  ]
  mono_reg = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
  ]
  mono_bold = [
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 2),
  ]
  return FontBundle(
    title=_try_font(cjk_bold, 18),
    subtitle=_try_font(cjk_reg, 12),
    hdr=_try_font(cjk_bold, 14),
    label=_try_font(cjk_bold, 13),
    label_sm=_try_font(cjk_reg, 12),
    cjk_b_sm=_try_font(cjk_bold, 12),
    cjk_xs=_try_font(cjk_reg, 11),
    mono=_try_font(mono_reg, 12),
    mono_b=_try_font(mono_bold, 13),
    mono_sm=_try_font(mono_reg, 11),
  )


def _configure_visuals(model: mj.MjModel) -> None:
  """Apply bright, clean lighting matching kuavo-ros2 acceptance renders."""
  model.vis.headlight.diffuse[:] = [0.80, 0.80, 0.80]
  model.vis.headlight.ambient[:] = [0.44, 0.44, 0.44]
  model.vis.headlight.specular[:] = [0.16, 0.16, 0.16]


def _add_sphere(
  scene: mj.MjvScene, pos: np.ndarray, radius: float, rgba: np.ndarray
) -> None:
  if scene.ngeom >= scene.maxgeom:
    return
  g = scene.geoms[scene.ngeom]
  mj.mjv_initGeom(
    g,
    mj.mjtGeom.mjGEOM_SPHERE,
    np.array([radius, 0.0, 0.0], dtype=np.float64),
    np.asarray(pos, dtype=np.float64),
    IDENTITY_FLAT,
    np.asarray(rgba, dtype=np.float32),
  )
  g.category = mj.mjtCatBit.mjCAT_DECOR
  scene.ngeom += 1


def _add_capsule(
  scene: mj.MjvScene,
  p0: np.ndarray,
  p1: np.ndarray,
  radius: float,
  rgba: np.ndarray,
) -> None:
  if scene.ngeom >= scene.maxgeom:
    return
  p0_f = np.asarray(p0, dtype=np.float64)
  p1_f = np.asarray(p1, dtype=np.float64)
  if float(np.linalg.norm(p1_f - p0_f)) < 1e-5:
    return
  g = scene.geoms[scene.ngeom]
  mj.mjv_initGeom(
    g,
    mj.mjtGeom.mjGEOM_CAPSULE,
    np.zeros(3, dtype=np.float64),
    np.zeros(3, dtype=np.float64),
    IDENTITY_FLAT,
    np.asarray(rgba, dtype=np.float32),
  )
  mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, float(radius), p0_f, p1_f)
  g.category = mj.mjtCatBit.mjCAT_DECOR
  scene.ngeom += 1


def _add_triad(
  scene: mj.MjvScene,
  pos: np.ndarray,
  rot: np.ndarray,
  axis_len: float,
  radius: float,
  alpha: float,
) -> None:
  """Draw an RGB coordinate triad (X=red, Y=green, Z=blue) at ``(pos, rot)``."""
  colors = (
    np.array([1.0, 0.28, 0.28, alpha], dtype=np.float32),
    np.array([0.24, 0.96, 0.42, alpha], dtype=np.float32),
    np.array([0.28, 0.62, 1.00, alpha], dtype=np.float32),
  )
  for axis_i in range(3):
    end = pos + rot[:, axis_i] * axis_len
    _add_capsule(scene, pos, end, radius, colors[axis_i])


def _add_trail(
  scene: mj.MjvScene,
  pts: np.ndarray,
  radius: float,
  base_rgba: np.ndarray,
  min_alpha: float = 0.18,
) -> None:
  """Draw a fading 3D polyline trail from oldest to newest point."""
  m = len(pts)
  if m < 2:
    return
  max_alpha = float(base_rgba[3])
  for i in range(m - 1):
    frac = (i + 1) / (m - 1)
    rgba = base_rgba.copy()
    rgba[3] = min_alpha + (max_alpha - min_alpha) * frac
    _add_capsule(scene, pts[i], pts[i + 1], radius, rgba)


def _add_flange_markers(
  scene: mj.MjvScene,
  tgt_pos: np.ndarray,
  tgt_rot: np.ndarray,
  act_pos: np.ndarray,
  act_rot: np.ndarray,
  tgt_trails: tuple[np.ndarray, np.ndarray],
  act_trails: tuple[np.ndarray, np.ndarray],
  act_rgba: np.ndarray,
  *,
  sphere_r: float = 0.022,
  triad_len: float = 0.072,
) -> None:
  """Overlay dual-flange target/actual spheres, triads, trails & error tether."""
  for side in range(2):
    _add_trail(scene, tgt_trails[side], 0.0032, RGBA_TGT_TRAIL, min_alpha=0.18)
    _add_trail(scene, act_trails[side], 0.0038, act_rgba, min_alpha=0.25)

    # Target translucent green sphere + coordinate triad
    _add_sphere(scene, tgt_pos[side], sphere_r, RGBA_TGT_SPHERE)
    _add_triad(scene, tgt_pos[side], tgt_rot[side], triad_len, 0.0030, 0.78)

    # Actual controller-colored core + coordinate triad
    _add_sphere(scene, act_pos[side], sphere_r * 0.48, act_rgba)
    _add_triad(scene, act_pos[side], act_rot[side], triad_len * 0.75, 0.0024, 0.96)

    # Instantaneous error connector when separation >= 2.5 mm
    err_m = float(np.linalg.norm(act_pos[side] - tgt_pos[side]))
    if err_m >= 0.0025:
      _add_capsule(scene, act_pos[side], tgt_pos[side], 0.0052, RGBA_ERR_LINE)


def _add_base_ground_overlay(
  scene: mj.MjvScene,
  ref_xy_full: np.ndarray,
  act_xy_hist: np.ndarray,
  ref_pose_now: np.ndarray,
  act_rgba: np.ndarray,
) -> None:
  """Draw reference base path (green) and traveled actual path on floor."""
  z_ref = 0.015
  z_act = 0.020
  ref_pts = np.column_stack((ref_xy_full, np.full(len(ref_xy_full), z_ref)))
  ref_rgba = np.array([0.16, 0.90, 0.48, 0.55], dtype=np.float32)
  for i in range(len(ref_pts) - 1):
    _add_capsule(scene, ref_pts[i], ref_pts[i + 1], 0.007, ref_rgba)

  if len(act_xy_hist) >= 2:
    act_pts = np.column_stack((act_xy_hist, np.full(len(act_xy_hist), z_act)))
    _add_trail(scene, act_pts, 0.009, act_rgba, min_alpha=0.35)

  # Reference heading arrow on the floor at current reference base pose
  rx, ry, ryaw = float(ref_pose_now[0]), float(ref_pose_now[1]), float(ref_pose_now[2])
  p0 = np.array([rx, ry, 0.025], dtype=np.float64)
  p1 = np.array(
    [rx + 0.28 * math.cos(ryaw), ry + 0.28 * math.sin(ryaw), 0.025], dtype=np.float64
  )
  _add_sphere(scene, p0, 0.026, np.array([0.18, 0.96, 0.48, 0.85], dtype=np.float32))
  _add_capsule(scene, p0, p1, 0.010, np.array([0.18, 0.96, 0.48, 0.90], dtype=np.float32))


def _quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
  shape = quat_wxyz.shape[:-1]
  q = quat_wxyz.reshape(-1, 4)
  xyzw = np.column_stack((q[:, 1], q[:, 2], q[:, 3], q[:, 0]))
  return Rotation.from_quat(xyzw).as_matrix().reshape(*shape, 3, 3)


def _draw_pill(
  draw: ImageDraw.ImageDraw,
  xy: tuple[int, int, int, int],
  text: str,
  font: Any,
  *,
  fill: tuple[int, int, int],
  outline: tuple[int, int, int] | None = None,
  text_fill: tuple[int, int, int] = TEXT_PRI,
  dot_fill: tuple[int, int, int] | None = None,
  radius: int = 6,
) -> None:
  draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=1)
  x0, y0, _, y1 = xy
  tx = x0 + 10
  if dot_fill is not None:
    cy = (y0 + y1) // 2
    draw.ellipse((x0 + 9, cy - 4, x0 + 17, cy + 4), fill=dot_fill)
    tx = x0 + 24
  bbox = draw.textbbox((0, 0), text, font=font)
  th = bbox[3] - bbox[1]
  ty = y0 + max(0, (y1 - y0 - th) // 2) - bbox[1]
  draw.text((tx, ty), text, fill=text_fill, font=font)


def _draw_hbar(
  draw: ImageDraw.ImageDraw,
  x: int,
  y: int,
  w: int,
  h: int,
  val: float,
  vmax: float,
  color: tuple[int, int, int],
) -> None:
  draw.rounded_rectangle((x, y, x + w, y + h), radius=4, fill=BG_TRACK)
  frac = max(0.0, min(1.0, val / max(vmax, 1e-6)))
  bw = int(round(w * frac))
  if bw >= 3:
    draw.rounded_rectangle((x, y, x + bw, y + h), radius=4, fill=color)


def _draw_signed_gauge(
  draw: ImageDraw.ImageDraw,
  x: int,
  y: int,
  w: int,
  h: int,
  val: float,
  cmd: float,
  vmax: float,
  color: tuple[int, int, int],
) -> None:
  """Draw a centered bipolar gauge with actual fill and green command tick."""
  draw.rounded_rectangle((x, y, x + w, y + h), radius=4, fill=BG_TRACK)
  cx = x + w // 2
  draw.line((cx, y + 1, cx, y + h - 1), fill=(92, 108, 134), width=1)
  half = w * 0.5
  frac = max(-1.0, min(1.0, val / max(vmax, 1e-6)))
  px = int(round(cx + half * frac))
  if px >= cx + 2:
    draw.rounded_rectangle((cx, y + 2, px, y + h - 2), radius=3, fill=color)
  elif px <= cx - 2:
    draw.rounded_rectangle((px, y + 2, cx, y + h - 2), radius=3, fill=color)
  cmd_frac = max(-1.0, min(1.0, cmd / max(vmax, 1e-6)))
  tx = int(round(cx + half * cmd_frac))
  draw.line((tx, y - 1, tx, y + h + 1), fill=CLR_TGT, width=2)


def _save_gif(
  frames: list[np.ndarray],
  out_path: Path,
  fps: float,
  max_colors: int = 192,
  bayer_scale: int = 3,
) -> dict[str, Any]:
  """Encode RGB frames into an optimized adaptive-palette GIF."""
  out_path.parent.mkdir(parents=True, exist_ok=True)
  h, w, _ = frames[0].shape
  n_frames = len(frames)

  ffmpeg = shutil.which("ffmpeg")
  if ffmpeg is not None:
    with tempfile.TemporaryDirectory(prefix="unit00_gif_") as tmpdir:
      raw_path = Path(tmpdir) / "frames.rgb"
      with open(raw_path, "wb") as f:
        for fr in frames:
          f.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
      flt = (
        f"[0:v]split[a][b];"
        f"[a]palettegen=max_colors={max_colors}:stats_mode=diff[p];"
        f"[b][p]paletteuse=dither=bayer:bayer_scale={bayer_scale}:diff_mode=rectangle"
      )
      cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.4f}",
        "-i",
        str(raw_path),
        "-lavfi",
        flt,
        str(out_path),
      ]
      subprocess.run(cmd, check=True)
  else:
    duration_ms = max(40, int(round(1000.0 / fps)))
    pal_frames = [
      Image.fromarray(fr).quantize(
        colors=max_colors,
        method=Image.Quantize.FASTOCTREE,
        dither=Image.Dither.NONE,
      )
      for fr in frames
    ]
    pal_frames[0].save(
      str(out_path),
      save_all=True,
      append_images=pal_frames[1:],
      duration=duration_ms,
      loop=0,
      optimize=True,
    )

  size_bytes = out_path.stat().st_size
  return {
    "path": str(out_path.resolve()),
    "width": w,
    "height": h,
    "frames": n_frames,
    "fps": fps,
    "duration_s": round(n_frames / fps, 2),
    "size_mb": round(size_bytes / (1024 * 1024), 2),
  }


def _trail_indices(idx: int, step_phy: int, count: int, min_idx: int = 0) -> np.ndarray:
  lo = max(min_idx, idx - step_phy * (count - 1))
  if lo >= idx:
    return np.array([idx], dtype=int)
  return np.unique(np.linspace(lo, idx, count, dtype=int))


# ---------------------------------------------------------------------------
# GIF 1: kuavo-ros2 Official 4-Stage EE Test — WBC vs IK+100 Hz RL
# ---------------------------------------------------------------------------


def render_official_ee_gif(
  official_dir: Path,
  out_dir: Path,
  *,
  keyframe_only: bool = False,
) -> dict[str, Any]:
  """Render GIF 1: kuavo-ros2 official 4-stage EE test (WBC vs IK+100 Hz RL)."""
  stream = build_official_stream()
  wbc = read_trace(official_dir / "wbc_official.npz")
  rl = read_trace(official_dir / "ik_rl_official.npz")
  assert str(wbc["command"]) == stream["command_id"]
  assert str(rl["command"]) == stream["command_id"]

  summary = json.loads((official_dir / "summary_official_ee.json").read_text())
  wbc_dyn = summary["controllers"]["wbc"]["suite_b_raw_500hz"]["dynamic_all"]
  rl_dyn = summary["controllers"]["ik_rl"]["suite_b_raw_500hz"]["dynamic_all"]
  wbc_dyn_pos = 0.5 * (wbc_dyn["left_pos_mm"]["rmse"] + wbc_dyn["right_pos_mm"]["rmse"])
  wbc_dyn_rot = 0.5 * (
    wbc_dyn["left_rot_deg"]["rmse"] + wbc_dyn["right_rot_deg"]["rmse"]
  )
  rl_dyn_pos = 0.5 * (rl_dyn["left_pos_mm"]["rmse"] + rl_dyn["right_pos_mm"]["rmse"])
  rl_dyn_rot = 0.5 * (rl_dyn["left_rot_deg"]["rmse"] + rl_dyn["right_rot_deg"]["rmse"])

  n_phy = len(stream["ref_t"])
  ref_pos_all = np.stack((stream["ref_l"], stream["ref_r"]), axis=1)  # (N, 2, 3)
  ref_rot_id = np.broadcast_to(np.eye(3, dtype=np.float64), (2, 3, 3)).copy()

  # Curated dynamic slices spanning all 4 official stages (~21.5 s @ 14 fps).
  # Each tuple: (label_cn, stage_tag, pill_color, t0, t1, speed_x)
  fps = 14.0
  slices = [
    ("STAGE 1 · HOLD 稳态保持", "HOLD", (52, 138, 92), 34.5, 36.5, 1.0),
    ("STAGE 2 · P2P 右臂 Z+30mm 阶跃", "P2P", (66, 128, 212), 66.3, 68.5, 1.15),
    ("STAGE 2 · P2P 左臂 Y+30mm 阶跃", "P2P", (66, 128, 212), 74.3, 76.5, 1.15),
    ("STAGE 3 · SINE-Z (0.75 Hz, ±40mm)", "SINE-Z", (142, 92, 208), 107.2, 110.8, 1.3),
    ("STAGE 3 · SINE-X (0.75 Hz, ±40mm)", "SINE-X", (142, 92, 208), 123.2, 126.8, 1.3),
    ("STAGE 3 · SINE-Y (0.75 Hz, ±40mm)", "SINE-Y", (142, 92, 208), 139.2, 142.8, 1.3),
    ("STAGE 4 · COMBO 3D 双臂联动", "COMBO", (214, 96, 56), 155.5, 165.5, 1.35),
  ]

  frame_specs: list[tuple[int, int, str, str, tuple[int, int, int], float]] = []
  for label_cn, tag, pclr, t0, t1, spd in slices:
    play_s = (t1 - t0) / spd
    n_f = max(4, int(round(play_s * fps)))
    times = np.linspace(t0, t1, n_f, endpoint=False)
    slice_start_phy = max(0, int(round(t0 / P5_DT)))
    for ts in times:
      idx = min(n_phy - 1, max(0, int(round(ts / P5_DT))))
      frame_specs.append((idx, slice_start_phy, label_cn, tag, pclr, spd))

  # Pick representative COMBO high-dynamic keyframe (~t=157.1s, peak WBC-RL gap).
  kf_pos = min(
    range(len(frame_specs)),
    key=lambda i: abs(frame_specs[i][0] * P5_DT - 157.1),
  )
  render_indices = [kf_pos] if keyframe_only else list(range(len(frame_specs)))

  model = p5_plant(SCENE_XML, fixed=True, noslip=1)
  _configure_visuals(model)
  data = mj.MjData(model)

  # Precompute exact FK only for needed physics indices (frames + trails).
  trail_step_phy = int(round(0.06 / P5_DT))  # 60 ms spacing, 18 pts ≈ 1.0 s
  trail_cnt = 18
  needed_set: set[int] = set()
  for fi in render_indices:
    idx, min_i = frame_specs[fi][0], frame_specs[fi][1]
    for ti in _trail_indices(idx, trail_step_phy, trail_cnt, min_i):
      needed_set.add(int(ti))
  needed_sorted = np.array(sorted(needed_set), dtype=int)
  idx_to_pos = {int(k): p for p, k in enumerate(needed_sorted)}

  wbc_pos_sub, wbc_rot_sub = fk_flanges(model, wbc["state"][needed_sorted])
  rl_pos_sub, rl_rot_sub = fk_flanges(model, rl["state"][needed_sorted])
  ref_pos_sub = ref_pos_all[needed_sorted]
  ref_rot_sub = np.broadcast_to(
    ref_rot_id, (len(needed_sorted), 2, 3, 3)
  )
  wbc_pos_err, wbc_rot_rad = pose_errors(
    wbc_pos_sub, wbc_rot_sub, ref_pos_sub, ref_rot_sub
  )
  rl_pos_err, rl_rot_rad = pose_errors(rl_pos_sub, rl_rot_sub, ref_pos_sub, ref_rot_sub)
  wbc_rot_deg = np.degrees(wbc_rot_rad)
  rl_rot_deg = np.degrees(rl_rot_rad)

  vw, vh = 540, 410
  banner_h = 58
  footer_h = 114
  total_w = vw * 2
  total_h = banner_h + vh + footer_h

  renderer = mj.Renderer(model, height=vh, width=vw)
  cam = mj.MjvCamera()
  cam.type = mj.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = [0.24, 0.0, 1.01]
  cam.distance = 2.24
  cam.azimuth = 136.0
  cam.elevation = -14.0

  fonts = _load_fonts()
  out_frames: list[np.ndarray] = []
  keyframe_img: np.ndarray | None = None

  # Stage progress timeline labels
  stage_order = ["HOLD", "P2P", "SINE-Z", "SINE-X", "SINE-Y", "COMBO"]

  for fi in render_indices:
    idx, min_i, label_cn, tag, pclr, spd = frame_specs[fi]
    p = idx_to_pos[idx]
    t_now = idx * P5_DT
    t_idxs = _trail_indices(idx, trail_step_phy, trail_cnt, min_i)
    t_pos_idxs = [idx_to_pos[int(k)] for k in t_idxs]

    tgt_trails = (ref_pos_all[t_idxs, 0], ref_pos_all[t_idxs, 1])

    # Render Left Panel: Real MPC + WBC
    data.qpos[:] = wbc["state"][idx]
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    _add_flange_markers(
      renderer.scene,
      ref_pos_sub[p],
      ref_rot_id,
      wbc_pos_sub[p],
      wbc_rot_sub[p],
      tgt_trails,
      (wbc_pos_sub[t_pos_idxs, 0], wbc_pos_sub[t_pos_idxs, 1]),
      RGBA_WBC,
      sphere_r=0.025,
      triad_len=0.078,
    )
    img_wbc = renderer.render()

    # Render Right Panel: Zero-Shot IK + 100 Hz RL
    data.qpos[:] = rl["state"][idx]
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    _add_flange_markers(
      renderer.scene,
      ref_pos_sub[p],
      ref_rot_id,
      rl_pos_sub[p],
      rl_rot_sub[p],
      tgt_trails,
      (rl_pos_sub[t_pos_idxs, 0], rl_pos_sub[t_pos_idxs, 1]),
      RGBA_RL,
      sphere_r=0.025,
      triad_len=0.078,
    )
    img_rl = renderer.render()

    # Compose HUD canvas
    canvas = Image.new("RGB", (total_w, total_h), BG_CANVAS)
    canvas.paste(Image.fromarray(img_wbc), (0, banner_h))
    canvas.paste(Image.fromarray(img_rl), (vw, banner_h))
    draw = ImageDraw.Draw(canvas)

    # Top banner
    draw.rectangle((0, 0, total_w, banner_h), fill=BG_BANNER)
    draw.line((0, banner_h - 1, total_w, banner_h - 1), fill=BORDER_CLR, width=1)
    draw.line((vw, banner_h, vw, banner_h + vh), fill=BORDER_CLR, width=2)

    draw.text(
      (16, 7),
      "Unit00 官方四段末端测试同方法对比  |  MPC + WBC vs IK + 100 Hz RL",
      fill=TEXT_PRI,
      font=fonts.title,
    )
    draw.text(
      (16, 33),
      "kuavo-ros2 Real-Parity (20 Hz 流式, ±40 mm, 0.75 Hz, 固定姿态) · 原生 MuJoCo NoSlip=1 (replay_max=0.0)",
      fill=TEXT_SEC,
      font=fonts.subtitle,
    )

    # Stage pill + clock on top-right
    _draw_pill(
      draw,
      (total_w - 392, 11, total_w - 138, 43),
      label_cn,
      fonts.label,
      fill=pclr,
      text_fill=(255, 255, 255),
    )
    _draw_pill(
      draw,
      (total_w - 130, 11, total_w - 14, 43),
      f"t={t_now:5.1f}s {spd:.1f}x",
      fonts.mono_b,
      fill=(28, 36, 50),
      outline=BORDER_CLR,
      text_fill=TEXT_PRI,
    )

    # Per-viewport controller header pills + live error overlay
    wl_p, wr_p = float(wbc_pos_err[p, 0]), float(wbc_pos_err[p, 1])
    wl_r, wr_r = float(wbc_rot_deg[p, 0]), float(wbc_rot_deg[p, 1])
    rl_p, rr_p = float(rl_pos_err[p, 0]), float(rl_pos_err[p, 1])
    rl_r, rr_r = float(rl_rot_deg[p, 0]), float(rl_rot_deg[p, 1])

    _draw_pill(
      draw,
      (12, banner_h + 10, 310, banner_h + 38),
      "真实 MPC + WBC (官方调优 ArmOnly)",
      fonts.label,
      fill=(20, 26, 38),
      outline=CLR_WBC,
      text_fill=TEXT_PRI,
      dot_fill=CLR_WBC,
    )
    _draw_pill(
      draw,
      (vw + 12, banner_h + 10, vw + 356, banner_h + 38),
      "零样本 IK + 100 Hz RL (model_4750, 严格因果)",
      fonts.label,
      fill=(20, 26, 38),
      outline=CLR_RL,
      text_fill=TEXT_PRI,
      dot_fill=CLR_RL,
    )

    # Compact live numeric readout pill in bottom-left of each viewport
    _draw_pill(
      draw,
      (12, banner_h + vh - 38, 356, banner_h + vh - 10),
      f"L/R 位置 {wl_p:4.1f}/{wr_p:4.1f} mm  |  姿态 {wl_r:4.2f}/{wr_r:4.2f}°",
      fonts.label_sm,
      fill=(16, 22, 32),
      outline=(86, 66, 44),
      text_fill=(255, 212, 160),
    )
    _draw_pill(
      draw,
      (vw + 12, banner_h + vh - 38, vw + 356, banner_h + vh - 10),
      f"L/R 位置 {rl_p:4.1f}/{rr_p:4.1f} mm  |  姿态 {rl_r:4.2f}/{rr_r:4.2f}°",
      fonts.label_sm,
      fill=(16, 22, 32),
      outline=(38, 96, 112),
      text_fill=(170, 244, 255),
    )

    # Bottom comparison telemetry strip
    fy = banner_h + vh
    draw.rectangle((0, fy, total_w, total_h), fill=BG_PANEL)
    draw.line((0, fy, total_w, fy), fill=BORDER_CLR, width=1)

    # Left half: live horizontal error comparison bars
    w_pos_avg = 0.5 * (wl_p + wr_p)
    r_pos_avg = 0.5 * (rl_p + rr_p)
    w_rot_avg = 0.5 * (wl_r + wr_r)
    r_rot_avg = 0.5 * (rl_r + rr_r)

    draw.text(
      (16, fy + 8), "实时双臂平均位置误差 (0..26 mm)", fill=TEXT_SEC, font=fonts.label_sm
    )
    draw.text((16, fy + 30), "WBC", fill=CLR_WBC, font=fonts.mono_b)
    _draw_hbar(draw, 54, fy + 31, 220, 14, w_pos_avg, 26.0, CLR_WBC)
    draw.text((282, fy + 30), f"{w_pos_avg:5.1f} mm", fill=CLR_WBC, font=fonts.mono_b)

    draw.text((16, fy + 52), "RL ", fill=CLR_RL, font=fonts.mono_b)
    _draw_hbar(draw, 54, fy + 53, 220, 14, r_pos_avg, 26.0, CLR_RL)
    draw.text((282, fy + 52), f"{r_pos_avg:5.1f} mm", fill=CLR_RL, font=fonts.mono_b)

    draw.text(
      (368, fy + 8), "实时姿态误差 (0..3.5°)", fill=TEXT_SEC, font=fonts.label_sm
    )
    draw.text((368, fy + 30), "WBC", fill=CLR_WBC, font=fonts.mono_b)
    _draw_hbar(draw, 406, fy + 31, 136, 14, w_rot_avg, 3.5, CLR_WBC)
    draw.text((548, fy + 30), f"{w_rot_avg:4.2f}°", fill=CLR_WBC, font=fonts.mono_b)

    draw.text((368, fy + 52), "RL ", fill=CLR_RL, font=fonts.mono_b)
    _draw_hbar(draw, 406, fy + 53, 136, 14, r_rot_avg, 3.5, CLR_RL)
    draw.text((548, fy + 52), f"{r_rot_avg:4.2f}°", fill=CLR_RL, font=fonts.mono_b)

    # Bottom-left 3D marker legend
    draw.text(
      (16, fy + 82),
      "3D 标记: 绿球/绿轨 = 目标法兰位姿与轨迹   |   橙/青球与尾迹 = 实际法兰   |   红线 = 瞬时误差矢量 (>=2.5 mm)",
      fill=TEXT_MUTED,
      font=fonts.label_sm,
    )

    # Right half: stage chips + dynamic RMSE summary box
    draw.line((612, fy + 10, 612, total_h - 10), fill=BORDER_CLR, width=1)
    cx = 626
    for st in stage_order:
      active = st == tag
      cw = 68 if len(st) <= 5 else 72
      _draw_pill(
        draw,
        (cx, fy + 10, cx + cw, fy + 34),
        st,
        fonts.mono_sm,
        fill=pclr if active else BG_TRACK,
        text_fill=(255, 255, 255) if active else TEXT_MUTED,
        radius=5,
      )
      cx += cw + 6

    draw.text(
      (626, fy + 44),
      f"全动态 500 Hz 原始 RMSE:  WBC {wbc_dyn_pos:.2f} mm / {wbc_dyn_rot:.2f}°",
      fill=(255, 206, 146),
      font=fonts.label_sm,
    )
    draw.text(
      (626, fy + 64),
      f"零样本 IK+RL (严格因果):  RL  {rl_dyn_pos:.2f} mm / {rl_dyn_rot:.2f}°  (位置-42% 姿态-95%)",
      fill=(152, 244, 255),
      font=fonts.cjk_b_sm,
    )
    draw.text(
      (626, fy + 86),
      "精选 4 阶段核心动态片段 (跳过长停顿，原全程 181.5 s)",
      fill=TEXT_MUTED,
      font=fonts.cjk_xs,
    )

    arr = np.asarray(canvas, dtype=np.uint8)
    out_frames.append(arr)
    if fi == kf_pos:
      keyframe_img = arr

  renderer.close()

  out_dir.mkdir(parents=True, exist_ok=True)
  kf_path = out_dir / "official_ee_wbc_vs_rl_keyframe.png"
  assert keyframe_img is not None
  Image.fromarray(keyframe_img).save(str(kf_path))

  if keyframe_only:
    return {"keyframe": str(kf_path.resolve())}

  gif_path = out_dir / "official_ee_wbc_vs_rl.gif"
  info = _save_gif(out_frames, gif_path, fps=fps, max_colors=192)
  info["keyframe"] = str(kf_path.resolve())
  return info


# ---------------------------------------------------------------------------
# GIF 2: P5 18 s 6-DoF Whole-Body 3-Way Comparison — PD | Tuned WBC | RL
# ---------------------------------------------------------------------------


def render_p5_wholebody_gif(
  p5_dir: Path,
  out_dir: Path,
  *,
  keyframe_only: bool = False,
) -> dict[str, Any]:
  """Render GIF 2: P5 18 s 6-DoF whole-body 3-way (IK+PD | Tuned WBC | IK+RL)."""
  ref = read_trace(p5_dir / "reference.npz")
  pd_tr = read_trace(p5_dir / "ik_pd.npz")
  wbc_tr = read_trace(p5_dir / "wbc_tuned_p5" / "wbc.npz")
  rl_tr = read_trace(p5_dir / "ik_rl.npz")
  assert str(pd_tr["command"]) == str(wbc_tr["command"]) == str(rl_tr["command"])

  ref_pos_all = ref["pos"]  # (9001, 2, 3)
  ref_rot_all = ref["rot"]  # (9001, 2, 3, 3)
  n_phy = len(ref["t"])

  # Real-time 1.0x speed: 18.0 s @ 14 fps -> 252 frames.
  fps = 14.0
  duration_s = float(ref["t"][-1])
  n_frames = int(round(duration_s * fps))
  frame_phy_idxs = [
    min(n_phy - 1, int(round((i / fps) / P5_DT))) for i in range(n_frames)
  ]
  # Representative high-dynamic keyframe in dual_wholebody (~t=10.6 s, peak PD contrast).
  kf_pos = min(
    range(n_frames),
    key=lambda i: abs(frame_phy_idxs[i] * P5_DT - 10.6),
  )
  render_indices = [kf_pos] if keyframe_only else list(range(n_frames))

  model = p5_plant(SCENE_XML, fixed=True, noslip=1)
  _configure_visuals(model)
  data = mj.MjData(model)

  # Precompute full-trajectory summary metrics from archived traces (exact).
  summary_p5 = json.loads((p5_dir / "summary.json").read_text())
  summary_off = json.loads(
    (p5_dir / "official_ee" / "summary_official_ee.json").read_text()
  )
  pd_all = summary_p5["controllers"]["ik_pd"]["windows"]["all"]
  wbc_all = summary_off["p5_18s_before_after"]["wbc_tuned"]["all"]
  rl_all = summary_p5["controllers"]["ik_rl"]["windows"]["all"]

  def _avg_lr(d: dict[str, Any], k_l: str, k_r: str) -> float:
    return 0.5 * (float(d[k_l]["rmse"]) + float(d[k_r]["rmse"]))

  pd_rmse_p, pd_rmse_r = (
    _avg_lr(pd_all, "left_pos_mm", "right_pos_mm"),
    _avg_lr(pd_all, "left_rot_deg", "right_rot_deg"),
  )
  wbc_rmse_p, wbc_rmse_r = (
    _avg_lr(wbc_all, "left_pos_mm", "right_pos_mm"),
    _avg_lr(wbc_all, "left_rot_deg", "right_rot_deg"),
  )
  rl_rmse_p, rl_rmse_r = (
    _avg_lr(rl_all, "left_pos_mm", "right_pos_mm"),
    _avg_lr(rl_all, "left_rot_deg", "right_rot_deg"),
  )

  trail_step_phy = int(round(0.06 / P5_DT))
  trail_cnt = 18
  needed_set: set[int] = set()
  for fi in render_indices:
    idx = frame_phy_idxs[fi]
    for ti in _trail_indices(idx, trail_step_phy, trail_cnt, 0):
      needed_set.add(int(ti))
  needed_sorted = np.array(sorted(needed_set), dtype=int)
  idx_to_pos = {int(k): p for p, k in enumerate(needed_sorted)}

  pd_pos_s, pd_rot_s = fk_flanges(model, pd_tr["state"][needed_sorted])
  wbc_pos_s, wbc_rot_s = fk_flanges(model, wbc_tr["state"][needed_sorted])
  rl_pos_s, rl_rot_s = fk_flanges(model, rl_tr["state"][needed_sorted])
  ref_pos_s = ref_pos_all[needed_sorted]
  ref_rot_s = ref_rot_all[needed_sorted]

  pd_perr, pd_rerr = pose_errors(pd_pos_s, pd_rot_s, ref_pos_s, ref_rot_s)
  wbc_perr, wbc_rerr = pose_errors(wbc_pos_s, wbc_rot_s, ref_pos_s, ref_rot_s)
  rl_perr, rl_rerr = pose_errors(rl_pos_s, rl_rot_s, ref_pos_s, ref_rot_s)
  pd_rdeg = np.degrees(pd_rerr)
  wbc_rdeg = np.degrees(wbc_rerr)
  rl_rdeg = np.degrees(rl_rerr)

  vw, vh = 420, 390
  banner_h = 58
  footer_h = 114
  total_w = vw * 3  # 1260 px
  total_h = banner_h + vh + footer_h  # 562 px

  renderer = mj.Renderer(model, height=vh, width=vw)
  cam = mj.MjvCamera()
  cam.type = mj.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = [0.22, 0.0, 0.94]
  cam.distance = 2.24
  cam.azimuth = 138.0
  cam.elevation = -15.0

  fonts = _load_fonts()
  stage_meta = [
    ("static_pose", "1. 静态保持", (52, 138, 92)),
    ("single_arm", "2. 单臂 6-DoF", (66, 128, 212)),
    ("dual_wholebody", "3. 双臂全身联动", (142, 92, 208)),
    ("heldout_dynamic", "4. 分布外高动态", (214, 96, 56)),
  ]

  def _stage_for_t(t_s: float) -> tuple[str, str, tuple[int, int, int]]:
    for key, cn, clr in stage_meta:
      lo, hi = P5_WINDOWS[key]
      if lo <= t_s <= hi + 1e-9:
        return key, cn, clr
    return stage_meta[-1]

  ctrl_specs = [
    ("IK + 纯 PD", CLR_PD, RGBA_PD, pd_tr["state"], pd_pos_s, pd_rot_s, pd_perr, pd_rdeg),
    (
      "调优 MPC + WBC",
      CLR_WBC,
      RGBA_WBC,
      wbc_tr["state"],
      wbc_pos_s,
      wbc_rot_s,
      wbc_perr,
      wbc_rdeg,
    ),
    (
      "IK + 100 Hz RL",
      CLR_RL,
      RGBA_RL,
      rl_tr["state"],
      rl_pos_s,
      rl_rot_s,
      rl_perr,
      rl_rdeg,
    ),
  ]

  out_frames: list[np.ndarray] = []
  keyframe_img: np.ndarray | None = None

  for fi in render_indices:
    idx = frame_phy_idxs[fi]
    p = idx_to_pos[idx]
    t_now = idx * P5_DT
    st_key, st_cn, st_clr = _stage_for_t(t_now)

    t_idxs = _trail_indices(idx, trail_step_phy, trail_cnt, 0)
    t_pos_idxs = [idx_to_pos[int(k)] for k in t_idxs]
    tgt_trails = (ref_pos_all[t_idxs, 0], ref_pos_all[t_idxs, 1])

    canvas = Image.new("RGB", (total_w, total_h), BG_CANVAS)

    for col, (_cname, _clr, rgba, states, pos_s, rot_s, _perr, _rdeg) in enumerate(
      ctrl_specs
    ):
      data.qpos[:] = states[idx]
      mj.mj_forward(model, data)
      renderer.update_scene(data, camera=cam)
      _add_flange_markers(
        renderer.scene,
        ref_pos_s[p],
        ref_rot_s[p],
        pos_s[p],
        rot_s[p],
        tgt_trails,
        (pos_s[t_pos_idxs, 0], pos_s[t_pos_idxs, 1]),
        rgba,
        sphere_r=0.025,
        triad_len=0.078,
      )
      canvas.paste(Image.fromarray(renderer.render()), (col * vw, banner_h))

    draw = ImageDraw.Draw(canvas)
    # Top banner
    draw.rectangle((0, 0, total_w, banner_h), fill=BG_BANNER)
    draw.line((0, banner_h - 1, total_w, banner_h - 1), fill=BORDER_CLR, width=1)
    draw.line((vw, banner_h, vw, banner_h + vh), fill=BORDER_CLR, width=2)
    draw.line((vw * 2, banner_h, vw * 2, banner_h + vh), fill=BORDER_CLR, width=2)

    draw.text(
      (16, 7),
      "Unit00 P5 全身 6-DoF 末端跟踪三方对比  |  IK+PD  vs  调优 MPC+WBC  vs  IK+100 Hz RL",
      fill=TEXT_PRI,
      font=fonts.title,
    )
    draw.text(
      (16, 33),
      "18.0 s 全程 1.0x 实速 · 原生 MuJoCo NoSlip=1 (replay_max=0.0) · 绿球/绿轨=6-DoF 目标位姿 · 红线=瞬时误差",
      fill=TEXT_SEC,
      font=fonts.subtitle,
    )

    _draw_pill(
      draw,
      (total_w - 314, 11, total_w - 146, 43),
      st_cn,
      fonts.label,
      fill=st_clr,
      text_fill=(255, 255, 255),
    )
    _draw_pill(
      draw,
      (total_w - 138, 11, total_w - 14, 43),
      f"t={t_now:4.1f}/18.0s",
      fonts.mono_b,
      fill=(28, 36, 50),
      outline=BORDER_CLR,
      text_fill=TEXT_PRI,
    )

    # Per-column pills & live L/R error readouts
    for col, (cname, clr, _rgba, _st, _ps, _rs, perr, rdeg) in enumerate(ctrl_specs):
      x0 = col * vw
      _draw_pill(
        draw,
        (x0 + 10, banner_h + 10, x0 + 162, banner_h + 36),
        cname,
        fonts.label,
        fill=(20, 26, 38),
        outline=clr,
        text_fill=TEXT_PRI,
        dot_fill=clr,
      )
      lp, rp = float(perr[p, 0]), float(perr[p, 1])
      lr, rr = float(rdeg[p, 0]), float(rdeg[p, 1])
      _draw_pill(
        draw,
        (x0 + 10, banner_h + vh - 36, x0 + vw - 10, banner_h + vh - 8),
        f"L/R 位置 {lp:4.1f}/{rp:4.1f} mm  |  姿态 {lr:4.2f}/{rr:4.2f}°",
        fonts.label_sm,
        fill=(16, 22, 32),
        outline=BORDER_CLR,
        text_fill=clr,
      )

    # Bottom footer: 3-way live bars + stage timeline + full-18s RMSE summary
    fy = banner_h + vh
    draw.rectangle((0, fy, total_w, total_h), fill=BG_PANEL)
    draw.line((0, fy, total_w, fy), fill=BORDER_CLR, width=1)

    pd_p = 0.5 * float(pd_perr[p, 0] + pd_perr[p, 1])
    wbc_p = 0.5 * float(wbc_perr[p, 0] + wbc_perr[p, 1])
    rl_p = 0.5 * float(rl_perr[p, 0] + rl_perr[p, 1])
    pd_r = 0.5 * float(pd_rdeg[p, 0] + pd_rdeg[p, 1])
    wbc_r = 0.5 * float(wbc_rdeg[p, 0] + wbc_rdeg[p, 1])
    rl_r = 0.5 * float(rl_rdeg[p, 0] + rl_rdeg[p, 1])

    draw.text(
      (16, fy + 8), "实时双臂平均位置误差 (0..65 mm)", fill=TEXT_SEC, font=fonts.label_sm
    )
    bar_rows_p = [
      ("PD ", pd_p, CLR_PD),
      ("WBC", wbc_p, CLR_WBC),
      ("RL ", rl_p, CLR_RL),
    ]
    for ri, (tag, val, clr) in enumerate(bar_rows_p):
      ry = fy + 29 + ri * 24
      draw.text((16, ry), tag, fill=clr, font=fonts.mono_b)
      _draw_hbar(draw, 56, ry + 2, 236, 13, val, 65.0, clr)
      draw.text((300, ry), f"{val:5.1f} mm", fill=clr, font=fonts.mono_b)

    draw.text(
      (394, fy + 8), "实时双臂平均姿态误差 (0..6.5°)", fill=TEXT_SEC, font=fonts.label_sm
    )
    bar_rows_r = [
      ("PD ", pd_r, CLR_PD),
      ("WBC", wbc_r, CLR_WBC),
      ("RL ", rl_r, CLR_RL),
    ]
    for ri, (tag, val, clr) in enumerate(bar_rows_r):
      ry = fy + 29 + ri * 24
      draw.text((394, ry), tag, fill=clr, font=fonts.mono_b)
      _draw_hbar(draw, 434, ry + 2, 168, 13, val, 6.5, clr)
      draw.text((610, ry), f"{val:4.2f}°", fill=clr, font=fonts.mono_b)

    # Right half: 4-stage timeline + full-18s RMSE comparison
    draw.line((682, fy + 10, 682, total_h - 10), fill=BORDER_CLR, width=1)
    cx = 698
    for key, cn, clr in stage_meta:
      active = key == st_key
      cw = 132
      _draw_pill(
        draw,
        (cx, fy + 10, cx + cw, fy + 34),
        cn,
        fonts.label_sm,
        fill=clr if active else BG_TRACK,
        text_fill=(255, 255, 255) if active else TEXT_MUTED,
        radius=5,
      )
      cx += cw + 8

    # Progress bar under stage chips
    px0, px1 = 698, total_w - 16
    _draw_hbar(draw, px0, fy + 42, px1 - px0, 7, t_now, duration_s, st_clr)

    draw.text(
      (698, fy + 58),
      f"全程 18 s RMSE:  IK+PD {pd_rmse_p:5.2f} mm/{pd_rmse_r:4.2f}°  |  调优 WBC {wbc_rmse_p:4.2f} mm/{wbc_rmse_r:4.2f}°",
      fill=TEXT_SEC,
      font=fonts.label_sm,
    )
    draw.text(
      (698, fy + 80),
      f"IK + 100 Hz RL:  {rl_rmse_p:4.2f} mm / {rl_rmse_r:4.2f}°  (较调优 WBC 位置 -77%, 姿态 -89%)",
      fill=CLR_RL,
      font=fonts.cjk_b_sm,
    )

    arr = np.asarray(canvas, dtype=np.uint8)
    out_frames.append(arr)
    if fi == kf_pos:
      keyframe_img = arr

  renderer.close()

  out_dir.mkdir(parents=True, exist_ok=True)
  kf_path = out_dir / "p5_6dof_wholebody_pd_wbc_rl_keyframe.png"
  assert keyframe_img is not None
  Image.fromarray(keyframe_img).save(str(kf_path))

  if keyframe_only:
    return {"keyframe": str(kf_path.resolve())}

  gif_path = out_dir / "p5_6dof_wholebody_pd_wbc_rl.gif"
  info = _save_gif(out_frames, gif_path, fps=fps, max_colors=160, bayer_scale=4)
  info["keyframe"] = str(kf_path.resolve())
  return info


# ---------------------------------------------------------------------------
# GIF 3: P6 20 s Mobile-Base Whole-Body Coordination — Mobile WBC vs P6 RL
# ---------------------------------------------------------------------------


def _extract_mobile_poses(
  model: mj.MjModel, states: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Return ``(base_pos[M,3], base_rot[M,3,3], fpos_w[M,2,3], frot_w[M,2,3,3])``."""
  d = mj.MjData(model)
  b_id = model.body("base_link").id
  l_id = model.body(FLANGES[0]).id
  r_id = model.body(FLANGES[1]).id
  m = len(states)
  b_pos = np.empty((m, 3), dtype=np.float64)
  b_rot = np.empty((m, 3, 3), dtype=np.float64)
  f_pos = np.empty((m, 2, 3), dtype=np.float64)
  f_rot = np.empty((m, 2, 3, 3), dtype=np.float64)
  for k in range(m):
    d.qpos[:] = states[k]
    mj.mj_kinematics(model, d)
    b_pos[k] = d.xpos[b_id]
    b_rot[k] = d.xmat[b_id].reshape(3, 3)
    f_pos[k, 0] = d.xpos[l_id]
    f_pos[k, 1] = d.xpos[r_id]
    f_rot[k, 0] = d.xmat[l_id].reshape(3, 3)
    f_rot[k, 1] = d.xmat[r_id].reshape(3, 3)
  return b_pos, b_rot, f_pos, f_rot


def render_p6_mobile_gif(
  p6_dir: Path,
  out_dir: Path,
  *,
  keyframe_only: bool = False,
) -> dict[str, Any]:
  """Render GIF 3: P6 20 s mobile-base WBC (BaseArm) vs P6 Mobile 100 Hz RL."""
  ref = read_trace(p6_dir / "reference.npz")
  wbc = read_trace(p6_dir / "wbc_mobile.npz")
  rl = read_trace(p6_dir / "mobile_p6_rl.npz")
  p4 = read_trace(p6_dir / "mobile_p4_zeroshot.npz")
  cmd_id = str(ref["command_id"])
  assert str(wbc["command_id"]) == cmd_id
  assert str(rl["command_id"]) == cmd_id
  assert str(p4["command_id"]) == cmd_id

  summary = json.loads((p6_dir / "summary.json").read_text())

  def _win_avg(ctrl: str, win: str, kl: str, kr: str) -> float:
    w = summary["controllers"][ctrl]["windows"][win]
    return 0.5 * (float(w[kl]["rmse"]) + float(w[kr]["rmse"]))

  wbc_all_p = _win_avg("wbc_mobile", "all", "local_pos_left_mm", "local_pos_right_mm")
  wbc_all_r = _win_avg("wbc_mobile", "all", "local_rot_left_deg", "local_rot_right_deg")
  rl_all_p = _win_avg("mobile_p6_rl", "all", "local_pos_left_mm", "local_pos_right_mm")
  rl_all_r = _win_avg("mobile_p6_rl", "all", "local_rot_left_deg", "local_rot_right_deg")
  wbc_brk_p = _win_avg(
    "wbc_mobile", "brake_reversal_6_7p2s", "local_pos_left_mm", "local_pos_right_mm"
  )
  p4_brk_p = _win_avg(
    "mobile_p4_zeroshot",
    "brake_reversal_6_7p2s",
    "local_pos_left_mm",
    "local_pos_right_mm",
  )
  rl_brk_p = _win_avg(
    "mobile_p6_rl", "brake_reversal_6_7p2s", "local_pos_left_mm", "local_pos_right_mm"
  )

  n_phy = len(ref["t"])
  duration_s = float(ref["t"][-1])  # 20.0 s
  fps = 12.5
  speed_x = 1.15  # 17.4 s playback @ 12.5 fps -> 217 frames (compact & smooth)
  n_frames = int(round((duration_s / speed_x) * fps))
  frame_phy_idxs = [
    min(n_phy - 1, int(round((i * speed_x / fps) / P6_DT))) for i in range(n_frames)
  ]
  # Representative keyframe during hard brake reversal (~t=6.55 s).
  kf_pos = min(
    range(n_frames),
    key=lambda i: abs(frame_phy_idxs[i] * P6_DT - 6.55),
  )
  render_indices = [kf_pos] if keyframe_only else list(range(n_frames))

  model = p6_plant(SCENE_XML, fixed=False, noslip=1)
  _configure_visuals(model)
  data = mj.MjData(model)

  # Precompute reference local flange poses & body velocities.
  ref_pos_loc = np.stack((ref["left_pos"], ref["right_pos"]), axis=1)  # (N, 2, 3)
  ref_rot_loc = np.stack(
    (
      _quat_wxyz_to_rotmat(ref["left_quat"]),
      _quat_wxyz_to_rotmat(ref["right_quat"]),
    ),
    axis=1,
  )  # (N, 2, 3, 3)
  base_pose_ref = ref["base_pose_ref"]
  vx_cmd = ref["vx_cmd"]
  wz_cmd = ref["wz_cmd"]

  wbc_vbody = world_to_body_planar_vel_np(
    wbc["state"][:, 2], wbc["vel"][:, 0], wbc["vel"][:, 1], wbc["vel"][:, 2]
  )
  rl_vbody = world_to_body_planar_vel_np(
    rl["state"][:, 2], rl["vel"][:, 0], rl["vel"][:, 1], rl["vel"][:, 2]
  )

  # Needed physics indices for frames + trails.
  trail_step_phy = int(round(0.06 / P6_DT))
  trail_cnt = 16
  needed_set: set[int] = set()
  for fi in render_indices:
    idx = frame_phy_idxs[fi]
    for ti in _trail_indices(idx, trail_step_phy, trail_cnt, 0):
      needed_set.add(int(ti))
  needed_sorted = np.array(sorted(needed_set), dtype=int)
  idx_to_pos = {int(k): p for p, k in enumerate(needed_sorted)}

  wb_bpos, wb_brot, wb_fpos_w, wb_frot_w = _extract_mobile_poses(
    model, wbc["state"][needed_sorted]
  )
  rl_bpos, rl_brot, rl_fpos_w, rl_frot_w = _extract_mobile_poses(
    model, rl["state"][needed_sorted]
  )
  p4_bpos, p4_brot, p4_fpos_w, p4_frot_w = _extract_mobile_poses(
    model, p4["state"][needed_sorted]
  )

  # Map base-local target flange pose into each robot's actual world frame
  # (so 3D separation equals exact local-frame flange error!).
  def _local_targets_to_world(
    bpos: np.ndarray, brot: np.ndarray, loc_pos: np.ndarray, loc_rot: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray]:
    tgt_w_pos = bpos[:, None, :] + np.einsum("mij,msj->msi", brot, loc_pos)
    tgt_w_rot = np.einsum("mij,msjk->msik", brot, loc_rot)
    return tgt_w_pos, tgt_w_rot

  loc_p_sub = ref_pos_loc[needed_sorted]
  loc_r_sub = ref_rot_loc[needed_sorted]
  wb_tgt_w, wb_tgt_rw = _local_targets_to_world(wb_bpos, wb_brot, loc_p_sub, loc_r_sub)
  rl_tgt_w, rl_tgt_rw = _local_targets_to_world(rl_bpos, rl_brot, loc_p_sub, loc_r_sub)
  p4_tgt_w, p4_tgt_rw = _local_targets_to_world(p4_bpos, p4_brot, loc_p_sub, loc_r_sub)

  wb_perr, wb_rerr = pose_errors(wb_fpos_w, wb_frot_w, wb_tgt_w, wb_tgt_rw)
  rl_perr, rl_rerr = pose_errors(rl_fpos_w, rl_frot_w, rl_tgt_w, rl_tgt_rw)
  p4_perr, _ = pose_errors(p4_fpos_w, p4_frot_w, p4_tgt_w, p4_tgt_rw)
  wb_rdeg = np.degrees(wb_rerr)
  rl_rdeg = np.degrees(rl_rerr)

  # Subsampled full ground reference path (~60 points for clean floor ribbon).
  ref_xy_full = base_pose_ref[:: max(1, n_phy // 60), :2]

  vw, vh = 480, 368
  banner_h = 58
  footer_h = 118
  total_w = vw * 2  # 960 px
  total_h = banner_h + vh + footer_h  # 544 px

  renderer = mj.Renderer(model, height=vh, width=vw)
  cam = mj.MjvCamera()
  cam.type = mj.mjtCamera.mjCAMERA_FREE
  cam.distance = 2.75
  cam.elevation = -19.0

  fonts = _load_fonts()
  stage_meta = [
    ("base_still", "1. 底盘静止", (52, 138, 92)),
    ("straight_braking", "2. 直线急刹反转", (214, 92, 54)),
    ("yaw_turn", "3. 航向转向反转", (66, 128, 212)),
    ("mobile_heldout", "4. 移动 S 弯高动态", (142, 92, 208)),
  ]
  brk_lo, brk_hi = P6_SUB_WINDOWS["brake_reversal_6_7p2s"]

  def _stage_for_t(t_s: float) -> tuple[str, str, tuple[int, int, int]]:
    for key, cn, clr in stage_meta:
      lo, hi = P6_WINDOWS[key]
      if lo <= t_s <= hi + 1e-9:
        return key, cn, clr
    return stage_meta[-1]

  out_frames: list[np.ndarray] = []
  keyframe_img: np.ndarray | None = None

  for fi in render_indices:
    idx = frame_phy_idxs[fi]
    p = idx_to_pos[idx]
    t_now = idx * P6_DT
    st_key, st_cn, st_clr = _stage_for_t(t_now)
    in_brake = brk_lo <= t_now <= brk_hi

    t_idxs = _trail_indices(idx, trail_step_phy, trail_cnt, 0)
    t_pos_idxs = [idx_to_pos[int(k)] for k in t_idxs]

    # Actual base path history up to current index (subsampled <= 45 pts).
    hist_step = max(1, max(idx, 1) // 45)
    hist_idxs = np.arange(0, idx + 1, hist_step, dtype=int)
    if hist_idxs[-1] != idx:
      hist_idxs = np.append(hist_idxs, idx)

    # Render Left Panel: Mobile MPC + WBC (BaseArm mode 3)
    data.qpos[:] = wbc["state"][idx]
    mj.mj_forward(model, data)
    wb_bx, wb_by, wb_byaw = (
      float(wbc["state"][idx, 0]),
      float(wbc["state"][idx, 1]),
      float(wbc["state"][idx, 2]),
    )
    cam.lookat[:] = [
      wb_bx + 0.22 * math.cos(wb_byaw),
      wb_by + 0.22 * math.sin(wb_byaw),
      0.90,
    ]
    cam.azimuth = 136.0 + 0.55 * math.degrees(wb_byaw)
    renderer.update_scene(data, camera=cam)
    _add_base_ground_overlay(
      renderer.scene,
      ref_xy_full,
      wbc["state"][hist_idxs, :2],
      base_pose_ref[idx],
      RGBA_WBC,
    )
    _add_flange_markers(
      renderer.scene,
      wb_tgt_w[p],
      wb_tgt_rw[p],
      wb_fpos_w[p],
      wb_frot_w[p],
      (wb_tgt_w[t_pos_idxs, 0], wb_tgt_w[t_pos_idxs, 1]),
      (wb_fpos_w[t_pos_idxs, 0], wb_fpos_w[t_pos_idxs, 1]),
      RGBA_WBC,
      sphere_r=0.027,
      triad_len=0.082,
    )
    img_wbc = renderer.render()

    # Render Right Panel: P6 Mobile 100 Hz RL (Route 11A model_3999)
    data.qpos[:] = rl["state"][idx]
    mj.mj_forward(model, data)
    rl_bx, rl_by, rl_byaw = (
      float(rl["state"][idx, 0]),
      float(rl["state"][idx, 1]),
      float(rl["state"][idx, 2]),
    )
    cam.lookat[:] = [
      rl_bx + 0.22 * math.cos(rl_byaw),
      rl_by + 0.22 * math.sin(rl_byaw),
      0.90,
    ]
    cam.azimuth = 136.0 + 0.55 * math.degrees(rl_byaw)
    renderer.update_scene(data, camera=cam)
    _add_base_ground_overlay(
      renderer.scene,
      ref_xy_full,
      rl["state"][hist_idxs, :2],
      base_pose_ref[idx],
      RGBA_RL,
    )
    _add_flange_markers(
      renderer.scene,
      rl_tgt_w[p],
      rl_tgt_rw[p],
      rl_fpos_w[p],
      rl_frot_w[p],
      (rl_tgt_w[t_pos_idxs, 0], rl_tgt_w[t_pos_idxs, 1]),
      (rl_fpos_w[t_pos_idxs, 0], rl_fpos_w[t_pos_idxs, 1]),
      RGBA_RL,
      sphere_r=0.027,
      triad_len=0.082,
    )
    img_rl = renderer.render()

    # Compose HUD canvas
    canvas = Image.new("RGB", (total_w, total_h), BG_CANVAS)
    canvas.paste(Image.fromarray(img_wbc), (0, banner_h))
    canvas.paste(Image.fromarray(img_rl), (vw, banner_h))
    draw = ImageDraw.Draw(canvas)

    # Top banner
    draw.rectangle((0, 0, total_w, banner_h), fill=BG_BANNER)
    draw.line((0, banner_h - 1, total_w, banner_h - 1), fill=BORDER_CLR, width=1)
    draw.line((vw, banner_h, vw, banner_h + vh), fill=BORDER_CLR, width=2)

    draw.text(
      (16, 7),
      "Unit00 P6 移动底盘对比  |  移动 MPC+WBC vs P6 100 Hz RL",
      fill=TEXT_PRI,
      font=fonts.title,
    )
    draw.text(
      (16, 33),
      "20 s 全程 (1.15x) · 原生 MuJoCo 轮式接触 NoSlip=1 · 跟随相机 · 地面绿线=参考底盘轨迹",
      fill=TEXT_SEC,
      font=fonts.subtitle,
    )

    badge_txt = "急刹反转 · Brake" if in_brake else st_cn
    badge_clr = (212, 46, 62) if in_brake else st_clr
    _draw_pill(
      draw,
      (total_w - 294, 11, total_w - 136, 43),
      badge_txt,
      fonts.label,
      fill=badge_clr,
      text_fill=(255, 255, 255),
    )
    _draw_pill(
      draw,
      (total_w - 128, 11, total_w - 12, 43),
      f"t={t_now:4.1f}/20.0s",
      fonts.mono_b,
      fill=(28, 36, 50),
      outline=BORDER_CLR,
      text_fill=TEXT_PRI,
    )

    # Viewport pills & live local flange errors
    wl_p, wr_p = float(wb_perr[p, 0]), float(wb_perr[p, 1])
    wl_r, wr_r = float(wb_rdeg[p, 0]), float(wb_rdeg[p, 1])
    rl_p, rr_p = float(rl_perr[p, 0]), float(rl_perr[p, 1])
    rl_r, rr_r = float(rl_rdeg[p, 0]), float(rl_rdeg[p, 1])
    p4_p_now = 0.5 * float(p4_perr[p, 0] + p4_perr[p, 1])

    _draw_pill(
      draw,
      (12, banner_h + 10, 316, banner_h + 38),
      "真实移动 MPC + WBC (BaseArm 模式 3)",
      fonts.label,
      fill=(20, 26, 38),
      outline=CLR_WBC,
      text_fill=TEXT_PRI,
      dot_fill=CLR_WBC,
    )
    _draw_pill(
      draw,
      (vw + 12, banner_h + 10, vw + 358, banner_h + 38),
      "P6 移动底盘 100 Hz RL (路由 11A model_3999)",
      fonts.label,
      fill=(20, 26, 38),
      outline=CLR_RL,
      text_fill=TEXT_PRI,
      dot_fill=CLR_RL,
    )

    _draw_pill(
      draw,
      (12, banner_h + vh - 38, 364, banner_h + vh - 10),
      f"局部 L/R {wl_p:4.1f}/{wr_p:4.1f} mm  |  姿态 {wl_r:4.2f}/{wr_r:4.2f}°",
      fonts.label_sm,
      fill=(16, 22, 32),
      outline=(86, 66, 44),
      text_fill=(255, 212, 160),
    )
    _draw_pill(
      draw,
      (vw + 12, banner_h + vh - 38, vw + 364, banner_h + vh - 10),
      f"局部 L/R {rl_p:4.1f}/{rr_p:4.1f} mm  |  姿态 {rl_r:4.2f}/{rr_r:4.2f}°",
      fonts.label_sm,
      fill=(16, 22, 32),
      outline=(38, 96, 112),
      text_fill=(170, 244, 255),
    )

    # Bottom telemetry strip: Base Velocity gauges + Local Error Bars + Brake Callout
    fy = banner_h + vh
    draw.rectangle((0, fy, total_w, total_h), fill=BG_PANEL)
    draw.line((0, fy, total_w, fy), fill=BORDER_CLR, width=1)

    vx_c, wz_c = float(vx_cmd[idx]), float(wz_cmd[idx])
    wb_vx, wb_wz = float(wbc_vbody[idx, 0]), float(wbc_vbody[idx, 2])
    rl_vx, rl_wz = float(rl_vbody[idx, 0]), float(rl_vbody[idx, 2])

    # Column A: Base velocity (vx, wz)
    draw.text(
      (16, fy + 8),
      f"底盘指令 vx={vx_c:+.2f}  wz={wz_c:+.2f}",
      fill=CLR_TGT,
      font=fonts.cjk_b_sm,
    )
    draw.text((16, fy + 31), "vx WBC", fill=CLR_WBC, font=fonts.mono_sm)
    _draw_signed_gauge(draw, 68, fy + 32, 128, 12, wb_vx, vx_c, 0.65, CLR_WBC)
    draw.text((202, fy + 31), f"{wb_vx:+.2f}", fill=CLR_WBC, font=fonts.mono_sm)

    draw.text((16, fy + 51), "vx RL ", fill=CLR_RL, font=fonts.mono_sm)
    _draw_signed_gauge(draw, 68, fy + 52, 128, 12, rl_vx, vx_c, 0.65, CLR_RL)
    draw.text((202, fy + 51), f"{rl_vx:+.2f}", fill=CLR_RL, font=fonts.mono_sm)

    draw.text((16, fy + 74), "wz WBC", fill=CLR_WBC, font=fonts.mono_sm)
    _draw_signed_gauge(draw, 68, fy + 75, 128, 12, wb_wz, wz_c, 0.50, CLR_WBC)
    draw.text((202, fy + 74), f"{wb_wz:+.2f}", fill=CLR_WBC, font=fonts.mono_sm)

    draw.text((16, fy + 94), "wz RL ", fill=CLR_RL, font=fonts.mono_sm)
    _draw_signed_gauge(draw, 68, fy + 95, 128, 12, rl_wz, wz_c, 0.50, CLR_RL)
    draw.text((202, fy + 94), f"{rl_wz:+.2f}", fill=CLR_RL, font=fonts.mono_sm)

    # Column B: Real-time local flange error bars (incl. P4 zero-shot)
    draw.line((254, fy + 10, 254, total_h - 10), fill=BORDER_CLR, width=1)
    wb_p_avg = 0.5 * (wl_p + wr_p)
    rl_p_avg = 0.5 * (rl_p + rr_p)
    draw.text(
      (264, fy + 8),
      "实时局部法兰误差 (0..14 mm)",
      fill=TEXT_SEC,
      font=fonts.label_sm,
    )
    err_rows = [
      ("WBC", wb_p_avg, CLR_WBC),
      ("P4零样本", p4_p_now, (186, 150, 255)),
      ("P6 RL", rl_p_avg, CLR_RL),
    ]
    for ri, (tag, val, clr) in enumerate(err_rows):
      ry = fy + 31 + ri * 25
      draw.text((264, ry), tag, fill=clr, font=fonts.cjk_b_sm)
      _draw_hbar(draw, 324, ry + 3, 122, 13, val, 14.0, clr)
      draw.text((452, ry + 1), f"{val:4.1f} mm", fill=clr, font=fonts.mono_b)

    # Column C: 4-stage timeline + overall & brake-reversal summary
    draw.line((520, fy + 10, 520, total_h - 10), fill=BORDER_CLR, width=1)
    cx = 532
    for key, cn, clr in stage_meta:
      active = key == st_key
      cw = 98
      _draw_pill(
        draw,
        (cx, fy + 10, cx + cw, fy + 34),
        cn,
        fonts.cjk_xs,
        fill=clr if active else BG_TRACK,
        text_fill=(255, 255, 255) if active else TEXT_MUTED,
        radius=5,
      )
      cx += cw + 5

    _draw_hbar(draw, 532, fy + 42, 407, 7, t_now, duration_s, badge_clr)

    draw.text(
      (532, fy + 58),
      f"全程 20s 局部RMSE: WBC {wbc_all_p:.2f}mm/{wbc_all_r:.2f}° vs RL {rl_all_p:.2f}mm/{rl_all_r:.2f}° (-89%)",
      fill=TEXT_PRI,
      font=fonts.cjk_xs,
    )
    brk_color = (255, 134, 142) if in_brake else (188, 224, 248)
    draw.text(
      (532, fy + 82),
      f"急刹(6-7.2s): WBC {wbc_brk_p:.2f} | P4零样本 {p4_brk_p:.2f} | P6 RL {rl_brk_p:.2f} mm",
      fill=brk_color,
      font=fonts.cjk_b_sm if in_brake else fonts.cjk_xs,
    )

    arr = np.asarray(canvas, dtype=np.uint8)
    out_frames.append(arr)
    if fi == kf_pos:
      keyframe_img = arr

  renderer.close()

  out_dir.mkdir(parents=True, exist_ok=True)
  kf_path = out_dir / "p6_mobile_wbc_vs_rl_keyframe.png"
  assert keyframe_img is not None
  Image.fromarray(keyframe_img).save(str(kf_path))

  if keyframe_only:
    return {"keyframe": str(kf_path.resolve())}

  gif_path = out_dir / "p6_mobile_wbc_vs_rl.gif"
  info = _save_gif(out_frames, gif_path, fps=fps, max_colors=128, bayer_scale=4)
  info["keyframe"] = str(kf_path.resolve())
  return info


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Render Unit00 MPC+WBC vs IK+100Hz RL comparison GIFs."
  )
  parser.add_argument(
    "--p5-dir",
    type=Path,
    default=Path("docs/benchmarks/unit00_p5"),
    help="Archived P5 benchmark directory.",
  )
  parser.add_argument(
    "--p6-dir",
    type=Path,
    default=Path("docs/benchmarks/unit00_p6"),
    help="Archived P6 mobile benchmark directory.",
  )
  parser.add_argument(
    "--out-dir",
    type=Path,
    default=Path("docs/benchmarks/unit00_gifs"),
    help="Output directory for GIFs and keyframe PNGs.",
  )
  parser.add_argument(
    "--only",
    nargs="+",
    choices=("official_ee", "p5", "p6"),
    default=["official_ee", "p5", "p6"],
    help="Subset of GIFs to render.",
  )
  parser.add_argument(
    "--keyframe-only",
    action="store_true",
    help="Render only representative keyframe PNGs for fast visual verification.",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  manifest: dict[str, Any] = {}
  if "official_ee" in args.only:
    print("[1/3] Rendering official_ee_wbc_vs_rl ...")
    manifest["official_ee"] = render_official_ee_gif(
      args.p5_dir / "official_ee",
      args.out_dir,
      keyframe_only=args.keyframe_only,
    )
    print("  ->", json.dumps(manifest["official_ee"], ensure_ascii=False))

  if "p5" in args.only:
    print("[2/3] Rendering p5_6dof_wholebody_pd_wbc_rl ...")
    manifest["p5"] = render_p5_wholebody_gif(
      args.p5_dir,
      args.out_dir,
      keyframe_only=args.keyframe_only,
    )
    print("  ->", json.dumps(manifest["p5"], ensure_ascii=False))

  if "p6" in args.only:
    print("[3/3] Rendering p6_mobile_wbc_vs_rl ...")
    manifest["p6"] = render_p6_mobile_gif(
      args.p6_dir,
      args.out_dir,
      keyframe_only=args.keyframe_only,
    )
    print("  ->", json.dumps(manifest["p6"], ensure_ascii=False))


if __name__ == "__main__":
  main()
