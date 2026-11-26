"""Generate self-contained browser MuJoCo WASM + ONNX Web assets for Gensong Omni.

Exports:
  - web/assets/scenes/{scene_park,scene_flat,scene_stairs,scene_slopes}.xml
  - web/assets/meshes/*.STL
  - web/assets/policy.onnx (single self-contained ONNX file, no external .data)
  - web/assets/web_config.json (exact joints, actuators, manifolds, scales, scan params)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import onnx

from mjlab.asset_zoo.robots import get_gensong_gs_omni_robot_cfg
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  DEFAULT_Q_1W_L,
  DEFAULT_Q_1W_R,
  DEFAULT_Q_2W,
  GENSONG_2W_NOMINAL_BASE_HEIGHT,
  GENSONG_2W_WHEEL_RADIUS,
  GENSONG_GS_OMNI_POS_ACTION_SCALE,
  GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
  GENSONG_GS_OMNI_WHEEL_VEL_SCALE,
  GENSONG_GS_XML,
  GENSONG_OMNI_1W_HEIGHT_NOMINAL,
  GENSONG_OMNI_2W_HEIGHT_ANCHORS,
  GENSONG_OMNI_2W_HEIGHT_NOMINAL,
  GENSONG_OMNI_2W_HEIGHT_RANGE,
  GENSONG_OMNI_4W_HEIGHT_ANCHORS,
  GENSONG_OMNI_4W_HEIGHT_NOMINAL,
  GENSONG_OMNI_4W_HEIGHT_RANGE,
  GENSONG_OMNI_ARM_2_NOMINAL,
  GENSONG_OMNI_ARM_4_NOMINAL,
  GENSONG_OMNI_POS_JOINTS,
  GENSONG_OMNI_VEL_JOINTS,
  GENSONG_WHEEL_1_JOINTS,
)
from mjlab.entity import Entity


def _resolve_action_pos_scales(joint_names: tuple[str, ...]) -> list[float]:
  scales: list[float] = []
  for jname in joint_names:
    matched = None
    for pat, val in GENSONG_GS_OMNI_POS_ACTION_SCALE.items():
      if re.fullmatch(pat, jname):
        matched = float(val)
        break
    if matched is None:
      raise KeyError(f"No action scale matched joint {jname!r}")
    scales.append(matched)
  return scales


def _add_terrain_box(
  parent: ET.Element,
  name: str,
  pos: tuple[float, float, float],
  size: tuple[float, float, float],
  rgba: tuple[float, float, float, float],
  euler: tuple[float, float, float] | None = None,
  contype: int = 1,
  conaffinity: int = 1,
  group: int = 0,
) -> None:
  attrib: dict[str, str] = {
    "name": name,
    "type": "box",
    "pos": f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}",
    "size": f"{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}",
    "rgba": f"{rgba[0]:.3f} {rgba[1]:.3f} {rgba[2]:.3f} {rgba[3]:.3f}",
    "group": str(group),
    "contype": str(contype),
    "conaffinity": str(conaffinity),
    "condim": "3",
    "friction": "1.0 0.005 0.0001",
  }
  if euler is not None:
    attrib["euler"] = f"{euler[0]:.5f} {euler[1]:.5f} {euler[2]:.5f}"
  ET.SubElement(parent, "geom", attrib)


def _add_stair_flight(
  worldbody: ET.Element,
  prefix: str,
  x_start: float,
  y_center: float,
  width: float,
  num_steps: int,
  step_rise: float,
  step_tread: float,
  top_length: float,
  direction: float = 1.0,
) -> None:
  """Add a symmetric up-platform-down staircase along +X (direction=+1) or -X (-1)."""
  half_w = 0.5 * width
  half_t = 0.5 * step_tread
  # Ascending steps
  for i in range(num_steps):
    h = (i + 1) * step_rise
    cx = x_start + direction * (i + 0.5) * step_tread
    shade = 0.34 + 0.03 * (i % 2)
    _add_terrain_box(
      worldbody,
      f"{prefix}_up_{i}",
      pos=(cx, y_center, 0.5 * h),
      size=(half_t, half_w, 0.5 * h),
      rgba=(shade, shade + 0.05, shade + 0.12, 1.0),
    )
  # Top landing platform
  top_h = num_steps * step_rise
  plat_cx = x_start + direction * (num_steps * step_tread + 0.5 * top_length)
  _add_terrain_box(
    worldbody,
    f"{prefix}_top",
    pos=(plat_cx, y_center, 0.5 * top_h),
    size=(0.5 * top_length, half_w, 0.5 * top_h),
    rgba=(0.30, 0.42, 0.54, 1.0),
  )
  # Descending steps
  down_start = x_start + direction * (num_steps * step_tread + top_length)
  for i in range(num_steps):
    h = (num_steps - i) * step_rise
    cx = down_start + direction * (i + 0.5) * step_tread
    shade = 0.34 + 0.03 * (i % 2)
    _add_terrain_box(
      worldbody,
      f"{prefix}_down_{i}",
      pos=(cx, y_center, 0.5 * h),
      size=(half_t, half_w, 0.5 * h),
      rgba=(shade, shade + 0.05, shade + 0.12, 1.0),
    )


def _add_ramp_bridge(
  worldbody: ET.Element,
  prefix: str,
  x_start: float,
  y_center: float,
  width: float,
  ramp_len: float,
  height: float,
  top_length: float,
  direction: float = 1.0,
) -> None:
  """Add a smooth uphill ramp -> elevated deck -> downhill ramp bridge."""
  half_w = 0.5 * width
  slope_angle = math.atan2(height, ramp_len)
  slab_len = math.hypot(ramp_len, height)
  slab_thick = 0.16
  # Position slab so its top surface meets z=0 at x_start and z=height at x_start+dir*ramp_len
  mid_x = x_start + direction * 0.5 * ramp_len
  mid_z = 0.5 * height
  # Shift slab center normal-downward by 0.5 * slab_thick
  nx = -direction * math.sin(slope_angle)
  nz = math.cos(slope_angle)
  up_cx = mid_x - 0.5 * slab_thick * nx
  up_cz = mid_z - 0.5 * slab_thick * nz
  # Pitch around Y: +pitch tilts +X downward, so uphill in +X needs -slope_angle
  pitch_up = -direction * slope_angle
  _add_terrain_box(
    worldbody,
    f"{prefix}_ramp_up",
    pos=(up_cx, y_center, up_cz),
    size=(0.5 * slab_len, half_w, 0.5 * slab_thick),
    rgba=(0.30, 0.48, 0.42, 1.0),
    euler=(0.0, pitch_up, 0.0),
  )
  # Flat top deck
  plat_cx = x_start + direction * (ramp_len + 0.5 * top_length)
  _add_terrain_box(
    worldbody,
    f"{prefix}_deck",
    pos=(plat_cx, y_center, 0.5 * height),
    size=(0.5 * top_length + 0.04, half_w, 0.5 * height),
    rgba=(0.27, 0.44, 0.40, 1.0),
  )
  # Downhill ramp
  down_x0 = x_start + direction * (ramp_len + top_length)
  d_mid_x = down_x0 + direction * 0.5 * ramp_len
  d_nx = direction * math.sin(slope_angle)
  down_cx = d_mid_x - 0.5 * slab_thick * d_nx
  down_cz = mid_z - 0.5 * slab_thick * nz
  pitch_down = direction * slope_angle
  _add_terrain_box(
    worldbody,
    f"{prefix}_ramp_down",
    pos=(down_cx, y_center, down_cz),
    size=(0.5 * slab_len, half_w, 0.5 * slab_thick),
    rgba=(0.30, 0.48, 0.42, 1.0),
    euler=(0.0, pitch_down, 0.0),
  )


def _add_rough_pad(
  worldbody: ET.Element,
  prefix: str,
  x_start: float,
  y_center: float,
  nx: int = 12,
  ny: int = 6,
  tile_xy: float = 0.42,
  direction: float = -1.0,
) -> None:
  """Add a deterministic low-amplitude cobblestone/bump patch (1.2 - 3.6 cm)."""
  rng = np.random.default_rng(42)
  half_tile = 0.5 * tile_xy
  y0 = y_center - 0.5 * ny * tile_xy
  for ix in range(nx):
    for iy in range(ny):
      h = float(rng.uniform(0.012, 0.036))
      cx = x_start + direction * (ix + 0.5) * tile_xy
      cy = y0 + (iy + 0.5) * tile_xy
      c = 0.32 + 3.0 * h
      _add_terrain_box(
        worldbody,
        f"{prefix}_{ix}_{iy}",
        pos=(cx, cy, 0.5 * h),
        size=(half_tile, half_tile, 0.5 * h),
        rgba=(c, c * 0.96, c * 0.88, 1.0),
      )


def _add_crouch_gate(
  worldbody: ET.Element, x_pos: float, y_center: float, clearance_z: float = 1.52
) -> None:
  """Visual height-lowering gate (pillars solid, overhead bar visual-only height marker)."""
  _add_terrain_box(
    worldbody,
    "gate_post_l",
    pos=(x_pos, y_center + 1.05, 0.5 * clearance_z),
    size=(0.07, 0.07, 0.5 * clearance_z),
    rgba=(0.82, 0.52, 0.16, 1.0),
    contype=0,
    conaffinity=0,
    group=2,
  )
  _add_terrain_box(
    worldbody,
    "gate_post_r",
    pos=(x_pos, y_center - 1.05, 0.5 * clearance_z),
    size=(0.07, 0.07, 0.5 * clearance_z),
    rgba=(0.82, 0.52, 0.16, 1.0),
    contype=0,
    conaffinity=0,
    group=2,
  )
  _add_terrain_box(
    worldbody,
    "gate_bar",
    pos=(x_pos, y_center, clearance_z + 0.06),
    size=(0.08, 1.15, 0.06),
    rgba=(0.92, 0.62, 0.18, 0.85),
    contype=0,
    conaffinity=0,
    group=2,
  )


def _build_scene_xml(base_robot_xml: str, scene_name: str) -> str:
  root = ET.fromstring(base_robot_xml)

  # Ensure portable MuJoCo 3.x WASM compiler & option attributes.
  compiler = root.find("compiler")
  if compiler is None:
    compiler = ET.Element("compiler")
    root.insert(0, compiler)
  compiler.set("angle", "radian")
  compiler.set("meshdir", "meshes/")

  option = root.find("option")
  if option is None:
    option = ET.Element("option")
    root.insert(1, option)
  option.set("timestep", "0.005")
  option.set("integrator", "implicitfast")
  option.set("iterations", "10")
  option.set("ls_iterations", "20")
  # Strip attributes that older MuJoCo 3.1/3.2 WASM builds may not recognize.
  for unsupported in ("ccd_iterations", "sdf_iterations", "sdf_initpoints"):
    option.attrib.pop(unsupported, None)

  # Ensure visual lighting & checkerboard floor material exist.
  asset = root.find("asset")
  if asset is None:
    asset = ET.SubElement(root, "asset")
  ET.SubElement(
    asset,
    "texture",
    {
      "name": "skybox",
      "type": "skybox",
      "builtin": "gradient",
      "rgb1": "0.14 0.19 0.28",
      "rgb2": "0.05 0.07 0.11",
      "width": "512",
      "height": "512",
    },
  )
  ET.SubElement(
    asset,
    "texture",
    {
      "name": "grid_tex",
      "type": "2d",
      "builtin": "checker",
      "rgb1": "0.21 0.24 0.29",
      "rgb2": "0.17 0.19 0.24",
      "width": "512",
      "height": "512",
      "mark": "edge",
      "markrgb": "0.35 0.42 0.52",
    },
  )
  ET.SubElement(
    asset,
    "material",
    {
      "name": "grid_mat",
      "texture": "grid_tex",
      "texrepeat": "40 40",
      "texuniform": "true",
      "reflectance": "0.08",
    },
  )

  # Sanitize mesh file paths to bare basenames relative to meshdir="meshes/".
  for mesh_el in asset.findall("mesh"):
    fpath = mesh_el.get("file")
    if fpath:
      mesh_el.set("file", Path(fpath).name)

  worldbody = root.find("worldbody")
  assert worldbody is not None

  # Add lights + infinite ground plane (group 0 for terrain_scan raycast!)
  ET.SubElement(
    worldbody,
    "light",
    {
      "name": "sun",
      "pos": "6 -6 12",
      "dir": "-0.4 0.4 -1",
      "diffuse": "0.95 0.95 0.98",
      "specular": "0.35 0.35 0.40",
      "directional": "true",
    },
  )
  ET.SubElement(
    worldbody,
    "geom",
    {
      "name": "ground_plane",
      "type": "plane",
      "pos": "0 0 0",
      "size": "60 60 0.1",
      "material": "grid_mat",
      "group": "0",
      "contype": "1",
      "conaffinity": "1",
      "condim": "3",
      "friction": "1.0 0.005 0.0001",
    },
  )

  if scene_name == "scene_park":
    # Front-left: 8.5 cm stairs up & down
    _add_stair_flight(
      worldbody,
      prefix="stairs_85",
      x_start=2.2,
      y_center=2.1,
      width=2.4,
      num_steps=8,
      step_rise=0.085,
      step_tread=0.34,
      top_length=1.8,
      direction=1.0,
    )
    # Front-right: smooth 10-degree uphill/downhill ramp bridge
    _add_ramp_bridge(
      worldbody,
      prefix="slope_main",
      x_start=2.2,
      y_center=-2.1,
      width=2.4,
      ramp_len=3.6,
      height=0.62,
      top_length=2.2,
      direction=1.0,
    )
    # Far-left: 11.0 cm tall stairs (Level 6 equivalent)
    _add_stair_flight(
      worldbody,
      prefix="stairs_110",
      x_start=2.2,
      y_center=5.2,
      width=2.2,
      num_steps=7,
      step_rise=0.110,
      step_tread=0.34,
      top_length=1.8,
      direction=1.0,
    )
    # Rear: rough cobblestone pad + crouch height gate
    _add_rough_pad(
      worldbody, prefix="rough", x_start=-2.4, y_center=0.0, nx=12, ny=6, direction=-1.0
    )
    _add_crouch_gate(worldbody, x_pos=-1.8, y_center=0.0, clearance_z=1.52)
  elif scene_name == "scene_stairs":
    # Straight ahead (+X): 8.5 cm stairs; straight behind (-X): 11.0 cm tall stairs
    _add_stair_flight(
      worldbody,
      prefix="stairs_85",
      x_start=1.6,
      y_center=0.0,
      width=3.2,
      num_steps=9,
      step_rise=0.085,
      step_tread=0.34,
      top_length=2.0,
      direction=1.0,
    )
    _add_stair_flight(
      worldbody,
      prefix="stairs_110",
      x_start=-1.8,
      y_center=0.0,
      width=3.2,
      num_steps=8,
      step_rise=0.110,
      step_tread=0.34,
      top_length=2.0,
      direction=-1.0,
    )
  elif scene_name == "scene_slopes":
    # Straight ahead (+X): 10° ramp; side (+Y): steeper 13° ramp; behind (-X): rough pad
    _add_ramp_bridge(
      worldbody,
      prefix="slope_10deg",
      x_start=1.8,
      y_center=0.0,
      width=3.0,
      ramp_len=4.0,
      height=0.70,
      top_length=2.4,
      direction=1.0,
    )
    _add_ramp_bridge(
      worldbody,
      prefix="slope_13deg",
      x_start=1.8,
      y_center=3.8,
      width=2.6,
      ramp_len=3.4,
      height=0.78,
      top_length=2.0,
      direction=1.0,
    )
    _add_rough_pad(
      worldbody, prefix="rough", x_start=-2.0, y_center=0.0, nx=14, ny=8, direction=-1.0
    )
  elif scene_name == "scene_flat":
    _add_crouch_gate(worldbody, x_pos=3.0, y_center=0.0, clearance_z=1.52)
  else:
    raise ValueError(f"Unknown scene_name: {scene_name}")

  ET.indent(root, space="  ")
  return ET.tostring(root, encoding="unicode")


def main() -> None:
  parser = argparse.ArgumentParser(description="Build browser MuJoCo WASM assets.")
  parser.add_argument(
    "--onnx-src",
    type=str,
    default="releases/gensong_omni_v5/policy.onnx",
    help="Source ONNX policy (external data automatically inlined).",
  )
  parser.add_argument("--out-dir", type=str, default="web/assets")
  args = parser.parse_args()

  out_dir = Path(args.out_dir)
  scenes_dir = out_dir / "scenes"
  meshes_dir = out_dir / "meshes"
  scenes_dir.mkdir(parents=True, exist_ok=True)
  meshes_dir.mkdir(parents=True, exist_ok=True)

  # 1. Copy all visual STL meshes from gs.xml meshes/
  src_meshes_dir = GENSONG_GS_XML.parent / "meshes"
  mesh_files: list[str] = []
  for src_file in sorted(src_meshes_dir.iterdir()):
    if src_file.is_file():
      shutil.copy2(src_file, meshes_dir / src_file.name)
      mesh_files.append(src_file.name)

  # 2. Export exact compiled Omni robot MJCF + 4 terrain scenes & compile-verify each!
  robot = Entity(get_gensong_gs_omni_robot_cfg())
  base_xml = robot.spec.to_xml()
  scene_names = ("scene_park", "scene_flat", "scene_stairs", "scene_slopes")
  compiled_model: mujoco.MjModel | None = None
  for sname in scene_names:
    xml_str = _build_scene_xml(base_xml, sname)
    out_xml = scenes_dir / f"{sname}.xml"
    out_xml.write_text(xml_str, encoding="utf-8")
    # Verify exact compilation with MuJoCo (with meshes resolved from out_dir)
    tmp_xml = out_dir / f"_verify_{sname}.xml"
    tmp_xml.write_text(xml_str, encoding="utf-8")
    try:
      m = mujoco.MjModel.from_xml_path(str(tmp_xml))
      if sname == "scene_park":
        compiled_model = m
    finally:
      tmp_xml.unlink(missing_ok=True)
    print(f"[WEB] Compiled & verified {out_xml}", flush=True)

  assert compiled_model is not None

  # 3. Export single self-contained ONNX file (weights inlined)
  onnx_src = Path(args.onnx_src)
  if not onnx_src.exists():
    raise FileNotFoundError(f"ONNX source not found: {onnx_src}")
  model_proto = onnx.load(str(onnx_src), load_external_data=True)
  onnx_out = out_dir / "policy.onnx"
  onnx.save_model(model_proto, str(onnx_out), save_as_external_data=False)
  print(
    f"[WEB] Wrote single-file ONNX {onnx_out} ({onnx_out.stat().st_size / 1e6:.2f} MB)",
    flush=True,
  )

  # 4. Extract exact MuJoCo qpos/qvel/actuator index tables so JS matches mjlab 1:1
  def _joint_qpos_adr(jname: str) -> int:
    jid = mujoco.mj_name2id(compiled_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    assert jid >= 0, f"Joint {jname} not found"
    return int(compiled_model.jnt_qposadr[jid])

  def _joint_dof_adr(jname: str) -> int:
    jid = mujoco.mj_name2id(compiled_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    assert jid >= 0, f"Joint {jname} not found"
    return int(compiled_model.jnt_dofadr[jid])

  def _actuator_id_for_joint(jname: str) -> int:
    jid = mujoco.mj_name2id(compiled_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    assert jid >= 0, f"Joint {jname} not found"
    for aid in range(compiled_model.nu):
      if int(compiled_model.actuator_trnid[aid, 0]) == jid:
        return aid
    raise KeyError(f"No actuator found targeting joint {jname!r}")

  root_body_id = mujoco.mj_name2id(compiled_model, mujoco.mjtObj.mjOBJ_BODY, "body")
  assert root_body_id >= 0

  web_config = {
    "control_hz": 50.0,
    "physics_dt": 0.005,
    "decimation": 4,
    "obs_dim": 577,
    "action_dim": 25,
    "history_length": 5,
    "clip_actions": 100.0,
    "root_body_id": int(root_body_id),
    "spawn_pos": [0.0, 0.0, 1.32],
    "pos_joints": list(GENSONG_OMNI_POS_JOINTS),
    "vel_joints": list(GENSONG_OMNI_VEL_JOINTS),
    "wheel_joints": list(GENSONG_WHEEL_1_JOINTS),
    "pos_qpos_adr": [_joint_qpos_adr(j) for j in GENSONG_OMNI_POS_JOINTS],
    "vel_dof_adr": [_joint_dof_adr(j) for j in GENSONG_OMNI_VEL_JOINTS],
    "pos_act_ids": [_actuator_id_for_joint(j) for j in GENSONG_OMNI_POS_JOINTS],
    "wheel_act_ids": [_actuator_id_for_joint(j) for j in GENSONG_WHEEL_1_JOINTS],
    "default_q_2w_pos23": [float(DEFAULT_Q_2W[j]) for j in GENSONG_OMNI_POS_JOINTS],
    "default_q_1w_l_pos23": [float(DEFAULT_Q_1W_L[j]) for j in GENSONG_OMNI_POS_JOINTS],
    "default_q_1w_r_pos23": [float(DEFAULT_Q_1W_R[j]) for j in GENSONG_OMNI_POS_JOINTS],
    "anchors_4w": [list(row) for row in GENSONG_OMNI_4W_HEIGHT_ANCHORS],
    "anchors_2w": [list(row) for row in GENSONG_OMNI_2W_HEIGHT_ANCHORS],
    "arm_2_nominal": float(GENSONG_OMNI_ARM_2_NOMINAL),
    "arm_4_nominal": float(GENSONG_OMNI_ARM_4_NOMINAL),
    "action_pos_scales": _resolve_action_pos_scales(GENSONG_OMNI_POS_JOINTS),
    "action_vel_scale": float(GENSONG_GS_OMNI_WHEEL_VEL_SCALE),
    "action_vel_clip": float(GENSONG_GS_OMNI_WHEEL_VEL_CLIP),
    "ref_filter_tau_s": 0.35,
    "period_s": 0.72,
    "hip_amp": 0.36,
    "knee_lift_amp": 0.56,
    "knee_extend_amp": 0.16,
    "stair_hip_abduction": 0.055,
    "arm_swing_amp": 0.22,
    "arm_elbow_swing_amp": 0.12,
    "cmd_deadband": 0.05,
    "cmd_full": 0.20,
    "height_ranges": {
      "4w": list(GENSONG_OMNI_4W_HEIGHT_RANGE),
      "2w": list(GENSONG_OMNI_2W_HEIGHT_RANGE),
      "1w": [GENSONG_OMNI_1W_HEIGHT_NOMINAL, GENSONG_OMNI_1W_HEIGHT_NOMINAL],
    },
    "nominal_heights": {
      "4w": float(GENSONG_OMNI_4W_HEIGHT_NOMINAL),
      "2w": float(GENSONG_OMNI_2W_HEIGHT_NOMINAL),
      "1w": float(GENSONG_OMNI_1W_HEIGHT_NOMINAL),
    },
    "height_slew_rate": 0.22,
    "wheel_radius": float(GENSONG_2W_WHEEL_RADIUS),
    "scan": {
      "size": [1.8, 0.9],
      "resolution": 0.15,
      "grid_shape": [7, 13],
      "offset": float(GENSONG_2W_NOMINAL_BASE_HEIGHT),
      "max_distance": 4.0,
      "scale": 0.5,
      "step_low": 0.018,
      "step_high": 0.036,
    },
    "obs_scales": {
      "base_ang_vel": 0.25,
      "joint_vel": 0.05,
    },
    "meshes": mesh_files,
    "scenes": [
      {"id": "scene_park", "label": "综合地形公园 (平地+楼梯+斜坡+颠簸)"},
      {"id": "scene_flat", "label": "纯平地广场 (4W/2W/1W 切换与降高)"},
      {"id": "scene_stairs", "label": "双楼梯专项场 (8.5cm & 11cm 台阶)"},
      {"id": "scene_slopes", "label": "上下坡与凹凸地形场"},
    ],
  }

  cfg_out = out_dir / "web_config.json"
  cfg_out.write_text(json.dumps(web_config, indent=2, ensure_ascii=False), encoding="utf-8")
  print(f"[WEB] Wrote {cfg_out} ({len(mesh_files)} meshes indexed)", flush=True)


if __name__ == "__main__":
  main()
