"""Build the pinned Unit-01 calibrated + twofinger_id MuJoCo asset in this repo.

Composes ``unit01_calibrated_body.urdf`` + ``tools/twofinger_id/fragment.urdf``
from ``gsrobot_cerebellum/robot_model`` onto the Unit-00/v3 spherical-wheel
planar base chassis, canonicalizes ``{left,right}_plate_joint`` ->
``{left,right}_wrist_pitch_joint`` to match Unit-01's ``hardware.yaml`` /
``controllers.yaml`` / ``/sensors_data_raw`` 19-joint wire contract, attaches
``v3_motor_*`` friction/damping/armature classes, verifies tool mass & CoM
against ``twofinger_id/tool.json`` (1.650071 kg/hand), and writes a
self-contained ``scene_friction.xml`` + ``source.json`` provenance manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "src/mjlab/asset_zoo/robots/gensong_unit01_twofinger_id"
MESH_DST = OUTPUT / "meshes"
UNIT00_SCENE = (
  ROOT / "src/mjlab/asset_zoo/robots/gensong_unit00_bare_flange/scene_friction.xml"
)

CANONICAL_BODY_JOINTS = (
  "ankle_joint",
  "knee_joint",
  "hip_pitch_joint",
  "hip_roll_joint",
  "waist_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_yaw_joint",
  "left_wrist_pitch_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_yaw_joint",
  "right_wrist_pitch_joint",
)

JOINT_RENAMES: dict[str, str] = {
  "left_plate_joint": "left_wrist_pitch_joint",
  "right_plate_joint": "right_wrist_pitch_joint",
}

REALISTIC_JOINT_CLASS: dict[str, str] = {
  "ankle_joint": "v3_motor_169nm",
  "knee_joint": "v3_motor_169nm",
  "hip_pitch_joint": "v3_motor_169nm",
  "hip_roll_joint": "v3_motor_50nm",
  "waist_joint": "v3_motor_50nm",
  "left_shoulder_pitch_joint": "v3_motor_84nm",
  "left_shoulder_roll_joint": "v3_motor_84nm",
  "left_shoulder_yaw_joint": "v3_motor_30nm",
  "left_elbow_joint": "v3_motor_50nm",
  "left_wrist_roll_joint": "v3_wrist_motor_9_6nm",
  "left_wrist_yaw_joint": "v3_wrist_motor_9_6nm",
  "left_wrist_pitch_joint": "v3_wrist_motor_9_6nm",
  "right_shoulder_pitch_joint": "v3_motor_84nm",
  "right_shoulder_roll_joint": "v3_motor_84nm",
  "right_shoulder_yaw_joint": "v3_motor_30nm",
  "right_elbow_joint": "v3_motor_50nm",
  "right_wrist_roll_joint": "v3_wrist_motor_9_6nm",
  "right_wrist_yaw_joint": "v3_wrist_motor_9_6nm",
  "right_wrist_pitch_joint": "v3_wrist_motor_9_6nm",
}

JOINT_ACTUATOR_FRCRANGE: dict[str, str] = {
  "ankle_joint": "-169 169",
  "knee_joint": "-260 260",
  "hip_pitch_joint": "-169 169",
  "hip_roll_joint": "-50 50",
  "waist_joint": "-50 50",
  "left_shoulder_pitch_joint": "-84 84",
  "left_shoulder_roll_joint": "-84 84",
  "left_shoulder_yaw_joint": "-30 30",
  "left_elbow_joint": "-50 50",
  "left_wrist_roll_joint": "-9.6 9.6",
  "left_wrist_yaw_joint": "-9.6 9.6",
  "left_wrist_pitch_joint": "-9.6 9.6",
  "right_shoulder_pitch_joint": "-84 84",
  "right_shoulder_roll_joint": "-84 84",
  "right_shoulder_yaw_joint": "-30 30",
  "right_elbow_joint": "-50 50",
  "right_wrist_roll_joint": "-9.6 9.6",
  "right_wrist_yaw_joint": "-9.6 9.6",
  "right_wrist_pitch_joint": "-9.6 9.6",
}


def sha256_file(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_vec(
  raw: str | None, default: tuple[float, ...] = (0.0, 0.0, 0.0)
) -> np.ndarray:
  if not raw:
    return np.array(default, dtype=np.float64)
  return np.array([float(x) for x in raw.strip().split()], dtype=np.float64)


def _fmt_vec(vals: np.ndarray | tuple[float, ...] | list[float], digits: int = 8) -> str:
  return " ".join(
    f"{0.0 if abs(float(x)) < 1e-12 else float(x):.{digits}g}" for x in vals
  )


def _rpy_to_rotmat(rpy: np.ndarray) -> np.ndarray:
  r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
  cr, sr = math.cos(r), math.sin(r)
  cp, sp = math.cos(p), math.sin(p)
  cy, sy = math.cos(y), math.sin(y)
  return np.array(
    [
      [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
      [-sp, cp * sr, cp * cr],
    ],
    dtype=np.float64,
  )


def _rpy_to_mj_quat(rpy: np.ndarray) -> np.ndarray:
  r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
  cr, sr = math.cos(0.5 * r), math.sin(0.5 * r)
  cp, sp = math.cos(0.5 * p), math.sin(0.5 * p)
  cy, sy = math.cos(0.5 * y), math.sin(0.5 * y)
  q = np.array(
    [
      cy * cp * cr + sy * sp * sr,
      cy * cp * sr - sy * sp * cr,
      cy * sp * cr + sy * cp * sr,
      sy * cp * cr - cy * sp * sr,
    ],
    dtype=np.float64,
  )
  n = float(np.linalg.norm(q))
  if n > 0.0:
    q /= n
  if q[0] < 0.0:
    q = -q
  return q


def _rot_to_mj_quat(rot: np.ndarray) -> np.ndarray:
  m = np.asarray(rot, dtype=np.float64)
  tr = float(m[0, 0] + m[1, 1] + m[2, 2])
  if tr > 0.0:
    s = math.sqrt(tr + 1.0) * 2.0
    w = 0.25 * s
    x = (m[2, 1] - m[1, 2]) / s
    y = (m[0, 2] - m[2, 0]) / s
    z = (m[1, 0] - m[0, 1]) / s
  elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
    s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
    w = (m[2, 1] - m[1, 2]) / s
    x = 0.25 * s
    y = (m[0, 1] + m[1, 0]) / s
    z = (m[0, 2] + m[2, 0]) / s
  elif m[1, 1] > m[2, 2]:
    s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
    w = (m[0, 2] - m[2, 0]) / s
    x = (m[0, 1] + m[1, 0]) / s
    y = 0.25 * s
    z = (m[1, 2] + m[2, 1]) / s
  else:
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
    w = (m[1, 0] - m[0, 1]) / s
    x = (m[0, 2] + m[2, 0]) / s
    y = (m[1, 2] + m[2, 1]) / s
    z = 0.25 * s
  q = np.array([w, x, y, z], dtype=np.float64)
  n = float(np.linalg.norm(q))
  if n > 0.0:
    q /= n
  if q[0] < 0.0:
    q = -q
  return q


def _extract_inertial(link_el: ET.Element) -> ET.Element | None:
  iner = link_el.find("inertial")
  if iner is None:
    return None
  mass_el = iner.find("mass")
  mass = float(mass_el.attrib["value"]) if mass_el is not None else 0.0
  if mass <= 1e-9:
    return None
  org = iner.find("origin")
  pos = _parse_vec(org.attrib.get("xyz") if org is not None else None)
  rpy = _parse_vec(org.attrib.get("rpy") if org is not None else None)
  ine = iner.find("inertia")
  if ine is None:
    return ET.Element(
      "inertial",
      {"pos": _fmt_vec(pos, 7), "mass": f"{mass:.7g}", "diaginertia": "1e-5 1e-5 1e-5"},
    )
  i_mat = np.array(
    [
      [float(ine.attrib["ixx"]), float(ine.attrib["ixy"]), float(ine.attrib["ixz"])],
      [float(ine.attrib["ixy"]), float(ine.attrib["iyy"]), float(ine.attrib["iyz"])],
      [float(ine.attrib["ixz"]), float(ine.attrib["iyz"]), float(ine.attrib["izz"])],
    ],
    dtype=np.float64,
  )
  r_org = _rpy_to_rotmat(rpy)
  i_body = 0.5 * (r_org @ i_mat @ r_org.T + (r_org @ i_mat @ r_org.T).T)
  eigvals, eigvecs = np.linalg.eigh(i_body)
  if np.linalg.det(eigvecs) < 0:
    eigvecs[:, 0] *= -1.0
  eigvals = np.maximum(eigvals, 1e-6)
  idx = np.argsort(eigvals)
  if eigvals[idx[0]] + eigvals[idx[1]] <= eigvals[idx[2]]:
    deficit = (eigvals[idx[2]] - (eigvals[idx[0]] + eigvals[idx[1]])) * 0.5 + 1e-6
    eigvals[idx[0]] += deficit
    eigvals[idx[1]] += deficit
  q = _rot_to_mj_quat(eigvecs)
  return ET.Element(
    "inertial",
    {
      "pos": _fmt_vec(pos, 7),
      "quat": _fmt_vec(q, 7),
      "mass": f"{mass:.7g}",
      "diaginertia": _fmt_vec(eigvals, 7),
    },
  )


def _extract_visual_mesh(
  link_el: ET.Element,
) -> tuple[str | None, str | None, np.ndarray, np.ndarray]:
  vis = link_el.find("visual")
  if vis is None:
    return None, None, np.zeros(3), np.zeros(3)
  mesh_el = vis.find("./geometry/mesh")
  if mesh_el is None or not mesh_el.attrib.get("filename"):
    return None, None, np.zeros(3), np.zeros(3)
  fn = str(mesh_el.attrib["filename"]).strip()
  org = vis.find("origin")
  pos = _parse_vec(org.attrib.get("xyz") if org is not None else None)
  rpy = _parse_vec(org.attrib.get("rpy") if org is not None else None)
  col = vis.find("./material/color")
  rgba = col.attrib.get("rgba") if col is not None else "0.752941 0.752941 0.752941 1"
  return fn, rgba, pos, rpy


def _compute_subtree_mass_com(
  root_link: str,
  links: dict[str, ET.Element],
  joints_by_parent: dict[str, list[ET.Element]],
) -> tuple[float, np.ndarray]:
  total_mass = 0.0
  weighted_pos = np.zeros(3, dtype=np.float64)

  def _walk(lname: str, t_parent: np.ndarray) -> None:
    nonlocal total_mass, weighted_pos
    lk = links.get(lname)
    if lk is not None:
      iner = lk.find("inertial")
      if iner is not None:
        m_el = iner.find("mass")
        m = float(m_el.attrib["value"]) if m_el is not None else 0.0
        if m > 0.0:
          org = iner.find("origin")
          p_loc = _parse_vec(org.attrib.get("xyz") if org is not None else None)
          p_root = t_parent[:3, :3] @ p_loc + t_parent[:3, 3]
          total_mass += m
          weighted_pos += m * p_root
    for j in joints_by_parent.get(lname, ()):
      org = j.find("origin")
      xyz = _parse_vec(org.attrib.get("xyz") if org is not None else None)
      rpy = _parse_vec(org.attrib.get("rpy") if org is not None else None)
      t_j = np.eye(4, dtype=np.float64)
      t_j[:3, :3] = _rpy_to_rotmat(rpy)
      t_j[:3, 3] = xyz
      _walk(j.find("child").attrib["link"], t_parent @ t_j)

  _walk(root_link, np.eye(4, dtype=np.float64))
  com = weighted_pos / total_mass if total_mass > 0.0 else np.zeros(3, dtype=np.float64)
  return total_mass, com


def build(cerebellum_root: Path) -> tuple[str, dict[str, Any]]:
  rm_root = cerebellum_root / "robot_model"
  body_urdf = rm_root / "body/unit01_calibrated_body.urdf"
  tool_dir = rm_root / "tools/twofinger_id"
  frag_urdf = tool_dir / "fragment.urdf"
  tool_json = tool_dir / "tool.json"

  body_root = ET.parse(body_urdf).getroot()
  frag_root = ET.parse(frag_urdf).getroot()
  for child in list(frag_root):
    body_root.append(child)
  tool_meta = json.loads(tool_json.read_text(encoding="utf-8"))

  links: dict[str, ET.Element] = {
    el.attrib["name"]: el for el in body_root.findall("link")
  }
  joints_by_parent: dict[str, list[ET.Element]] = {}
  for j in body_root.findall("joint"):
    parent = j.find("parent").attrib["link"]
    joints_by_parent.setdefault(parent, []).append(j)

  # Start from Unit-00 scene_friction.xml (preserves skybox, grid, v3_motor_*
  # classes, spherical 0.10 m drive wheels, passive wheels, sensors, and 21-motor
  # actuator block), then swap the entire ankle_link subtree with Unit-01 + twofinger_id.
  scene_root = ET.parse(UNIT00_SCENE).getroot()
  scene_root.attrib["model"] = "unit01_calibrated_twofinger_id"

  # Keep only base/wheel meshes in the mesh <asset> block; add Unit-01 body + gripper meshes.
  all_assets = scene_root.findall("asset")
  mesh_asset = all_assets[-1]
  existing_meshes: dict[str, ET.Element] = {}
  for m_el in list(mesh_asset.findall("mesh")):
    mname = m_el.attrib["name"]
    if mname.startswith("robot_mesh_"):
      existing_meshes[mname] = m_el
    else:
      mesh_asset.remove(m_el)

  # Candidate mesh search order matching gsrobot_cerebellum/robot_model/compose_model.py.
  local_mesh_roots = (
    ROOT / "gensong_asseets/gensong_wheel_v3/meshes",
    ROOT / "gensong_asseets/gsrobot_description/meshes",
  )
  ext_twofinger_root = (
    cerebellum_root
    / "shared/gensong_asseets/gsrobot_description/meshes/gensong_v3_twofinger"
  )
  MESH_DST.mkdir(parents=True, exist_ok=True)
  copied_meshes: dict[str, str] = {}

  def _resolve_and_register_mesh(raw_fn: str) -> str:
    basename = Path(raw_fn).name
    stem = Path(basename).stem
    local_hit: Path | None = None
    for mr in local_mesh_roots:
      cand = mr / basename
      if cand.is_file():
        local_hit = cand
        break
    if local_hit is not None:
      target_path = local_hit
    else:
      ext_hit = ext_twofinger_root / basename
      if not ext_hit.is_file():
        raise FileNotFoundError(
          f"Cannot locate mesh '{raw_fn}' in repo or {ext_twofinger_root}"
        )
      dst = MESH_DST / basename
      if not dst.is_file() or sha256_file(dst) != sha256_file(ext_hit):
        shutil.copy2(ext_hit, dst)
      copied_meshes[dst.relative_to(ROOT).as_posix()] = sha256_file(dst)
      target_path = dst

    rel_file = Path(os.path.relpath(target_path, OUTPUT)).as_posix()
    if stem not in existing_meshes:
      m_el = ET.SubElement(
        mesh_asset,
        "mesh",
        {"name": stem, "content_type": "model/stl", "file": rel_file},
      )
      existing_meshes[stem] = m_el
    else:
      existing_meshes[stem].set("file", rel_file)
    return stem

  wb = scene_root.find("worldbody")
  assert wb is not None
  base_body = wb.find("./body[@name='base_link']")
  assert base_body is not None
  old_head = base_body.find(".//body[@name='camera_head_link']")
  head_cams = list(old_head.findall("camera")) if old_head is not None else []
  old_ankle = base_body.find("./body[@name='ankle_link']")
  assert old_ankle is not None
  base_body.remove(old_ankle)

  emitted_joints: list[str] = []

  def _emit_subtree(parent_mj: ET.Element, parent_link: str) -> None:
    for j in joints_by_parent.get(parent_link, ()):
      raw_jname = j.attrib["name"]
      jtype = j.attrib.get("type", "fixed")
      child_name = j.find("child").attrib["link"]
      if "wheel" in raw_jname or "wheel" in child_name:
        continue

      org = j.find("origin")
      pos = _parse_vec(org.attrib.get("xyz") if org is not None else None)
      rpy = _parse_vec(org.attrib.get("rpy") if org is not None else None)
      b_attrs: dict[str, str] = {"name": child_name}
      if float(np.linalg.norm(pos)) > 1e-12:
        b_attrs["pos"] = _fmt_vec(pos, 7)
      if float(np.linalg.norm(rpy)) > 1e-9:
        b_attrs["quat"] = _fmt_vec(_rpy_to_mj_quat(rpy), 7)
      b_el = ET.SubElement(parent_mj, "body", b_attrs)

      lk = links[child_name]
      iner = _extract_inertial(lk)
      if iner is not None:
        b_el.append(iner)

      if jtype == "revolute":
        jname = JOINT_RENAMES.get(raw_jname, raw_jname)
        axis = _parse_vec(j.find("axis").attrib.get("xyz"))
        lim = j.find("limit")
        lo = float(lim.attrib["lower"])
        hi = float(lim.attrib["upper"])
        j_attrs: dict[str, str] = {
          "name": jname,
          "pos": "0 0 0",
          "axis": _fmt_vec(axis, 8),
          "range": f"{lo:.7g} {hi:.7g}",
          "actuatorfrcrange": JOINT_ACTUATOR_FRCRANGE[jname],
          "class": REALISTIC_JOINT_CLASS[jname],
        }
        ET.SubElement(b_el, "joint", j_attrs)
        emitted_joints.append(jname)

      raw_fn, rgba, vpos, vrpy = _extract_visual_mesh(lk)
      if raw_fn is not None:
        mname = _resolve_and_register_mesh(raw_fn)
        g_attrs: dict[str, str] = {
          "name": f"{child_name}_hull",
          "type": "mesh",
          "mesh": mname,
          "contype": "0",
          "conaffinity": "0",
          "group": "1",
          "density": "0",
          "rgba": rgba or "0.752941 0.752941 0.752941 1",
        }
        if float(np.linalg.norm(vpos)) > 1e-12:
          g_attrs["pos"] = _fmt_vec(vpos, 7)
        if float(np.linalg.norm(vrpy)) > 1e-9:
          g_attrs["quat"] = _fmt_vec(_rpy_to_mj_quat(vrpy), 7)
        ET.SubElement(b_el, "geom", g_attrs)

      if child_name == "camera_head_link" and head_cams:
        for cam in head_cams:
          b_el.append(cam)

      if child_name.endswith("_gripper_tcp"):
        ET.SubElement(
          b_el,
          "site",
          {
            "name": f"{child_name}_site",
            "pos": "0 0 0",
            "size": "0.006",
            "rgba": "1 1 0 0.8",
          },
        )

      _emit_subtree(b_el, child_name)

  _emit_subtree(base_body, "base_link")

  if tuple(emitted_joints) != CANONICAL_BODY_JOINTS:
    raise RuntimeError(
      f"Emitted joints {emitted_joints} != canonical {list(CANONICAL_BODY_JOINTS)}"
    )

  # Exclude rigidly bolted intra-hand tool siblings on the same wrist from self-collision
  # so enabling gripper/camera/wrist3 hulls produces zero false-positive contacts while
  # preserving all cross-arm, gripper-to-torso/head, and gripper-to-elbow/shoulder checks.
  old_contact = scene_root.find("contact")
  if old_contact is not None:
    scene_root.remove(old_contact)
  contact_el = ET.SubElement(scene_root, "contact")
  for side in ("left", "right"):
    rigid_hand = (
      f"wrist3_{side}_link",
      f"{side}_gripper_body_link",
      f"{side}_camera_wrist_link",
      f"{side}_gripper_finger1_link",
      f"{side}_gripper_finger2_link",
    )
    for i in range(len(rigid_hand)):
      for k in range(i + 1, len(rigid_hand)):
        ET.SubElement(
          contact_el,
          "exclude",
          {"body1": rigid_hand[i], "body2": rigid_hand[k]},
        )

  # Verify exact tool mass & CoM against twofinger_id/tool.json.
  left_mass, left_com = _compute_subtree_mass_com(
    "left_tool_flange", links, joints_by_parent
  )
  right_mass, right_com = _compute_subtree_mass_com(
    "right_tool_flange", links, joints_by_parent
  )
  for side, m_act, c_act in (("left", left_mass, left_com), ("right", right_mass, right_com)):
    m_exp = float(tool_meta[side]["mass"])
    c_exp = np.asarray(tool_meta[side]["com"], dtype=np.float64)
    if abs(m_act - m_exp) > 1e-3:
      raise RuntimeError(f"{side} mass mismatch: {m_act:.6f} vs {m_exp:.6f}")
    if float(np.linalg.norm(c_act - c_exp)) * 1000.0 > 2.0:
      raise RuntimeError(f"{side} CoM mismatch: {c_act.tolist()} vs {c_exp.tolist()}")

  ET.indent(scene_root, space="  ")
  xml_str = ET.tostring(scene_root, encoding="unicode") + "\n"

  manifest = {
    "robot": "unit01_calibrated_twofinger_id",
    "tool_id": "twofinger_id",
    "left_tool_mass_kg": round(left_mass, 6),
    "left_tool_com_m": [round(float(x), 6) for x in left_com],
    "right_tool_mass_kg": round(right_mass, 6),
    "right_tool_com_m": [round(float(x), 6) for x in right_com],
    "sha256": {
      "body/unit01_calibrated_body.urdf": sha256_file(body_urdf),
      "tools/twofinger_id/fragment.urdf": sha256_file(frag_urdf),
      "tools/twofinger_id/tool.json": sha256_file(tool_json),
      **copied_meshes,
    },
  }
  return xml_str, manifest


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--cerebellum",
    type=Path,
    default=Path("/home/robot-zhao/work/gsrobot_cerebellum/gsrobot_cerebellum"),
  )
  args = ap.parse_args()
  xml_str, manifest = build(args.cerebellum.resolve())
  OUTPUT.mkdir(parents=True, exist_ok=True)
  (OUTPUT / "scene_friction.xml").write_text(xml_str, encoding="utf-8")
  (OUTPUT / "source.json").write_text(
    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
  )
  print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
  main()
