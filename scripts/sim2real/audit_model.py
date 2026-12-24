"""Static physics, symmetry, collision, and hardware contract auditor for gs_sim2real.xml."""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  DEFAULT_Q_SIM2REAL_4W,
  ECCONFIG_EXPECTED_ORIEN,
  GENSONG_SIM2REAL_XML,
  GENSONG_SYSID_YAML,
  build_sim2real_spec,
  load_sysid_params,
)
from mjlab.asset_zoo.robots.gensong_gs.leg5_audit import audit_leg5

# STL-verified expected geometric relation between left_* and right_* parts:
#   - ROTZ_180:       c_R = [-cx, -cy, cz], offdiag = [+Ixy, -Ixz, -Iyz]
#   - IDENTICAL_COPY: c_R = [+cx, +cy, cz], offdiag = [+Ixy, +Ixz, +Iyz]
#   - MIRROR_XZ:      c_R = [+cx, -cy, cz], offdiag = [-Ixy, +Ixz, -Iyz]
STL_PART_TRANSFORMS: dict[str, str] = {
  "arm_1": "ROTZ_180",
  "arm_2": "ROTZ_180",
  "arm_3": "IDENTICAL_COPY",
  "arm_4": "IDENTICAL_COPY",
  "arm_5": "MIRROR_XZ",
  "leg_1": "IDENTICAL_COPY",
  "leg_2": "ROTZ_180",
  "leg_3": "MIRROR_XZ",
  "leg_4": "MIRROR_XZ",
  "leg_5": "MIRROR_XZ",
  "wheel_1": "MIRROR_XZ",
  "wheel_2": "MIRROR_XZ",
}


def _read_stl_vertices(path: Path) -> np.ndarray:
  data = path.read_bytes()
  if len(data) > 84:
    n_tri = struct.unpack("<I", data[80:84])[0]
    if 84 + n_tri * 50 == len(data):
      dt = np.dtype(
        [("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("a", "<u2")]
      )
      arr = np.frombuffer(data[84:], dtype=dt)
      return np.concatenate([arr["v0"], arr["v1"], arr["v2"]], axis=0).astype(
        np.float64
      )
  pts = []
  for line in data.decode("utf-8", errors="ignore").splitlines():
    s = line.strip()
    if s.startswith("vertex "):
      pts.append([float(x) for x in s.split()[1:4]])
  return np.asarray(pts, dtype=np.float64)


def run_audit(
  xml_path: Path = GENSONG_SIM2REAL_XML,
  sysid_path: Path = GENSONG_SYSID_YAML,
  ecconfig_path: Path | None = None,
  *,
  hal_ecconfig_path: Path | None = None,
  policies: tuple[Path, ...] = (),
  urdfs: tuple[Path, ...] = (),
) -> dict[str, Any]:
  """Run comprehensive static audit on gs_sim2real.xml and hardware contracts."""
  errors: list[str] = []
  warnings: list[str] = []
  checks: dict[str, Any] = {}

  tree = ET.parse(xml_path)
  root = tree.getroot()
  spec = build_sim2real_spec(sysid_path=sysid_path, xml_path=xml_path)
  model = spec.compile()
  data = mujoco.MjData(model)

  # 1. Floating base pollution check
  fb_damp = float(np.max(np.abs(model.dof_damping[:6])))
  fb_arm = float(np.max(np.abs(model.dof_armature[:6])))
  fb_fric = float(np.max(np.abs(model.dof_frictionloss[:6])))
  checks["floating_base"] = {
    "max_damping": fb_damp,
    "max_armature": fb_arm,
    "max_frictionloss": fb_fric,
    "pass": fb_damp == 0.0 and fb_arm == 0.0 and fb_fric == 0.0,
  }
  if not checks["floating_base"]["pass"]:
    errors.append(
      f"Floating base polluted: damping={fb_damp}, armature={fb_arm}, fric={fb_fric}"
    )

  # 2. Check no inflated passive damping in raw XML (before ActuatorCfg injection)
  raw_model = mujoco.MjModel.from_xml_path(str(xml_path))
  max_raw_damp = float(np.max(raw_model.dof_damping))
  max_raw_arm = float(np.max(raw_model.dof_armature))
  max_raw_fric = float(np.max(raw_model.dof_frictionloss))
  checks["raw_xml_passive_clean"] = {
    "max_damping": max_raw_damp,
    "max_armature": max_raw_arm,
    "max_frictionloss": max_raw_fric,
    "pass": max_raw_damp <= 0.01 and max_raw_arm <= 0.01 and max_raw_fric <= 0.05,
  }
  if not checks["raw_xml_passive_clean"]["pass"]:
    errors.append(
      f"Raw XML contains non-trivial passive joint params "
      f"(damp={max_raw_damp}, arm={max_raw_arm}, fric={max_raw_fric}); "
      "must be injected solely via sysid_params.yaml + ActuatorCfg."
    )

  # 3. STL-verified link symmetry & body position check
  bodies = {b.attrib["name"]: b for b in root.iter("body")}
  mesh_dir = xml_path.parent / "meshes"
  sym_report: dict[str, Any] = {}
  for part, mode in STL_PART_TRANSFORMS.items():
    bl, br = bodies[f"left_{part}"], bodies[f"right_{part}"]
    pl = np.fromstring(bl.attrib.get("pos", "0 0 0"), sep=" ")
    pr = np.fromstring(br.attrib.get("pos", "0 0 0"), sep=" ")
    pos_err = float(np.linalg.norm(pr - np.array([pl[0], -pl[1], pl[2]])))

    il = bl.find("inertial")
    ir = br.find("inertial")
    assert il is not None and ir is not None
    ml, mr = float(il.attrib["mass"]), float(ir.attrib["mass"])
    cl = np.fromstring(il.attrib["pos"], sep=" ")
    cr = np.fromstring(ir.attrib["pos"], sep=" ")
    fl = np.fromstring(il.attrib["fullinertia"], sep=" ")
    fr = np.fromstring(ir.attrib["fullinertia"], sep=" ")

    if mode == "MIRROR_XZ":
      exp_c = np.array([cl[0], -cl[1], cl[2]])
      exp_f = np.array([fl[0], fl[1], fl[2], -fl[3], fl[4], -fl[5]])
    elif mode == "ROTZ_180":
      exp_c = np.array([-cl[0], -cl[1], cl[2]])
      exp_f = np.array([fl[0], fl[1], fl[2], fl[3], -fl[4], -fl[5]])
    else:  # IDENTICAL_COPY
      exp_c = cl.copy()
      exp_f = fl.copy()

    com_err_mm = float(np.linalg.norm(cr - exp_c) * 1000.0)
    iner_err = float(np.linalg.norm(fr - exp_f))
    mass_err = abs(mr - ml)

    stl_note = "unchecked"
    if (mesh_dir / f"left_{part}.STL").exists() and (
      mesh_dir / f"right_{part}.STL"
    ).exists():
      v_l = _read_stl_vertices(mesh_dir / f"left_{part}.STL")
      v_r = _read_stl_vertices(mesh_dir / f"right_{part}.STL")
      stl_note = f"verts_L={len(v_l)},verts_R={len(v_r)}"

    ok = pos_err < 1e-4 and com_err_mm < 0.2 and iner_err < 1e-4 and mass_err < 1e-4
    sym_report[part] = {
      "transform": mode,
      "pos_err_mm": round(pos_err * 1000.0, 4),
      "com_err_mm": round(com_err_mm, 4),
      "inertia_err": round(iner_err, 6),
      "mass_err_kg": round(mass_err, 6),
      "stl": stl_note,
      "pass": ok,
    }
    if not ok:
      errors.append(
        f"Link pair {part} ({mode}) failed symmetry check: "
        f"pos_err={pos_err * 1000:.2f}mm, com_err={com_err_mm:.2f}mm, "
        f"iner_err={iner_err:.5f}"
      )
  checks["link_symmetry"] = sym_report

  # 4. Collision group consistency (all class="collision" geoms must be group=3)
  bad_groups = []
  for g in root.iter("geom"):
    if g.attrib.get("class") == "collision":
      grp = g.attrib.get("group", "3")
      if grp != "3":
        bad_groups.append((g.attrib.get("name", "<unnamed>"), grp))
  checks["collision_groups"] = {"non_group3": bad_groups, "pass": len(bad_groups) == 0}
  if bad_groups:
    errors.append(f"Collision geoms with group != 3: {bad_groups}")

  # 5. Waist2 vs Body clearance across full joint_waist2 range [-0.2253, +0.2253]
  w2_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_waist2")
  body_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "body_collision")
  w2_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "waist2_collision")
  min_dist = float("inf")
  for angle in np.linspace(-0.225322, 0.225322, 21):
    mujoco.mj_resetData(model, data)
    data.qpos[model.jnt_qposadr[w2_jid]] = angle
    mujoco.mj_forward(model, data)
    fromto = np.zeros(6)
    dist = float(mujoco.mj_geomDistance(model, data, body_gid, w2_gid, 1.0, fromto))
    min_dist = min(min_dist, dist)
  checks["waist2_clearance"] = {
    "min_distance_m": round(min_dist, 4),
    "required_m": 0.04,
    "pass": min_dist >= 0.04,
  }
  if min_dist < 0.04:
    errors.append(
      f"waist2_collision min clearance to body_collision is {min_dist * 100:.2f} cm (< 4.0 cm)"
    )

  # 6. IMU site & sensors
  required_sensors = ("quat_sensor", "gyro_sensor", "accel_sensor")
  missing_sensors = [
    s
    for s in required_sensors
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, s) < 0
  ]
  checks["imu_sensors"] = {
    "missing": missing_sensors,
    "pass": len(missing_sensors) == 0,
  }
  if missing_sensors:
    errors.append(f"Missing IMU sensors: {missing_sensors}")

  # 7. leg_5 mechanical hard-stop & 4W static load envelope
  sysid = load_sysid_params(sysid_path)
  leg5_eff = float(sysid["actuators"]["leg_5"]["effort_limit"])
  w1_eff = float(sysid["actuators"]["wheel_1"]["effort_limit"])
  l5_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_left_leg_5")
  r5_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_right_leg_5")
  l5_limited = bool(model.jnt_limited[l5_jid] and model.jnt_limited[r5_jid])

  mujoco.mj_resetData(model, data)
  for jname, qval in DEFAULT_Q_SIM2REAL_4W.items():
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    data.qpos[model.jnt_qposadr[jid]] = qval
  data.qpos[2] = 1.40
  mujoco.mj_forward(model, data)
  w1_pos = data.geom_xpos[
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_1_collision")
  ]
  w2_pos = data.geom_xpos[
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_wheel_2_collision")
  ]
  wb = float(w2_pos[0] - w1_pos[0])
  com_dx = float(data.subtree_com[1][0] - w1_pos[0])
  aux_share = com_dx / max(wb, 1e-6)
  w_diff_mm = float(((w2_pos[2] - 0.075) - (w1_pos[2] - 0.107)) * 1000.0)
  checks["four_wheel_statics"] = {
    "total_mass_kg": round(float(model.body_mass.sum()), 4),
    "leg_5_effort_limit_nm": leg5_eff,
    "wheel_1_effort_limit_nm": w1_eff,
    "leg_5_hardstop_enabled": l5_limited,
    "wheelbase_mm": round(wb * 1000.0, 2),
    "com_ahead_of_wheel1_mm": round(com_dx * 1000.0, 2),
    "aux_wheel_load_share_pct": round(aux_share * 100.0, 2),
    "w2_minus_w1_height_mm": round(w_diff_mm, 2),
    "pass": (
      leg5_eff <= 13.5
      and w1_eff <= 18.0
      and l5_limited
      and 0.10 <= aux_share <= 0.48
      and abs(w_diff_mm) <= 5.0
    ),
  }
  if not checks["four_wheel_statics"]["pass"]:
    errors.append(f"4W statics/limits check failed: {checks['four_wheel_statics']}")

  # 8. Optional cross-check against ros2_ws ecConfig.json
  try:
    ec = json.loads(ecconfig_path.read_text()) if ecconfig_path is not None else None
    if ecconfig_path is not None and not isinstance(ec, dict):
      raise ValueError("Expected a ROS ecConfig object")
    leg5 = audit_leg5(model, ec, hal_ecconfig_path, policies, urdfs)
    checks["leg5_coordinates"] = leg5
    for name, axis in leg5["axes"].items():
      for path, delta in axis["fk"]["standby"]["urdf_minus_mj_wheel2_mm"].items():
        if np.linalg.norm(delta) > 1e-6:
          warnings.append(f"{name} {path} URDF-MJ wheel centre delta (mm): {delta}")
    if ec is None:
      warnings.append("No ROS ecConfig checked")
    if ecconfig_path is not None:
      ec_mismatches: list[str] = []
      group_prefix_map = {
        "X2": "joint_left_arm",
        "X3": "joint_right_arm",
        "X4": "joint_waist",
        "X5": "joint_left_leg",
        "X6": "joint_right_leg",
      }
      for key, prefix in group_prefix_map.items():
        if key not in ec:
          ec_mismatches.append(f"Missing group {key}")
          continue
        prop = ec[key]["property"]
        oriens = prop["orien"]
        for idx, orien in enumerate(oriens, start=1):
          jname = f"{prefix}{idx}" if prefix == "joint_waist" else f"{prefix}_{idx}"
          exp_o = ECCONFIG_EXPECTED_ORIEN.get(jname)
          if exp_o is not None and orien != exp_o:
            ec_mismatches.append(f"{jname}: ecConfig orien={orien} != expected {exp_o}")
      checks["ecconfig_cross_check"] = {
        "path": str(ecconfig_path),
        "mismatches": ec_mismatches,
        "pass": len(ec_mismatches) == 0,
      }
      if ec_mismatches:
        errors.append(f"ecConfig orientation mismatches: {ec_mismatches}")

  except (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    OverflowError,
    ET.ParseError,
    yaml.YAMLError,
  ) as exc:
    errors.append(f"Coordinate contract failed: {exc}")

  return {
    "xml_path": str(xml_path),
    "sysid_path": str(sysid_path),
    "scope": "offline model and supplied file consistency only",
    "passed": len(errors) == 0,
    "hardware_ready": False,
    "hardware_blockers": [
      "Physical stop, zero, encoder mode and drive limits unverified",
      "Standby margin unqualified and residual actions can saturate at a stop",
    ],
    "errors": errors,
    "warnings": warnings,
    "checks": checks,
  }


ECCONFIG_ENV_VAR = "GENSONG_ECCONFIG_PATH"
_ECCONFIG_REL = (
  Path("robotframework_ros2") / "gsrobot_hw_real" / "cfg" / "ecConfig.json"
)


def resolve_ecconfig_path(cli_path: Path | None = None) -> Path | None:
  """Resolve ecConfig.json via CLI arg -> GENSONG_ECCONFIG_PATH -> auto-discovery."""
  if cli_path is not None:
    return cli_path if cli_path.is_file() else None

  env_val = os.environ.get(ECCONFIG_ENV_VAR)
  if env_val:
    env_path = Path(env_val).expanduser()
    return env_path if env_path.is_file() else None

  repo_root = Path(__file__).resolve().parents[2]
  candidates = [
    repo_root.parent / _ECCONFIG_REL,
    repo_root.parent / "ros2_ws" / "src" / _ECCONFIG_REL,
    repo_root.parent / "wheel_legged_ros2_ws" / "src" / _ECCONFIG_REL,
    Path.home() / "wheel_legged_ros2_ws" / "src" / _ECCONFIG_REL,
    Path.home() / "ros2_ws" / "src" / _ECCONFIG_REL,
  ]
  for cand in candidates:
    if cand.is_file():
      return cand

  home = Path.home()
  for pat in (
    str(_ECCONFIG_REL),
    str(Path("*") / _ECCONFIG_REL),
    str(Path("*") / "src" / _ECCONFIG_REL),
    str(Path("*") / "*" / "src" / _ECCONFIG_REL),
    str(Path("*") / "*" / "*" / "src" / _ECCONFIG_REL),
  ):
    for match in sorted(home.glob(pat)):
      if match.is_file():
        return match
  return None


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Audit gs_sim2real.xml & hardware contracts."
  )
  parser.add_argument("--xml", type=Path, default=GENSONG_SIM2REAL_XML)
  parser.add_argument("--sysid", type=Path, default=GENSONG_SYSID_YAML)
  parser.add_argument(
    "--ecconfig",
    type=Path,
    default=None,
    help=(
      "Path to robotframework_ros2 ecConfig.json. Defaults to "
      f"${ECCONFIG_ENV_VAR} or local workspace auto-discovery."
    ),
  )
  parser.add_argument(
    "--hal-ecconfig", type=Path, help="Separate HAL reference for leg_5"
  )
  parser.add_argument(
    "--policy", type=Path, action="append", default=[], help="4W ROS YAML (repeatable)"
  )
  parser.add_argument(
    "--urdf",
    type=Path,
    action="append",
    default=[],
    help="ROS URDF for wheel FK (repeatable)",
  )
  parser.add_argument(
    "--require-hardware-ready",
    action="store_true",
    help="Exit nonzero if hardware readiness is not established (always offline)",
  )
  parser.add_argument("--save-json", type=Path, default=None)
  parser.add_argument("--check-strict", action="store_true")
  args = parser.parse_args()

  ec_path = resolve_ecconfig_path(args.ecconfig)
  if ec_path is None and (args.ecconfig or os.environ.get(ECCONFIG_ENV_VAR)):
    parser.error("Explicit ROS ecConfig path does not exist")
  report = run_audit(
    xml_path=args.xml,
    sysid_path=args.sysid,
    ecconfig_path=ec_path,
    hal_ecconfig_path=args.hal_ecconfig,
    policies=tuple(args.policy),
    urdfs=tuple(args.urdf),
  )

  if args.save_json is not None:
    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(
      json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

  print(json.dumps(report, indent=2, ensure_ascii=False))
  if args.require_hardware_ready and not report["hardware_ready"]:
    sys.exit(2)
  if args.check_strict and not report["passed"]:
    sys.exit(1)


if __name__ == "__main__":
  main()
