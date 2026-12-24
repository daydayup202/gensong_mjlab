"""Sim-to-Real hardware contract and EntityCfg builder for Gensong 83.3 kg robot.

Single source of truth for:
  - Cleaned MJCF model (`gs_sim2real.xml`) + `sysid_params.yaml` loading.
  - Real Ti5 CRA-PRO-2 harmonic drives (22 EtherCAT joints, PT mode) &
    SteadyWin CAN MIT hub wheels (`t_max=18 Nm`, `v_max=45 rad/s`).
  - Unified 24-DoF policy joint ordering aligned with `ros2_ws` (`gsrobot_deploy`).
  - Hardware polarity (`ecConfig.json` `orien` / `offset`) audit constants.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
import yaml

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import (
  ActuatorCfg,
  BuiltinMotorActuatorCfg,
  BuiltinPositionActuatorCfg,
  BuiltinVelocityActuatorCfg,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

GENSONG_SIM2REAL_DIR: Path = MJLAB_SRC_PATH / "asset_zoo" / "robots" / "gensong_gs"
GENSONG_SIM2REAL_XML: Path = GENSONG_SIM2REAL_DIR / "xmls" / "gs_sim2real.xml"
GENSONG_SYSID_YAML: Path = GENSONG_SIM2REAL_DIR / "sysid_params.yaml"
assert GENSONG_SIM2REAL_XML.exists(), f"Missing {GENSONG_SIM2REAL_XML}"
assert GENSONG_SYSID_YAML.exists(), f"Missing {GENSONG_SYSID_YAML}"

# ---------------------------------------------------------------------------
# Unified 24-DoF Policy Joint Contract (excludes head & passive wheel_2)
# ---------------------------------------------------------------------------
# Grouped left-then-right order matches `gsrobot_deploy` command_labels cleanly.
SIM2REAL_UPPER_JOINTS: tuple[str, ...] = (
  "joint_left_arm_1",
  "joint_left_arm_2",
  "joint_left_arm_3",
  "joint_left_arm_4",
  "joint_left_arm_5",
  "joint_right_arm_1",
  "joint_right_arm_2",
  "joint_right_arm_3",
  "joint_right_arm_4",
  "joint_right_arm_5",
  "joint_waist1",
  "joint_waist2",
)
SIM2REAL_LEG_JOINTS: tuple[str, ...] = (
  "joint_left_leg_1",
  "joint_left_leg_2",
  "joint_left_leg_3",
  "joint_left_leg_4",
  "joint_left_leg_5",
  "joint_right_leg_1",
  "joint_right_leg_2",
  "joint_right_leg_3",
  "joint_right_leg_4",
  "joint_right_leg_5",
)
SIM2REAL_WHEEL_JOINTS: tuple[str, ...] = (
  "joint_left_wheel_1",
  "joint_right_wheel_1",
)
SIM2REAL_PASSIVE_WHEEL_JOINTS: tuple[str, ...] = (
  "joint_left_wheel_2",
  "joint_right_wheel_2",
)
# 22 non-wheel active joints for joint_pos_rel observation
SIM2REAL_POS_OBS_JOINTS: tuple[str, ...] = SIM2REAL_UPPER_JOINTS + SIM2REAL_LEG_JOINTS
# 24 active joints for joint_vel observation & unified action slot contract
SIM2REAL_ALL_ACTIVE_JOINTS: tuple[str, ...] = (
  SIM2REAL_POS_OBS_JOINTS + SIM2REAL_WHEEL_JOINTS
)
# Phase 1 (4W) & Phase 2a (2W) lower-body active action joints (12 DoF)
SIM2REAL_LOWER_ACTIVE_JOINTS: tuple[str, ...] = (
  SIM2REAL_LEG_JOINTS + SIM2REAL_WHEEL_JOINTS
)

SIM2REAL_WHEEL_1_RADIUS: float = 0.107
SIM2REAL_WHEEL_2_RADIUS: float = 0.075
SIM2REAL_EFFECTIVE_TRACK_WIDTH: float = 0.335

# Hardware ecConfig.json orientation signs (xml_to_hw_sign handled inside EtherDriver)
# Recorded here for audit_model.py cross-checking and L0 dry-run verification.
ECCONFIG_EXPECTED_ORIEN: dict[str, int] = {
  "joint_left_arm_1": -1,
  "joint_left_arm_2": 1,
  "joint_left_arm_3": 1,
  "joint_left_arm_4": 1,
  "joint_left_arm_5": -1,
  "joint_right_arm_1": -1,
  "joint_right_arm_2": 1,
  "joint_right_arm_3": 1,
  "joint_right_arm_4": 1,
  "joint_right_arm_5": -1,
  "joint_waist1": 1,
  "joint_waist2": -1,
  "joint_left_leg_1": -1,
  "joint_left_leg_2": -1,
  "joint_left_leg_3": -1,
  "joint_left_leg_4": 1,
  "joint_left_leg_5": -1,
  "joint_right_leg_1": -1,
  "joint_right_leg_2": -1,
  "joint_right_leg_3": -1,
  "joint_right_leg_4": 1,
  "joint_right_leg_5": -1,
  "joint_left_wheel_1": -1,
  "joint_right_wheel_1": -1,
}

# Passively stable 4W Standby & nominal pose (verified 3s pure-Standby hold without RL):
#   - q3 = 8 deg, q4 = 45 deg, q5 = -1.3119 rad (-75.17 deg firmly into the 2-bar
#     scissor-linkage mechanical dead-stop): coplanar wheels (+3.1 mm), CoM +135 mm ahead
#     of wheel_1 (~40% front omni-wheel load carried by mechanical stop with ~0 Nm on leg_5,
#     ~60% rear rubber tire drive traction), massive forward & backward Standby stability margin.
#   - Arms tucked safely beside torso (+8 deg abduction, +25 deg elbow flex).
DEFAULT_Q_SIM2REAL_4W: dict[str, float] = {
  "joint_head": 0.0,
  "joint_waist1": 0.0,
  "joint_waist2": 0.0,
  "joint_left_arm_1": 0.0,
  "joint_left_arm_2": math.radians(8.0),
  "joint_left_arm_3": 0.0,
  "joint_left_arm_4": math.radians(25.0),
  "joint_left_arm_5": 0.0,
  "joint_right_arm_1": 0.0,
  "joint_right_arm_2": -math.radians(8.0),
  "joint_right_arm_3": 0.0,
  "joint_right_arm_4": math.radians(25.0),
  "joint_right_arm_5": 0.0,
  "joint_left_leg_1": 0.0,
  "joint_left_leg_2": 0.0,
  "joint_left_leg_3": math.radians(8.0),
  "joint_left_leg_4": math.radians(45.0),
  "joint_left_leg_5": -1.3119,
  "joint_right_leg_1": 0.0,
  "joint_right_leg_2": 0.0,
  "joint_right_leg_3": -math.radians(8.0),
  "joint_right_leg_4": -math.radians(45.0),
  "joint_right_leg_5": 1.3119,
  "joint_left_wheel_1": 0.0,
  "joint_right_wheel_1": 0.0,
  "joint_left_wheel_2": 0.0,
  "joint_right_wheel_2": 0.0,
}

# Safe 2W upright balance pose (CoM X aligned over wheel_1 axle, leg_5 folded to 0)
DEFAULT_Q_SIM2REAL_2W: dict[str, float] = {
  **DEFAULT_Q_SIM2REAL_4W,
  "joint_left_leg_3": math.radians(21.0),
  "joint_left_leg_4": math.radians(45.0),
  "joint_left_leg_5": 0.0,
  "joint_right_leg_3": -math.radians(21.0),
  "joint_right_leg_4": -math.radians(45.0),
  "joint_right_leg_5": 0.0,
}

SIM2REAL_ILLEGAL_CONTACT_BODIES: tuple[str, ...] = (
  "body",
  "head",
  "waist2",
  "left_arm_2",
  "left_arm_3",
  "left_arm_4",
  "left_arm_5",
  "right_arm_2",
  "right_arm_3",
  "right_arm_4",
  "right_arm_5",
  "left_leg_1",
  "right_leg_1",
  "left_leg_2",
  "right_leg_2",
  "left_leg_3",
  "right_leg_3",
  "left_leg_4",
  "right_leg_4",
  "left_leg_5",
  "right_leg_5",
)

# Conservative Stage-1 4W action scales (rad for legs, rad/s for wheel_1 MIT velocity)
SIM2REAL_4W_LEG_ACTION_SCALE: dict[str, float] = {
  r"joint_.*_leg_[12]": 0.12,
  r"joint_.*_leg_3": 0.25,
  r"joint_.*_leg_4": 0.30,
  r"joint_.*_leg_5": 0.10,
}
SIM2REAL_4W_WHEEL_VEL_SCALE: float = (
  6.0  # ±1 action -> ±6 rad/s (~0.64 m/s), clip ±15 rad/s (~1.6 m/s)
)
SIM2REAL_4W_WHEEL_VEL_CLIP: float = 15.0

# Stage-2 2W direct torque scale (Nm)
SIM2REAL_2W_WHEEL_TORQUE_SCALE: float = 18.0

# Hardware harmonic speed limits (rad/s) for soft-penalty & Sim2Sim gate checks
SIM2REAL_JOINT_VEL_LIMITS: dict[str, float] = {
  "joint_left_arm_1": 3.77,
  "joint_left_arm_2": 3.77,
  "joint_left_arm_3": 4.29,
  "joint_left_arm_4": 4.19,
  "joint_left_arm_5": 6.39,
  "joint_right_arm_1": 3.77,
  "joint_right_arm_2": 3.77,
  "joint_right_arm_3": 4.29,
  "joint_right_arm_4": 4.19,
  "joint_right_arm_5": 6.39,
  "joint_waist1": 3.77,
  "joint_waist2": 3.77,
  "joint_left_leg_1": 3.77,
  "joint_left_leg_2": 3.77,
  "joint_left_leg_3": 2.51,
  "joint_left_leg_4": 3.04,
  "joint_left_leg_5": 6.39,
  "joint_right_leg_1": 3.77,
  "joint_right_leg_2": 3.77,
  "joint_right_leg_3": 2.51,
  "joint_right_leg_4": 3.04,
  "joint_right_leg_5": 6.39,
  "joint_left_wheel_1": 45.0,
  "joint_right_wheel_1": 45.0,
}


def load_sysid_params(path: Path | None = None) -> dict[str, Any]:
  """Load physical parameters YAML (cold-start priors or measured SysID)."""
  yaml_path = Path(path) if path is not None else GENSONG_SYSID_YAML
  with open(yaml_path, encoding="utf-8") as f:
    data = yaml.safe_load(f)
  assert isinstance(data, dict), f"Invalid sysid YAML at {yaml_path}"
  return data


def _pad_solimp(
  vals: list[float] | tuple[float, ...],
) -> tuple[float, float, float, float, float]:
  """Pad 3-element MuJoCo solimp to 5 elements [dmin, dmax, width, midpoint, power]."""
  v = [float(x) for x in vals]
  if len(v) == 3:
    v.extend([0.5, 2.0])
  if len(v) != 5:
    raise ValueError(f"Expected 3 or 5 solimp values, got {len(v)}")
  return (v[0], v[1], v[2], v[3], v[4])


def build_sim2real_spec(
  sysid_path: Path | None = None, *, xml_path: Path = GENSONG_SIM2REAL_XML
) -> mujoco.MjSpec:
  """Load `gs_sim2real.xml` and apply calibrated IMU/body/contact/hard-stop params."""
  params = load_sysid_params(sysid_path)
  spec = mujoco.MjSpec.from_file(str(xml_path))
  mesh_dir = xml_path.parent / "meshes"
  assets: dict[str, bytes] = dict(spec.assets)
  if mesh_dir.is_dir():
    for mesh_file in mesh_dir.iterdir():
      if mesh_file.is_file():
        assets[mesh_file.name] = mesh_file.read_bytes()
  spec.assets = assets

  # 1. Apply calibrated IMU mounting extrinsics (pos & quat)
  imu_cfg = params.get("imu", {})
  for site in spec.sites:
    if site.name == "imu":
      if "pos" in imu_cfg:
        site.pos = np.asarray(imu_cfg["pos"], dtype=np.float64)
      if "quat" in imu_cfg:
        site.quat = np.asarray(imu_cfg["quat"], dtype=np.float64)

  # 2. Optional L2 calibrated torso mass/CoM/inertia override
  body_ovr = params.get("body_inertial_override", {})
  if body_ovr.get("enabled", False):
    for body in spec.bodies:
      if body.name == "body":
        body.mass = float(body_ovr["body_mass_kg"])
        body.ipos = np.asarray(body_ovr["body_com_pos_m"], dtype=np.float64)
        iyy_scale = float(body_ovr.get("body_iyy_scale", 1.0))
        if abs(iyy_scale - 1.0) > 1e-6:
          full = np.asarray(body.fullinertia, dtype=np.float64)
          if np.any(full != 0.0):
            full[1] *= iyy_scale
            body.fullinertia = full
          else:
            inert = np.asarray(body.inertia, dtype=np.float64)
            inert[1] *= iyy_scale
            body.inertia = inert

  # 3. Apply L1/L3 contact & mechanical hard-stop stiffness
  contact_cfg = params.get("contact", {})
  w1_cfg = contact_cfg.get("wheel_1", {})
  w2_cfg = contact_cfg.get("wheel_2", {})
  hs_cfg = contact_cfg.get("leg_5_hardstop", {})

  for geom in spec.geoms:
    if geom.name in ("left_wheel_1_collision", "right_wheel_1_collision"):
      if "friction" in w1_cfg:
        geom.friction = np.asarray(w1_cfg["friction"], dtype=np.float64)
      if "solref" in w1_cfg:
        geom.solref = np.asarray(w1_cfg["solref"], dtype=np.float64)
      if "solimp" in w1_cfg:
        geom.solimp = np.asarray(_pad_solimp(w1_cfg["solimp"]), dtype=np.float64)
    elif geom.name in ("left_wheel_2_collision", "right_wheel_2_collision"):
      if "friction" in w2_cfg:
        geom.friction = np.asarray(w2_cfg["friction"], dtype=np.float64)
      if "solref" in w2_cfg:
        geom.solref = np.asarray(w2_cfg["solref"], dtype=np.float64)
      if "solimp" in w2_cfg:
        geom.solimp = np.asarray(_pad_solimp(w2_cfg["solimp"]), dtype=np.float64)

  for joint in spec.joints:
    if joint.name in ("joint_left_leg_5", "joint_right_leg_5"):
      if "solreflimit" in hs_cfg:
        joint.solref_limit = np.asarray(hs_cfg["solreflimit"], dtype=np.float64)
      if "solimplimit" in hs_cfg:
        joint.solimp_limit = np.asarray(
          _pad_solimp(hs_cfg["solimplimit"]), dtype=np.float64
        )
    elif joint.name in ("joint_left_wheel_2", "joint_right_wheel_2"):
      joint.armature = float(w2_cfg.get("joint_armature", 0.0002))
      joint.damping = np.array(
        [float(w2_cfg.get("joint_damping", 0.003)), 0.0, 0.0], dtype=np.float64
      )
      joint.frictionloss = float(w2_cfg.get("joint_frictionloss", 0.03))

  return spec


def build_sim2real_actuators(
  wheel_mode: Literal["velocity", "torque"] = "velocity",
  enable_delay: bool = True,
  sysid_path: Path | None = None,
) -> tuple[ActuatorCfg, ...]:
  """Build actuator configs from `sysid_params.yaml` with over-margin delay buffers."""
  params = load_sysid_params(sysid_path)
  acts = params["actuators"]
  lat = params["latency_steps_500hz"]
  ec_lat = lat["ethercat"]
  can_lat = lat["can_wheel"]

  def _pos_act(
    expr: tuple[str, ...],
    key: str,
    bus_lat: dict[str, Any],
  ) -> BuiltinPositionActuatorCfg:
    a = acts[key]
    return BuiltinPositionActuatorCfg(
      target_names_expr=expr,
      stiffness=float(a["stiffness"]),
      damping=float(a["damping"]),
      effort_limit=float(a["effort_limit"]),
      armature=float(a["armature"]),
      viscous_damping=float(a["viscous_damping"]),
      frictionloss=float(a["frictionloss"]),
      delay_min_lag=int(bus_lat["delay_min_lag"]) if enable_delay else 0,
      delay_max_lag=int(bus_lat["delay_max_lag"]) if enable_delay else 0,
      delay_hold_prob=float(bus_lat["delay_hold_prob"]) if enable_delay else 0.0,
      delay_update_period=int(bus_lat["delay_update_period"]) if enable_delay else 0,
      delay_per_env_phase=enable_delay,
    )

  w = acts["wheel_1"]
  if wheel_mode == "velocity":
    wheel_act: ActuatorCfg = BuiltinVelocityActuatorCfg(
      target_names_expr=("joint_.*_wheel_1",),
      damping=float(w["velocity_damping"]),
      effort_limit=float(w["effort_limit"]),
      armature=float(w["armature"]),
      viscous_damping=float(w["viscous_damping"]),
      frictionloss=float(w["frictionloss"]),
      delay_min_lag=int(can_lat["delay_min_lag"]) if enable_delay else 0,
      delay_max_lag=int(can_lat["delay_max_lag"]) if enable_delay else 0,
      delay_hold_prob=float(can_lat["delay_hold_prob"]) if enable_delay else 0.0,
      delay_update_period=int(can_lat["delay_update_period"]) if enable_delay else 0,
      delay_per_env_phase=enable_delay,
    )
  elif wheel_mode == "torque":
    wheel_act = BuiltinMotorActuatorCfg(
      target_names_expr=("joint_.*_wheel_1",),
      effort_limit=float(w["effort_limit"]),
      gear=1.0,
      armature=float(w["armature"]),
      viscous_damping=float(w["viscous_damping"]),
      frictionloss=float(w["frictionloss"]),
      delay_min_lag=int(can_lat["delay_min_lag"]) if enable_delay else 0,
      delay_max_lag=int(can_lat["delay_max_lag"]) if enable_delay else 0,
      delay_hold_prob=float(can_lat["delay_hold_prob"]) if enable_delay else 0.0,
      delay_update_period=int(can_lat["delay_update_period"]) if enable_delay else 0,
      delay_per_env_phase=enable_delay,
    )
  else:
    raise ValueError(f"Unsupported wheel_mode: {wheel_mode!r}")

  return (
    _pos_act(("joint_head",), "head", can_lat),
    _pos_act(("joint_waist.*",), "waist", ec_lat),
    _pos_act(("joint_.*_arm_[12]",), "arm_1_2", ec_lat),
    _pos_act(("joint_.*_arm_3",), "arm_3", ec_lat),
    _pos_act(("joint_.*_arm_4",), "arm_4", ec_lat),
    _pos_act(("joint_.*_arm_5",), "arm_5", ec_lat),
    _pos_act(("joint_.*_leg_[12]",), "leg_1_2", ec_lat),
    _pos_act(("joint_.*_leg_3",), "leg_3", ec_lat),
    _pos_act(("joint_.*_leg_4",), "leg_4", ec_lat),
    _pos_act(("joint_.*_leg_5",), "leg_5", ec_lat),
    wheel_act,
  )


def get_gensong_sim2real_collision_cfg(
  sysid_path: Path | None = None,
) -> CollisionCfg:
  """Collision config preserving group=3, condim=6 wheels, and compliant tire solref."""
  params = load_sysid_params(sysid_path)
  w1 = params["contact"]["wheel_1"]
  w2 = params["contact"]["wheel_2"]
  w1_re = r".*_wheel_1_collision"
  w2_re = r".*_wheel_2_collision"
  return CollisionCfg(
    geom_names_expr=(".*_collision",),
    contype={".*_collision": 1},
    conaffinity={".*_collision": 1},
    condim={
      w1_re: 6,
      w2_re: 6,
      ".*_collision": 3,
    },
    priority={
      w1_re: 3,
      w2_re: 2,
      ".*_collision": 1,
    },
    friction={
      w1_re: tuple(float(x) for x in w1["friction"]),
      w2_re: tuple(float(x) for x in w2["friction"]),
      ".*_collision": (0.6, 0.01, 0.0001),
    },
    solref={
      w1_re: tuple(float(x) for x in w1["solref"]),
      w2_re: tuple(float(x) for x in w2["solref"]),
    },
    solimp={
      w1_re: _pad_solimp(w1["solimp"]),
      w2_re: _pad_solimp(w2["solimp"]),
    },
  )


def get_gensong_sim2real_robot_cfg(
  mode: Literal["4w", "2w"] = "4w",
  wheel_mode: Literal["velocity", "torque"] | None = None,
  enable_delay: bool = True,
  sysid_path: Path | None = None,
) -> EntityCfg:
  """Create the Sim-to-Real EntityCfg for Stage 1 (4W) or Stage 2 (2W)."""
  resolved_wheel_mode: Literal["velocity", "torque"] = (
    wheel_mode if wheel_mode is not None else ("velocity" if mode == "4w" else "torque")
  )
  default_q = (
    DEFAULT_Q_SIM2REAL_4W.copy() if mode == "4w" else DEFAULT_Q_SIM2REAL_2W.copy()
  )
  init_z = 1.298 if mode == "4w" else 1.318

  def _spec_fn() -> mujoco.MjSpec:
    return build_sim2real_spec(sysid_path=sysid_path)

  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, init_z),
      joint_pos=default_q,
      joint_vel={".*": 0.0},
    ),
    collisions=(get_gensong_sim2real_collision_cfg(sysid_path=sysid_path),),
    spec_fn=_spec_fn,
    articulation=EntityArticulationInfoCfg(
      actuators=build_sim2real_actuators(
        wheel_mode=resolved_wheel_mode,
        enable_delay=enable_delay,
        sysid_path=sysid_path,
      ),
      soft_joint_pos_limit_factor=0.92,
    ),
  )


def get_active_joint_gains(
  wheel_mode: Literal["velocity", "torque"] = "velocity",
  sysid_path: Path | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
  """Return per-joint (kp, kd, effort_limit) dicts for the 24 active joints."""
  params = load_sysid_params(sysid_path)
  acts = params["actuators"]
  key_map = {
    "joint_left_arm_1": "arm_1_2",
    "joint_left_arm_2": "arm_1_2",
    "joint_left_arm_3": "arm_3",
    "joint_left_arm_4": "arm_4",
    "joint_left_arm_5": "arm_5",
    "joint_right_arm_1": "arm_1_2",
    "joint_right_arm_2": "arm_1_2",
    "joint_right_arm_3": "arm_3",
    "joint_right_arm_4": "arm_4",
    "joint_right_arm_5": "arm_5",
    "joint_waist1": "waist",
    "joint_waist2": "waist",
    "joint_left_leg_1": "leg_1_2",
    "joint_left_leg_2": "leg_1_2",
    "joint_left_leg_3": "leg_3",
    "joint_left_leg_4": "leg_4",
    "joint_left_leg_5": "leg_5",
    "joint_right_leg_1": "leg_1_2",
    "joint_right_leg_2": "leg_1_2",
    "joint_right_leg_3": "leg_3",
    "joint_right_leg_4": "leg_4",
    "joint_right_leg_5": "leg_5",
    "joint_left_wheel_1": "wheel_1",
    "joint_right_wheel_1": "wheel_1",
  }
  kp: dict[str, float] = {}
  kd: dict[str, float] = {}
  eff: dict[str, float] = {}
  for jname in SIM2REAL_ALL_ACTIVE_JOINTS:
    a = acts[key_map[jname]]
    if jname in SIM2REAL_WHEEL_JOINTS:
      kp[jname] = 0.0
      kd[jname] = float(a["velocity_damping"]) if wheel_mode == "velocity" else 0.0
      eff[jname] = float(a["effort_limit"])
    else:
      kp[jname] = float(a["stiffness"])
      kd[jname] = float(a["damping"])
      eff[jname] = float(a["effort_limit"])
  return kp, kd, eff
