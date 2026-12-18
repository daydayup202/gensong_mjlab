"""Full-physics MuJoCo regression tests for ROS2 C++ SIL, Latency, L1 & L3 SysID."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts" / "sim2real"
_SYSID_DIR = _SCRIPTS_DIR / "sysid"
_RELEASE_DIR = Path(__file__).resolve().parents[1] / "releases" / "4w_omni_standby_dr"


def _load(path: Path, name: str):
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def test_ros2_cpp_sil_closed_loop_and_guardrails(tmp_path: Path) -> None:
  mod = _load(_SCRIPTS_DIR / "sim_sil_ros2_closed_loop.py", "sim_sil_ros2")
  rep = mod.run_sil_suite(_RELEASE_DIR, tmp_path)
  assert rep["all_passed"]
  sil1 = rep["SIL1_nominal_ramped_vs_unramped"]
  assert sil1["ramped"]["cpp_vs_py_648d_obs_max_diff"] < 1e-5
  assert sil1["replay_track1_pass"]
  assert sil1["w1_torque_reduction_nm"] > 1.0
  assert rep["SIL2_watchdog_timeout"]["soft_stop_reason"] == "command_timeout"
  assert rep["SIL3_tilt_exceeded_guard"]["soft_stop_reason"] == "tilt_exceeded"
  assert rep["SIL4_onnx_zero_fallback"]["pass"]


def test_prbs_latency_blind_validation_full_physics(tmp_path: Path) -> None:
  mod = _load(_SYSID_DIR / "sim_validate_latency.py", "sim_val_lat")
  rep = mod.run_latency_blind_validation(tmp_path)
  assert rep["all_passed"]
  # Confirm naive position xcorr exhibits mechanical phase-lag trap while edge_diff removes it
  for row in rep["ethercat_ti5_leg3_pt"]:
    assert row["naive_q_err_ms"] > 25.0
    assert abs(row["pdo_tau_edge_err_ms"]) <= 2.5
    assert abs(row["enc_accel_edge_err_ms"]) <= 2.5


def test_l1_joints_and_wheel_blind_validation_full_physics(tmp_path: Path) -> None:
  mod = _load(_SYSID_DIR / "sim_validate_l1.py", "sim_val_l1")
  rep = mod.run_l1_blind_validation(tmp_path)
  assert rep["all_passed"]
  for j in rep["harmonic_joints"]:
    assert j["zero_self_collision"]
    assert j["errors"]["const_vel_friction_rel_err_pct"] < 5.0
    assert j["errors"]["armature_rel_err_pct"] < 12.0
  sw = rep["wheel_and_tire"]["suspended_wheel"]
  assert sw["errors"]["friction_abs_err_nm"] < 0.025
  assert rep["wheel_and_tire"]["coast_down_4w"]["pass"]
  assert rep["wheel_and_tire"]["tire_solref_static"]["pass"]


def test_l3_hardstop_and_centroidal_pitch_inertia_full_physics(tmp_path: Path) -> None:
  mod = _load(_SYSID_DIR / "sim_validate_l3_inertia.py", "sim_val_l3")
  rep = mod.run_l3_blind_validation(tmp_path)
  assert rep["all_passed"]
  l3a = rep["L3A_leg5_hardstop_load_sharing"]
  assert l3a["motor_within_11_5_nm_gate"]
  assert l3a["estimated_hardstop_relief_max_nm"] > 10.0
  for tr in rep["L3B_whole_body_pitch_inertia_2w"]["trials"]:
    assert tr["iyy_rel_err_pct"] < 5.0
