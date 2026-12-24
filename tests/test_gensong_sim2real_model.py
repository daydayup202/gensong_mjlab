"""Tests for cleaned gs_sim2real.xml physics model & static auditor."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mujoco

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  GENSONG_SIM2REAL_XML,
  GENSONG_SYSID_YAML,
  get_active_joint_gains,
  get_gensong_sim2real_robot_cfg,
)
from mjlab.entity import Entity


def _load_audit_module():
  script = (
    Path(__file__).resolve().parents[1] / "scripts" / "sim2real" / "audit_model.py"
  )
  spec = importlib.util.spec_from_file_location("audit_model", script)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def test_gs_sim2real_static_audit_passes() -> None:
  mod = _load_audit_module()
  report = mod.run_audit(
    xml_path=GENSONG_SIM2REAL_XML,
    sysid_path=GENSONG_SYSID_YAML,
    ecconfig_path=None,
  )
  assert report["passed"], f"Audit failed: {report['errors']}"
  assert report["hardware_ready"] is False
  assert report["checks"]["leg5_coordinates"]["ros_config_checked"] is False
  assert report["checks"]["floating_base"]["pass"]
  assert report["checks"]["raw_xml_passive_clean"]["pass"]
  assert report["checks"]["collision_groups"]["pass"]
  assert report["checks"]["waist2_clearance"]["min_distance_m"] >= 0.04
  assert report["checks"]["four_wheel_statics"]["leg_5_hardstop_enabled"]
  assert report["checks"]["four_wheel_statics"]["leg_5_effort_limit_nm"] == 13.5
  assert report["checks"]["four_wheel_statics"]["wheel_1_effort_limit_nm"] == 18.0


def test_sim2real_entity_actuators_match_real_hardware_ratings() -> None:
  ent_4w = Entity(get_gensong_sim2real_robot_cfg(mode="4w", enable_delay=False))
  m_4w = ent_4w.spec.compile()
  assert m_4w.nu == 25
  kp, kd, eff = get_active_joint_gains(wheel_mode="velocity")
  for jname, expected_eff in eff.items():
    aid = mujoco.mj_name2id(m_4w, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
    assert aid >= 0
    assert abs(float(m_4w.actuator_forcerange[aid, 1]) - expected_eff) < 1e-6
    if "wheel" in jname:
      assert abs(float(m_4w.actuator_gainprm[aid, 0]) - kd[jname]) < 1e-6
    else:
      assert abs(float(m_4w.actuator_gainprm[aid, 0]) - kp[jname]) < 1e-6

  # Stage 2 2W defaults to direct torque motor actuator on wheel_1 (+/-18 Nm)
  ent_2w = Entity(get_gensong_sim2real_robot_cfg(mode="2w", enable_delay=False))
  m_2w = ent_2w.spec.compile()
  w_aid = mujoco.mj_name2id(m_2w, mujoco.mjtObj.mjOBJ_ACTUATOR, "joint_left_wheel_1")
  assert abs(float(m_2w.actuator_gainprm[w_aid, 0]) - 1.0) < 1e-6
  assert abs(float(m_2w.actuator_forcerange[w_aid, 1]) - 18.0) < 1e-6


def test_audit_model_resolve_ecconfig_path(tmp_path: Path, monkeypatch) -> None:
  mod = _load_audit_module()
  fake_cli = tmp_path / "cli_ec.json"
  fake_env = tmp_path / "env_ec.json"
  fake_cli.write_text("{}", encoding="utf-8")
  fake_env.write_text("{}", encoding="utf-8")

  monkeypatch.setenv(mod.ECCONFIG_ENV_VAR, str(fake_env))
  assert mod.resolve_ecconfig_path(fake_cli) == fake_cli
  assert mod.resolve_ecconfig_path(None) == fake_env

  monkeypatch.setenv(mod.ECCONFIG_ENV_VAR, str(tmp_path / "missing.json"))
  assert mod.resolve_ecconfig_path(None) is None


def test_audit_rejects_partial_ecconfig(tmp_path: Path) -> None:
  config = tmp_path / "ecConfig.json"
  config.write_text("{}")
  report = _load_audit_module().run_audit(ecconfig_path=config)
  assert not report["passed"]
  assert report["hardware_ready"] is False
  assert "X5" in report["errors"][0]
