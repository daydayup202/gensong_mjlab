"""Full-physics MuJoCo 4-wheel scale L2 weighing & CoM SysID regression tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from mjlab.asset_zoo.robots.gensong_gs.gensong_sim2real_cfg import (
  SIM2REAL_ALL_ACTIVE_JOINTS,
)

_SYSID_DIR = Path(__file__).resolve().parents[1] / "scripts" / "sim2real" / "sysid"


def _load(name: str):
  path = _SYSID_DIR / f"{name}.py"
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def test_full_physics_4scale_ideal_and_noisy_recovery() -> None:
  sim_mod = _load("sim_validate_l2_scales")
  fit_mod = _load("fit_l2_com_inertia")
  pose_mod = sim_mod._load_pose_generator()
  names8, q8 = pose_mod.generate_quick8_poses()
  q_heldout = sim_mod._generate_heldout_poses(seed=999, count=6)
  jnames = list(SIM2REAL_ALL_ACTIVE_JOINTS)

  pert = {"body": {"dm_kg": 4.5, "dcom_m": [0.025, -0.012, 0.030]}}

  # 1. Ideal 4-scale full physics
  m, meta = sim_mod.build_4scale_mujoco_model()
  gt = sim_mod.apply_part_perturbations(m, pert)
  sim_res = sim_mod.simulate_4scale_weighing(
    m, meta, names8, q8, transition_s=0.6, settle_s=0.9, sample_s=0.3, seed=1
  )
  assert sim_res["min_wheel_kg"] >= 7.0
  assert sim_res["max_tilt_deg"] <= 10.0
  assert sim_res["illegal_contacts"] == 0

  fit = fit_mod.fit_body_com_from_4wheel_scales(
    q_poses=sim_res["q_meas"],
    joint_names=jnames,
    scale_forces_n=sim_res["scale_forces_n"],
    use_wheel_plane_attitude=True,
  )
  heldout = sim_mod.evaluate_heldout_com_error(
    m, fit["body_mass_kg"], fit["body_com_pos_m"], q_heldout
  )
  assert abs(fit["measured_total_mass_kg"] - gt["true_total_mass_kg"]) < 0.15
  assert heldout["heldout_com_norm_after_mm"] < 3.0

  # 2. Realistic lab noise (scales ±50g, height ±1.5mm, enc ±0.2deg, IMU ±0.3deg)
  m_n, meta_n = sim_mod.build_4scale_mujoco_model(
    scale_height_err_mm=(0.0, 1.2, -1.5, 0.8)
  )
  gt_n = sim_mod.apply_part_perturbations(m_n, pert)
  sim_n = sim_mod.simulate_4scale_weighing(
    m_n,
    meta_n,
    names8,
    q8,
    scale_noise_g=50.0,
    encoder_bias_deg=0.2,
    imu_bias_deg=(0.25, -0.30),
    transition_s=0.6,
    settle_s=0.9,
    sample_s=0.3,
    seed=3,
  )
  fit_n = fit_mod.fit_body_com_from_4wheel_scales(
    q_poses=sim_n["q_meas"],
    joint_names=jnames,
    scale_forces_n=sim_n["scale_forces_n"],
    use_wheel_plane_attitude=True,
  )
  heldout_n = sim_mod.evaluate_heldout_com_error(
    m_n, fit_n["body_mass_kg"], fit_n["body_com_pos_m"], q_heldout
  )
  assert abs(fit_n["measured_total_mass_kg"] - gt_n["true_total_mass_kg"]) < 0.25
  assert heldout_n["heldout_com_norm_after_mm"] < 5.0


def test_multilink_randomized_part_mass_com_improves_heldout_com() -> None:
  sim_mod = _load("sim_validate_l2_scales")
  fit_mod = _load("fit_l2_com_inertia")
  pose_mod = sim_mod._load_pose_generator()
  names8, q8 = pose_mod.generate_quick8_poses()
  q_heldout = sim_mod._generate_heldout_poses(seed=999, count=6)
  jnames = list(SIM2REAL_ALL_ACTIVE_JOINTS)

  pert = {
    "body": {"dm_kg": 3.0, "dcom_m": [0.020, -0.010, 0.020]},
    "left_arm_3": {"dm_kg": 0.4, "dcom_m": [0.010, 0.0, -0.010]},
    "right_arm_3": {"dm_kg": 0.4, "dcom_m": [0.010, 0.0, -0.010]},
    "left_leg_3": {"dm_kg": 0.5, "dcom_m": [0.012, 0.0, 0.0]},
    "right_leg_3": {"dm_kg": 0.5, "dcom_m": [0.012, 0.0, 0.0]},
  }
  m, meta = sim_mod.build_4scale_mujoco_model()
  gt = sim_mod.apply_part_perturbations(m, pert)
  sim_res = sim_mod.simulate_4scale_weighing(
    m,
    meta,
    names8,
    q8,
    scale_noise_g=50.0,
    transition_s=0.6,
    settle_s=0.9,
    sample_s=0.3,
    seed=6,
  )
  fit = fit_mod.fit_body_com_from_4wheel_scales(
    q_poses=sim_res["q_meas"],
    joint_names=jnames,
    scale_forces_n=sim_res["scale_forces_n"],
    use_wheel_plane_attitude=True,
  )
  heldout = sim_mod.evaluate_heldout_com_error(
    m, fit["body_mass_kg"], fit["body_com_pos_m"], q_heldout
  )
  assert abs(fit["measured_total_mass_kg"] - gt["true_total_mass_kg"]) < 0.20
  assert heldout["heldout_com_norm_after_mm"] < heldout["heldout_com_norm_before_mm"]
  assert heldout["heldout_com_norm_after_mm"] < 4.0
