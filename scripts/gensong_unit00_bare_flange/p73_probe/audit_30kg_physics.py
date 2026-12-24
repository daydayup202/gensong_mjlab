"""Exact MuJoCo physics feasibility audit for Unit-00 30 kg bimanual payload target.

Runs exact MuJoCo mj_inverse static and low-speed carry (dq = 0.2, 0.5 rad/s)
torque + ZMP tipping-margin audits across:
  - Payloads: 0, 5, 7.5, 10, 12.5, 15 kg/side (0..30 kg total)
  - CoM offsets: 0 cm (flange origin) and +5 cm (realistic object grip offset)
  - 4 physical carrying postures:
      (a) Outstretched straight arm (worst case)
      (b) Bent-elbow hugged carry (elbow ~90 deg, hands close to chest)
      (c) Hanging / vertical wrist-aligned grip (lever arm minimized)
      (d) Forearm / chest-braced passive load-bearing carry (wrist bypassed)
  - 4 torso heights: dz = 0, -200, -350, -520 mm (plus -520/+250/30 deg reach)
  - 4 actuator torque-limit regimes from hardware configs:
      1. RL operational cap (0.78 x sim rated)
      2. Sim / Rated continuous (169/260/169/50/50 legs; 84/84/30/50/9.6 arms)
      3. Deployed HAL PT / unit00 task.info (300/360/240/70/70 legs; rated arms)
      4. Vendor Ti5 peak (4-5 s I2t window: 400/400/400/102/102; 194/194/66/102/29)
  - With and without real-sysid Coulomb friction & viscous damping.

Outputs JSON audit to /tmp/unit00-item69-phase1/audit_30kg_results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
_P6_DIR = Path(__file__).resolve().parents[1] / "p6_mobile"
for _d in (str(_REPO_ROOT), str(_P6_DIR)):
  if _d not in sys.path:
    sys.path.insert(0, _d)

from scripts.gensong_unit00_bare_flange.p6_mobile.evaluate import (  # noqa: E402
  SUPPORT_X_MAX,
  SUPPORT_X_MIN,
  SUPPORT_Y_HALF,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import plant  # noqa: E402
from scripts.gensong_unit00_bare_flange.p73_probe.eval_p73_probe import (  # noqa: E402
  mirror_left_to_right_arm,
  solve_torso_pose,
)

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (  # noqa: E402
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  SCENE_XML,
)
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (  # noqa: E402
  FLANGE_OFFSET_IN_WRIST_M,
  REAL_UNIT00_PT_TAU_MAX,
  UNIT00_REAL_SYSID_DAMPING,
  UNIT00_REAL_SYSID_FRICTION_NM,
)

LIMITS_SIM_RATED = np.asarray(BODY_EFFORT_LIMITS, dtype=np.float64)
LIMITS_OP78 = 0.78 * LIMITS_SIM_RATED
LIMITS_HAL_PT = np.asarray(REAL_UNIT00_PT_TAU_MAX, dtype=np.float64)
# Vendor Ti5 CRA module start-stop peak (4-5 s I2t window, ecConfig.json:160,702)
LIMITS_TI5_PEAK = np.array(
  [400.0, 400.0, 400.0, 102.0, 102.0]
  + [194.0, 194.0, 66.0, 102.0, 29.0, 29.0, 29.0] * 2,
  dtype=np.float64,
)

REGIMES: dict[str, np.ndarray] = {
  "op78_cap": LIMITS_OP78,
  "sim_rated": LIMITS_SIM_RATED,
  "hal_pt": LIMITS_HAL_PT,
  "ti5_peak_5s": LIMITS_TI5_PEAK,
}

REAL_FRIC = np.asarray(UNIT00_REAL_SYSID_FRICTION_NM, dtype=np.float64)
REAL_DAMP = np.asarray(UNIT00_REAL_SYSID_DAMPING, dtype=np.float64)

# 4 physical carrying postures (left 7-DoF arm angles; right is mirrored).
# Also define load attachment body & local offset.
POSTURES: dict[str, dict[str, Any]] = {
  "a_outstretched": {
    "label": "(a) Outstretched straight arm (worst case)",
    "q_arm_l": np.array([-1.57, 0.0, 0.0, -1.55, 0.0, 0.0, 0.0]),
    "attach_mode": "flange",
  },
  "b_bent_hugged": {
    "label": "(b) Bent-elbow hugged carry (elbow ~90 deg, close to chest)",
    "q_arm_l": np.array([0.30, 0.0, 0.0, 0.60, 0.0, 0.0, 0.0]),
    "attach_mode": "flange",
  },
  "b0_home_90deg": {
    "label": "(b0) Standard q=0 90-deg bent-elbow carry",
    "q_arm_l": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    "attach_mode": "flange",
  },
  "c_hanging_vertical": {
    "label": "(c) Hanging / vertical wrist-aligned grip (wrist lever minimized)",
    "q_arm_l": np.array([0.0, 0.0, 0.0, -1.55, 0.0, 0.0, 0.0]),
    "attach_mode": "flange",
  },
  "d_forearm_braced": {
    "label": "(d) Forearm/chest-braced passive carry (wrist bypassed, load on forearm)",
    "q_arm_l": np.array([0.30, 0.0, 0.0, 0.60, 0.0, 0.0, 0.0]),
    "attach_mode": "forearm",
  },
}

TORSO_HEIGHTS: list[tuple[str, float, float, float]] = [
  ("dz_0mm", 0.0, 0.0, 0.0),
  ("dz_-200mm", -0.20, 0.0, 0.0),
  ("dz_-350mm", -0.35, 0.0, 0.0),
  ("dz_-520mm", -0.52, 0.0, 0.0),
  ("dz_-520_reach", -0.52, 0.25, 30.0),
]

PAYLOADS_PER_SIDE_KG = [0.0, 5.0, 7.5, 10.0, 12.5, 15.0]


_BASE_MODEL_CACHE: dict[str, Any] = {}


def _get_base_model() -> tuple[mj.MjModel, np.ndarray, np.ndarray, np.ndarray]:
  if "m" not in _BASE_MODEL_CACHE:
    m = plant(SCENE_XML, fixed=True, noslip=1)
    m.dof_damping[:] = 0.0
    m.dof_frictionloss[:] = 0.0
    _BASE_MODEL_CACHE["m"] = m
    _BASE_MODEL_CACHE["mass0"] = m.body_mass.copy()
    _BASE_MODEL_CACHE["ipos0"] = m.body_ipos.copy()
    _BASE_MODEL_CACHE["iner0"] = m.body_inertia.copy()
  return (
    _BASE_MODEL_CACHE["m"],
    _BASE_MODEL_CACHE["mass0"],
    _BASE_MODEL_CACHE["ipos0"],
    _BASE_MODEL_CACHE["iner0"],
  )


def make_loaded_model(
  mass_per_side: float, attach_mode: str, com_offset_m: float
) -> mj.MjModel:
  """Configure cached fixed-base model with symmetric bimanual payload cleanly."""
  m, mass0, ipos0, iner0 = _get_base_model()
  m.body_mass[:] = mass0
  m.body_ipos[:] = ipos0
  m.body_inertia[:] = iner0
  if mass_per_side <= 0.0:
    mj.mj_setConst(m, mj.MjData(m))
    return m

  if attach_mode == "flange":
    bodies = ("left_wrist_pitch_link", "right_wrist_pitch_link")
    p_pay = np.asarray(FLANGE_OFFSET_IN_WRIST_M, dtype=np.float64) + np.array(
      [com_offset_m, 0.0, 0.0], dtype=np.float64
    )
  elif attach_mode == "forearm":
    # Load cradled on forearm (elbow_link, 12 cm distal from elbow joint, bypassing wrist).
    bodies = ("left_elbow_link", "right_elbow_link")
    p_pay = np.array([0.12, 0.0, 0.0], dtype=np.float64)
  else:
    raise ValueError(attach_mode)

  for bname in bodies:
    bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, bname)
    m0 = float(m.body_mass[bid])
    c0 = m.body_ipos[bid].copy()
    i0 = m.body_inertia[bid].copy()
    m_new = m0 + mass_per_side
    c_new = (m0 * c0 + mass_per_side * p_pay) / m_new
    d0 = c0 - c_new
    dp = p_pay - c_new
    i_new = (
      i0 + m0 * (np.dot(d0, d0) - d0 * d0) + mass_per_side * (np.dot(dp, dp) - dp * dp)
    )
    m.body_mass[bid] = m_new
    m.body_ipos[bid] = c_new
    m.body_inertia[bid] = i_new

  mj.mj_setConst(m, mj.MjData(m))
  return m


def evaluate_point(
  q: np.ndarray,
  mass_per_side: float,
  attach_mode: str,
  com_offset_m: float,
  dq_carry: float = 0.0,
  ddq_carry: float = 0.0,
) -> dict[str, Any]:
  """Compute exact mj_inverse torques (ideal + real-sysid) and ZMP margins."""
  m = make_loaded_model(mass_per_side, attach_mode, com_offset_m)
  # Zero passive damping/friction inside mj_inverse so we isolate pure rigid-body
  # gravity+inertial torque first, then add exact Coulomb + viscous loss explicitly!
  dof_adr = np.array(
    [m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, j)] for j in BODY_JOINTS]
  )
  qpos_adr = np.array(
    [m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, j)] for j in BODY_JOINTS]
  )
  m.dof_damping[:] = 0.0
  m.dof_frictionloss[:] = 0.0

  d = mj.MjData(m)
  mj.mj_resetData(m, d)
  d.qpos[qpos_adr] = q
  # Pure static gravity torque
  d.qvel[:] = 0.0
  d.qacc[:] = 0.0
  mj.mj_inverse(m, d)
  tau_grav = d.qfrc_inverse[dof_adr].copy()

  # Worst-case lifting/carrying direction: opposing gravity on sagittal leg + arm pitch/elbow/wrist
  # Sign convention: lifting against gravity means dq has same sign as tau_grav (positive power!).
  lift_sign = np.where(np.abs(tau_grav) > 1e-3, np.sign(tau_grav), 1.0)
  d.qvel[dof_adr] = lift_sign * dq_carry
  d.qacc[dof_adr] = lift_sign * ddq_carry
  mj.mj_inverse(m, d)
  tau_dyn_ideal = d.qfrc_inverse[dof_adr].copy()

  # Worst-case total actuator torque WITH real-sysid Coulomb friction & viscous damping
  # opposing motion (when moving or breaking static stiction).
  tau_sysid_fric = np.abs(tau_dyn_ideal) + REAL_FRIC + REAL_DAMP * abs(dq_carry)
  tau_static_fric = np.abs(tau_grav) + REAL_FRIC

  # Exact ZMP (static & under 0.3 / 0.6 m/s^2 braking deceleration).
  base_id = m.body("base_link").id
  rb = d.xmat[base_id].reshape(3, 3)
  com = rb.T @ (d.subtree_com[base_id] - d.xpos[base_id])

  def zmp_margin_at_ax(ax: float) -> float:
    zx = com[0] - (com[2] / 9.81) * ax
    zy = com[1]
    return float(
      min(zx - SUPPORT_X_MIN, SUPPORT_X_MAX - zx, SUPPORT_Y_HALF - abs(zy)) * 1000.0
    )

  def summarize_tau(tau_abs: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for rname, lim in REGIMES.items():
      pct = (tau_abs / lim) * 100.0
      j_idx = int(np.argmax(pct))
      j_leg = int(np.argmax(pct[:5]))
      j_arm = 5 + int(np.argmax(pct[5:]))
      out[rname] = {
        "max_pct": round(float(pct[j_idx]), 1),
        "bottleneck_joint": BODY_JOINTS[j_idx],
        "bottleneck_nm": round(float(tau_abs[j_idx]), 2),
        "bottleneck_lim_nm": float(lim[j_idx]),
        "leg_max_pct": round(float(pct[j_leg]), 1),
        "leg_joint": BODY_JOINTS[j_leg],
        "leg_nm": round(float(tau_abs[j_leg]), 2),
        "arm_max_pct": round(float(pct[j_arm]), 1),
        "arm_joint": BODY_JOINTS[j_arm],
        "arm_nm": round(float(tau_abs[j_arm]), 2),
        "feasible": bool(pct[j_idx] <= 100.0),
      }
    return out

  key_joints = [0, 1, 2, 5, 8, 9, 10, 11]
  return {
    "mass_per_side_kg": mass_per_side,
    "total_mass_kg": 2.0 * mass_per_side,
    "dq_carry_rad_s": dq_carry,
    "com_m": [round(float(x), 4) for x in com],
    "zmp_static_margin_mm": round(zmp_margin_at_ax(0.0), 1),
    "zmp_brake_0p3_margin_mm": round(
      min(zmp_margin_at_ax(0.3), zmp_margin_at_ax(-0.3)), 1
    ),
    "zmp_brake_0p6_margin_mm": round(
      min(zmp_margin_at_ax(0.6), zmp_margin_at_ax(-0.6)), 1
    ),
    "tau_grav_nm": {BODY_JOINTS[j]: round(float(tau_grav[j]), 2) for j in key_joints},
    "tau_dyn_ideal_nm": {
      BODY_JOINTS[j]: round(float(tau_dyn_ideal[j]), 2) for j in key_joints
    },
    "tau_sysid_nm": {
      BODY_JOINTS[j]: round(float(tau_sysid_fric[j]), 2) for j in key_joints
    },
    "ideal_static": summarize_tau(np.abs(tau_grav)),
    "static_with_sysid_fric": summarize_tau(tau_static_fric),
    "carry_with_sysid": summarize_tau(tau_sysid_fric),
  }


def derive_max_payload_kg(
  q: np.ndarray,
  attach_mode: str,
  com_offset_m: float,
  dq_carry: float,
  include_sysid_fric: bool,
) -> dict[str, dict[str, Any]]:
  """Exact linear-in-mass analytical max feasible bimanual payload (kg total)."""
  # Rigid-body gravity torque is strictly affine in payload mass:
  # tau(m) = tau(0) + m * dtau_dm (checked at m=0 and m=10 kg/side!).
  # Also ZMP_x(m) = (M0*x0 + 2*m*x_load) / (M0 + 2*m) stays strictly linear in numerator.
  p10 = evaluate_point(
    q, 10.0, attach_mode, com_offset_m, dq_carry=dq_carry, ddq_carry=0.0
  )

  # Recompute exact full 19-joint vectors at m=0 and m=10 kg/side.
  def get_tau_vec(mass_side: float) -> np.ndarray:
    m = make_loaded_model(mass_side, attach_mode, com_offset_m)
    dof_adr = np.array(
      [m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, j)] for j in BODY_JOINTS]
    )
    qpos_adr = np.array(
      [m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, j)] for j in BODY_JOINTS]
    )
    m.dof_damping[:] = 0.0
    m.dof_frictionloss[:] = 0.0
    d = mj.MjData(m)
    mj.mj_resetData(m, d)
    d.qpos[qpos_adr] = q
    mj.mj_inverse(m, d)
    tg = d.qfrc_inverse[dof_adr].copy()
    if dq_carry > 0.0:
      ls = np.where(np.abs(tg) > 1e-3, np.sign(tg), 1.0)
      d.qvel[dof_adr] = ls * dq_carry
      mj.mj_inverse(m, d)
      td = d.qfrc_inverse[dof_adr].copy()
    else:
      td = tg
    return td

  t0 = get_tau_vec(0.0)
  t10 = get_tau_vec(10.0)
  slope = (t10 - t0) / 10.0  # Nm per (kg/side)
  fric_add = (
    (REAL_FRIC + REAL_DAMP * abs(dq_carry)) if include_sysid_fric else np.zeros(19)
  )

  # Binary search over m_side in [0, 60] kg for exact feasibility per regime.
  out: dict[str, dict[str, Any]] = {}
  for rname, lim in REGIMES.items():
    lo, hi = 0.0, 60.0
    bottleneck_j = 0
    for _ in range(40):
      mid = 0.5 * (lo + hi)
      t_mid = np.abs(t0 + mid * slope) + fric_add
      ratios = t_mid / lim
      if float(np.max(ratios)) <= 1.0:
        lo = mid
      else:
        hi = mid
    # Identify bottleneck at hi.
    t_hi = np.abs(t0 + (lo + 0.05) * slope) + fric_add
    bottleneck_j = int(np.argmax(t_hi / lim))
    # Also check ZMP feasibility at lo.
    m_zmp = lo
    if p10["zmp_static_margin_mm"] < 0.0:
      # Binary search ZMP margin >= 0
      zlo, zhi = 0.0, lo
      for _ in range(30):
        zmid = 0.5 * (zlo + zhi)
        pt = evaluate_point(q, zmid, attach_mode, com_offset_m)
        if pt["zmp_static_margin_mm"] >= 0.0:
          zlo = zmid
        else:
          zhi = zmid
      m_zmp = zlo
    out[rname] = {
      "max_total_kg_torque": round(2.0 * lo, 2),
      "max_per_side_kg_torque": round(lo, 2),
      "max_total_kg_with_zmp": round(2.0 * m_zmp, 2),
      "bottleneck_joint": BODY_JOINTS[bottleneck_j],
      "tau_at_0kg_nm": round(
        float(np.abs(t0[bottleneck_j]) + fric_add[bottleneck_j]), 2
      ),
      "slope_nm_per_kg_side": round(float(abs(slope[bottleneck_j])), 3),
      "limit_nm": float(lim[bottleneck_j]),
    }
  return out


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--out",
    type=Path,
    default=Path("/tmp/unit00-item69-phase1/audit_30kg_results.json"),
  )
  args = ap.parse_args()
  args.out.parent.mkdir(parents=True, exist_ok=True)

  m_nom = plant(SCENE_XML, fixed=True, noslip=1)
  torso_q: dict[str, tuple[np.ndarray, dict[str, float]]] = {}
  for h_key, dz, dx, pitch in TORSO_HEIGHTS:
    torso_q[h_key] = solve_torso_pose(m_nom, dz, dx, pitch)

  audit: dict[str, Any] = {
    "torque_regimes_nm": {k: v.tolist() for k, v in REGIMES.items()},
    "joint_names": list(BODY_JOINTS),
    "postures": {k: v["label"] for k, v in POSTURES.items()},
    "sweep_0cm_static": {},
    "sweep_5cm_static": {},
    "sweep_5cm_carry_dq0p3": {},
    "sweep_5cm_carry_dq0p5": {},
    "max_feasible_payload_kg": {},
  }

  for p_key, p_cfg in POSTURES.items():
    q_arm_l = p_cfg["q_arm_l"]
    q_arm_r = mirror_left_to_right_arm(q_arm_l)
    attach = p_cfg["attach_mode"]

    for h_key, _, _, _ in TORSO_HEIGHTS:
      q = torso_q[h_key][0].copy()
      q[5:12] = q_arm_l
      q[12:19] = q_arm_r

      # 0 cm & +5 cm static sweeps across payloads.
      audit["sweep_0cm_static"].setdefault(p_key, {})[h_key] = [
        evaluate_point(q, m_s, attach, 0.0, dq_carry=0.0, ddq_carry=0.0)
        for m_s in PAYLOADS_PER_SIDE_KG
      ]
      audit["sweep_5cm_static"].setdefault(p_key, {})[h_key] = [
        evaluate_point(q, m_s, attach, 0.05, dq_carry=0.0, ddq_carry=0.0)
        for m_s in PAYLOADS_PER_SIDE_KG
      ]
      audit["sweep_5cm_carry_dq0p3"].setdefault(p_key, {})[h_key] = [
        evaluate_point(q, m_s, attach, 0.05, dq_carry=0.30, ddq_carry=0.50)
        for m_s in (0.0, 5.0, 10.0, 15.0)
      ]
      audit["sweep_5cm_carry_dq0p5"].setdefault(p_key, {})[h_key] = [
        evaluate_point(q, m_s, attach, 0.05, dq_carry=0.50, ddq_carry=0.50)
        for m_s in (0.0, 5.0, 10.0, 15.0)
      ]

      # Exact max feasible payload (kg total) for 4 conditions:
      audit["max_feasible_payload_kg"].setdefault(p_key, {})[h_key] = {
        "static_0cm_ideal": derive_max_payload_kg(q, attach, 0.0, 0.0, False),
        "static_0cm_sysid_fric": derive_max_payload_kg(q, attach, 0.0, 0.0, True),
        "static_5cm_ideal": derive_max_payload_kg(q, attach, 0.05, 0.0, False),
        "static_5cm_sysid_fric": derive_max_payload_kg(q, attach, 0.05, 0.0, True),
        "carry_5cm_dq0p3_sysid": derive_max_payload_kg(q, attach, 0.05, 0.30, True),
      }

  args.out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
  print(f"[Done] Wrote {args.out}", flush=True)

  # Print concise console summary at 15 kg/side (30 kg total) & max feasible payloads.
  print(
    "\n=== 15 kg/side (30 kg TOTAL) @ +5 cm CoM (Static Ideal vs Real-SysID Friction) ==="
  )
  for p_key in POSTURES:
    for h_key in ("dz_0mm", "dz_-200mm", "dz_-350mm", "dz_-520mm"):
      pt = audit["sweep_5cm_static"][p_key][h_key][-1]  # 15 kg/side
      sim = pt["ideal_static"]["sim_rated"]
      hal = pt["ideal_static"]["hal_pt"]
      pk = pt["ideal_static"]["ti5_peak_5s"]
      s_fr = pt["static_with_sysid_fric"]["hal_pt"]
      print(
        f"  {p_key:18s} {h_key:10s} | ZMP={pt['zmp_static_margin_mm']:+6.1f}mm "
        f"(brk0.6={pt['zmp_brake_0p6_margin_mm']:+6.1f}) | "
        f"SIM={sim['max_pct']:5.1f}%({sim['bottleneck_joint'][:14]}) "
        f"HAL={hal['max_pct']:5.1f}%({hal['bottleneck_joint'][:14]}) "
        f"HAL+fric={s_fr['max_pct']:5.1f}%({s_fr['bottleneck_joint'][:14]}) "
        f"Ti5Pk={pk['max_pct']:5.1f}%({pk['bottleneck_joint'][:14]})"
      )

  print(
    "\n=== MAX FEASIBLE BIMANUAL PAYLOAD (kg TOTAL, +5 cm CoM, Static w/ Real-SysID Fric) ==="
  )
  for p_key in POSTURES:
    for h_key in ("dz_0mm", "dz_-200mm", "dz_-350mm", "dz_-520mm"):
      mp = audit["max_feasible_payload_kg"][p_key][h_key]["static_5cm_sysid_fric"]
      print(
        f"  {p_key:18s} {h_key:10s} | "
        f"op78={mp['op78_cap']['max_total_kg_torque']:5.1f}kg({mp['op78_cap']['bottleneck_joint'][:12]}) | "
        f"SIM={mp['sim_rated']['max_total_kg_torque']:5.1f}kg({mp['sim_rated']['bottleneck_joint'][:12]}) | "
        f"HAL={mp['hal_pt']['max_total_kg_torque']:5.1f}kg({mp['hal_pt']['bottleneck_joint'][:12]}) | "
        f"Ti5Pk={mp['ti5_peak_5s']['max_total_kg_torque']:5.1f}kg({mp['ti5_peak_5s']['bottleneck_joint'][:12]})"
      )


if __name__ == "__main__":
  main()
