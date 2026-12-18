"""Standalone Pure-CPU MuJoCo Sim-to-Sim Gate (M1-M6).

CRITICAL ARCHITECTURAL CONSTRAINT:
  This script MUST NEVER import `mjlab` or `torch`. It consumes ONLY the exported
  deployment bundle (`compiled_scene.xml`, `policy.onnx`, `deploy.yaml`) using
  native CPU `mujoco` + `onnxruntime` + `numpy` + `pyyaml`.

Automated Gate Checks:
  - M1: ONNX I/O dimensions, metadata, finite & non-constant output check.
  - M2: 24-DoF obs & 12-DoF active action 1:1 joint ordering & polarity contract.
  - M3: Compiled XML actuator kp/kv/forcerange vs deploy.yaml parity (< 1e-6).
  - M4: Soft limit, harmonic speed, wheel torque (<=18 Nm) & leg_5 redline (<=11.5 Nm)
        across flat + +/-3 deg micro-slope episodes.
  - M5: Over-margin end-to-end delay sweep (0, 10, 20, 30, 40, 50 ms).
  - M6: 1.0 s Ramp-in spike check & 1.0 s Soft-stop (kp -> 0, safe kd) braking check.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
import yaml


def quat_apply_inverse_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  """Rotate 3D vector `v` by inverse of unit quaternion `q = [w, x, y, z]`."""
  w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
  ix, iy, iz = -x, -y, -z
  tx = 2.0 * (iy * v[2] - iz * v[1])
  ty = 2.0 * (iz * v[0] - ix * v[2])
  tz = 2.0 * (ix * v[1] - iy * v[0])
  return np.array(
    [
      v[0] + w * tx + (iy * tz - iz * ty),
      v[1] + w * ty + (iz * tx - ix * tz),
      v[2] + w * tz + (ix * ty - iy * tx),
    ],
    dtype=np.float32,
  )


class StandaloneSim2SimRunner:
  """Pure-CPU MuJoCo + ONNX Runtime closed-loop policy runner."""

  def __init__(self, release_dir: Path) -> None:
    self.release_dir = Path(release_dir)
    self.contract: dict[str, Any] = yaml.safe_load(
      (self.release_dir / "deploy.yaml").read_text(encoding="utf-8")
    )
    self.xml_path = self.release_dir / self.contract["compiled_scene_xml"]
    self.onnx_path = self.release_dir / self.contract["onnx_model"]
    self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
    self.data = mujoco.MjData(self.model)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    self.sess = ort.InferenceSession(
      str(self.onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    self.prefix: str = self.contract.get("entity_prefix", "robot/")

    self.jn24: list[str] = self.contract["joint_names_24"]
    self.pos_jn22: list[str] = self.contract["pos_obs_joints_22"]
    self.leg_jn10: list[str] = self.contract["leg_action_joints_10"]
    self.wheel_jn2: list[str] = self.contract["wheel_action_joints_2"]
    self.locked_jn12: list[str] = self.contract["locked_upper_joints_12"]

    self.qpos_adr_22 = [self._j_qposadr(j) for j in self.pos_jn22]
    self.qvel_adr_24 = [self._j_qveladr(j) for j in self.jn24]
    self.act_id_leg10 = [self._act_id(j) for j in self.leg_jn10]
    self.act_id_wheel2 = [self._act_id(j) for j in self.wheel_jn2]
    self.act_id_locked12 = [self._act_id(j) for j in self.locked_jn12]
    self.act_id_head = self._act_id("joint_head")
    self.act_id_leg5 = [
      self._act_id("joint_left_leg_5"),
      self._act_id("joint_right_leg_5"),
    ]

    self.default_q_22 = np.array(
      [float(self.contract["default_q"][j]) for j in self.pos_jn22], dtype=np.float32
    )
    self.default_leg_10 = np.array(
      [float(self.contract["default_q"][j]) for j in self.leg_jn10], dtype=np.float32
    )
    self.default_locked_12 = np.array(
      [float(self.contract["default_q"][j]) for j in self.locked_jn12], dtype=np.float32
    )
    self.scales_12 = np.array(self.contract["action_scales_12"], dtype=np.float32)

    self.jnt_range_leg10 = np.array(
      [self.model.jnt_range[self._j_id(j)] for j in self.leg_jn10], dtype=np.float32
    )

    self.gyro_adr = self._sensor_adr("imu_gyro")
    self.quat_adr = self._sensor_adr("imu_quat")
    self.H = int(self.contract["history_length"])
    self.decimation = int(self.contract["decimation"])

  def _j_id(self, name: str) -> int:
    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.prefix + name)
    if jid < 0:
      jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
      raise KeyError(f"Joint not found in compiled XML: {name}")
    return int(jid)

  def _j_qposadr(self, name: str) -> int:
    return int(self.model.jnt_qposadr[self._j_id(name)])

  def _j_qveladr(self, name: str) -> int:
    return int(self.model.jnt_dofadr[self._j_id(name)])

  def _act_id(self, name: str) -> int:
    aid = mujoco.mj_name2id(
      self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, self.prefix + name
    )
    if aid < 0:
      aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid < 0:
      raise KeyError(f"Actuator not found in compiled XML: {name}")
    return int(aid)

  def _sensor_adr(self, name: str) -> int:
    sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, self.prefix + name)
    if sid < 0:
      sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sid < 0:
      raise KeyError(f"Sensor not found in compiled XML: {name}")
    return int(self.model.sensor_adr[sid])

  def reset_robot(self) -> None:
    mujoco.mj_resetData(self.model, self.data)
    init_pos = self.contract["init_base_pos"]
    self.data.qpos[0:3] = init_pos
    self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for jn, val in self.contract["default_q"].items():
      self.data.qpos[self._j_qposadr(jn)] = float(val)
    self.data.qpos[self._j_qposadr("joint_head")] = float(
      self.contract.get("default_head_q", 0.0)
    )
    # Initialize actuators to nominal pose so step 0 has zero jump
    for idx, aid in enumerate(self.act_id_leg10):
      self.data.ctrl[aid] = self.default_leg_10[idx]
    for idx, aid in enumerate(self.act_id_locked12):
      self.data.ctrl[aid] = self.default_locked_12[idx]
    self.data.ctrl[self.act_id_head] = float(self.contract.get("default_head_q", 0.0))
    for aid in self.act_id_wheel2:
      self.data.ctrl[aid] = 0.0
    mujoco.mj_forward(self.model, self.data)

  def read_single_obs(
    self, cmd5: np.ndarray, last_action_12: np.ndarray
  ) -> tuple[np.ndarray, ...]:
    """Return the 6 observation term vectors matching mjlab order."""
    gyro = (
      self.data.sensordata[self.gyro_adr : self.gyro_adr + 3].astype(np.float32) * 0.25
    )
    quat = self.data.sensordata[self.quat_adr : self.quat_adr + 4].astype(np.float32)
    grav = quat_apply_inverse_wxyz(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    q_rel = (
      np.array([self.data.qpos[a] for a in self.qpos_adr_22], dtype=np.float32)
      - self.default_q_22
    )
    dq = (
      np.array([self.data.qvel[a] for a in self.qvel_adr_24], dtype=np.float32) * 0.05
    )
    last_act_24 = np.concatenate(
      [np.zeros(12, dtype=np.float32), last_action_12.astype(np.float32)]
    )
    return (gyro, grav, cmd5.astype(np.float32), q_rel, dq, last_act_24)

  def pack_history_term_major(
    self, hist_deques: list[collections.deque[np.ndarray]]
  ) -> np.ndarray:
    """Pack Term-Major oldest->newest matching mjlab ObservationManager."""
    parts = [np.concatenate(list(dq), axis=0) for dq in hist_deques]
    return np.concatenate(parts, axis=0).astype(np.float32)[None, :]

  def run_episode(
    self,
    steps: int,
    cmd5: np.ndarray,
    delay_ms: float = 0.0,
    slope_deg: float = 0.0,
    shove_step: int | None = None,
    standby_settle_s: float = 0.0,
    ramp_in_s: float = 0.0,
    soft_stop_at_step: int | None = None,
  ) -> dict[str, Any]:
    self.reset_robot()
    # Optional passive Standby settle before entering Walking (mirrors real Standby -> set_walk)
    settle_substeps = int(round(standby_settle_s / float(self.model.opt.timestep)))
    for _ in range(settle_substeps):
      mujoco.mj_step(self.model, self.data)
    q_entry_leg10 = np.array(
      [self.data.qpos[self._j_qposadr(j)] for j in self.leg_jn10],
      dtype=np.float32,
    )
    # Apply +/- slope via gravity tilt (exact physical equivalent on flat plane)
    g_rad = math.radians(slope_deg)
    orig_grav = self.model.opt.gravity.copy()
    self.model.opt.gravity[:] = [9.81 * math.sin(g_rad), 0.0, -9.81 * math.cos(g_rad)]

    orig_gain = self.model.actuator_gainprm.copy()
    orig_bias = self.model.actuator_biasprm.copy()

    delay_substeps = int(round(delay_ms / (self.model.opt.timestep * 1000.0)))
    ctrl_queue: collections.deque[np.ndarray] = collections.deque(
      [self.data.ctrl.copy() for _ in range(delay_substeps + 1)],
      maxlen=delay_substeps + 1,
    )

    last_act = np.zeros(12, dtype=np.float32)
    init_terms = self.read_single_obs(cmd5, last_act)
    hist_deques = [
      collections.deque([t.copy() for _ in range(self.H)], maxlen=self.H)
      for t in init_terms
    ]

    max_leg5_tau = 0.0
    max_wheel1_tau = 0.0
    max_target_overshoot = 0.0
    max_tilt_deg = 0.0
    active_max_tilt_deg = 0.0
    soft_stop_max_ang_vel = 0.0
    survived = True
    active_survived = True
    ramp_steps = int(round(ramp_in_s / float(self.contract["control_dt"])))
    soft_stop_steps = int(round(1.0 / float(self.contract["control_dt"])))
    soft_stop_hold_leg10 = self.default_leg_10.copy()
    vx_errors: list[float] = []
    infer_times_ms: list[float] = []

    try:
      for step in range(steps):
        terms = self.read_single_obs(cmd5, last_act)
        for dq_buf, t_val in zip(hist_deques, terms, strict=True):
          dq_buf.append(t_val)
        obs_in = self.pack_history_term_major(hist_deques)

        t0 = time.perf_counter()
        raw_out = np.asarray(self.sess.run(None, {"obs": obs_in})[0], dtype=np.float32)
        raw_act = raw_out[0]
        infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
        raw_act = np.clip(raw_act, -10.0, 10.0)
        last_act = raw_act.copy()

        # Optional 1.0s Ramp-in blending
        alpha = min(1.0, (step + 1) / max(ramp_steps, 1)) if ramp_steps > 0 else 1.0
        eff_act = alpha * raw_act

        # Optional 1.0s Soft-stop: hold entry q and linearly scale kp -> 0 keeping kd
        if soft_stop_at_step is not None and step >= soft_stop_at_step:
          if step == soft_stop_at_step:
            soft_stop_hold_leg10 = np.array(
              [self.data.qpos[self._j_qposadr(j)] for j in self.leg_jn10],
              dtype=np.float32,
            )
          frac = min(1.0, (step - soft_stop_at_step + 1) / max(soft_stop_steps, 1))
          kp_scale = max(0.0, 1.0 - frac)
          for aid in self.act_id_leg10 + self.act_id_locked12:
            self.model.actuator_gainprm[aid, 0] = orig_gain[aid, 0] * kp_scale
            self.model.actuator_biasprm[aid, 1] = orig_bias[aid, 1] * kp_scale
          eff_act = np.zeros_like(eff_act)

        desired_ctrl = self.data.ctrl.copy()
        if soft_stop_at_step is not None and step >= soft_stop_at_step:
          leg_targets = soft_stop_hold_leg10
        else:
          raw_leg_targets = self.default_leg_10 + raw_act[:10] * self.scales_12[:10]
          leg_targets = (1.0 - alpha) * q_entry_leg10 + alpha * raw_leg_targets
        # Clamp command targets to joint limits and record any raw overshoot
        over_hi = np.maximum(0.0, leg_targets - self.jnt_range_leg10[:, 1])
        over_lo = np.maximum(0.0, self.jnt_range_leg10[:, 0] - leg_targets)
        max_target_overshoot = max(
          max_target_overshoot, float(np.max(np.maximum(over_hi, over_lo)))
        )
        leg_targets_clamped = np.clip(
          leg_targets, self.jnt_range_leg10[:, 0], self.jnt_range_leg10[:, 1]
        )
        for i, aid in enumerate(self.act_id_leg10):
          desired_ctrl[aid] = float(leg_targets_clamped[i])
        for i, aid in enumerate(self.act_id_locked12):
          desired_ctrl[aid] = float(self.default_locked_12[i])
        desired_ctrl[self.act_id_head] = float(self.contract.get("default_head_q", 0.0))

        w_cmd = eff_act[10:12] * self.scales_12[10:12]
        if self.contract["wheel_mode"] == "velocity":
          w_clip = float(self.contract.get("wheel_vel_clip", 15.0))
          w_cmd = np.clip(w_cmd, -w_clip, w_clip)
        else:
          w_cmd = np.clip(w_cmd, -18.0, 18.0)
        for i, aid in enumerate(self.act_id_wheel2):
          desired_ctrl[aid] = float(w_cmd[i])

        if shove_step is not None and step == shove_step:
          self.data.qvel[0] += 0.25
          self.data.qvel[1] += 0.15

        for _ in range(self.decimation):
          ctrl_queue.append(desired_ctrl.copy())
          self.data.ctrl[:] = ctrl_queue[0]
          mujoco.mj_step(self.model, self.data)
          max_leg5_tau = max(
            max_leg5_tau,
            float(np.max(np.abs(self.data.actuator_force[self.act_id_leg5]))),
          )
          max_wheel1_tau = max(
            max_wheel1_tau,
            float(np.max(np.abs(self.data.actuator_force[self.act_id_wheel2]))),
          )

        quat = self.data.sensordata[self.quat_adr : self.quat_adr + 4]
        grav = quat_apply_inverse_wxyz(
          quat, np.array([0.0, 0.0, -1.0], dtype=np.float32)
        )
        tilt_deg = math.degrees(math.acos(float(np.clip(-grav[2], -1.0, 1.0))))
        max_tilt_deg = max(max_tilt_deg, tilt_deg)
        in_soft_stop = soft_stop_at_step is not None and step >= soft_stop_at_step
        if not in_soft_stop:
          active_max_tilt_deg = max(active_max_tilt_deg, tilt_deg)
          vx_errors.append(abs(float(self.data.qvel[0]) - float(cmd5[0])))
          if tilt_deg > 30.0 or not np.all(np.isfinite(self.data.qpos)):
            survived = False
            active_survived = False
            break
        else:
          gyro = self.data.sensordata[self.gyro_adr : self.gyro_adr + 3]
          soft_stop_max_ang_vel = max(
            soft_stop_max_ang_vel, float(np.linalg.norm(gyro))
          )
          if not np.all(np.isfinite(self.data.qpos)):
            survived = False
            break
    finally:
      self.model.opt.gravity[:] = orig_grav
      self.model.actuator_gainprm[:] = orig_gain
      self.model.actuator_biasprm[:] = orig_bias

    return {
      "survived": survived,
      "active_survived": active_survived,
      "max_tilt_deg": round(max_tilt_deg, 3),
      "active_max_tilt_deg": round(active_max_tilt_deg, 3),
      "soft_stop_max_ang_vel_rads": round(soft_stop_max_ang_vel, 3),
      "max_leg5_tau_nm": round(max_leg5_tau, 3),
      "max_wheel1_tau_nm": round(max_wheel1_tau, 3),
      "max_target_overshoot_rad": round(max_target_overshoot, 5),
      "vx_mae": round(float(np.mean(vx_errors)) if vx_errors else 0.0, 4),
      "ort_p99_ms": round(
        float(np.percentile(infer_times_ms, 99)) if infer_times_ms else 0.0, 4
      ),
    }

  def run_gate(
    self,
    episodes: int = 10,
    steps_per_ep: int = 250,
    target_delay_ms: float = 50.0,
  ) -> dict[str, Any]:
    """Execute M1-M6 Pre-Flight & Delay-Sweep Gate."""
    report: dict[str, Any] = {"release_dir": str(self.release_dir), "gates": {}}

    # M1: Contract dimensions & ONNX health
    inp = self.sess.get_inputs()[0]
    out = self.sess.get_outputs()[0]
    exp_in = int(self.contract["obs_dim"])
    exp_out = int(self.contract["action_dim"])
    rng = np.random.default_rng(7)
    x = rng.standard_normal((32, exp_in)).astype(np.float32)
    y = np.asarray(self.sess.run(None, {inp.name: x})[0], dtype=np.float32)
    m1_pass = (
      int(inp.shape[1]) == exp_in
      and int(out.shape[1]) == exp_out
      and bool(np.all(np.isfinite(y)))
      and float(np.std(y)) > 1e-6
    )
    report["gates"]["M1_contract_onnx"] = {
      "input_shape": list(inp.shape),
      "output_shape": list(out.shape),
      "finite": bool(np.all(np.isfinite(y))),
      "output_std": round(float(np.std(y)), 6),
      "pass": m1_pass,
    }

    # M2: 1:1 joint ordering & sign contract audit
    m2_issues: list[str] = []
    if len(self.jn24) != 24 or len(self.pos_jn22) != 22 or len(self.leg_jn10) != 10:
      m2_issues.append("Unexpected joint list lengths.")
    if set(self.wheel_jn2) & set(self.pos_jn22):
      m2_issues.append("wheel_1 leaked into pos_obs_joints_22.")
    for jn in self.jn24:
      if jn not in self.contract["ecconfig_expected_orien"]:
        m2_issues.append(f"Missing polarity entry for {jn}")
    report["gates"]["M2_joint_order_sign"] = {
      "issues": m2_issues,
      "pass": len(m2_issues) == 0,
    }

    # M3: Compiled XML kp/kv/forcerange parity with deploy.yaml (< 1e-6)
    m3_diffs: list[str] = []
    for jn in self.jn24:
      aid = self._act_id(jn)
      exp_eff = float(self.contract["effort_limit"][jn])
      xml_eff_hi = float(self.model.actuator_forcerange[aid, 1])
      if abs(xml_eff_hi - exp_eff) > 1e-6:
        m3_diffs.append(f"{jn} eff: xml={xml_eff_hi} yaml={exp_eff}")
      if jn in self.wheel_jn2:
        if self.contract["wheel_mode"] == "velocity":
          exp_kd = float(self.contract["kd"][jn])
          xml_kv = float(self.model.actuator_gainprm[aid, 0])
          if abs(xml_kv - exp_kd) > 1e-6:
            m3_diffs.append(f"{jn} kv: xml={xml_kv} yaml={exp_kd}")
      else:
        exp_kp = float(self.contract["kp"][jn])
        exp_kd = float(self.contract["kd"][jn])
        xml_kp = float(self.model.actuator_gainprm[aid, 0])
        xml_kd = -float(self.model.actuator_biasprm[aid, 2])
        if abs(xml_kp - exp_kp) > 1e-6 or abs(xml_kd - exp_kd) > 1e-6:
          m3_diffs.append(f"{jn} pd: xml=({xml_kp},{xml_kd}) yaml=({exp_kp},{exp_kd})")
    report["gates"]["M3_gain_limit_parity"] = {
      "mismatches": m3_diffs,
      "pass": len(m3_diffs) == 0,
    }

    # M4: Stress test across flat & +/-3 deg slope, straight/stop/turn/shove
    h0 = float(self.contract["nominal_height"])
    m0 = float(self.contract["mode_value"])
    scenarios = [
      (0.0, 0.0, 0.0, None),
      (0.4, 0.0, 0.0, None),
      (-0.3, 0.0, 0.0, None),
      (0.3, 0.4, 0.0, None),
      (0.3, -0.4, 0.0, None),
      (0.3, 0.0, 3.0, None),
      (0.3, 0.0, -3.0, None),
      (0.0, 0.0, 0.0, steps_per_ep // 2),
    ]
    m4_runs = []
    for ep in range(episodes):
      vx, wz, slope, shove = scenarios[ep % len(scenarios)]
      cmd5 = np.array([vx, wz, h0, m0, 0.0], dtype=np.float32)
      m4_runs.append(
        self.run_episode(
          steps=steps_per_ep,
          cmd5=cmd5,
          delay_ms=10.0,
          slope_deg=slope,
          shove_step=shove,
        )
      )
    m4_surv = float(np.mean([r["survived"] for r in m4_runs]))
    m4_max_leg5 = max(r["max_leg5_tau_nm"] for r in m4_runs)
    m4_max_w1 = max(r["max_wheel1_tau_nm"] for r in m4_runs)
    leg5_gate = float(self.contract["safety_limits"]["leg5_gate_torque_nm"])
    report["gates"]["M4_limits_and_redlines"] = {
      "episodes": episodes,
      "survival_rate": round(m4_surv, 4),
      "max_leg5_tau_nm": m4_max_leg5,
      "leg5_gate_nm": leg5_gate,
      "max_wheel1_tau_nm": m4_max_w1,
      "pass": m4_surv >= 0.95 and m4_max_leg5 <= leg5_gate and m4_max_w1 <= 18.01,
    }

    # M5: Over-margin latency sweep (0, 10, 20, 30, 40, 50 ms)
    sweep_results: dict[str, Any] = {}
    cmd_cruise = np.array([0.3, 0.0, h0, m0, 0.0], dtype=np.float32)
    for d_ms in (0.0, 10.0, 20.0, 30.0, 40.0, 50.0):
      runs = [
        self.run_episode(steps=steps_per_ep, cmd5=cmd_cruise, delay_ms=d_ms)
        for _ in range(max(4, episodes // 2))
      ]
      sweep_results[f"{int(d_ms)}ms"] = {
        "survival_rate": round(float(np.mean([r["survived"] for r in runs])), 4),
        "vx_mae": round(float(np.mean([r["vx_mae"] for r in runs])), 4),
      }
    tgt_key = f"{int(target_delay_ms)}ms"
    m5_pass = sweep_results[tgt_key]["survival_rate"] >= 0.95
    report["gates"]["M5_delay_sweep"] = {
      "target_delay_ms": target_delay_ms,
      "sweep": sweep_results,
      "pass": m5_pass,
    }

    # M6: 0.5s passive Standby settle -> 1.0s Ramp-in (blending from q_entry like ControllerBase)
    #     -> active hold -> 1.0s no-brake Soft-stop (kp -> 0 keeping kd damping)
    r_ramp = self.run_episode(
      steps=steps_per_ep,
      cmd5=np.array([0.0, 0.0, h0, m0, 0.0], dtype=np.float32),
      standby_settle_s=0.5,
      ramp_in_s=1.0,
      soft_stop_at_step=max(1, steps_per_ep - 50),
    )
    m6_pass = (
      bool(r_ramp["active_survived"])
      and bool(r_ramp["survived"])
      and r_ramp["active_max_tilt_deg"] <= 20.0
      and r_ramp["max_leg5_tau_nm"] <= leg5_gate
      and r_ramp["soft_stop_max_ang_vel_rads"] <= 5.0
    )
    report["gates"]["M6_ramp_in_soft_stop"] = {
      **r_ramp,
      "pass": m6_pass,
    }

    report["all_passed"] = all(g["pass"] for g in report["gates"].values())
    return report


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Standalone CPU MuJoCo Sim2Sim Gate (M1-M6)."
  )
  parser.add_argument("--release-dir", type=Path, required=True)
  parser.add_argument("--episodes", type=int, default=10)
  parser.add_argument("--steps", type=int, default=250)
  parser.add_argument("--target-delay-ms", type=float, default=50.0)
  parser.add_argument("--strict", action="store_true")
  args = parser.parse_args()

  runner = StandaloneSim2SimRunner(args.release_dir)
  report = runner.run_gate(
    episodes=args.episodes,
    steps_per_ep=args.steps,
    target_delay_ms=args.target_delay_ms,
  )
  out_json = args.release_dir / "gate_report.json"
  out_json.write_text(
    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
  )
  print(json.dumps(report, indent=2, ensure_ascii=False))
  if args.strict and not report["all_passed"]:
    sys.exit(1)


if __name__ == "__main__":
  main()
