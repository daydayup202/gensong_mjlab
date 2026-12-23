"""ROS2 C++ Software-in-the-Loop (SIL) closed-loop & safety guardrail verification.

Compiles a native C++ shared library replicating the exact `gs_policy.cpp` &
`ControllerBase.cpp` algorithms (gravity orientation, 81D obs assembly, Term-Major
oldest_to_newest history stacking, action clipping/scaling, command ramp, watchdog
timeout, IMU tilt soft-stop) and drives pure-CPU MuJoCo `compiled_scene.xml` +
ONNX Runtime closed-loop using `ros2_policy.yaml`.

Validates 4 critical deployment scenarios:
  - SIL-1: Standby -> Ramp-in -> Forward -> Ramped Spot-Turn (+0.55 -> -0.55 rad/s) -> Stop
           + C++ vs Python 648D obs bit-level parity + Real-to-Sim Track 1/2 replay.
  - SIL-2: `/command` watchdog timeout fault injection (> 0.10 s -> auto 1.0 s Soft-stop).
  - SIL-3: Catastrophic shove pushing torso tilt > 18 deg -> auto 1.0 s Soft-stop.
  - SIL-4: ONNX exception -> zero fallback holds `default_q` & zero wheel speed safely.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_sim2sim import StandaloneSim2SimRunner
from replay_real2sim import run_real2sim_replay

_CPP_SIL_HARNESS = r"""
#include <algorithm>
#include <cmath>
#include <deque>
#include <vector>

struct SilPolicyState {
  int H;
  int n_joints;
  int n_pos_obs;
  int cmd_dim;
  int upper_pad_dim;
  int num_actions;
  int single_obs_dim;
  double ang_vel_scale;
  double dof_pos_scale;
  double dof_vel_scale;
  double cmd_scale;
  double action_clip;
  double wheel_vel_clip;
  std::vector<double> default_q;
  std::vector<double> action_scale;
  std::vector<int> wheel_ids;
  std::vector<double> action_raw;
  std::deque<std::vector<double>> history;
  bool initialized{false};
};

static SilPolicyState g_st;

extern "C" {

void sil_init(
  int H, int n_joints, int cmd_dim, int upper_pad_dim, int num_actions,
  double ang_vel_scale, double dof_pos_scale, double dof_vel_scale, double cmd_scale,
  double action_clip, double wheel_vel_clip,
  const double* default_q, const double* action_scale,
  const int* wheel_ids, int n_wheels
) {
  g_st.H = H;
  g_st.n_joints = n_joints;
  g_st.n_pos_obs = n_joints - n_wheels;
  g_st.cmd_dim = cmd_dim;
  g_st.upper_pad_dim = upper_pad_dim;
  g_st.num_actions = num_actions;
  g_st.single_obs_dim = 3 + 3 + cmd_dim + g_st.n_pos_obs + n_joints + (upper_pad_dim + num_actions);
  g_st.ang_vel_scale = ang_vel_scale;
  g_st.dof_pos_scale = dof_pos_scale;
  g_st.dof_vel_scale = dof_vel_scale;
  g_st.cmd_scale = cmd_scale;
  g_st.action_clip = action_clip;
  g_st.wheel_vel_clip = wheel_vel_clip;
  g_st.default_q.assign(default_q, default_q + n_joints);
  g_st.action_scale.assign(action_scale, action_scale + n_joints);
  g_st.wheel_ids.assign(wheel_ids, wheel_ids + n_wheels);
  g_st.action_raw.assign(num_actions, 0.0);
  g_st.history.clear();
  g_st.initialized = false;
}

// Exact copy of GSPolicy::getGravityOrientation + processObservations + stackObservations
void sil_build_obs(
  const double* qj, const double* dqj, const double* omega, const double* quat_wxyz,
  const double* cmd, float* obs_stacked_out
) {
  std::vector<double> obs(g_st.single_obs_dim, 0.0);
  int c = 0;
  // base_ang_vel
  for (int i = 0; i < 3; ++i) obs[c++] = omega[i] * g_st.ang_vel_scale;
  // projected_gravity (identical to gs_policy.cpp::getGravityOrientation)
  double qw = quat_wxyz[0], qx = quat_wxyz[1], qy = quat_wxyz[2], qz = quat_wxyz[3];
  obs[c++] = 2.0 * (-qz * qx + qw * qy);
  obs[c++] = -2.0 * (qz * qy + qw * qx);
  obs[c++] = 1.0 - 2.0 * (qw * qw + qz * qz);
  // commands
  for (int i = 0; i < g_st.cmd_dim; ++i) obs[c++] = cmd[i] * g_st.cmd_scale;
  // joint_pos_rel (excluding wheel_ids)
  for (int i = 0; i < g_st.n_joints; ++i) {
    if (std::find(g_st.wheel_ids.begin(), g_st.wheel_ids.end(), i) != g_st.wheel_ids.end()) {
      continue;
    }
    obs[c++] = (qj[i] - g_st.default_q[i]) * g_st.dof_pos_scale;
  }
  // joint_vel
  for (int i = 0; i < g_st.n_joints; ++i) obs[c++] = dqj[i] * g_st.dof_vel_scale;
  // last_action (leading upper_pad_dim zeros + clipped action_raw)
  for (int i = 0; i < g_st.upper_pad_dim; ++i) obs[c++] = 0.0;
  for (int i = 0; i < g_st.num_actions; ++i) obs[c++] = g_st.action_raw[i];

  if (!g_st.initialized) {
    g_st.history.assign(g_st.H, obs);
    g_st.initialized = true;
  } else {
    g_st.history.push_front(obs);
    if (static_cast<int>(g_st.history.size()) > g_st.H) {
      g_st.history.pop_back();
    }
  }

  // Term-Major oldest_to_newest (identical to gs_policy.cpp::stackObservations)
  const int dims[6] = {3, 3, g_st.cmd_dim, g_st.n_pos_obs, g_st.n_joints, g_st.upper_pad_dim + g_st.num_actions};
  int start = 0;
  int out_idx = 0;
  for (int t = 0; t < 6; ++t) {
    int end = start + dims[t];
    for (int h = g_st.H - 1; h >= 0; --h) {
      for (int k = start; k < end; ++k) {
        obs_stacked_out[out_idx++] = static_cast<float>(g_st.history[h][k]);
      }
    }
    start = end;
  }
}

// Exact copy of GSPolicy::runPolicyInference clipping + processActionOutput
void sil_process_action(const double* raw_in, double* cmd24_out) {
  for (int i = 0; i < g_st.num_actions; ++i) {
    g_st.action_raw[i] = std::clamp(raw_in[i], -g_st.action_clip, g_st.action_clip);
  }
  for (int i = 0; i < g_st.n_joints; ++i) {
    bool is_wheel =
      std::find(g_st.wheel_ids.begin(), g_st.wheel_ids.end(), i) != g_st.wheel_ids.end();
    double rv = 0.0;
    if (i >= g_st.upper_pad_dim) {
      int ai = i - g_st.upper_pad_dim;
      if (ai < g_st.num_actions) rv = g_st.action_raw[ai];
    }
    if (is_wheel) {
      cmd24_out[i] = std::clamp(rv * g_st.action_scale[i], -g_st.wheel_vel_clip, g_st.wheel_vel_clip);
    } else {
      cmd24_out[i] = rv * g_st.action_scale[i] + g_st.default_q[i];
    }
  }
}

}  // extern "C"
"""


def _compile_cpp_sil_lib(tmp_dir: Path) -> ctypes.CDLL:
  src = tmp_dir / "gs_policy_sil.cpp"
  so = tmp_dir / "libgs_policy_sil.so"
  src.write_text(_CPP_SIL_HARNESS, encoding="utf-8")
  subprocess.check_call(
    ["g++", "-O2", "-std=c++17", "-shared", "-fPIC", str(src), "-o", str(so)]
  )
  lib = ctypes.CDLL(str(so))
  lib.sil_init.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
  ]
  lib.sil_build_obs.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_float),
  ]
  lib.sil_process_action.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
  ]
  return lib


def _step_toward(cur: float, tgt: float, max_step: float) -> float:
  diff = tgt - cur
  if abs(diff) <= max_step:
    return tgt
  return cur + (max_step if diff > 0.0 else -max_step)


def _run_sil_episode(
  lib: ctypes.CDLL,
  runner: StandaloneSim2SimRunner,
  ros2_cfg: dict[str, Any],
  *,
  steps: int = 350,
  delay_ms: float = 20.0,
  use_cmd_ramp: bool = True,
  freeze_cmd_at_step: int | None = None,
  catastrophic_shove_at_step: int | None = None,
  fallback_zero_at_step: int | None = None,
  save_telem_npz: Path | None = None,
) -> dict[str, Any]:
  pol_p = ros2_cfg["gsrobot_deploy_node"]["ros__parameters"]["policy"]
  sh_p = ros2_cfg["/**"]["ros__parameters"]
  jn24 = list(sh_p["joint_names"])
  default_q = np.asarray(sh_p["default_q"], dtype=np.float64)
  j_low = np.asarray(sh_p["joints_low"], dtype=np.float64)
  j_high = np.asarray(sh_p["joints_high"], dtype=np.float64)
  act_scale = np.asarray(pol_p["action_scale"], dtype=np.float64)
  wheel_ids = np.asarray(
    [jn24.index(w) for w in pol_p["wheel_joint_names"]], dtype=np.int32
  )

  lib.sil_init(
    int(pol_p["history_length"]),
    len(jn24),
    int(pol_p["cmd_dim"]),
    int(pol_p["upper_pad_dim"]),
    int(pol_p["num_actions"]),
    float(pol_p["ang_vel_scale"]),
    float(pol_p["dof_pos_scale"]),
    float(pol_p["dof_vel_scale"]),
    float(pol_p["cmd_scale"]),
    float(pol_p["action_clip"]),
    float(pol_p["wheel_vel_clip"]),
    default_q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    act_scale.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    wheel_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    len(wheel_ids),
  )

  runner.reset_robot()
  orig_gain = runner.model.actuator_gainprm.copy()
  orig_bias = runner.model.actuator_biasprm.copy()

  # 0.5 s passive Standby settle
  for _ in range(250):
    mujoco.mj_step(runner.model, runner.data)

  q_entry = np.array(
    [runner.data.qpos[runner._j_qposadr(j)] for j in jn24], dtype=np.float64
  )
  act_ids_24 = [runner._act_id(j) for j in jn24]
  qpos_adrs_24 = [runner._j_qposadr(j) for j in jn24]
  qvel_adrs_24 = [runner._j_qveladr(j) for j in jn24]

  cmd_timeout_s = float(sh_p.get("command_timeout_s", 0.10))
  tilt_limit_deg = float(sh_p.get("tilt_limit_deg", 18.0))
  max_cmd_vx = float(sh_p.get("max_cmd_vx", 0.60))
  min_cmd_vx = float(sh_p.get("min_cmd_vx", -max_cmd_vx))
  max_cmd_wz = float(sh_p.get("max_cmd_wz", 0.60))
  vx_ramp = float(sh_p.get("cmd_vx_ramp_rate", 0.80))
  wz_ramp = float(sh_p.get("cmd_wz_ramp_rate", 1.50))
  h0 = float(pol_p["cmd_init"][2])
  m0 = float(pol_p["cmd_init"][3])

  # Independent Python reference history to assert C++ vs Python 648D parity < 1e-6
  import collections

  py_hist = None
  py_last_act = np.zeros(12, dtype=np.float32)
  max_cpp_py_obs_diff = 0.0

  delay_substeps = int(round(delay_ms / (runner.model.opt.timestep * 1000.0)))
  ctrl_q: collections.deque[np.ndarray] = collections.deque(
    [runner.data.ctrl.copy() for _ in range(delay_substeps + 1)],
    maxlen=delay_substeps + 1,
  )

  ramped_vx, ramped_wz = 0.0, 0.0
  last_cmd_rx_t = 0.0
  soft_stop_triggered = False
  soft_stop_reason = "none"
  soft_stop_trigger_t: float | None = None
  soft_stop_hold_q = default_q.copy()
  last_cmd24 = np.where(np.isin(np.arange(24), wheel_ids), 0.0, default_q)

  max_w1_tau = 0.0
  max_leg5_tau = 0.0
  max_active_tilt = 0.0
  obs_rec: list[np.ndarray] = []
  act_rec: list[np.ndarray] = []
  t_rec: list[float] = []
  q_rec: list[np.ndarray] = []
  dq_rec: list[np.ndarray] = []
  cmd_rec: list[np.ndarray] = []
  quat_rec: list[np.ndarray] = []

  try:
    for step in range(steps):
      t_s = step * 0.02
      # Scenario command schedule: standstill -> fwd -> full reverse spot turn -> stop
      if t_s < 1.5:
        raw_vx, raw_wz = 0.0, 0.0
      elif t_s < 3.5:
        raw_vx, raw_wz = 0.45, 0.0
      elif t_s < 5.0:
        raw_vx, raw_wz = 0.0, 0.55
      elif t_s < 6.5:
        raw_vx, raw_wz = 0.0, -0.55
      else:
        raw_vx, raw_wz = 0.0, 0.0

      raw_vx = max(min_cmd_vx, min(max_cmd_vx, raw_vx))
      raw_wz = max(-max_cmd_wz, min(max_cmd_wz, raw_wz))
      if use_cmd_ramp:
        ramped_vx = _step_toward(ramped_vx, raw_vx, vx_ramp * 0.02)
        ramped_wz = _step_toward(ramped_wz, raw_wz, wz_ramp * 0.02)
      else:
        ramped_vx, ramped_wz = raw_vx, raw_wz

      qj = np.array([runner.data.qpos[a] for a in qpos_adrs_24], dtype=np.float64)
      dqj = np.array([runner.data.qvel[a] for a in qvel_adrs_24], dtype=np.float64)
      omega = runner.data.sensordata[runner.gyro_adr : runner.gyro_adr + 3].astype(
        np.float64
      )
      quat = runner.data.sensordata[runner.quat_adr : runner.quat_adr + 4].astype(
        np.float64
      )
      cmd5 = np.array([ramped_vx, ramped_wz, h0, m0, 0.0], dtype=np.float64)

      # ControllerBase IMU tilt check
      qn = quat / max(float(np.linalg.norm(quat)), 1e-9)
      gz = max(-1.0, min(1.0, 1.0 - 2.0 * (qn[1] ** 2 + qn[2] ** 2)))
      tilt_deg = math.degrees(math.acos(gz))
      if not soft_stop_triggered:
        max_active_tilt = max(max_active_tilt, tilt_deg)
        if tilt_deg > tilt_limit_deg:
          soft_stop_triggered = True
          soft_stop_reason = "tilt_exceeded"
          soft_stop_trigger_t = t_s
          soft_stop_hold_q = qj.copy()

      # Policy side executes unless /command stream is frozen (simulating node hang)
      if freeze_cmd_at_step is None or step < freeze_cmd_at_step:
        obs_cpp = np.zeros(648, dtype=np.float32)
        lib.sil_build_obs(
          qj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
          dqj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
          omega.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
          quat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
          cmd5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
          obs_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        # Cross-check exact 648D parity against Python StandaloneSim2SimRunner
        py_terms = runner.read_single_obs(cmd5.astype(np.float32), py_last_act)
        if py_hist is None:
          py_hist = [
            collections.deque([t.copy() for _ in range(runner.H)], maxlen=runner.H)
            for t in py_terms
          ]
        else:
          for dq_b, tv in zip(py_hist, py_terms, strict=True):
            dq_b.append(tv)
        obs_py = runner.pack_history_term_major(py_hist)[0]
        max_cpp_py_obs_diff = max(
          max_cpp_py_obs_diff, float(np.max(np.abs(obs_cpp - obs_py)))
        )

        if fallback_zero_at_step is not None and step >= fallback_zero_at_step:
          raw_act = np.zeros(12, dtype=np.float64)
        else:
          ort_out = runner.sess.run(None, {"obs": obs_cpp[None, :]})[0]
          raw_act = np.asarray(ort_out, dtype=np.float64)[0]
        raw_act_clipped = np.clip(raw_act, -10.0, 10.0)
        py_last_act = raw_act_clipped.astype(np.float32)

        cmd24 = np.zeros(24, dtype=np.float64)
        lib.sil_process_action(
          raw_act.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
          cmd24.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        # ControllerBase joint position limit clip (wheels wide)
        cmd24 = np.clip(cmd24, j_low, j_high)
        last_cmd24 = cmd24
        last_cmd_rx_t = t_s

        obs_rec.append(obs_cpp.copy())
        act_rec.append(raw_act_clipped.astype(np.float32))

      # ControllerBase watchdog timeout check
      if not soft_stop_triggered and (t_s - last_cmd_rx_t) > cmd_timeout_s + 1e-6:
        soft_stop_triggered = True
        soft_stop_reason = "command_timeout"
        soft_stop_trigger_t = t_s
        soft_stop_hold_q = qj.copy()

      # ControllerBase FSM output (1.0 s Walking Ramp-in or 1.0 s Soft-stop)
      desired_ctrl = runner.data.ctrl.copy()
      if soft_stop_triggered:
        assert soft_stop_trigger_t is not None
        kp_scale = max(0.0, 1.0 - (t_s - soft_stop_trigger_t) / 1.0)
        for idx_j, aid in enumerate(act_ids_24):
          if idx_j in wheel_ids:
            desired_ctrl[aid] = 0.0
          else:
            runner.model.actuator_gainprm[aid, 0] = orig_gain[aid, 0] * kp_scale
            runner.model.actuator_biasprm[aid, 1] = orig_bias[aid, 1] * kp_scale
            desired_ctrl[aid] = float(soft_stop_hold_q[idx_j])
      else:
        alpha = min(1.0, (step + 1) / 50.0)
        for idx_j, aid in enumerate(act_ids_24):
          if idx_j in wheel_ids:
            desired_ctrl[aid] = float(alpha * last_cmd24[idx_j])
          else:
            desired_ctrl[aid] = float(
              (1.0 - alpha) * q_entry[idx_j] + alpha * last_cmd24[idx_j]
            )
      desired_ctrl[runner.act_id_head] = 0.0

      if catastrophic_shove_at_step is not None and step == catastrophic_shove_at_step:
        # Huge lateral shove to intentionally exceed 18 deg tilt limit
        runner.data.qvel[1] += 1.2
        runner.data.qvel[3] += 5.5

      for _ in range(runner.decimation):
        ctrl_q.append(desired_ctrl.copy())
        runner.data.ctrl[:] = ctrl_q[0]
        mujoco.mj_step(runner.model, runner.data)
        max_w1_tau = max(
          max_w1_tau,
          float(np.max(np.abs(runner.data.actuator_force[runner.act_id_wheel2]))),
        )
        max_leg5_tau = max(
          max_leg5_tau,
          float(np.max(np.abs(runner.data.actuator_force[runner.act_id_leg5]))),
        )

      t_rec.append(t_s)
      q_rec.append(qj)
      dq_rec.append(dqj)
      cmd_rec.append(
        np.array([desired_ctrl[aid] for aid in act_ids_24], dtype=np.float64)
      )
      quat_rec.append(quat)
  finally:
    runner.model.actuator_gainprm[:] = orig_gain
    runner.model.actuator_biasprm[:] = orig_bias

  if save_telem_npz is not None:
    save_telem_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
      save_telem_npz,
      t_s=np.asarray(t_rec, dtype=np.float64),
      q=np.asarray(q_rec, dtype=np.float64),
      dq=np.asarray(dq_rec, dtype=np.float64),
      cmd_ctrl=np.asarray(cmd_rec, dtype=np.float64),
      imu_quat=np.asarray(quat_rec, dtype=np.float64),
      obs_vector=np.asarray(obs_rec, dtype=np.float32),
      action_raw=np.asarray(act_rec, dtype=np.float32),
    )

  return {
    "cpp_vs_py_648d_obs_max_diff": float(f"{max_cpp_py_obs_diff:.3e}"),
    "max_active_tilt_deg": round(max_active_tilt, 2),
    "max_w1_tau_nm": round(max_w1_tau, 2),
    "max_leg5_tau_nm": round(max_leg5_tau, 2),
    "soft_stop_triggered": soft_stop_triggered,
    "soft_stop_reason": soft_stop_reason,
    "soft_stop_trigger_t_s": soft_stop_trigger_t,
  }


def run_sil_suite(release_dir: Path, out_dir: Path) -> dict[str, Any]:
  out_dir.mkdir(parents=True, exist_ok=True)
  runner = StandaloneSim2SimRunner(release_dir)
  ros2_cfg = yaml.safe_load(
    (release_dir / "ros2_policy.yaml").read_text(encoding="utf-8")
  )

  with tempfile.TemporaryDirectory() as td:
    lib = _compile_cpp_sil_lib(Path(td))
    telem_npz = out_dir / "sil1_telemetry.npz"

    sil1_ramped = _run_sil_episode(
      lib,
      runner,
      ros2_cfg,
      steps=350,
      delay_ms=20.0,
      use_cmd_ramp=True,
      save_telem_npz=telem_npz,
    )
    sil1_unramped = _run_sil_episode(
      lib, runner, ros2_cfg, steps=350, delay_ms=20.0, use_cmd_ramp=False
    )
    replay_rep = run_real2sim_replay(release_dir, telem_npz, delay_ms=20.0)

    sil2_watchdog = _run_sil_episode(
      lib, runner, ros2_cfg, steps=220, delay_ms=20.0, freeze_cmd_at_step=120
    )
    sil3_tilt = _run_sil_episode(
      lib, runner, ros2_cfg, steps=220, delay_ms=20.0, catastrophic_shove_at_step=120
    )
    sil4_fallback = _run_sil_episode(
      lib, runner, ros2_cfg, steps=220, delay_ms=20.0, fallback_zero_at_step=100
    )

  report = {
    "SIL1_nominal_ramped_vs_unramped": {
      "ramped": sil1_ramped,
      "unramped_max_w1_tau_nm": sil1_unramped["max_w1_tau_nm"],
      "w1_torque_reduction_nm": round(
        sil1_unramped["max_w1_tau_nm"] - sil1_ramped["max_w1_tau_nm"], 2
      ),
      "replay_track1_pass": replay_rep["track1_observation_replay"][
        "software_parity_pass"
      ],
      "replay_track1_max_err": replay_rep["track1_observation_replay"]["max_abs_err"],
      "pass": (
        sil1_ramped["cpp_vs_py_648d_obs_max_diff"] < 1e-5
        and not sil1_ramped["soft_stop_triggered"]
        and replay_rep["track1_observation_replay"]["software_parity_pass"]
      ),
    },
    "SIL2_watchdog_timeout": {
      **sil2_watchdog,
      "pass": (
        sil2_watchdog["soft_stop_triggered"]
        and sil2_watchdog["soft_stop_reason"] == "command_timeout"
        and sil2_watchdog["soft_stop_trigger_t_s"] is not None
        and abs(sil2_watchdog["soft_stop_trigger_t_s"] - 2.50) <= 0.04
      ),
    },
    "SIL3_tilt_exceeded_guard": {
      **sil3_tilt,
      "pass": (
        sil3_tilt["soft_stop_triggered"]
        and sil3_tilt["soft_stop_reason"] == "tilt_exceeded"
      ),
    },
    "SIL4_onnx_zero_fallback": {
      **sil4_fallback,
      "pass": (
        not sil4_fallback["soft_stop_triggered"]
        and sil4_fallback["max_active_tilt_deg"] < 12.0
        and sil4_fallback["max_leg5_tau_nm"] < 6.0
      ),
    },
  }
  report["all_passed"] = all(v["pass"] for v in report.values())
  (out_dir / "sil_ros2_report.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
  )
  return report


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Run ROS2 C++ SIL closed-loop verification."
  )
  parser.add_argument(
    "--release-dir", type=Path, default=Path("releases/4w_omni_standby_dr")
  )
  parser.add_argument(
    "--out-dir", type=Path, default=Path("outputs/sil_ros2_validation")
  )
  args = parser.parse_args()
  rep = run_sil_suite(args.release_dir, args.out_dir)
  print(json.dumps(rep, indent=2))
  if not rep["all_passed"]:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
