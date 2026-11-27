"""Comprehensive 28-scenario multi-mode, symmetry, 4W anti-wheelie & brake-lock evaluator for Gensong Omni."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_LEG_JOINTS,
  GENSONG_2W_WHEEL_RADIUS,
  GENSONG_ALL_WHEEL_BODIES,
  GENSONG_WHEEL_1_JOINTS,
  GENSONG_WHEEL_2_BODIES,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_omni.config.env_cfgs import (
  gensong_omni_env_cfg,
  gensong_omni_flat_env_cfg,
)
from mjlab.tasks.gensong_omni.config.rl_cfg import gensong_omni_ppo_runner_cfg
from mjlab.tasks.gensong_omni.mdp.commands import (
  MODE_1W_L,
  MODE_1W_R,
  MODE_2W,
  MODE_4W,
  OmniModeCommand,
  OmniVelocityCommand,
  set_omni_reset_override,
)
from mjlab.tasks.gensong_omni.mdp.observations import (
  _contact_body_indices_ordered,
  _scan_hit_z_grid,
)
from mjlab.tasks.gensong_omni.mdp.symmetry import (
  mirror_actions,
  mirror_obs_td,
  remap_legacy_v8_checkpoint,
)
from mjlab.utils.lab_api.math import quat_apply_inverse


def _yaw_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
  """Extract yaw angle (rad) from [B, 4] wxyz quaternion."""
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  siny_cosp = 2.0 * (w * z + x * y)
  cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
  return torch.atan2(siny_cosp, cosy_cosp)


def _wrap_angle(a: torch.Tensor) -> torch.Tensor:
  return torch.atan2(torch.sin(a), torch.cos(a))


def _make_symmetrized_policy(policy_fn, symmetrize: bool = True):
  if not symmetrize:
    return policy_fn

  def _wrapped(obs):
    act_orig = policy_fn(obs)
    obs_mir = mirror_obs_td(obs)
    act_mir = mirror_actions(policy_fn(obs_mir))
    return 0.5 * (act_orig + act_mir)

  return _wrapped


def _eval_scenario(
  env: RslRlVecEnvWrapper,
  policy,
  name: str,
  schedule: list[tuple[int, int, float, float, float, float]],
  total_steps: int,
  terrain_col: int | None = None,
  terrain_level: int = 4,
  push_window: tuple[int, int, float, float] | None = None,
) -> dict[str, float]:
  """Run a deterministic scenario schedule: [(step, mode, height, vx, wz, stair_ov), ...]."""
  raw = env.unwrapped
  if terrain_col is not None and raw.scene.terrain is not None:
    raw.scene.terrain.terrain_types[:] = terrain_col
    raw.scene.terrain.terrain_levels[:] = terrain_level
    raw.scene.env_origins[:] = raw.scene.terrain.terrain_origins[
      terrain_level, terrain_col
    ]

  init_mode, init_h = schedule[0][1], schedule[0][2]
  set_omni_reset_override(raw, None, init_mode, init_h)

  obs, _ = env.reset()
  mode_term = raw.command_manager.get_term("omni_mode")
  vel_term = raw.command_manager.get_term("base_velocity")
  assert isinstance(mode_term, OmniModeCommand)
  assert isinstance(vel_term, OmniVelocityCommand)

  robot = raw.scene["robot"]
  contact_sensor = raw.scene["contact_forces"]
  wh_sensor = raw.scene["wheel_height_scan"]

  head_ids, _ = robot.find_joints(("joint_head",), preserve_order=True)
  waist_ids, _ = robot.find_joints(("joint_waist1", "joint_waist2"), preserve_order=True)
  leg14_ids, _ = robot.find_joints(GENSONG_2W_LEG_JOINTS, preserve_order=True)
  leg5_ids, _ = robot.find_joints(("joint_left_leg_5", "joint_right_leg_5"), preserve_order=True)
  arm2_ids, _ = robot.find_joints(("joint_left_arm_2", "joint_right_arm_2"), preserve_order=True)
  arm4_ids, _ = robot.find_joints(("joint_left_arm_4", "joint_right_arm_4"), preserve_order=True)
  w1_j_ids, _ = robot.find_joints(GENSONG_WHEEL_1_JOINTS, preserve_order=True)
  all_w_ids, _ = robot.find_bodies(GENSONG_ALL_WHEEL_BODIES, preserve_order=True)
  body_root_ids, _ = robot.find_bodies(("body",), preserve_order=True)
  sel_w2_contact = _contact_body_indices_ordered(contact_sensor, GENSONG_WHEEL_2_BODIES)

  start_pos = robot.data.root_link_pos_w.clone()
  start_yaw = _yaw_from_quat_wxyz(robot.data.root_link_quat_w).clone()
  expected_yaw = start_yaw.clone()
  settled_pos: torch.Tensor | None = None

  # Detect if final phase is a zero-velocity stop audit.
  last_sched = schedule[-1]
  ends_at_stop = (
    last_sched[1] in (MODE_4W, MODE_2W)
    and abs(last_sched[3]) < 1e-4
    and abs(last_sched[4]) < 1e-4
  )
  stop_settle_step = max(35, last_sched[0] + 60) if ends_at_stop else total_steps + 999
  stop_anchor_pos: torch.Tensor | None = None

  alive = torch.ones(raw.num_envs, dtype=torch.bool, device=raw.device)
  vx_errs, vy_errs, wz_errs, h_errs = [], [], [], []
  stop_vx_list, stop_wz_list = [], []
  yaw_errs_deg, w_vel_list, pitch_deg_list, roll_deg_list = [], [], [], []
  waist_deg_list, head_deg_list, leg_asym_deg_list = [], [], []
  leg5_abs_list, swing_clear_list = [], []
  arm2_max_list, arm2_asym_list, arm4_mean_list = [], [], []
  w1_span_min_list, w1_span_p05_list, w2_span_min_list = [], [], []
  w2_liftoff_list, w2_clear_max_list, f_front_min_list = [], [], []

  sched_idx = 0
  cur_mode, cur_h, cur_vx, cur_wz, cur_ov = schedule[0][1:]
  mode_term.set_manual_command(cur_mode, cur_h, cur_ov)
  vel_term.set_manual_velocity(cur_vx, cur_wz)

  with torch.no_grad():
    for step in range(total_steps):
      while sched_idx + 1 < len(schedule) and step >= schedule[sched_idx + 1][0]:
        sched_idx += 1
        cur_mode, cur_h, cur_vx, cur_wz, cur_ov = schedule[sched_idx][1:]
        mode_term.set_manual_command(cur_mode, cur_h, cur_ov)
        vel_term.set_manual_velocity(cur_vx, cur_wz)

      # Optional deterministic external push disturbance pulse (e.g. standstill push audit).
      if push_window is not None:
        p_start, p_end, fx, fy = push_window
        if p_start <= step < p_end:
          f_ext = torch.zeros((raw.num_envs, 1, 3), device=raw.device)
          f_ext[:, 0, 0] = fx
          f_ext[:, 0, 1] = fy
          t_ext = torch.zeros_like(f_ext)
          robot.write_external_wrench_to_sim(f_ext, t_ext, body_ids=body_root_ids)
        elif step == p_end:
          z_ext = torch.zeros((raw.num_envs, 1, 3), device=raw.device)
          robot.write_external_wrench_to_sim(z_ext, z_ext, body_ids=body_root_ids)

      obs, _, done, _ = env.step(policy(obs))
      alive &= ~done.bool()

      if step == 25:
        expected_yaw = _yaw_from_quat_wxyz(robot.data.root_link_quat_w).clone()
        settled_pos = robot.data.root_link_pos_w.clone()
      elif step > 25:
        expected_yaw = _wrap_angle(expected_yaw + cur_wz * raw.step_dt)

      if step == stop_settle_step:
        stop_anchor_pos = robot.data.root_link_pos_w.clone()

      if alive.any() and step >= 25:
        a = alive
        v_b = robot.data.root_link_lin_vel_b[a]
        w_b = robot.data.root_link_ang_vel_b[a]
        g_b = robot.data.projected_gravity_b[a]
        vx_errs.append(float((v_b[:, 0] - cur_vx).abs().mean()))
        vy_errs.append(float(v_b[:, 1].abs().mean()))
        wz_errs.append(float((w_b[:, 2] - cur_wz).abs().mean()))

        if step >= stop_settle_step:
          stop_vx_list.append(float(v_b[:, 0].abs().mean()))
          stop_wz_list.append(float(w_b[:, 2].abs().mean()))

        cur_yaw = _yaw_from_quat_wxyz(robot.data.root_link_quat_w[a])
        yaw_err = _wrap_angle(cur_yaw - expected_yaw[a]).abs().mean()
        yaw_errs_deg.append(math.degrees(float(yaw_err)))

        pitch_deg_list.append(math.degrees(float(torch.asin(g_b[:, 0].abs().clamp(0, 1)).mean())))
        roll_deg_list.append(math.degrees(float(torch.asin(g_b[:, 1].abs().clamp(0, 1)).mean())))

        q_w = robot.data.joint_pos[a][:, waist_ids]
        q_h = robot.data.joint_pos[a][:, head_ids]
        q_l14 = robot.data.joint_pos[a][:, leg14_ids]
        waist_deg_list.append(math.degrees(float(q_w.abs().mean())))
        head_deg_list.append(math.degrees(float(q_h.abs().mean())))
        leg_asym_deg_list.append(math.degrees(float((q_l14[:, :4] + q_l14[:, 4:]).abs().mean())))

        w_qd = robot.data.joint_vel[a][:, w1_j_ids]
        w_vel_list.append(float(w_qd.abs().mean()))

        z_grid = _scan_hit_z_grid(raw, sensor_name="terrain_scan", grid_shape=(7, 13))
        z_loc = z_grid[:, 2:5, 5:8].mean(dim=(1, 2))
        rel_h = robot.data.root_link_pos_w[a, 2] - z_loc[a]
        h_errs.append(float((rel_h - mode_term.smooth_height[a]).abs().mean()))
        leg5_abs_list.append(float(robot.data.joint_pos[a][:, leg5_ids].abs().mean()))
        q_a2 = robot.data.joint_pos[a][:, arm2_ids]
        q_a4 = robot.data.joint_pos[a][:, arm4_ids]
        arm2_max_list.append(float(q_a2.abs().max()))
        arm2_asym_list.append(float((q_a2[:, 0] + q_a2[:, 1]).abs().mean()))
        arm4_mean_list.append(float(q_a4.mean()))

        if cur_mode == MODE_4W and mode_term.mode_elapsed.mean() > 0.65 and len(sel_w2_contact) >= 2:
          f_w2 = torch.norm(contact_sensor.data.force[a][:, sel_w2_contact], dim=-1)
          cl_w2 = (wh_sensor.data.heights[a, 2:4] - 0.075).clamp_min(0.0) * 1000.0
          liftoff = ((f_w2 < 5.0) & (cl_w2 > 3.0)).any(dim=1).float().mean()
          w2_liftoff_list.append(float(liftoff))
          w2_clear_max_list.append(float(cl_w2.max()))
          f_front_min_list.append(float(f_w2.mean(dim=1).min()))

        if cur_mode in (MODE_4W, MODE_2W):
          w_pos_w = robot.data.body_link_pos_w[a][:, all_w_ids]
          bq = robot.data.root_link_quat_w[a].unsqueeze(1).expand(-1, 4, -1)
          bp = robot.data.root_link_pos_w[a].unsqueeze(1).expand(-1, 4, -1)
          w_pos_b = quat_apply_inverse(bq, w_pos_w - bp)
          w1_sp = w_pos_b[:, 0, 1] - w_pos_b[:, 1, 1]
          w2_sp = w_pos_b[:, 2, 1] - w_pos_b[:, 3, 1]
          w1_span_min_list.append(float(w1_sp.min()))
          w1_span_p05_list.append(float(torch.quantile(w1_sp, 0.05)))
          w2_span_min_list.append(float(w2_sp.min()))
        if cur_mode in (MODE_1W_L, MODE_1W_R):
          wh = wh_sensor.data.heights[a, :2] - GENSONG_2W_WHEEL_RADIUS
          sw_idx = 1 if cur_mode == MODE_1W_L else 0
          swing_clear_list.append(float(wh[:, sw_idx].mean()))

  end_pos = robot.data.root_link_pos_w
  ref_pos = settled_pos if settled_pos is not None else start_pos
  dist_xy = float(torch.norm(end_pos[:, :2] - ref_pos[:, :2], dim=1).mean())
  dz = float((end_pos[:, 2] - start_pos[:, 2]).mean())
  stop_drift_cm = (
    100.0 * float(torch.norm(end_pos[:, :2] - stop_anchor_pos[:, :2], dim=1).mean())
    if stop_anchor_pos is not None
    else 0.0
  )
  metrics = {
    "survival": float(alive.float().mean()),
    "dist_m": dist_xy,
    "dz_m": dz,
    "vx_mae": sum(vx_errs) / max(len(vx_errs), 1),
    "vy_mae": sum(vy_errs) / max(len(vy_errs), 1),
    "wz_mae": sum(wz_errs) / max(len(wz_errs), 1),
    "stop_vx_mae": sum(stop_vx_list) / max(len(stop_vx_list), 1) if stop_vx_list else 0.0,
    "stop_wz_mae": sum(stop_wz_list) / max(len(stop_wz_list), 1) if stop_wz_list else 0.0,
    "stop_drift_cm": stop_drift_cm,
    "yaw_err_deg": sum(yaw_errs_deg) / max(len(yaw_errs_deg), 1),
    "yaw_end_deg": yaw_errs_deg[-1] if yaw_errs_deg else 0.0,
    "wheel_qd_mae": sum(w_vel_list) / max(len(w_vel_list), 1),
    "pitch_deg": sum(pitch_deg_list) / max(len(pitch_deg_list), 1),
    "roll_deg": sum(roll_deg_list) / max(len(roll_deg_list), 1),
    "waist_deg": sum(waist_deg_list) / max(len(waist_deg_list), 1),
    "head_deg": sum(head_deg_list) / max(len(head_deg_list), 1),
    "leg_asym_deg": sum(leg_asym_deg_list) / max(len(leg_asym_deg_list), 1),
    "height_mae_mm": 1000.0 * sum(h_errs) / max(len(h_errs), 1),
    "leg5_abs_deg": math.degrees(sum(leg5_abs_list) / max(len(leg5_abs_list), 1)),
    "arm2_max_deg": math.degrees(max(arm2_max_list) if arm2_max_list else 0.0),
    "arm2_asym_deg": math.degrees(sum(arm2_asym_list) / max(len(arm2_asym_list), 1)),
    "arm4_mean_deg": math.degrees(sum(arm4_mean_list) / max(len(arm4_mean_list), 1)),
    "w2_liftoff_pct": 100.0 * sum(w2_liftoff_list) / max(len(w2_liftoff_list), 1)
    if w2_liftoff_list
    else 0.0,
    "w2_clear_max_mm": max(w2_clear_max_list) if w2_clear_max_list else 0.0,
    "f_front_min_n": min(f_front_min_list) if f_front_min_list else 0.0,
    "w1_span_min_cm": 100.0 * min(w1_span_min_list) if w1_span_min_list else 0.0,
    "w1_span_p05_cm": 100.0 * sum(w1_span_p05_list) / max(len(w1_span_p05_list), 1)
    if w1_span_p05_list
    else 0.0,
    "w2_span_min_cm": 100.0 * min(w2_span_min_list) if w2_span_min_list else 0.0,
    "swing_clear_mm": 1000.0 * sum(swing_clear_list) / max(len(swing_clear_list), 1)
    if swing_clear_list
    else 0.0,
  }
  extra_stop = (
    f" | stop_vx={metrics['stop_vx_mae']:.3f} drift={metrics['stop_drift_cm']:4.1f}cm"
    if stop_vx_list
    else ""
  )
  extra_4w = (
    f" | w2Lift={metrics['w2_liftoff_pct']:4.1f}%(max:{metrics['w2_clear_max_mm']:4.1f}mm)"
    if w2_liftoff_list
    else ""
  )
  print(
    f"  [{name:28s}] surv={metrics['survival']*100:5.1f}% | "
    f"vx={metrics['vx_mae']:.2f} yaw={metrics['yaw_err_deg']:4.1f}°({metrics['yaw_end_deg']:4.1f}°) | "
    f"roll={metrics['roll_deg']:4.2f}° asymL={metrics['leg_asym_deg']:4.2f}°"
    + extra_stop
    + extra_4w
    + (
      f" | w1={metrics['w1_span_min_cm']:4.1f} w2={metrics['w2_span_min_cm']:4.1f}cm"
      if w1_span_min_list
      else ""
    )
    + (f" | 1W={metrics['swing_clear_mm']:4.1f}mm" if swing_clear_list else ""),
    flush=True,
  )
  return metrics


def main() -> None:
  parser = argparse.ArgumentParser(description="Evaluate Gensong Omni checkpoint.")
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--level", type=int, default=4)
  parser.add_argument("--with-dr", action="store_true")
  parser.add_argument("--flat-only", action="store_true")
  parser.add_argument("--no-symmetrize", action="store_true")
  parser.add_argument("--remap-legacy-action-order", action="store_true")
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--save-json", type=str, default="")
  args = parser.parse_args()

  cfg = (
    gensong_omni_flat_env_cfg(play=not args.with_dr, enable_full_dr=args.with_dr)
    if args.flat_only
    else gensong_omni_env_cfg(play=not args.with_dr, enable_full_dr=args.with_dr)
  )
  cfg.scene.num_envs = args.num_envs
  cfg.episode_length_s = 35.0
  cfg.curriculum = {}
  vel_cmd_cfg = cfg.commands.get("base_velocity")
  if vel_cmd_cfg is not None and hasattr(vel_cmd_cfg, "vx_range_4w"):
    vel_cmd_cfg.ranges.lin_vel_x = (-1.60, 3.30)  # type: ignore[attr-defined]
    vel_cmd_cfg.vx_range_4w = (-1.60, 3.30)  # type: ignore[attr-defined]
    vel_cmd_cfg.ranges.ang_vel_z = (-0.80, 0.80)  # type: ignore[attr-defined]
  if not args.flat_only and cfg.scene.terrain and cfg.scene.terrain.terrain_generator:
    cfg.scene.terrain.terrain_generator.num_rows = 10
    cfg.scene.terrain.terrain_generator.num_cols = 8
    cfg.scene.terrain.terrain_generator.curriculum = True

  rl_cfg = gensong_omni_ppo_runner_cfg()
  raw_env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(rl_cfg), device=args.device)

  ckpt_path = Path(args.checkpoint)
  tmp_remapped: Path | None = None
  if args.remap_legacy_action_order:
    raw_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    tmp_remapped = ckpt_path.parent / "_tmp_eval_remapped.pt"
    torch.save(remap_legacy_v8_checkpoint(raw_ckpt), str(tmp_remapped))
    ckpt_path = tmp_remapped

  runner.load(str(ckpt_path), load_cfg={"actor": True}, strict=True, map_location=args.device)
  if tmp_remapped is not None and tmp_remapped.exists():
    tmp_remapped.unlink()

  raw_policy = runner.get_inference_policy(device=args.device)
  policy = _make_symmetrized_policy(raw_policy, symmetrize=not args.no_symmetrize)

  results: dict[str, dict[str, float]] = {}
  print(
    f"=== Evaluating {args.checkpoint} (level={args.level}, with_dr={args.with_dr}, "
    f"symmetrized={not args.no_symmetrize}) ===",
    flush=True,
  )

  flat_col = None if args.flat_only else 0

  # 0. Dedicated Standstill, Brake-Lock, Multi-Cycle Start-Stop & Anti-Wheelie Audits
  results["flat_4w_standstill"] = _eval_scenario(
    env, policy, "flat_4w_standstill",
    [(0, MODE_4W, 1.305, 0.0, 0.0, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_2w_standstill"] = _eval_scenario(
    env, policy, "flat_2w_standstill",
    [(0, MODE_2W, 1.314, 0.0, 0.0, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_4w_stop_after_drive"] = _eval_scenario(
    env, policy, "flat_4w_stop_after_drive",
    [(0, MODE_4W, 1.305, 0.55, 0.0, 0.0), (100, MODE_4W, 1.305, 0.0, 0.0, 0.0)],
    total_steps=340, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_2w_stop_after_drive"] = _eval_scenario(
    env, policy, "flat_2w_stop_after_drive",
    [(0, MODE_2W, 1.314, 0.60, 0.0, 0.0), (100, MODE_2W, 1.314, 0.0, 0.0, 0.0)],
    total_steps=340, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_4w_hard_accel_085"] = _eval_scenario(
    env, policy, "flat_4w_hard_accel_085",
    [
      (0, MODE_4W, 1.305, 0.0, 0.0, 0.0),
      (50, MODE_4W, 1.305, 0.85, 0.0, 0.0),
      (200, MODE_4W, 1.305, 0.0, 0.0, 0.0),
    ],
    total_steps=380, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_4w_sprint_3ms"] = _eval_scenario(
    env, policy, "flat_4w_sprint_3ms",
    [
      (0, MODE_4W, 1.305, 0.0, 0.0, 0.0),
      (25, MODE_4W, 1.305, 1.0, 0.0, 0.0),
      (50, MODE_4W, 1.305, 2.0, 0.0, 0.0),
      (75, MODE_4W, 1.305, 3.0, 0.0, 0.0),
      (225, MODE_4W, 1.305, 1.5, 0.0, 0.0),
      (255, MODE_4W, 1.305, 0.0, 0.0, 0.0),
    ],
    total_steps=420, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_2w_sprint_3ms"] = _eval_scenario(
    env, policy, "flat_2w_sprint_3ms",
    [
      (0, MODE_2W, 1.314, 0.0, 0.0, 0.0),
      (25, MODE_2W, 1.314, 1.0, 0.0, 0.0),
      (50, MODE_2W, 1.314, 2.0, 0.0, 0.0),
      (75, MODE_2W, 1.314, 3.0, 0.0, 0.0),
      (225, MODE_2W, 1.314, 1.5, 0.0, 0.0),
      (255, MODE_2W, 1.314, 0.0, 0.0, 0.0),
    ],
    total_steps=420, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_4w_multi_start_stop_rev"] = _eval_scenario(
    env, policy, "flat_4w_multi_start_stop_rev",
    [
      (0, MODE_4W, 1.305, 0.0, 0.0, 0.0),
      (40, MODE_4W, 1.305, 0.70, 0.0, 0.0),
      (130, MODE_4W, 1.305, 0.0, 0.0, 0.0),
      (230, MODE_4W, 1.305, -0.50, 0.0, 0.0),
      (310, MODE_4W, 1.305, 0.0, 0.0, 0.0),
      (400, MODE_4W, 1.305, 0.50, 0.40, 0.0),
      (470, MODE_4W, 1.305, 0.0, 0.0, 0.0),
    ],
    total_steps=620, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_2w_multi_start_stop_rev"] = _eval_scenario(
    env, policy, "flat_2w_multi_start_stop_rev",
    [
      (0, MODE_2W, 1.314, 0.0, 0.0, 0.0),
      (40, MODE_2W, 1.314, 0.70, 0.0, 0.0),
      (130, MODE_2W, 1.314, 0.0, 0.0, 0.0),
      (230, MODE_2W, 1.314, -0.45, 0.0, 0.0),
      (310, MODE_2W, 1.314, 0.0, 0.0, 0.0),
      (400, MODE_2W, 1.314, 0.55, 0.45, 0.0),
      (470, MODE_2W, 1.314, 0.0, 0.0, 0.0),
    ],
    total_steps=620, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_4w_push_standstill"] = _eval_scenario(
    env, policy, "flat_4w_push_standstill",
    [(0, MODE_4W, 1.305, 0.0, 0.0, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
    push_window=(60, 72, 140.0, 120.0),
  )
  results["flat_2w_push_standstill"] = _eval_scenario(
    env, policy, "flat_2w_push_standstill",
    [(0, MODE_2W, 1.314, 0.0, 0.0, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
    push_window=(60, 72, 130.0, 110.0),
  )

  # 1. Flat mode, turn, height & live switch matrix
  results["flat_4w_drive_turn"] = _eval_scenario(
    env, policy, "flat_4w_drive_turn",
    [(0, MODE_4W, 1.305, 0.60, 0.35, 0.0), (150, MODE_4W, 1.305, -0.45, -0.35, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_4w_lower_height"] = _eval_scenario(
    env, policy, "flat_4w_lower_height",
    [(0, MODE_4W, 1.305, 0.35, 0.0, 0.0), (80, MODE_4W, 1.20, 0.35, 0.0, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_2w_drive_turn"] = _eval_scenario(
    env, policy, "flat_2w_drive_turn",
    [(0, MODE_2W, 1.314, 0.65, 0.45, 0.0), (150, MODE_2W, 1.314, -0.50, -0.45, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_2w_lower_height"] = _eval_scenario(
    env, policy, "flat_2w_lower_height",
    [(0, MODE_2W, 1.314, 0.40, 0.0, 0.0), (80, MODE_2W, 1.03, 0.40, 0.0, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_1w_left_balance"] = _eval_scenario(
    env, policy, "flat_1w_left_balance",
    [(0, MODE_1W_L, 1.315, 0.0, 0.0, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_1w_right_balance"] = _eval_scenario(
    env, policy, "flat_1w_right_balance",
    [(0, MODE_1W_R, 1.315, 0.0, 0.0, 0.0)],
    total_steps=300, terrain_col=flat_col, terrain_level=args.level,
  )
  results["flat_switch_4w_2w_1w_4w"] = _eval_scenario(
    env, policy, "flat_switch_4w_2w_1w_4w",
    [
      (0, MODE_4W, 1.305, 0.40, 0.0, 0.0),
      (100, MODE_2W, 1.314, 0.40, 0.0, 0.0),
      (220, MODE_1W_L, 1.315, 0.0, 0.0, 0.0),
      (360, MODE_2W, 1.314, 0.0, 0.0, 0.0),
      (460, MODE_4W, 1.305, 0.30, 0.0, 0.0),
    ],
    total_steps=600, terrain_col=flat_col, terrain_level=args.level,
  )

  if not args.flat_only:
    # 2. Multi-terrain 4W & 2W + Cobblestones + Wave Crests + Slope Hill-Hold + Stairs
    for col, tname in (
      (1, "rough"),
      (6, "cobble"),
      (7, "wave"),
      (2, "slope_up"),
      (3, "slope_down"),
    ):
      results[f"{tname}_4w"] = _eval_scenario(
        env, policy, f"{tname}_4w",
        [(0, MODE_4W, 1.305, 0.55, 0.0, 0.0)],
        total_steps=400, terrain_col=col, terrain_level=args.level,
      )
      results[f"{tname}_2w"] = _eval_scenario(
        env, policy, f"{tname}_2w",
        [(0, MODE_2W, 1.314, 0.60, 0.0, 0.0)],
        total_steps=400, terrain_col=col, terrain_level=args.level,
      )
    results["slope_up_4w_hill_hold"] = _eval_scenario(
      env, policy, "slope_up_4w_hill_hold",
      [(0, MODE_4W, 1.305, 0.55, 0.0, 0.0), (150, MODE_4W, 1.305, 0.0, 0.0, 0.0)],
      total_steps=360, terrain_col=2, terrain_level=args.level,
    )
    results["slope_up_2w_hill_hold"] = _eval_scenario(
      env, policy, "slope_up_2w_hill_hold",
      [(0, MODE_2W, 1.314, 0.55, 0.0, 0.0), (150, MODE_2W, 1.314, 0.0, 0.0, 0.0)],
      total_steps=360, terrain_col=2, terrain_level=args.level,
    )
    results["stairs_up_2w"] = _eval_scenario(
      env, policy, "stairs_up_2w",
      [(0, MODE_2W, 1.26, 0.60, 0.0, 0.0)],
      total_steps=500, terrain_col=4, terrain_level=args.level,
    )
    results["stairs_up_2w_turn"] = _eval_scenario(
      env, policy, "stairs_up_2w_turn",
      [(0, MODE_2W, 1.26, 0.55, 0.25, 0.0), (200, MODE_2W, 1.26, 0.55, -0.25, 0.0)],
      total_steps=400, terrain_col=4, terrain_level=args.level,
    )
    results["stairs_up_2w_standstill"] = _eval_scenario(
      env, policy, "stairs_up_2w_standstill",
      [(0, MODE_2W, 1.26, 0.60, 0.0, 0.0), (150, MODE_2W, 1.26, 0.0, 0.0, 0.0)],
      total_steps=360, terrain_col=4, terrain_level=args.level,
    )
    results["stairs_down_2w"] = _eval_scenario(
      env, policy, "stairs_down_2w",
      [(0, MODE_2W, 1.26, 0.60, 0.0, 0.0)],
      total_steps=500, terrain_col=5, terrain_level=args.level,
    )

  avg_surv = 100.0 * sum(v["survival"] for v in results.values()) / max(len(results), 1)
  print(f"=== Overall avg survival ({len(results)} scenarios): {avg_surv:.1f}% ===", flush=True)

  if args.save_json:
    out_path = Path(args.save_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[INFO] Saved evaluation JSON to {out_path}", flush=True)

  env.close()


if __name__ == "__main__":
  main()
