"""Evaluate symmetric 4W + 2W driving, turning, leg symmetry, and mode switching."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.tasks.gensong_easywheel.mdp.rewards import _contact_body_indices
from mjlab.utils.lab_api.math import quat_apply_inverse
from unified_stage1_reference_v3 import JOINTS
from unified_stage1_warm import make_warm_cfg


def _symmetry_metrics(robot, leg_ids: list[int], wheel_body_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  q = robot.data.joint_pos[:, leg_ids]
  leg_mirror_mae = (q[:, :5] + q[:, 5:]).abs().mean(dim=1)
  hip_roll_mae = q[:, (0, 5)].abs().mean(dim=1)
  hip_yaw_mae = q[:, (1, 6)].abs().mean(dim=1)
  pos_w = robot.data.body_link_pos_w[:, wheel_body_ids, :]
  root_pos = robot.data.root_link_pos_w[:, None, :]
  root_quat = robot.data.root_link_quat_w[:, None, :].expand(-1, 4, -1)
  rel_b = quat_apply_inverse(root_quat, pos_w - root_pos)
  rear_err = (
    (rel_b[:, 0, 0] - rel_b[:, 1, 0]).abs()
    + (rel_b[:, 0, 1] + rel_b[:, 1, 1]).abs()
    + (rel_b[:, 0, 2] - rel_b[:, 1, 2]).abs()
  )
  front_err = (
    (rel_b[:, 2, 0] - rel_b[:, 3, 0]).abs()
    + (rel_b[:, 2, 1] + rel_b[:, 3, 1]).abs()
    + (rel_b[:, 2, 2] - rel_b[:, 3, 2]).abs()
  )
  wheel_err = 0.5 * (rear_err + front_err)
  return leg_mirror_mae, hip_roll_mae, hip_yaw_mae, wheel_err


def eval_4w2w_suite(
  raw,
  env,
  policy,
  seed: int,
  num_envs: int,
  speed: float = 0.4,
) -> dict:
  robot = raw.scene['robot']
  sensor = raw.scene['contact_forces']
  front = _contact_body_indices(sensor, ('left_wheel_2', 'right_wheel_2'))
  rear = _contact_body_indices(sensor, ('left_wheel_1', 'right_wheel_1'))
  front_bodies, _ = robot.find_bodies(('left_wheel_2', 'right_wheel_2'))
  wheel_bodies, _ = robot.find_bodies(('left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'), preserve_order=True)
  leg_ids, _ = robot.find_joints(JOINTS, preserve_order=True)

  ids = torch.arange(num_envs, device='cuda:0')
  mode = raw.command_manager.get_term('wheel_mode')
  vel = raw.command_manager.get_term('base_velocity')

  scenarios = [
    ('4w_fwd', 0.0, speed, 0.0),
    ('4w_bwd', 0.0, -speed, 0.0),
    ('4w_turn_L', 0.0, 0.0, speed),
    ('4w_turn_R', 0.0, 0.0, -speed),
    ('2w_fwd', 1.0, speed, 0.0),
    ('2w_bwd', 1.0, -speed, 0.0),
    ('2w_turn_L', 1.0, 0.0, speed),
    ('2w_turn_R', 1.0, 0.0, -speed),
    ('2w_combo', 1.0, 0.30, 0.30),
  ]

  results = []
  with torch.no_grad():
    for name, drive_mode, vx_t, wz_t in scenarios:
      raw.seed(seed)
      obs, _ = env.reset()
      dead = torch.zeros(num_envs, dtype=torch.bool, device='cuda:0')
      mode.set_mode(ids, 0.0)
      mode.time_left[:] = 1e8
      vel.vel_command_b[:] = 0.0
      vel.is_standing_env[:] = False
      vel.time_left[:] = 1e8
      obs = env.get_observations()

      drive_vx, drive_wz, drive_mode_ok, drive_alive = [], [], [], []
      sym_leg, sym_roll, sym_yaw, sym_wheel = [], [], [], []

      if drive_mode < 0.5:
        # 4W driving mission:
        #   0..149   : 4W stand (3s)
        #   150..299 : ramp up (3s)
        #   300..599 : hold (6s) -> measure on 400..599 (4s)
        #   600..749 : ramp down (3s)
        #   750..849 : 4W hold (2s)
        #   850..1149: lift to 2W (6s) -> measure post-drive lift on 1050..1149 (2s)
        post_ok_steps, post_v, post_w = [], [], []
        for t in range(1150):
          if t == 850:
            mode.set_mode(ids, 1.0)
            mode.time_left[:] = 1e8
            obs = env.get_observations()
          if 150 <= t < 300:
            ramp = (t - 150) / 150.0
          elif 300 <= t < 600:
            ramp = 1.0
          elif 600 <= t < 750:
            ramp = max(0.0, 1.0 - (t - 600) / 150.0)
          else:
            ramp = 0.0

          vel.vel_command_b[:] = 0.0
          vel.vel_command_b[:, 0] = vx_t * ramp
          vel.vel_command_b[:, 2] = wz_t * ramp
          vel.is_standing_env[:] = False
          vel.time_left[:] = 1e8

          obs, _, done, _ = env.step(policy(obs))
          dead |= done.bool()

          contacts = torch.linalg.vector_norm(sensor.data.force, dim=-1) > 1.0
          rear_both = contacts[:, rear].all(dim=1)
          front_both = contacts[:, front].all(dim=1)
          h_min = robot.data.body_link_pos_w[:, front_bodies, 2].min(dim=1).values
          is_4w = rear_both & front_both
          is_2w = rear_both & (h_min > 0.105)

          if 400 <= t < 600:
            drive_vx.append(robot.data.root_link_lin_vel_b[:, 0].clone())
            drive_wz.append(robot.data.root_link_ang_vel_b[:, 2].clone())
            drive_mode_ok.append(is_4w.clone())
            drive_alive.append((~dead).clone())
            lm, hr, hy, we = _symmetry_metrics(robot, leg_ids, wheel_bodies)
            sym_leg.append(lm)
            sym_roll.append(hr)
            sym_yaw.append(hy)
            sym_wheel.append(we)
          if 1050 <= t < 1150:
            post_ok_steps.append(is_2w.clone())
            post_v.append(torch.linalg.vector_norm(robot.data.root_link_lin_vel_b[:, :2], dim=1))
            post_w.append(robot.data.root_link_ang_vel_b[:, 2].abs())

        mask = torch.stack(drive_alive)
        denom = mask.sum().clamp_min(1)
        dvx, dwz, dmode = torch.stack(drive_vx), torch.stack(drive_wz), torch.stack(drive_mode_ok)
        post_ok = (
          (torch.stack(post_ok_steps).float().mean(0) > 0.8)
          & (torch.stack(post_v).mean(0) < 0.12)
          & (torch.stack(post_w).mean(0) < 0.12)
          & (~dead)
        )
        mode_pass = (dmode.float().mean(0) > 0.85) & (~dead)
        full_ok = mode_pass & post_ok
        pre_ok_count = int((~dead).sum())
        post_switch_count = int(post_ok.sum())
      else:
        # 2W driving mission:
        #   0..199   : 4W stand (4s)
        #   200..499 : lift to 2W (6s) -> check lift1 at 499
        #   500..649 : ramp up (3s)
        #   650..949 : hold (6s) -> measure on 750..949 (4s)
        #   950..1099: ramp down (3s)
        #   1100..1199: 2W hold (2s)
        #   1200..1499: lower to 4W (6s) -> check return_4w on 1400..1499
        #   1500..1799: re-lift to 2W (6s) -> check relift_2w on 1700..1799
        ret_4w, ret_v, ret_w = [], [], []
        rel_2w, rel_v, rel_w = [], [], []
        lift1_ok = None
        for t in range(1800):
          if t == 200:
            mode.set_mode(ids, 1.0)
            mode.time_left[:] = 1e8
            obs = env.get_observations()
          elif t == 1200:
            mode.set_mode(ids, 0.0)
            mode.time_left[:] = 1e8
            obs = env.get_observations()
          elif t == 1500:
            mode.set_mode(ids, 1.0)
            mode.time_left[:] = 1e8
            obs = env.get_observations()

          if 500 <= t < 650:
            ramp = (t - 500) / 150.0
          elif 650 <= t < 950:
            ramp = 1.0
          elif 950 <= t < 1100:
            ramp = max(0.0, 1.0 - (t - 950) / 150.0)
          else:
            ramp = 0.0

          vel.vel_command_b[:] = 0.0
          vel.vel_command_b[:, 0] = vx_t * ramp
          vel.vel_command_b[:, 2] = wz_t * ramp
          vel.is_standing_env[:] = False
          vel.time_left[:] = 1e8

          obs, _, done, _ = env.step(policy(obs))
          dead |= done.bool()

          contacts = torch.linalg.vector_norm(sensor.data.force, dim=-1) > 1.0
          rear_both = contacts[:, rear].all(dim=1)
          front_both = contacts[:, front].all(dim=1)
          h_min = robot.data.body_link_pos_w[:, front_bodies, 2].min(dim=1).values
          is_4w = rear_both & front_both
          is_2w = rear_both & (h_min > 0.105)

          if t == 499:
            lift1_ok = (~dead) & is_2w
          if 750 <= t < 950:
            drive_vx.append(robot.data.root_link_lin_vel_b[:, 0].clone())
            drive_wz.append(robot.data.root_link_ang_vel_b[:, 2].clone())
            drive_mode_ok.append(is_2w.clone())
            drive_alive.append((~dead).clone())
            lm, hr, hy, we = _symmetry_metrics(robot, leg_ids, wheel_bodies)
            sym_leg.append(lm)
            sym_roll.append(hr)
            sym_yaw.append(hy)
            sym_wheel.append(we)
          if 1400 <= t < 1500:
            ret_4w.append(is_4w.clone())
            ret_v.append(torch.linalg.vector_norm(robot.data.root_link_lin_vel_b[:, :2], dim=1))
            ret_w.append(robot.data.root_link_ang_vel_b[:, 2].abs())
          if 1700 <= t < 1800:
            rel_2w.append(is_2w.clone())
            rel_v.append(torch.linalg.vector_norm(robot.data.root_link_lin_vel_b[:, :2], dim=1))
            rel_w.append(robot.data.root_link_ang_vel_b[:, 2].abs())

        mask = torch.stack(drive_alive) & lift1_ok.unsqueeze(0)
        denom = mask.sum().clamp_min(1)
        dvx, dwz, dmode = torch.stack(drive_vx), torch.stack(drive_wz), torch.stack(drive_mode_ok)
        ret_ok = (
          (torch.stack(ret_4w).float().mean(0) > 0.8)
          & (torch.stack(ret_v).mean(0) < 0.12)
          & (torch.stack(ret_w).mean(0) < 0.12)
          & (~dead)
        )
        rel_ok = (
          (torch.stack(rel_2w).float().mean(0) > 0.8)
          & (torch.stack(rel_v).mean(0) < 0.12)
          & (torch.stack(rel_w).mean(0) < 0.12)
          & (~dead)
        )
        full_ok = lift1_ok & (dmode.float().mean(0) > 0.9) & ret_ok & rel_ok
        pre_ok_count = int(lift1_ok.sum())
        post_switch_count = int((ret_ok & rel_ok).sum())

      lm_t = torch.stack(sym_leg)
      hr_t = torch.stack(sym_roll)
      hy_t = torch.stack(sym_yaw)
      we_t = torch.stack(sym_wheel)

      entry = {
        'scenario': name,
        'mode': '2W' if drive_mode > 0.5 else '4W',
        'vx_target': vx_t,
        'wz_target': wz_t,
        'pre_ok': pre_ok_count,
        'post_switch_ok': post_switch_count,
        'full_pass': int(full_ok.sum()),
        'num_envs': num_envs,
        'drive_vx': round(float((dvx * mask).sum() / denom), 4),
        'drive_wz': round(float((dwz * mask).sum() / denom), 4),
        'err_vx': round(float(((dvx - vx_t).abs() * mask).sum() / denom), 4),
        'err_wz': round(float(((dwz - wz_t).abs() * mask).sum() / denom), 4),
        'mode_frac': round(float((dmode & mask).sum() / denom), 4),
        'leg_mirror_mae': round(float((lm_t * mask).sum() / denom), 4),
        'hip_roll_mae': round(float((hr_t * mask).sum() / denom), 4),
        'hip_yaw_mae': round(float((hy_t * mask).sum() / denom), 4),
        'wheel_mirror_err': round(float((we_t * mask).sum() / denom), 4),
      }
      results.append(entry)
      print(
        f"[4W2W] {name:10s}: pass={entry['full_pass']:2d}/{num_envs} "
        f"vx={entry['drive_vx']:+.3f}({vx_t:+.2f}) wz={entry['drive_wz']:+.3f}({wz_t:+.2f}) "
        f"mode={entry['mode_frac']:.3f} leg_mir={entry['leg_mirror_mae']:.3f} "
        f"hip_yaw={entry['hip_yaw_mae']:.3f} whl_mir={entry['wheel_mirror_err']:.3f}",
        flush=True,
      )

  by_name = {r['scenario']: r for r in results}
  summary = {
    'total_pass': sum(r['full_pass'] for r in results),
    'total_possible': len(results) * num_envs,
    'mean_err_vx': round(sum(r['err_vx'] for r in results) / len(results), 4),
    'mean_err_wz': round(sum(r['err_wz'] for r in results) / len(results), 4),
    'mean_leg_mirror_mae': round(sum(r['leg_mirror_mae'] for r in results) / len(results), 4),
    'mean_hip_yaw_mae': round(sum(r['hip_yaw_mae'] for r in results) / len(results), 4),
    'mean_wheel_mirror_err': round(sum(r['wheel_mirror_err'] for r in results) / len(results), 4),
    'turn_asym_4w': round(abs(by_name['4w_turn_L']['drive_wz'] + by_name['4w_turn_R']['drive_wz']), 4),
    'turn_asym_2w': round(abs(by_name['2w_turn_L']['drive_wz'] + by_name['2w_turn_R']['drive_wz']), 4),
  }
  return {'summary': summary, 'scenarios': results}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('checkpoint')
  parser.add_argument('output')
  parser.add_argument('--seed', type=int, default=5001)
  parser.add_argument('--num-envs', type=int, default=32)
  parser.add_argument('--speed', type=float, default=0.4)
  args = parser.parse_args()

  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  cfg = make_warm_cfg(play=True)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  cfg.commands['wheel_mode'].resampling_time_range = (1e8, 1e8)
  cfg.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  agent = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device='cuda:0')
  runner.load(args.checkpoint, load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  policy = runner.get_inference_policy(device='cuda:0')

  report = eval_4w2w_suite(raw, env, policy, seed=args.seed, num_envs=args.num_envs, speed=args.speed)
  report['checkpoint'] = args.checkpoint
  report['seed'] = args.seed
  report['speed'] = args.speed
  Path(args.output).parent.mkdir(parents=True, exist_ok=True)
  Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
  print(f"[SUMMARY] {json.dumps(report['summary'])}", flush=True)
  env.close()


if __name__ == '__main__':
  main()
