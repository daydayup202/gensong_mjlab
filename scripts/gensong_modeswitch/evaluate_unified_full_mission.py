"""Evaluate full mission: 4W -> 2W lift -> 2W drive (ramp up/hold/ramp down) -> 4W lower -> 2W re-lift."""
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
from unified_stage1_warm import make_warm_cfg


def eval_mission(
  raw,
  env,
  policy,
  scenarios: list[tuple[str, float, float]],
  seed: int,
  num_envs: int,
) -> list[dict]:
  robot = raw.scene['robot']
  sensor = raw.scene['contact_forces']
  front = _contact_body_indices(sensor, ('left_wheel_2', 'right_wheel_2'))
  rear = _contact_body_indices(sensor, ('left_wheel_1', 'right_wheel_1'))
  bodies, _ = robot.find_bodies(('left_wheel_2', 'right_wheel_2'))
  ids = torch.arange(num_envs, device='cuda:0')
  mode = raw.command_manager.get_term('wheel_mode')
  vel = raw.command_manager.get_term('base_velocity')

  out = []
  with torch.no_grad():
    for name, vx_t, wz_t in scenarios:
      raw.seed(seed)
      obs, _ = env.reset()
      dead = torch.zeros(num_envs, dtype=torch.bool, device='cuda:0')
      mode.set_mode(ids, 0.0)
      mode.time_left[:] = 1e8
      vel.vel_command_b[:] = 0.0
      vel.is_standing_env[:] = False
      vel.time_left[:] = 1e8
      obs = env.get_observations()

      # Timeline (dt=0.02s, 50 steps/s):
      #   0..299   : 4W stationary (6s)
      #   300..599 : 2W lift & stabilize (6s)
      #   600..799 : ramp up to (vx_t, wz_t) (4s)
      #   800..1199: hold (vx_t, wz_t) (8s) -> measure tracking on 950..1199 (5s)
      #   1200..1399: ramp down to 0 (4s)
      #   1400..1499: 2W stationary hold (2s)
      #   1500..1799: lower back to 4W (6s) -> measure 4W return on 1700..1799 (2s)
      #   1800..2099: re-lift to 2W (6s) -> measure 2W re-lift on 2000..2099 (2s)
      drive_vx, drive_wz, drive_2w, drive_alive = [], [], [], []
      return_4w, return_v, return_w = [], [], []
      relift_2w, relift_v, relift_w = [], [], []
      lift1_ok = None

      for t in range(2100):
        if t == 300:
          mode.set_mode(ids, 1.0)
          mode.time_left[:] = 1e8
        elif t == 1500:
          mode.set_mode(ids, 0.0)
          mode.time_left[:] = 1e8
        elif t == 1800:
          mode.set_mode(ids, 1.0)
          mode.time_left[:] = 1e8

        if 600 <= t < 800:
          ramp = (t - 600) / 200.0
        elif 800 <= t < 1200:
          ramp = 1.0
        elif 1200 <= t < 1400:
          ramp = max(0.0, 1.0 - (t - 1200) / 200.0)
        else:
          ramp = 0.0

        vel.vel_command_b[:] = 0.0
        vel.vel_command_b[:, 0] = vx_t * ramp
        vel.vel_command_b[:, 2] = wz_t * ramp
        vel.is_standing_env[:] = False
        vel.time_left[:] = 1e8
        if t in (300, 1500, 1800):
          obs = env.get_observations()

        obs, _, done, _ = env.step(policy(obs))
        dead |= done.bool()

        contacts = torch.linalg.vector_norm(sensor.data.force, dim=-1) > 1.0
        rear_both = contacts[:, rear].all(dim=1)
        front_both = contacts[:, front].all(dim=1)
        h_min = robot.data.body_link_pos_w[:, bodies, 2].min(dim=1).values
        is_2w = rear_both & (h_min > 0.105)
        is_4w = rear_both & front_both

        if t == 599:
          lift1_ok = (~dead) & is_2w
        if 950 <= t < 1200:
          drive_vx.append(robot.data.root_link_lin_vel_b[:, 0].clone())
          drive_wz.append(robot.data.root_link_ang_vel_b[:, 2].clone())
          drive_2w.append(is_2w.clone())
          drive_alive.append((~dead).clone())
        if 1700 <= t < 1800:
          return_4w.append(is_4w.clone())
          return_v.append(torch.linalg.vector_norm(robot.data.root_link_lin_vel_b[:, :2], dim=1))
          return_w.append(robot.data.root_link_ang_vel_b[:, 2].abs())
        if 2000 <= t < 2100:
          relift_2w.append(is_2w.clone())
          relift_v.append(torch.linalg.vector_norm(robot.data.root_link_lin_vel_b[:, :2], dim=1))
          relift_w.append(robot.data.root_link_ang_vel_b[:, 2].abs())

      mask = torch.stack(drive_alive) & lift1_ok.unsqueeze(0)
      denom = mask.sum().clamp_min(1)
      dvx = torch.stack(drive_vx)
      dwz = torch.stack(drive_wz)
      d2w = torch.stack(drive_2w)

      ret_frac = torch.stack(return_4w).float().mean(0)
      ret_v = torch.stack(return_v).mean(0)
      ret_w = torch.stack(return_w).mean(0)
      ret_ok = (ret_frac > 0.8) & (ret_v < 0.1) & (ret_w < 0.1) & (~dead)

      rel_frac = torch.stack(relift_2w).float().mean(0)
      rel_v = torch.stack(relift_v).mean(0)
      rel_w = torch.stack(relift_w).mean(0)
      rel_ok = (rel_frac > 0.8) & (rel_v < 0.1) & (rel_w < 0.1) & (~dead)

      full_ok = lift1_ok & ret_ok & rel_ok & (d2w.float().mean(0) > 0.9)
      entry = {
        'scenario': name,
        'vx_target': vx_t,
        'wz_target': wz_t,
        'lift1_count': int(lift1_ok.sum()),
        'drive_survived': int((lift1_ok & drive_alive[-1]).sum()),
        'drive_vx': round(float((dvx * mask).sum() / denom), 4),
        'drive_wz': round(float((dwz * mask).sum() / denom), 4),
        'drive_err_vx': round(float(((dvx - vx_t).abs() * mask).sum() / denom), 4),
        'drive_err_wz': round(float(((dwz - wz_t).abs() * mask).sum() / denom), 4),
        'drive_2w_frac': round(float((d2w & mask).sum() / denom), 4),
        'return_4w_pass': int(ret_ok.sum()),
        'relift_2w_pass': int(rel_ok.sum()),
        'full_mission_pass': int(full_ok.sum()),
        'final_survived': int((~dead).sum()),
      }
      out.append(entry)
      print(
        f"[MISSION] {name:14s}: lift1={entry['lift1_count']:2d}/32 "
        f"vx={entry['drive_vx']:+.3f}(tgt {vx_t:+.2f}) wz={entry['drive_wz']:+.3f}(tgt {wz_t:+.2f}) "
        f"2w={entry['drive_2w_frac']:.3f} ret4w={entry['return_4w_pass']:2d}/32 "
        f"relift={entry['relift_2w_pass']:2d}/32 full={entry['full_mission_pass']:2d}/32",
        flush=True,
      )
  return out


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('checkpoint')
  parser.add_argument('output')
  parser.add_argument('--seed', type=int, default=5001)
  parser.add_argument('--num-envs', type=int, default=32)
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

  scenarios = [
    ('fwd_0.3', 0.3, 0.0),
    ('bwd_0.3', -0.3, 0.0),
    ('turn_L_0.3', 0.0, 0.3),
    ('turn_R_0.3', 0.0, -0.3),
    ('combo_fwd_L', 0.25, 0.25),
    ('fwd_0.5', 0.5, 0.0),
    ('bwd_0.5', -0.5, 0.0),
    ('turn_L_0.5', 0.0, 0.5),
    ('turn_R_0.5', 0.0, -0.5),
  ]
  results = eval_mission(raw, env, policy, scenarios, args.seed, args.num_envs)
  Path(args.output).parent.mkdir(parents=True, exist_ok=True)
  Path(args.output).write_text(json.dumps({'checkpoint': args.checkpoint, 'seed': args.seed, 'scenarios': results}, indent=2) + '\n')
  env.close()


if __name__ == '__main__':
  main()
