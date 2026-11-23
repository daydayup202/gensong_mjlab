"""Screen v15 checkpoints on switching, 9-scenario 4W+2W driving/braking, AND 12-segment sequential leg-spacing/symmetry/stability."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import subprocess
import sys

import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from unified_stage1_reference_v3 import JOINTS
from unified_stage1_warm import make_warm_cfg

NOMINAL_W1 = 0.355


def eval_sequential_12seg(ckpt: Path, speed: float = 0.4, seed: int = 5001) -> dict:
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  cfg = make_warm_cfg(play=True)
  cfg.scene.num_envs = 1
  cfg.seed = seed
  cfg.commands['wheel_mode'].resampling_time_range = (1e8, 1e8)
  cfg.commands['base_velocity'].resampling_time_range = (1e8, 1e8)
  agent = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device='cuda:0')
  runner.load(str(ckpt), load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  policy = runner.get_inference_policy(device='cuda:0')

  robot = raw.scene['robot']
  leg_ids, _ = robot.find_joints(JOINTS, preserve_order=True)
  w_ids, _ = robot.find_bodies(['left_wheel_1', 'right_wheel_1', 'left_wheel_2', 'right_wheel_2'], preserve_order=True)
  mode = raw.command_manager.get_term('wheel_mode')
  vel = raw.command_manager.get_term('base_velocity')
  ids = torch.arange(1, device='cuda:0')

  v = speed
  segments = [
    ('4W_stand', 0.0, 80, 0.0, 0.0, 1),
    ('4W_fwd', 0.0, 180, v, 0.0, 60),
    ('4W_bwd', 0.0, 200, -v, 0.0, 80),
    ('4W_turnL', 0.0, 180, 0.0, v, 60),
    ('4W_turnR', 0.0, 200, 0.0, -v, 80),
    ('Lift', 1.0, 200, 0.0, 0.0, 50),
    ('2W_fwd', 1.0, 180, v, 0.0, 60),
    ('2W_bwd', 1.0, 200, -v, 0.0, 80),
    ('2W_turnL', 1.0, 180, 0.0, v, 60),
    ('2W_turnR', 1.0, 200, 0.0, -v, 80),
    ('2W_brake', 1.0, 120, 0.0, 0.0, 60),
    ('Lower', 0.0, 150, 0.0, 0.0, 1),
  ]

  env.reset()
  mode.set_mode(ids, 0.0)
  mode.time_left[:] = 1e8
  vel.vel_command_b[:] = 0.0
  vel.is_standing_env[:] = False
  vel.time_left[:] = 1e8
  obs = env.get_observations()

  cur_vx, cur_wz = 0.0, 0.0
  fell = False
  per_seg = {}
  with torch.no_grad():
    for label, m_tgt, steps, vx_tgt, wz_tgt, ramp in segments:
      svx, swz = cur_vx, cur_wz
      mode.set_mode(ids, 0.0 if label == 'Lift' else m_tgt)
      mode.time_left[:] = 1e8
      obs = env.get_observations()
      Q, W1, W2, ANG, VX, WZ, FZ = [], [], [], [], [], [], []
      for s in range(steps):
        if label == 'Lift' and s == 60:
          mode.set_mode(ids, 1.0)
          mode.time_left[:] = 1e8
          obs = env.get_observations()
        a = min(1.0, (s + 1) / max(1, ramp))
        cur_vx = svx + (vx_tgt - svx) * a
        cur_wz = swz + (wz_tgt - swz) * a
        vel.vel_command_b[:] = 0.0
        vel.vel_command_b[:, 0] = cur_vx
        vel.vel_command_b[:, 2] = cur_wz
        vel.is_standing_env[:] = False
        vel.time_left[:] = 1e8
        obs, _, dones, _ = env.step(policy(obs))
        if bool(dones[0].item()) or float(robot.data.projected_gravity_b[0, 2]) > -0.5:
          fell = True
        if s >= steps // 2:
          Q.append(robot.data.joint_pos[0, leg_ids].cpu())
          pw = robot.data.body_link_pos_w[0, w_ids]
          rp = robot.data.root_link_pos_w[0]
          rq = robot.data.root_link_quat_w[0:1].expand(4, -1)
          rel = quat_apply_inverse(rq, pw - rp)
          W1.append(float(rel[0, 1] - rel[1, 1]))
          W2.append(float(rel[2, 1] - rel[3, 1]))
          ANG.append(float(robot.data.root_link_ang_vel_b[0, :2].norm()))
          VX.append(float(robot.data.root_link_lin_vel_b[0, 0]))
          WZ.append(float(robot.data.root_link_ang_vel_b[0, 2]))
          FZ.append(float(pw[2:4, 2].min()))
      Qt = torch.stack(Q)
      qasym = (Qt[:, :5] + Qt[:, 5:]).abs().mean(0)
      per_seg[label] = {
        'w1_span': sum(W1) / len(W1),
        'w2_span': sum(W2) / len(W2),
        'hip_roll': float(Qt[:, (0, 5)].abs().mean()),
        'hip_yaw': float(Qt[:, (1, 6)].abs().mean()),
        'asym_max': float(qasym.max()),
        'ang_xy': sum(ANG) / len(ANG),
        'vx': sum(VX) / len(VX),
        'wz': sum(WZ) / len(WZ),
        'fz': sum(FZ) / len(FZ),
        'vx_err': abs(sum(VX) / len(VX) - vx_tgt),
        'wz_err': abs(sum(WZ) / len(WZ) - wz_tgt),
      }
  env.close()

  w1s = [d['w1_span'] for d in per_seg.values()]
  return {
    'fell': fell,
    'min_w1_span': min(w1s),
    'max_w1_span': max(w1s),
    'max_w1_dev': max(abs(x - NOMINAL_W1) for x in w1s),
    'max_hip_roll': max(d['hip_roll'] for d in per_seg.values()),
    'max_hip_yaw': max(d['hip_yaw'] for d in per_seg.values()),
    'max_asym': max(d['asym_max'] for d in per_seg.values()),
    'max_ang_xy': max(d['ang_xy'] for d in per_seg.values()),
    'mean_vel_err': sum(d['vx_err'] + d['wz_err'] for d in per_seg.values()) / len(per_seg),
    'per_seg': per_seg,
  }


def run_json_cmd(cmd: list[str], out_path: Path) -> dict:
  subprocess.run(cmd, check=True)
  return json.loads(out_path.read_text())


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('run_dir')
  parser.add_argument('--speed', type=float, default=0.4)
  parser.add_argument('--num-envs', type=int, default=32)
  args = parser.parse_args()

  run_dir = Path(args.run_dir).resolve()
  screen_dir = run_dir / 'screening_v15'
  screen_dir.mkdir(parents=True, exist_ok=True)
  py = sys.executable

  ckpts = sorted(
    [p for p in run_dir.glob('model_*.pt') if int(re.search(r'model_(\d+)\.pt', p.name).group(1)) >= 500],
    key=lambda p: int(re.search(r'model_(\d+)\.pt', p.name).group(1)),
  )
  results = []
  for ckpt in ckpts:
    tag = ckpt.stem
    print(f'\n=== Screening {tag} ===', flush=True)
    sw0_p = screen_dir / f'{tag}_sw0.json'
    sw25_p = screen_dir / f'{tag}_sw25.json'
    drv_p = screen_dir / f'{tag}_drv.json'

    sw0 = json.loads(sw0_p.read_text()) if sw0_p.exists() else run_json_cmd(
      [py, 'scripts/gensong_modeswitch/evaluate_unified_push_v1.py', str(ckpt), str(sw0_p), '--warm-reference', '--num-envs', '32', '--seed', '3001', '--push-dv', '0'],
      sw0_p,
    )
    sw25 = json.loads(sw25_p.read_text()) if sw25_p.exists() else run_json_cmd(
      [py, 'scripts/gensong_modeswitch/evaluate_unified_push_v1.py', str(ckpt), str(sw25_p), '--warm-reference', '--num-envs', '32', '--seed', '3001', '--push-dv', '0.25'],
      sw25_p,
    )
    drv = json.loads(drv_p.read_text()) if drv_p.exists() else run_json_cmd(
      [py, 'scripts/gensong_modeswitch/evaluate_unified_symmetric_4w2w.py', str(ckpt), str(drv_p), '--num-envs', str(args.num_envs), '--seed', '5001', '--speed', str(args.speed)],
      drv_p,
    )
    seq = eval_sequential_12seg(ckpt, speed=args.speed, seed=5001)

    sw0_ok = int(sw0['full_cycles_pass_count'])
    sw25_ok = int(sw25['full_cycles_pass_count'])
    ms = drv['summary']
    drv_ok = int(ms['total_pass'])
    drv_tot = int(ms['total_possible'])
    sc = {s['scenario']: s for s in drv['scenarios']}
    s4w_min_mode = min(float(sc[k]['mode_frac']) for k in ('4w_fwd', '4w_bwd', '4w_turn_L', '4w_turn_R'))
    s2w_fwd_ok = int(sc['2w_fwd']['full_pass'])

    # Composite score heavily rewarding: 100% switching, 100% driving+braking, narrow spacing, symmetry, stability!
    score = (
      1.5 * (sw0_ok / 32.0)
      + 1.5 * (sw25_ok / 32.0)
      + 4.0 * (drv_ok / max(1, drv_tot))
      + 1.5 * (0.0 if seq['fell'] else 1.0)
      + 1.0 * s4w_min_mode
      - 8.0 * seq['max_w1_dev']
      - 5.0 * seq['max_asym']
      - 5.0 * seq['max_hip_yaw']
      - 4.0 * seq['max_hip_roll']
      - 2.0 * seq['max_ang_xy']
      - 2.0 * seq['mean_vel_err']
    )
    row = {
      'checkpoint': str(ckpt),
      'tag': tag,
      'score': score,
      'sw0_ok': sw0_ok,
      'sw25_ok': sw25_ok,
      'drv_ok': drv_ok,
      'drv_tot': drv_tot,
      's2w_fwd_ok': s2w_fwd_ok,
      's4w_min_mode': s4w_min_mode,
      'turn_asym_4w': ms['turn_asym_4w'],
      'turn_asym_2w': ms['turn_asym_2w'],
      'mean_leg_mirror_mae': ms['mean_leg_mirror_mae'],
      'mean_hip_yaw_mae': ms['mean_hip_yaw_mae'],
      'mean_wheel_mirror_err': ms['mean_wheel_mirror_err'],
      'seq_fell': seq['fell'],
      'seq_w1_range': [round(seq['min_w1_span'], 3), round(seq['max_w1_span'], 3)],
      'seq_max_w1_dev': round(seq['max_w1_dev'], 3),
      'seq_max_roll': round(seq['max_hip_roll'], 3),
      'seq_max_yaw': round(seq['max_hip_yaw'], 3),
      'seq_max_asym': round(seq['max_asym'], 3),
      'seq_max_ang_xy': round(seq['max_ang_xy'], 3),
      'seq_mean_vel_err': round(seq['mean_vel_err'], 3),
      'seq': seq,
    }
    results.append(row)
    print(
      f'[{tag}] score={score:.3f} | sw0={sw0_ok}/32 sw25={sw25_ok}/32 | drv={drv_ok}/{drv_tot} (2w_fwd={s2w_fwd_ok}/{args.num_envs}) '
      f'| 4w_min_mode={s4w_min_mode:.2f} | seq_fell={seq["fell"]} w1={row["seq_w1_range"]} '
      f'roll={row["seq_max_roll"]} yaw={row["seq_max_yaw"]} asym={row["seq_max_asym"]} angxy={row["seq_max_ang_xy"]}',
      flush=True,
    )

  results.sort(key=lambda r: r['score'], reverse=True)
  summary = {'best': results[0]['checkpoint'], 'ranked': results}
  (run_dir / 'checkpoint_screening_v15.json').write_text(json.dumps(summary, indent=2))
  print(f'\nBEST_CHECKPOINT={results[0]["checkpoint"]}', flush=True)


if __name__ == '__main__':
  main()
