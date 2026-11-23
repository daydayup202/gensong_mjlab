"""Screen all saved v14 checkpoints on switching + symmetric 4W/2W driving and select the best."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run_cmd(cmd: list[str]) -> None:
  subprocess.run(cmd, check=True)


def score_checkpoint(s: dict) -> tuple:
  sw_total = s['switch_dv0_full'] + s['switch_dv025_full']
  min_p1 = min(s['switch_dv0_p1'], s['switch_dv025_p1'])
  m_pass = s['mission_total_pass']
  m_possible = s['mission_total_possible']
  sym_err = s['mean_leg_mirror_mae'] + 0.8 * s['mean_hip_yaw_mae'] + s['mean_wheel_mirror_err']
  track_err = s['mean_err_vx'] + s['mean_err_wz'] + 0.5 * (s['turn_asym_4w'] + s['turn_asym_2w'])
  excellent_switch = int(sw_total >= 60 and min_p1 >= 30)
  excellent_mission = int(m_pass >= int(0.92 * m_possible))
  good_sym = int(s['mean_leg_mirror_mae'] <= 0.08 and s['mean_hip_yaw_mae'] <= 0.10)
  return (excellent_switch, excellent_mission, good_sym, sw_total + m_pass, -(track_err + 1.5 * sym_err))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('run_dir')
  parser.add_argument('--seed', type=int, default=3001)
  parser.add_argument('--speed', type=float, default=0.4)
  args = parser.parse_args()

  run_dir = Path(args.run_dir)
  screen_dir = run_dir / 'screen'
  screen_dir.mkdir(parents=True, exist_ok=True)
  py = sys.executable

  ckpts = sorted(
    [p for p in run_dir.glob('model_*.pt') if int(p.stem.split('_')[-1]) > 0],
    key=lambda p: int(p.stem.split('_')[-1]),
  )
  if not ckpts:
    raise RuntimeError(f'No model_*.pt checkpoints found in {run_dir}')

  results = []
  for ckpt in ckpts:
    tag = ckpt.stem
    sw0 = screen_dir / f'{tag}_switch_dv0.json'
    sw25 = screen_dir / f'{tag}_switch_dv025.json'
    m42 = screen_dir / f'{tag}_4w2w.json'

    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_push_v1.py', str(ckpt), str(sw0), '--warm-reference', '--seed', str(args.seed), '--num-envs', '32', '--push-dv', '0'])
    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_push_v1.py', str(ckpt), str(sw25), '--warm-reference', '--seed', str(args.seed), '--num-envs', '32', '--push-dv', '0.25'])
    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_symmetric_4w2w.py', str(ckpt), str(m42), '--seed', '5001', '--num-envs', '32', '--speed', str(args.speed)])

    d_sw0 = json.loads(sw0.read_text())
    d_sw25 = json.loads(sw25.read_text())
    d_m42 = json.loads(m42.read_text())
    ms = d_m42['summary']

    entry = {
      'checkpoint': str(ckpt),
      'iteration': int(tag.split('_')[-1]),
      'switch_dv0_full': d_sw0['full_cycles_pass_count'],
      'switch_dv0_p1': d_sw0['phases'][1]['phase_pass_count'],
      'switch_dv025_full': d_sw25['full_cycles_pass_count'],
      'switch_dv025_p1': d_sw25['phases'][1]['phase_pass_count'],
      'mission_total_pass': ms['total_pass'],
      'mission_total_possible': ms['total_possible'],
      'mean_err_vx': ms['mean_err_vx'],
      'mean_err_wz': ms['mean_err_wz'],
      'mean_leg_mirror_mae': ms['mean_leg_mirror_mae'],
      'mean_hip_yaw_mae': ms['mean_hip_yaw_mae'],
      'mean_wheel_mirror_err': ms['mean_wheel_mirror_err'],
      'turn_asym_4w': ms['turn_asym_4w'],
      'turn_asym_2w': ms['turn_asym_2w'],
    }
    entry['score'] = list(score_checkpoint(entry))
    results.append(entry)
    print(
      f"[SCREEN] {tag}: dv0={entry['switch_dv0_full']}/32 dv025={entry['switch_dv025_full']}/32 "
      f"4w2w={entry['mission_total_pass']}/{entry['mission_total_possible']} "
      f"err_v={entry['mean_err_vx']:.3f} err_w={entry['mean_err_wz']:.3f} "
      f"leg_mir={entry['mean_leg_mirror_mae']:.3f} hip_yaw={entry['mean_hip_yaw_mae']:.3f} "
      f"turn_asym=(4W:{entry['turn_asym_4w']:.3f},2W:{entry['turn_asym_2w']:.3f})",
      flush=True,
    )

  best = max(results, key=lambda r: tuple(r['score']))
  out = {'seed': args.seed, 'speed': args.speed, 'best_checkpoint': best['checkpoint'], 'checkpoints': results}
  (run_dir / 'checkpoint_screening.json').write_text(json.dumps(out, indent=2) + '\n')
  print('BEST_CHECKPOINT=' + best['checkpoint'], flush=True)


if __name__ == '__main__':
  main()
