"""Screen all saved v13 checkpoints across switching + full ±0.3/±0.5 mission."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run_cmd(cmd: list[str]) -> None:
  subprocess.run(cmd, check=True)


def score_entry(entry: dict) -> tuple:
  sw_total = entry['switch_dv0_full'] + entry['switch_dv025_full']
  mission_total = entry['mission_full_sum']  # out of 9 * 32 = 288
  bwd05 = entry['bwd_0p5_full']
  all_perfect = int(sw_total == 64 and mission_total >= 282 and bwd05 >= 30)
  sw_good = int(sw_total >= 62)
  return (all_perfect, sw_good, mission_total + 2 * sw_total, -entry['mean_track_err'])


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('run_dir')
  parser.add_argument('--seed', type=int, default=3001)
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
    raise RuntimeError(f'No checkpoints found in {run_dir}')

  results = []
  for ckpt in ckpts:
    tag = ckpt.stem
    sw0 = screen_dir / f'{tag}_switch_dv0.json'
    sw25 = screen_dir / f'{tag}_switch_dv025.json'
    mis = screen_dir / f'{tag}_mission.json'

    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_push_v1.py', str(ckpt), str(sw0), '--warm-reference', '--seed', str(args.seed), '--num-envs', '32', '--push-dv', '0'])
    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_push_v1.py', str(ckpt), str(sw25), '--warm-reference', '--seed', str(args.seed), '--num-envs', '32', '--push-dv', '0.25'])
    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_full_mission.py', str(ckpt), str(mis), '--seed', str(args.seed), '--num-envs', '32'])

    d0 = json.loads(sw0.read_text())
    d25 = json.loads(sw25.read_text())
    dm = json.loads(mis.read_text())
    sc_map = {s['scenario']: s for s in dm['scenarios']}
    mission_sum = sum(s['full_mission_pass'] for s in dm['scenarios'])
    track_err = sum(s['drive_err_vx'] + s['drive_err_wz'] for s in dm['scenarios']) / len(dm['scenarios'])

    entry = {
      'checkpoint': str(ckpt),
      'iteration': int(tag.split('_')[-1]),
      'switch_dv0_full': d0['full_cycles_pass_count'],
      'switch_dv025_full': d25['full_cycles_pass_count'],
      'mission_full_sum': mission_sum,
      'bwd_0p5_full': sc_map['bwd_0.5']['full_mission_pass'],
      'bwd_0p5_vx': sc_map['bwd_0.5']['drive_vx'],
      'fwd_0p5_vx': sc_map['fwd_0.5']['drive_vx'],
      'turn_L_0p5_wz': sc_map['turn_L_0.5']['drive_wz'],
      'turn_R_0p5_wz': sc_map['turn_R_0.5']['drive_wz'],
      'bwd_0p3_vx': sc_map['bwd_0.3']['drive_vx'],
      'turn_R_0p3_wz': sc_map['turn_R_0.3']['drive_wz'],
      'mean_track_err': round(track_err, 4),
    }
    entry['score'] = list(score_entry(entry))
    results.append(entry)
    print(
      f"[SCREEN] {tag}: sw={entry['switch_dv0_full']}/{entry['switch_dv025_full']} "
      f"mission={mission_sum}/288 bwd0.5={entry['bwd_0p5_vx']}({entry['bwd_0p5_full']}) "
      f"fwd0.5={entry['fwd_0p5_vx']} turnL/R0.5={entry['turn_L_0p5_wz']}/{entry['turn_R_0p5_wz']} "
      f"err={entry['mean_track_err']}",
      flush=True,
    )

  best = max(results, key=lambda r: tuple(r['score']))
  out = {'seed': args.seed, 'best_checkpoint': best['checkpoint'], 'checkpoints': results}
  (run_dir / 'checkpoint_screening.json').write_text(json.dumps(out, indent=2) + '\n')
  print('BEST_CHECKPOINT=' + best['checkpoint'], flush=True)


if __name__ == '__main__':
  main()
