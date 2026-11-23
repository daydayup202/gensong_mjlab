"""Screen v16 checkpoints on BOTH clean narrow-stance 4W+2W symmetry AND Heavy-DR + External-Force push rejection."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from screen_v15_checkpoints import eval_sequential_12seg


def run_json(cmd: list[str], out_path: Path) -> dict:
  if out_path.exists():
    return json.loads(out_path.read_text())
  subprocess.run(cmd, check=True)
  return json.loads(out_path.read_text())


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument('run_dir')
  parser.add_argument('--speed', type=float, default=0.4)
  args = parser.parse_args()

  run_dir = Path(args.run_dir).resolve()
  screen_dir = run_dir / 'screening_v16'
  screen_dir.mkdir(parents=True, exist_ok=True)
  py = sys.executable

  ckpts = sorted(
    [p for p in run_dir.glob('model_*.pt') if int(re.search(r'model_(\d+)\.pt', p.name).group(1)) >= 200],
    key=lambda p: int(re.search(r'model_(\d+)\.pt', p.name).group(1)),
  )

  results = []
  for ckpt in ckpts:
    tag = ckpt.stem
    print(f'\n=== Screening {tag} ===', flush=True)
    sw25_p = screen_dir / f'{tag}_sw25.json'
    drv_p = screen_dir / f'{tag}_drv.json'
    rob_p = screen_dir / f'{tag}_robust.json'

    sw25 = run_json(
      [py, 'scripts/gensong_modeswitch/evaluate_unified_push_v1.py', str(ckpt), str(sw25_p), '--warm-reference', '--num-envs', '32', '--seed', '3001', '--push-dv', '0.25'],
      sw25_p,
    )
    drv = run_json(
      [py, 'scripts/gensong_modeswitch/evaluate_unified_symmetric_4w2w.py', str(ckpt), str(drv_p), '--num-envs', '32', '--seed', '5001', '--speed', str(args.speed)],
      drv_p,
    )
    rob = run_json(
      [py, 'scripts/gensong_modeswitch/evaluate_unified_robustness_v16.py', str(ckpt), str(rob_p), '--num-envs', '32', '--seed', '7001'],
      rob_p,
    )
    seq = eval_sequential_12seg(ckpt, speed=args.speed, seed=5001)

    sw25_ok = int(sw25['full_cycles_pass_count'])
    ms = drv['summary']
    drv_ok = int(ms['total_pass'])
    drv_tot = int(ms['total_possible'])
    sc = {s['scenario']: s for s in drv['scenarios']}
    s4w_min_mode = min(float(sc[k]['mode_frac']) for k in ('4w_fwd', '4w_bwd', '4w_turn_L', '4w_turn_R'))
    rob_rate = float(rob['overall_rate'])

    # Jointly optimize: clean 4W/2W driving & switching + strict narrow symmetric legs + high DR/push robustness!
    score = (
      1.5 * (sw25_ok / 32.0)
      + 3.5 * (drv_ok / max(1, drv_tot))
      + 4.5 * rob_rate
      + 1.0 * (0.0 if seq['fell'] else 1.0)
      + 0.8 * s4w_min_mode
      - 7.0 * seq['max_w1_dev']
      - 4.0 * seq['max_asym']
      - 4.0 * seq['max_hip_yaw']
      - 3.5 * seq['max_hip_roll']
      - 1.5 * seq['max_ang_xy']
    )
    row = {
      'checkpoint': str(ckpt),
      'tag': tag,
      'score': score,
      'sw25_ok': sw25_ok,
      'drv_ok': drv_ok,
      'drv_tot': drv_tot,
      'rob_alive': int(rob['total_alive']),
      'rob_tot': int(rob['total_possible']),
      'rob_rate': round(rob_rate, 4),
      's4w_min_mode': round(s4w_min_mode, 3),
      'mean_leg_mirror_mae': ms['mean_leg_mirror_mae'],
      'mean_hip_yaw_mae': ms['mean_hip_yaw_mae'],
      'seq_fell': seq['fell'],
      'seq_w1_range': [round(seq['min_w1_span'], 3), round(seq['max_w1_span'], 3)],
      'seq_max_w1_dev': round(seq['max_w1_dev'], 3),
      'seq_max_roll': round(seq['max_hip_roll'], 3),
      'seq_max_yaw': round(seq['max_hip_yaw'], 3),
      'seq_max_asym': round(seq['max_asym'], 3),
      'seq_max_ang_xy': round(seq['max_ang_xy'], 3),
    }
    results.append(row)
    print(
      f'[{tag}] score={score:.3f} | sw25={sw25_ok}/32 | drv={drv_ok}/{drv_tot} | rob={row["rob_alive"]}/{row["rob_tot"]} ({100*rob_rate:.1f}%) '
      f'| w1={row["seq_w1_range"]} roll={row["seq_max_roll"]} yaw={row["seq_max_yaw"]} asym={row["seq_max_asym"]}',
      flush=True,
    )

  results.sort(key=lambda r: r['score'], reverse=True)
  summary = {'best': results[0]['checkpoint'], 'ranked': results}
  (run_dir / 'checkpoint_screening_v16.json').write_text(json.dumps(summary, indent=2) + '\n')
  print(f'\nBEST_CHECKPOINT={results[0]["checkpoint"]}', flush=True)


if __name__ == '__main__':
  main()
