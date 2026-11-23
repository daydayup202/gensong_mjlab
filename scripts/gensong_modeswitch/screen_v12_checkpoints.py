"""Screen all saved checkpoints in a run directory and select the best one."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run_cmd(cmd: list[str]) -> None:
  subprocess.run(cmd, check=True)


def score_checkpoint(summary: dict) -> tuple:
  # Strongly prioritize full-cycle switch reliability (especially Phase 1 lift) + speed probe survival,
  # then minimize tracking error across forward, backward, and turn.
  switch_total = summary['switch_dv0_full'] + summary['switch_dv025_full']
  min_phase1 = min(summary['switch_dv0_p1'], summary['switch_dv025_p1'])
  min_surv = min(summary['fwd_survived'], summary['bwd_survived'], summary['turn_survived'])
  valid_ok = int(
    summary['fwd_two_frac'] >= 0.95
    and summary['bwd_two_frac'] >= 0.95
    and summary['turn_two_frac'] >= 0.95
  )
  track_err = (
    abs(summary['fwd_vx'] - 0.3)
    + abs(summary['bwd_vx'] + 0.3)
    + abs(summary['turn_wz'] - 0.3)
    + 0.5 * abs(summary['turn_vx'])
  )
  # Tier 1: near-perfect switching (>=60/64) and >=30/32 survival in all 3 probes
  excellent_switch = int(switch_total >= 60 and min_phase1 >= 30 and min_surv >= 30 and valid_ok)
  return (excellent_switch, valid_ok, switch_total + min_surv, -track_err)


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
    raise RuntimeError(f'No model_*.pt checkpoints found in {run_dir}')

  results = []
  for ckpt in ckpts:
    tag = ckpt.stem
    sw0 = screen_dir / f'{tag}_switch_dv0.json'
    sw25 = screen_dir / f'{tag}_switch_dv025.json'
    fwd = screen_dir / f'{tag}_speed_forward.json'
    bwd = screen_dir / f'{tag}_speed_backward.json'
    trn = screen_dir / f'{tag}_speed_turn.json'

    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_push_v1.py', str(ckpt), str(sw0), '--warm-reference', '--seed', str(args.seed), '--num-envs', '32', '--push-dv', '0'])
    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_push_v1.py', str(ckpt), str(sw25), '--warm-reference', '--seed', str(args.seed), '--num-envs', '32', '--push-dv', '0.25'])
    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_speed_probe.py', str(ckpt), str(fwd), '--seed', str(args.seed), '--vx', '0.3', '--wz', '0'])
    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_speed_probe.py', str(ckpt), str(bwd), '--seed', str(args.seed), '--vx', '-0.3', '--wz', '0'])
    run_cmd([py, 'scripts/gensong_modeswitch/evaluate_unified_speed_probe.py', str(ckpt), str(trn), '--seed', str(args.seed), '--vx', '0', '--wz', '0.3'])

    d_sw0 = json.loads(sw0.read_text())
    d_sw25 = json.loads(sw25.read_text())
    d_fwd = json.loads(fwd.read_text())
    d_bwd = json.loads(bwd.read_text())
    d_trn = json.loads(trn.read_text())

    summary = {
      'checkpoint': str(ckpt),
      'iteration': int(tag.split('_')[-1]),
      'switch_dv0_full': d_sw0['full_cycles_pass_count'],
      'switch_dv0_p1': d_sw0['phases'][1]['phase_pass_count'],
      'switch_dv025_full': d_sw25['full_cycles_pass_count'],
      'switch_dv025_p1': d_sw25['phases'][1]['phase_pass_count'],
      'fwd_survived': d_fwd['survived_count'],
      'fwd_vx': round(d_fwd['mean_vx_surviving'], 4),
      'fwd_two_frac': round(d_fwd['two_wheel_valid_fraction_surviving'], 4),
      'bwd_survived': d_bwd['survived_count'],
      'bwd_vx': round(d_bwd['mean_vx_surviving'], 4),
      'bwd_two_frac': round(d_bwd['two_wheel_valid_fraction_surviving'], 4),
      'turn_survived': d_trn['survived_count'],
      'turn_vx': round(d_trn['mean_vx_surviving'], 4),
      'turn_wz': round(d_trn['mean_wz_surviving'], 4),
      'turn_two_frac': round(d_trn['two_wheel_valid_fraction_surviving'], 4),
    }
    summary['score'] = list(score_checkpoint(summary))
    results.append(summary)
    print(f"[SCREEN] {tag}: dv0={summary['switch_dv0_full']}/32 dv025={summary['switch_dv025_full']}/32 fwd={summary['fwd_vx']}({summary['fwd_survived']}) bwd={summary['bwd_vx']}({summary['bwd_survived']}) turn_wz={summary['turn_wz']}/vx={summary['turn_vx']}({summary['turn_survived']})", flush=True)

  best = max(results, key=lambda r: tuple(r['score']))
  out = {'seed': args.seed, 'best_checkpoint': best['checkpoint'], 'checkpoints': results}
  (run_dir / 'checkpoint_screening.json').write_text(json.dumps(out, indent=2) + '\n')
  print('BEST_CHECKPOINT=' + best['checkpoint'], flush=True)


if __name__ == '__main__':
  main()
