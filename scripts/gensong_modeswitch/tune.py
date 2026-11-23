"""Sequential, reward-independent Optuna search for the mode-switch policy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import optuna

ROOT = Path(__file__).resolve().parents[2]
TASK = "Mjlab-Gensong-EasyWheel-ModeSwitch"
WEIGHTS = {
  "rew_front_wheel_lift_2w": (1.0, 8.0),
  "rew_front_wheel_contact_4w": (.5, 4.0),
  "rew_lin_vel_xy": (5.0, 16.0),
  "rew_ang_vel_z": (4.0, 12.0),
  "pen_flat_orientation_l2": (-4.0, -.5),
  "pen_action_rate": (-.3, -.03),
  "pen_joint_torque": (-.0004, -.00005),
}


def train_and_evaluate(label, weights, iterations, num_envs, seed, out):
  experiment = 'gensong_switch_' + label
  command = [sys.executable, '-m', 'mjlab.scripts.train', TASK,
             '--agent.experiment-name', experiment, '--agent.max-iterations', str(iterations),
             '--agent.save-interval', '500', '--agent.logger', 'tensorboard',
             '--agent.seed', str(seed), '--env.scene.num-envs', str(num_envs)]
  for name, weight in weights.items():
    command += [f'--env.rewards.{name.replace("_", "-")}.weight', str(weight)]
  out.mkdir(parents=True, exist_ok=True)
  (out/'config.json').write_text(json.dumps({'weights': weights, 'iterations': iterations, 'num_envs': num_envs, 'seed': seed}, indent=2))
  with (out/'train.log').open('w') as log:
    subprocess.run(command, cwd=ROOT, env={**os.environ, 'PYTHONUNBUFFERED':'1'}, stdout=log, stderr=subprocess.STDOUT, check=True)
  runs = sorted((ROOT/'logs'/'rsl_rl'/experiment).iterdir())
  checkpoint = runs[-1] / f'model_{iterations-1}.pt'
  if not checkpoint.exists():
    raise FileNotFoundError(checkpoint)
  with (out/'eval.log').open('w') as log:
    subprocess.run([sys.executable, str(ROOT/'scripts/gensong_modeswitch/evaluate.py'), str(checkpoint), '--output', str(out/'evaluation.json')], cwd=ROOT, env={**os.environ, 'PYTHONUNBUFFERED':'1'}, stdout=log, stderr=subprocess.STDOUT, check=True)
  result = json.loads((out/'evaluation.json').read_text())
  result['checkpoint'] = str(checkpoint)
  (out/'evaluation.json').write_text(json.dumps(result, indent=2) + '\n')
  return result


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--trials', type=int, default=8)
  p.add_argument('--iterations', type=int, default=500)
  p.add_argument('--num-envs', type=int, default=4096)
  p.add_argument('--budget-hours', type=float, default=24)
  p.add_argument('--out', default='logs/gensong_modeswitch_search')
  args = p.parse_args()
  out = (ROOT/args.out).resolve()
  out.mkdir(parents=True, exist_ok=True)
  deadline = time.monotonic() + args.budget_hours * 3600
  study = optuna.create_study(direction='maximize', storage=f'sqlite:///{out}/study.db', study_name='modeswitch', load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=42))
  if not study.trials:
    study.enqueue_trial({"rew_front_wheel_lift_2w": 3.0, "rew_front_wheel_contact_4w": 1.0, "rew_lin_vel_xy": 12.0, "rew_ang_vel_z": 8.0, "pen_flat_orientation_l2": -2.0, "pen_action_rate": -.15, "pen_joint_torque": -.00016})
  def objective(trial):
    weights = {name: trial.suggest_float(name, lo, hi) for name, (lo, hi) in WEIGHTS.items()}
    try:
      result = train_and_evaluate(f'trial_{trial.number:03d}', weights, args.iterations, args.num_envs, 42, out/f'trial_{trial.number:03d}')
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
      trial.set_user_attr('error', str(exc))
      raise
    trial.set_user_attr('evaluation', result)
    return result['score']
  study.optimize(objective, n_trials=args.trials, timeout=max(0., deadline-time.monotonic()), catch=(subprocess.CalledProcessError, FileNotFoundError))
  completed = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE), key=lambda t: t.value, reverse=True)
  if not completed:
    raise RuntimeError('No successful trials; inspect trial logs.')
  final_candidates = []
  for rank, candidate in enumerate(completed[:2]):
    if time.monotonic() >= deadline:
      break
    result = train_and_evaluate(f'confirm_{rank}', candidate.params, 1200, args.num_envs, 101+rank, out/f'confirm_{rank}')
    final_candidates.append((result['score'], candidate.params))
  best_weights = max(final_candidates, key=lambda x: x[0])[1] if final_candidates else completed[0].params
  (out/'selected_weights.json').write_text(json.dumps(best_weights, indent=2)+'\n')
  if time.monotonic() < deadline:
    train_and_evaluate('final', best_weights, 4000, args.num_envs, 42, out/'final')


if __name__ == '__main__':
  main()
