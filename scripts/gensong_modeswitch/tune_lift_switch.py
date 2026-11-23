"""Search lift-switch rewards using separate 2W success and movement metrics."""
import json
import subprocess
from pathlib import Path
import optuna
import tune

tune.TASK = 'Mjlab-Gensong-EasyWheel-LiftSwitch'
tune.WEIGHTS = {
    'rew_front_wheel_lift_2w': (6.0, 16.0),
    'lift_pose': (2.0, 10.0),
    'pen_front_wheel_contact_2w': (-5.0, -0.5),
    'pen_action_rate': (-0.12, -0.01),
    'pen_vel_non_wheel_l2': (-0.06, -0.005),
}
# Ensure the evaluation uses the same task as training.
_original_run = subprocess.run
def run(command, **kwargs):
    if any(str(x).endswith('gensong_modeswitch/evaluate.py') for x in command):
        command = list(command) + ['--task', tune.TASK]
    return _original_run(command, **kwargs)
tune.subprocess.run = run
out = Path('logs/gensong_lift_switch_optuna_v2'); out.mkdir(parents=True, exist_ok=True)
study = optuna.create_study(direction='maximize', storage=f'sqlite:///{out}/study.db', study_name='lift_switch_v2', load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=42))
def objective(trial):
    weights = {n: trial.suggest_float(n, *bounds) for n, bounds in tune.WEIGHTS.items()}
    result = tune.train_and_evaluate(f'lift_v2_{trial.number:03d}', weights, 2000, 4096, 42, out / f'trial_{trial.number:03d}')
    phases = result['scenarios']
    two = sum(v[1]['success'] for v in phases.values()) / len(phases)
    four = sum((v[0]['success'] + v[2]['success']) / 2 for v in phases.values()) / len(phases)
    moving_error = sum(phases[n][1]['velocity_error'] for n in ('forward','backward','turn')) / 3
    trial.set_user_attr('two_wheel_success', two); trial.set_user_attr('four_wheel_success', four); trial.set_user_attr('moving_error', moving_error)
    trial.set_user_attr('checkpoint', result['checkpoint'])
    return 2 * two + 0.25 * four - 0.2 * min(moving_error, 1.0)
study.optimize(objective, n_trials=4, catch=(subprocess.CalledProcessError, FileNotFoundError))
best = study.best_trial
(out / 'best.json').write_text(json.dumps({'trial':best.number,'weights':best.params,'metrics':best.user_attrs}, indent=2) + '\n')
print('OPTUNA_BEST', best.number, best.value, best.user_attrs, flush=True)
