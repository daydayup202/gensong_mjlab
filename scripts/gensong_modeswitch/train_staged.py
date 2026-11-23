"""Resume 2000-step segments, evaluate, then use bounded Optuna suggestions."""
import json, os, re, subprocess, sys, time
from pathlib import Path
import optuna

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'logs/gensong_guided_staged'
OUT.mkdir(parents=True, exist_ok=True)
EXPERIMENT = 'gensong_guided_switch_v1'
run = '2026-11-11_14-37-59'
checkpoint = 'model_2000.pt'
weights = {'auxiliary_wheel_mode': 5.0, 'rew_front_wheel_lift_2w': 3.0, 'pen_action_rate': -0.15}
search = {'auxiliary_wheel_mode': (3.0, 10.0), 'rew_front_wheel_lift_2w': (3.0, 10.0), 'pen_action_rate': (-0.2, -0.03)}
study = optuna.create_study(direction='maximize', storage=f'sqlite:///{OUT}/study.db', study_name='staged_switch', load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=2026, n_startup_trials=1))
previous_success = 0.0
for stage in range(1, 5):
    trial = study.ask()
    for key,(lo,hi) in search.items(): trial.suggest_float(key,lo,hi)
    if stage == 1: weights = trial.params  # first bounded proposal after the failed baseline
    else: weights = trial.params
    name = f'staged_{int(time.time())}_{stage}'
    cmd = [sys.executable, '-m', 'mjlab.scripts.train', 'Mjlab-Gensong-EasyWheel-GuidedSwitch', '--env.scene.num-envs','4096','--agent.max-iterations','2000','--agent.save-interval','500','--agent.logger','tensorboard','--agent.experiment-name',EXPERIMENT,'--agent.resume','True','--agent.load-run',re.escape(run),'--agent.load-checkpoint',re.escape(checkpoint),'--agent.run-name',name]
    for key,value in weights.items(): cmd += [f'--env.rewards.{key.replace("_","-")}.weight',str(value)]
    (OUT/f'stage_{stage}_weights.json').write_text(json.dumps(weights,indent=2)+'\n')
    with (OUT/f'stage_{stage}_train.log').open('w') as log:
        subprocess.run(cmd,cwd=ROOT,env={**os.environ,'PYTHONUNBUFFERED':'1'},stdout=log,stderr=subprocess.STDOUT,check=True)
    candidates=list((ROOT/'logs/rsl_rl'/EXPERIMENT).glob('*_'+name))
    if len(candidates)!=1: raise RuntimeError(f'Expected exactly one run: {candidates}')
    run_dir=candidates[0]; pts=list(run_dir.glob('model_*.pt'))
    if not pts: raise RuntimeError('No checkpoint was saved')
    ckpt=max(pts,key=lambda p:int(p.stem.split('_')[-1])); result_path=OUT/f'stage_{stage}_evaluation.json'
    with (OUT/f'stage_{stage}_evaluation.log').open('w') as log:
        subprocess.run([sys.executable,'scripts/gensong_modeswitch/evaluate.py',str(ckpt),'--task','Mjlab-Gensong-EasyWheel-GuidedSwitch','--output',str(result_path)],cwd=ROOT,env={**os.environ,'PYTHONUNBUFFERED':'1'},stdout=log,stderr=subprocess.STDOUT,check=True)
    data=json.loads(result_path.read_text()); phases=list(data['scenarios'].values()); two=sum(p[1]['success'] for p in phases)/len(phases); four=sum((p[0]['success']+p[2]['success'])/2 for p in phases)/len(phases)
    study.tell(trial,data['score']); status={'stage':stage,'checkpoint':str(ckpt),'two_wheel_success':two,'four_wheel_success':four,'score':data['score'],'weights':weights}
    status['continue'] = four >= 0.8 and (two >= 0.5 or two >= previous_success + 0.1)
    (OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status),flush=True)
    if not status['continue']: break
    previous_success=two; run=run_dir.name; checkpoint=ckpt.name
