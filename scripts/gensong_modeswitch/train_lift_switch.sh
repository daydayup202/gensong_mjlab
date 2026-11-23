#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-LiftSwitch --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_lift_switch_v1 --agent.run-name initial
run_dir=$(ls -td logs/rsl_rl/gensong_lift_switch_v1/*_initial/ | head -n 1)
.venv/bin/python scripts/gensong_modeswitch/evaluate.py "${run_dir}model_1999.pt" --task Mjlab-Gensong-EasyWheel-LiftSwitch --output logs/training/gensong_lift_switch_eval_2000.json
.venv/bin/python - <<'PY'
import json,sys
r=json.load(open('logs/training/gensong_lift_switch_eval_2000.json'))
p=list(r['scenarios'].values()); two=sum(x[1]['success'] for x in p)/len(p); four=sum((x[0]['success']+x[2]['success'])/2 for x in p)/len(p)
ok=two>=.1 and four>=.8
print('EVALUATION_GATE',{'2w_success':two,'4w_success':four,'continue':ok},flush=True)
sys.exit(0 if ok else 3)
PY
run_name=$(basename "$run_dir")
.venv/bin/train Mjlab-Gensong-EasyWheel-LiftSwitch --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_lift_switch_v1 --agent.resume True --agent.load-run "$run_name" --agent.load-checkpoint model_1999.pt --agent.run-name continued
