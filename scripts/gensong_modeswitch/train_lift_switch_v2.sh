#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-LiftSwitch --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_lift_switch_v1 --agent.resume True --agent.load-run 2026-11-12_09-00-57_initial --agent.load-checkpoint model_1999.pt --agent.run-name v2_resume
run_dir=$(ls -td logs/rsl_rl/gensong_lift_switch_v1/*_v2_resume/ | head -n 1)
.venv/bin/python scripts/gensong_modeswitch/evaluate.py "${run_dir}model_3998.pt" --task Mjlab-Gensong-EasyWheel-LiftSwitch --output logs/training/gensong_lift_switch_v2_eval.json
if .venv/bin/python - <<'PY'
import json,sys
r=json.load(open('logs/training/gensong_lift_switch_v2_eval.json')); p=list(r['scenarios'].values()); two=sum(x[1]['success'] for x in p)/len(p); four=sum((x[0]['success']+x[2]['success'])/2 for x in p)/len(p)
print('EVALUATION_GATE',{'2w_success':two,'4w_success':four},flush=True); sys.exit(0 if two>=.8 and four>=.8 else 1)
PY
then
  run_name=$(basename "$run_dir")
  .venv/bin/train Mjlab-Gensong-EasyWheel-LiftSwitch --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_lift_switch_v1 --agent.resume True --agent.load-run "$run_name" --agent.load-checkpoint model_3998.pt --agent.run-name v2_continued
else
  .venv/bin/python scripts/gensong_modeswitch/tune_lift_switch.py
fi
