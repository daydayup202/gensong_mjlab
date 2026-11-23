#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-TwoWheelFolded --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_folded_two_wheel_v1 --agent.run-name initial
run_dir=$(ls -td logs/rsl_rl/gensong_folded_two_wheel_v1/*_initial/ | head -n 1)
.venv/bin/python scripts/gensong_modeswitch/evaluate_folded.py "${run_dir}model_1999.pt"
.venv/bin/python - <<'PY'
import json, sys
x=json.load(open('logs/training/gensong_folded_robustness.json'))
# Continue only if all nominal cases maintain folded clearance in >=80% of environments.
ok=all(v['survival_and_clearance']>=.8 for k,v in x.items() if k.startswith('nominal_'))
print('CONTINUE_AFTER_EVALUATION',ok,flush=True)
sys.exit(0 if ok else 3)
PY
run_name=$(basename "$run_dir")
.venv/bin/train Mjlab-Gensong-EasyWheel-TwoWheelFolded --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_folded_two_wheel_v1 --agent.resume True --agent.load-run "$run_name" --agent.load-checkpoint model_1999.pt --agent.run-name continued
