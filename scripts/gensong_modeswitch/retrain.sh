#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-ModeSwitch --env.scene.num-envs 4096 --agent.max-iterations 4000 --agent.save-interval 2000 --agent.logger tensorboard --agent.experiment-name gensong_switch_retrain_v2
run_dir=$(ls -td logs/rsl_rl/gensong_switch_retrain_v2/*/ | head -n 1)
.venv/bin/python scripts/gensong_modeswitch/evaluate.py "${run_dir}model_3999.pt" --output logs/training/gensong_modeswitch_retrain_evaluation.json
