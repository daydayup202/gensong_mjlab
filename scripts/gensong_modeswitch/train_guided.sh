#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-GuidedSwitch --env.scene.num-envs 4096 --agent.max-iterations 4000 --agent.save-interval 2000 --agent.logger tensorboard --agent.experiment-name gensong_guided_switch_v1
run_dir=$(ls -td logs/rsl_rl/gensong_guided_switch_v1/*/ | head -n 1)
.venv/bin/python scripts/gensong_modeswitch/evaluate.py "${run_dir}model_3999.pt" --task Mjlab-Gensong-EasyWheel-GuidedSwitch --output logs/training/gensong_guided_switch_evaluation.json
