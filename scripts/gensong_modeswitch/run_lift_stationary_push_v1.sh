#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_lift_stationary_push_v1.py
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_lift_stationary_push_v1/ | head -n 1)
export GENSONG_RETURN_CHECKPOINT=logs/rsl_rl/gensong_two_wheel_v1/2026-11-16_10-19-52_return_mild_disturbance_v1/model_17992.pt
for checkpoint in "${run_dir}"model_*.pt; do
  export GENSONG_LIFT_CHECKPOINT="$checkpoint"
  label=$(basename "$checkpoint" .pt)
  .venv/bin/python scripts/gensong_modeswitch/evaluate_full_cycle_blend.py "logs/training/gensong_stationary_push_v1_${label}_nopush.json" 0 0 25 1234
  GENSONG_PUSH_DV=0.25 GENSONG_PUSH_STEPS=150 .venv/bin/python scripts/gensong_modeswitch/evaluate_full_cycle_push.py "logs/training/gensong_stationary_push_v1_${label}_push.json" 0 0 25 1234
  GENSONG_PUSH_DV=0.25 GENSONG_PUSH_STEPS=150,450 .venv/bin/python scripts/gensong_modeswitch/evaluate_full_cycle_push.py "logs/training/gensong_stationary_push_v1_${label}_both_switches.json" 0 0 25 1234
done
