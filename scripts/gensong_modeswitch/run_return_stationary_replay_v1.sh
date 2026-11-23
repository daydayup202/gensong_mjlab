#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_return_stationary_replay_v1.py
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_return_stationary_replay_v1/ | head -n 1)
export GENSONG_LIFT_CHECKPOINT=logs/rsl_rl/gensong_two_wheel_v1/2026-11-16_16-45-53_lift_stationary_push_v1/model_11995.pt
for checkpoint in "${run_dir}"model_*.pt; do
 export GENSONG_RETURN_CHECKPOINT="$checkpoint"
 label=$(basename "$checkpoint" .pt)
 for seed in 1234 2026; do
  .venv/bin/python scripts/gensong_modeswitch/evaluate_full_cycle_blend.py "logs/training/gensong_return_stationary_replay_v1_${label}_nopush_${seed}.json" 0 0 25 "$seed"
  GENSONG_PUSH_DV=0.25 GENSONG_PUSH_STEPS=150,450 .venv/bin/python scripts/gensong_modeswitch/evaluate_full_cycle_push.py "logs/training/gensong_return_stationary_replay_v1_${label}_push_${seed}.json" 0 0 25 "$seed"
 done
done
