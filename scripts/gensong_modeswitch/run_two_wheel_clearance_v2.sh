#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_two_wheel_clearance_v2.py
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_two_wheel_clearance_v2/ | head -n 1)
for checkpoint in "${run_dir}"model_*.pt; do
 export GENSONG_SPEED_CHECKPOINT="$checkpoint"
 label=$(basename "$checkpoint" .pt)
 for spec in 'forward 1.5' 'backward -1.5'; do
  read -r direction speed <<< "$spec"
  .venv/bin/python scripts/gensong_modeswitch/evaluate_static_switch_speed_bridge.py "logs/training/gensong_clearance_v2_${label}_${direction}_1234.json" "$speed" 0 25 1234
 done
done
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
for spec in '-1.5 1234' '1.5 1234' '-1.5 2026' '1.5 2026'; do
 read -r speed seed <<< "$spec"
 EVAL_SEED="$seed" .venv/bin/python scripts/gensong_modeswitch/evaluate_speed_long_push.py "$checkpoint" "logs/training/gensong_clearance_v2_long_${speed}_${seed}.json" "$speed" 0
done
