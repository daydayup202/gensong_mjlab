#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_stop_bridge_v1.py
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_stop_bridge_v1/ | head -n 1)
export GENSONG_SPEED_CHECKPOINT=logs/rsl_rl/gensong_two_wheel_v1/2026-11-17_13-53-23_two_wheel_handoff_v3/model_14999.pt
for checkpoint in "${run_dir}"model_*.pt; do
 export GENSONG_BRIDGE_CHECKPOINT="$checkpoint"
 label=$(basename "$checkpoint" .pt)
 for spec in 'forward 1.5' 'backward -1.5'; do
  read -r direction speed <<< "$spec"
  GENSONG_HANDOFF_DELAY=0 GENSONG_PUSH_STEPS=450 GENSONG_PUSH_DV=0 .venv/bin/python scripts/gensong_modeswitch/evaluate_stop_bridge_v1.py "logs/training/gensong_stop_bridge_v1_${label}_${direction}_nopush_2026.json" "$speed" 0 25 2026
 done
done
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
export GENSONG_BRIDGE_CHECKPOINT="$checkpoint"
for spec in 'forward 1.5 2026' 'backward -1.5 2026' 'forward 1.5 3001' 'backward -1.5 3001'; do
 read -r direction speed seed <<< "$spec"
 GENSONG_HANDOFF_DELAY=0 GENSONG_PUSH_STEPS=150,450,1000,1400 GENSONG_PUSH_DV=0.15 .venv/bin/python scripts/gensong_modeswitch/evaluate_stop_bridge_v1.py "logs/training/gensong_stop_bridge_v1_final_${direction}_push_${seed}.json" "$speed" 0 25 "$seed"
done
