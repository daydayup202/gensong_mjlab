#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_two_wheel_handoff_v3.py
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_two_wheel_handoff_v3/ | head -n 1)
for checkpoint in "${run_dir}"model_*.pt; do
 export GENSONG_SPEED_CHECKPOINT="$checkpoint"
 label=$(basename "$checkpoint" .pt)
 .venv/bin/python scripts/gensong_modeswitch/evaluate_static_switch_speed_waitlong.py "logs/training/gensong_handoff_v3_${label}_nopush_2026.json" 1.5 0 25 2026
 GENSONG_HANDOFF_DELAY=0 GENSONG_PUSH_STEPS=450 GENSONG_PUSH_DV=0.15 .venv/bin/python scripts/gensong_modeswitch/evaluate_integrated_push_delayed.py "logs/training/gensong_handoff_v3_${label}_push450_2026.json" 1.5 0 25 2026
done
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
export GENSONG_SPEED_CHECKPOINT="$checkpoint"
for spec in 'forward 1.5 2026' 'backward -1.5 2026' 'forward 1.5 3001' 'backward -1.5 3001'; do
 read -r direction speed seed <<< "$spec"
 GENSONG_PUSH_DV=0.15 .venv/bin/python scripts/gensong_modeswitch/evaluate_static_switch_speed_waitlong_push.py "logs/training/gensong_handoff_v3_final_allpush_${direction}_${seed}.json" "$speed" 0 25 "$seed"
done
