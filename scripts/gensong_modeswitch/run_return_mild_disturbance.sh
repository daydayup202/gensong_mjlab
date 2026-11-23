#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_return_mild_disturbance.py
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_return_mild_disturbance_v1/ | head -n 1)
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
export GENSONG_RETURN_CHECKPOINT="$checkpoint"
for spec in 'stationary 0 0 1234' 'forward 0.3 0 1234' 'backward -0.3 0 1234' 'turn_left 0 0.3 1234' 'turn_right 0 -0.3 1234' 'turn_left_seed2026 0 0.3 2026' 'turn_right_seed2026 0 -0.3 2026'; do
  read -r label vx yaw seed <<< "$spec"
  .venv/bin/python scripts/gensong_modeswitch/evaluate_full_cycle_blend.py "logs/training/gensong_mild_v1_nopush_${label}.json" "$vx" "$yaw" 25 "$seed"
  GENSONG_PUSH_DV=0.15 .venv/bin/python scripts/gensong_modeswitch/evaluate_full_cycle_push.py "logs/training/gensong_mild_v1_push_${label}.json" "$vx" "$yaw" 25 "$seed"
done
