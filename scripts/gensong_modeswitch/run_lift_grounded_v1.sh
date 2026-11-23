#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_lift_grounded_v1.py
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_lift_grounded_v1/ | head -n 1)
export GENSONG_LIFT_CHECKPOINT=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
export GENSONG_RETURN_CHECKPOINT=logs/rsl_rl/gensong_two_wheel_v1/2026-11-16_10-19-52_return_mild_disturbance_v1/model_17992.pt
for spec in 'stationary 0 0 1234' 'forward .3 0 1234' 'backward -.3 0 1234' 'left 0 .3 1234' 'left2026 0 .3 2026' 'right 0 -.3 1234' 'right2026 0 -.3 2026'; do
  read -r label vx yaw seed <<< "$spec"
  .venv/bin/python scripts/gensong_modeswitch/evaluate_full_cycle_blend.py "logs/training/gensong_lift_grounded_v1_${label}.json" "$vx" "$yaw" 25 "$seed"
done
