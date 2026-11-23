#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_two_wheel_speed_v1.py
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_two_wheel_speed_v1/ | head -n 1)
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
for speed in -1.5 -1.0 -0.5 0.5 1.0 1.5; do
  .venv/bin/python scripts/gensong_modeswitch/evaluate_speed_baseline.py "$checkpoint" "logs/training/gensong_speed_v1_${speed}.json" "$speed" 0
done
