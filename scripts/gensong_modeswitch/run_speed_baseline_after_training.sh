#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
train_pid="$1"
tail --pid="$train_pid" -f /dev/null
for speed in -1.5 -1.0 -0.5 0.5 1.0 1.5; do
  .venv/bin/python scripts/gensong_modeswitch/evaluate_speed_baseline.py logs/rsl_rl/gensong_two_wheel_v1/2026-11-13_13-27-21_curriculum_stage3/model_9996.pt "logs/training/gensong_speed_baseline_${speed}.json" "$speed" 0
done
