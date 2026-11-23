#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1

.venv/bin/python scripts/gensong_modeswitch/train_unified_speed_v12.py

run_dir=$(.venv/bin/python -c "from pathlib import Path; print(max(Path('logs/rsl_rl/gensong_unified_v1').glob('*_stage2_low_speed_v12'), key=lambda p: p.stat().st_mtime))")
echo "[INFO] Screening checkpoints in $run_dir"
.venv/bin/python scripts/gensong_modeswitch/screen_v12_checkpoints.py "$run_dir" --seed 3001

checkpoint=$(.venv/bin/python -c "import json, sys; from pathlib import Path; print(json.loads((Path(sys.argv[1]) / 'checkpoint_screening.json').read_text())['best_checkpoint'])" "$run_dir")
echo "[INFO] Running full 12-test validation on best checkpoint: $checkpoint"

for seed in 3001 4001; do
  for dv in 0 0.15 0.25; do
    .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_push_v1.py "$checkpoint" "$run_dir/switch_seed_${seed}_dv_${dv}.json" --warm-reference --seed "$seed" --num-envs 32 --push-dv "$dv"
  done
  for scenario in forward backward turn; do
    case "$scenario" in
      forward) vx=0.3; wz=0;;
      backward) vx=-0.3; wz=0;;
      turn) vx=0; wz=0.3;;
    esac
    .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_speed_probe.py "$checkpoint" "$run_dir/speed_seed_${seed}_${scenario}.json" --seed "$seed" --vx "$vx" --wz "$wz"
  done
done
echo "[INFO] Full v12 pipeline completed for $checkpoint"
