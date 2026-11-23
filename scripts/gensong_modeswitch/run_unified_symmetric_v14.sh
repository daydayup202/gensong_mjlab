#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

.venv/bin/python scripts/gensong_modeswitch/train_unified_symmetric_v14.py

run_dir=$(.venv/bin/python -c "from pathlib import Path; print(max(Path('logs/rsl_rl/gensong_unified_v1').glob('*_stage2_symmetric_4w2w_v14'), key=lambda p: p.stat().st_mtime))")
echo "[INFO] Screening checkpoints in $run_dir"
.venv/bin/python scripts/gensong_modeswitch/screen_v14_checkpoints.py "$run_dir" --seed 3001 --speed 0.4

checkpoint=$(.venv/bin/python -c "import json, sys; from pathlib import Path; print(json.loads((Path(sys.argv[1]) / 'checkpoint_screening.json').read_text())['best_checkpoint'])" "$run_dir")
echo "[INFO] Running full validation on best checkpoint: $checkpoint"

val_dir="$run_dir/validation_v14"
mkdir -p "$val_dir"

for seed in 3001 4001; do
  for dv in 0 0.15 0.25; do
    .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_push_v1.py "$checkpoint" "$val_dir/switch_seed_${seed}_dv_${dv}.json" --warm-reference --seed "$seed" --num-envs 32 --push-dv "$dv"
  done
done

for seed in 5001 6001; do
  .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_symmetric_4w2w.py "$checkpoint" "$val_dir/symmetric_4w2w_seed_${seed}.json" --seed "$seed" --num-envs 32 --speed 0.4
  for step in 5 75 175; do
    .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_disturbance_v2.py "$checkpoint" "$val_dir/disturb_seed_${seed}_step_${step}.json" --warm-reference --seed "$seed" --num-envs 32 --push-dv 0.25 --push-step "$step" --directions cardinal
  done
done

.venv/bin/python scripts/gensong_modeswitch/render_unified_4w2w.py "$checkpoint" "$val_dir/v14_symmetric_4w2w_0p4.mp4" --seed 5001 --speed 0.4
echo "[INFO] Full v14 pipeline completed for $checkpoint"
