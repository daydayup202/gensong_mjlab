#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MUJOCO_GL=egl
export GENSONG_RUN_NAME=stage2_convergence_v20 GENSONG_TRAIN_ITERS=2000 GENSONG_SAVE_INTERVAL=2000 GENSONG_LR=0.00005
export GENSONG_INIT_CKPT=logs/rsl_rl/gensong_unified_v1/2026-11-21_16-28-16_stage2_convergence_v19/model_1999.pt
test -s "$GENSONG_INIT_CKPT"
.venv/bin/python scripts/gensong_modeswitch/train_unified_robust_v18.py
run_dir=$(ls -dt logs/rsl_rl/gensong_unified_v1/*_stage2_convergence_v20 | head -n 1)
checkpoint="$run_dir/model_1999.pt"
test -s "$checkpoint"
validation="$run_dir/validation_v20"
mkdir -p "$validation"
for seed in 3001 4001; do
  for dv in 0 0.15 0.25; do
    .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_push_v1.py "$checkpoint" "$validation/switch_${seed}_${dv}.json" --warm-reference --seed "$seed" --num-envs 32 --push-dv "$dv"
  done
done
for seed in 5001 6001; do
  .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_symmetric_4w2w.py "$checkpoint" "$validation/drive_${seed}.json" --seed "$seed" --num-envs 32 --speed 0.8
done
for seed in 7001 8001; do
  .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_robustness_v17.py "$checkpoint" "$validation/robust_${seed}.json" --seed "$seed" --num-envs 32
done
echo "V20 VALIDATION COMPLETE"
