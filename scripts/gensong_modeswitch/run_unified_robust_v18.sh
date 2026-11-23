#!/usr/bin/env bash
set -euo pipefail

cd /home/robot-zhao/work/gensong_mjlab
export PYTHONPATH="scripts/gensong_modeswitch:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0

PY=.venv/bin/python
LOG_FILE=logs/training/gensong_unified_robust_v18.log
mkdir -p logs/training

echo "=== [1/4] Starting v18 Full-Convergence Robust High-Speed (±1.0 m/s) 1800-iter Training ===" | tee "$LOG_FILE"
$PY scripts/gensong_modeswitch/train_unified_robust_v18.py 2>&1 | tee -a "$LOG_FILE"

RUN_DIR=$(ls -dt logs/rsl_rl/gensong_unified_v1/*_stage2_robust_converged_v18 | head -n 1)
echo "=== [2/4] Screening all v18 checkpoints in $RUN_DIR ===" | tee -a "$LOG_FILE"
$PY scripts/gensong_modeswitch/screen_v17_checkpoints.py "$RUN_DIR" --speed 0.4 2>&1 | tee -a "$LOG_FILE"

BEST_CKPT=$($PY -c "import json; print(json.load(open('$RUN_DIR/checkpoint_screening_v17.json'))['best'])")
echo "=== [3/4] Full double-seed nominal + high-speed (0.8 m/s) + 16-case robustness validation on $BEST_CKPT ===" | tee -a "$LOG_FILE"
VAL_DIR="$RUN_DIR/validation_v18"
mkdir -p "$VAL_DIR"

for seed in 3001 4001; do
  for dv in 0 0.15 0.25; do
    $PY scripts/gensong_modeswitch/evaluate_unified_push_v1.py "$BEST_CKPT" \
      "$VAL_DIR/switch_seed_${seed}_dv_${dv}.json" \
      --warm-reference --seed "$seed" --num-envs 32 --push-dv "$dv" 2>&1 | tee -a "$LOG_FILE"
  done
done

for seed in 5001 6001; do
  $PY scripts/gensong_modeswitch/evaluate_unified_symmetric_4w2w.py "$BEST_CKPT" \
    "$VAL_DIR/symmetric_4w2w_0p4_seed_${seed}.json" \
    --seed "$seed" --num-envs 32 --speed 0.4 2>&1 | tee -a "$LOG_FILE"
  $PY scripts/gensong_modeswitch/evaluate_unified_symmetric_4w2w.py "$BEST_CKPT" \
    "$VAL_DIR/symmetric_4w2w_0p8_seed_${seed}.json" \
    --seed "$seed" --num-envs 32 --speed 0.8 2>&1 | tee -a "$LOG_FILE"
  for step in 5 75 175; do
    $PY scripts/gensong_modeswitch/evaluate_unified_disturbance_v2.py "$BEST_CKPT" \
      "$VAL_DIR/disturb_seed_${seed}_step_${step}.json" \
      --warm-reference --seed "$seed" --num-envs 32 --push-dv 0.25 --push-step "$step" --directions cardinal 2>&1 | tee -a "$LOG_FILE"
  done
done

for seed in 7001 8001; do
  $PY scripts/gensong_modeswitch/evaluate_unified_robustness_v17.py "$BEST_CKPT" \
    "$VAL_DIR/robustness17_seed_${seed}.json" \
    --num-envs 32 --seed "$seed" 2>&1 | tee -a "$LOG_FILE"
done

echo "=== [4/4] Rendering 12-segment High-Speed (0.8 m/s) MP4 AND Heavy-DR + 0.90 m/s + Push Audited Showcase MP4 ===" | tee -a "$LOG_FILE"
$PY scripts/gensong_modeswitch/render_unified_4w2w.py "$BEST_CKPT" "$VAL_DIR/v18_narrow_sym_4w2w_0p8.mp4" --seed 5001 --speed 0.8 2>&1 | tee -a "$LOG_FILE"
$PY scripts/gensong_modeswitch/render_unified_robust_push_v17.py "$BEST_CKPT" "$VAL_DIR/v18_push_highspeed_dr.mp4" --seed 7001 2>&1 | tee -a "$LOG_FILE"

$PY -c "
from PIL import Image, ImageSequence
from pathlib import Path
val = Path('$VAL_DIR')
for gif_name, png_name in [
    ('v18_narrow_sym_4w2w_0p8.gif', 'v18_highspeed_contact_sheet.png'),
    ('v18_push_highspeed_dr.gif', 'v18_push_dr_contact_sheet.png'),
]:
    im = Image.open(val / gif_name)
    frames = [f.convert('RGB') for f in ImageSequence.Iterator(im)]
    n = len(frames)
    idxs = [int(i * (n - 1) / 8) for i in range(9)]
    w, h = frames[0].size
    tw, th = w // 2, h // 2
    sheet = Image.new('RGB', (tw * 3, th * 3))
    for k, idx in enumerate(idxs):
        r, c = divmod(k, 3)
        sheet.paste(frames[idx].resize((tw, th), Image.Resampling.LANCZOS), (c * tw, r * th))
    sheet.save(val / png_name)
    print('Saved contact sheet:', val / png_name)
" 2>&1 | tee -a "$LOG_FILE"

echo "=== v18 FULL PIPELINE COMPLETE ===" | tee -a "$LOG_FILE"
