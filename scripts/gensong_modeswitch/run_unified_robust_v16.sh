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
LOG_FILE=logs/training/gensong_unified_robust_v16.log
mkdir -p logs/training

echo "=== [1/4] Starting v16 Robust DR + External-Force Push Rejection training ===" | tee "$LOG_FILE"
$PY scripts/gensong_modeswitch/train_unified_robust_v16.py 2>&1 | tee -a "$LOG_FILE"

RUN_DIR=$(ls -dt logs/rsl_rl/gensong_unified_v1/*_stage2_robust_dr_push_v16 | head -n 1)
echo "=== [2/4] Screening all v16 checkpoints in $RUN_DIR ===" | tee -a "$LOG_FILE"
$PY scripts/gensong_modeswitch/screen_v16_checkpoints.py "$RUN_DIR" --speed 0.4 2>&1 | tee -a "$LOG_FILE"

BEST_CKPT=$($PY -c "import json; print(json.load(open('$RUN_DIR/checkpoint_screening_v16.json'))['best'])")
echo "=== [3/4] Full double-seed nominal + robustness validation on $BEST_CKPT ===" | tee -a "$LOG_FILE"
VAL_DIR="$RUN_DIR/validation_v16"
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
    "$VAL_DIR/symmetric_4w2w_seed_${seed}.json" \
    --seed "$seed" --num-envs 32 --speed 0.4 2>&1 | tee -a "$LOG_FILE"
  for step in 5 75 175; do
    $PY scripts/gensong_modeswitch/evaluate_unified_disturbance_v2.py "$BEST_CKPT" \
      "$VAL_DIR/disturb_seed_${seed}_step_${step}.json" \
      --warm-reference --seed "$seed" --num-envs 32 --push-dv 0.25 --push-step "$step" --directions cardinal 2>&1 | tee -a "$LOG_FILE"
  done
done

for seed in 7001 8001; do
  $PY scripts/gensong_modeswitch/evaluate_unified_robustness_v16.py "$BEST_CKPT" \
    "$VAL_DIR/robustness_seed_${seed}.json" \
    --num-envs 32 --seed "$seed" 2>&1 | tee -a "$LOG_FILE"
done

echo "=== [4/4] Rendering 12-segment nominal MP4 AND Heavy-DR + 220-240N Push Rejection Showcase MP4 ===" | tee -a "$LOG_FILE"
$PY scripts/gensong_modeswitch/render_unified_4w2w.py "$BEST_CKPT" "$VAL_DIR/v16_narrow_sym_4w2w_0p4.mp4" --seed 5001 --speed 0.4 2>&1 | tee -a "$LOG_FILE"
$PY scripts/gensong_modeswitch/render_unified_robust_push.py "$BEST_CKPT" "$VAL_DIR/v16_push_dr_showcase.mp4" --seed 7001 2>&1 | tee -a "$LOG_FILE"

$PY -c "
from PIL import Image
for gif_name, png_name, fracs in [
    ('v16_narrow_sym_4w2w_0p4.gif', 'v16_contact_sheet.png', (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.85, 0.96)),
    ('v16_push_dr_showcase.gif', 'v16_push_dr_contact_sheet.png', (0.07, 0.21, 0.36, 0.51, 0.56, 0.68, 0.73, 0.85, 0.95)),
]:
    gif = Image.open('$VAL_DIR/' + gif_name)
    n = gif.n_frames
    imgs = []
    for f in fracs:
        gif.seek(min(n - 1, int(n * f)))
        imgs.append(gif.convert('RGB'))
    w, h = imgs[0].size
    sheet = Image.new('RGB', (w * 3, h * 3))
    for i, im in enumerate(imgs):
        sheet.paste(im, ((i % 3) * w, (i // 3) * h))
    sheet.save('$VAL_DIR/' + png_name)
    print('Saved contact sheet:', '$VAL_DIR/' + png_name)
" 2>&1 | tee -a "$LOG_FILE"

echo "=== v16 FULL PIPELINE COMPLETE ===" | tee -a "$LOG_FILE"
