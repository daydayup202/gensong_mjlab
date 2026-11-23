#!/usr/bin/env bash
set -euo pipefail

cd /home/robot-zhao/work/gensong_mjlab
export PYTHONPATH="scripts/gensong_modeswitch:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0

PY=.venv/bin/python
RUN_DIR="logs/rsl_rl/gensong_unified_v1/2026-11-21_00-16-34_stage2_narrow_sym_stable_v15"
LOG_FILE="logs/training/gensong_v15_eval.log"

echo "=== [1/3] Screening model_500..1499 in $RUN_DIR ===" | tee "$LOG_FILE"
$PY scripts/gensong_modeswitch/screen_v15_checkpoints.py "$RUN_DIR" --speed 0.4 --num-envs 32 2>&1 | tee -a "$LOG_FILE"

BEST_CKPT=$($PY -c "import json; print(json.load(open('$RUN_DIR/checkpoint_screening_v15.json'))['best'])")
echo "=== [2/3] Full double-seed validation on $BEST_CKPT ===" | tee -a "$LOG_FILE"
VAL_DIR="$RUN_DIR/validation_v15"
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

echo "=== [3/3] Rendering 12-segment MP4 + contact sheet on $BEST_CKPT ===" | tee -a "$LOG_FILE"
MP4_OUT="$VAL_DIR/v15_narrow_sym_4w2w_0p4.mp4"
$PY scripts/gensong_modeswitch/render_unified_4w2w.py "$BEST_CKPT" "$MP4_OUT" --seed 5001 --speed 0.4 2>&1 | tee -a "$LOG_FILE"

$PY -c "
from PIL import Image
gif = Image.open('$VAL_DIR/v15_narrow_sym_4w2w_0p4.gif')
n = gif.n_frames
indices = [int(n * f) for f in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.85, 0.96)]
imgs = []
for idx in indices:
    gif.seek(min(n - 1, idx))
    imgs.append(gif.convert('RGB'))
w, h = imgs[0].size
sheet = Image.new('RGB', (w * 3, h * 3))
for i, im in enumerate(imgs):
    sheet.paste(im, ((i % 3) * w, (i // 3) * h))
sheet.save('$VAL_DIR/v15_contact_sheet.png')
print('Saved contact sheet:', '$VAL_DIR/v15_contact_sheet.png')
" 2>&1 | tee -a "$LOG_FILE"

echo "=== v15 EVAL PIPELINE COMPLETE ===" | tee -a "$LOG_FILE"
