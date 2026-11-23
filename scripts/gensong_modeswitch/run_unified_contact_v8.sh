#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_unified_contact_v8.py
run_dir=$(.venv/bin/python -c "from pathlib import Path; print(max(Path('logs/rsl_rl/gensong_unified_v1').glob('*_stage1_contact_v8'), key=lambda p:p.stat().st_mtime))")
checkpoint=$(.venv/bin/python -c "from pathlib import Path; import sys; print(max(Path(sys.argv[1]).glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1])))" "$run_dir")
for seed in 3001 4001; do
 for dv in 0 0.15 0.25; do
  .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_push_v1.py "$checkpoint" "$run_dir/eval_seed_${seed}_dv_${dv}.json" --warm-reference --seed "$seed" --num-envs 32 --push-dv "$dv"
 done
done
