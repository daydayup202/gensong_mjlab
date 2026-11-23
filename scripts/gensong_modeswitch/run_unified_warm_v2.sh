#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/python scripts/gensong_modeswitch/train_unified_warm_v2.py
run_dir=$(ls -td logs/rsl_rl/gensong_unified_v1/*_stage1_warm_v2/ | head -n 1)
for checkpoint in "${run_dir}"model_*.pt; do
 label=$(basename "$checkpoint" .pt)
 for seed in 1234 2026; do
  .venv/bin/python scripts/gensong_modeswitch/evaluate_unified_stage1.py "$checkpoint" "${run_dir}${label}_eval_${seed}.json" --warm-reference --seed "$seed" --num-envs 32 --phase-steps 300
 done
done
.venv/bin/python - "$run_dir" <<'PY'
import json, sys
from pathlib import Path
run=Path(sys.argv[1]);candidates=[]
for ckpt in run.glob('model_*.pt'):
 paths=[run/f'{ckpt.stem}_eval_{seed}.json' for seed in (1234,2026)]
 if not all(p.exists() for p in paths): continue
 evaluations=[json.loads(p.read_text()) for p in paths]
 counts=[d['full_cycles_pass_count'] for d in evaluations]
 two_counts=[d['phases'][1]['phase_pass_count'] for d in evaluations]
 candidates.append({'checkpoint':str(ckpt),'full_pass_counts':counts,'first_lift_counts':two_counts})
if not candidates:raise RuntimeError('No completed checkpoint evaluations')
best=max(candidates,key=lambda c:(min(c['full_pass_counts']),sum(c['full_pass_counts']),min(c['first_lift_counts'])))
status={'best':best,'all':candidates,'stage2_ready':min(best['full_pass_counts'])>=29,
        'criterion':'At least 29/32 complete 4W-2W-4W-2W-4W phases in each of two seeds, no disturbances.'}
(run/'stage1_status.json').write_text(json.dumps(status,indent=2)+'\n')
print('STAGE1_STATUS='+json.dumps(status),flush=True)
PY
