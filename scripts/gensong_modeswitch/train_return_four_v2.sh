#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-ReturnFour --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_two_wheel_v1 --agent.resume True --agent.load-run 2026-11-13_16-56-35_return_four --agent.load-checkpoint model_11995.pt --agent.run-name return_four_v2
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_return_four_v2/ | head -n 1)
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
.venv/bin/python scripts/gensong_modeswitch/evaluate_return_four_v2.py "$checkpoint" logs/training/gensong_return_four_v2_stationary.json 0 0
.venv/bin/python scripts/gensong_modeswitch/evaluate_return_four_v2.py "$checkpoint" logs/training/gensong_return_four_v2_forward.json 0.3 0
.venv/bin/python scripts/gensong_modeswitch/evaluate_return_four_v2.py "$checkpoint" logs/training/gensong_return_four_v2_backward.json -0.3 0
.venv/bin/python scripts/gensong_modeswitch/evaluate_return_four_v2.py "$checkpoint" logs/training/gensong_return_four_v2_turn.json 0 0.3
if .venv/bin/python - <<'PY'
import json,sys
names=('stationary','forward','backward','turn')
results={n:json.load(open(f'logs/training/gensong_return_four_v2_{n}.json')) for n in names}
ok=all(r['successful_four_contact_count'] >= 26 and r['mean_abs_velocity_error_before_reset'] < .12 and r['mean_abs_yaw_rate_error_before_reset'] < .12 for r in results.values())
print('CONTINUATION_GATE',{'continue':ok,'success_counts':{n:r['successful_four_contact_count'] for n,r in results.items()}},flush=True)
sys.exit(0 if ok else 1)
PY
then
 run_name=$(basename "$run_dir")
 ckpt_name=$(basename "$checkpoint")
 .venv/bin/train Mjlab-Gensong-EasyWheel-ReturnFour --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_two_wheel_v1 --agent.resume True --agent.load-run "$run_name" --agent.load-checkpoint "$ckpt_name" --agent.run-name return_four_v2_continued
else
 echo 'Gate not met; training stopped for review.'
fi
