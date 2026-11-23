#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-ReturnReplay --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_two_wheel_v1 --agent.resume True --agent.load-run 2026-11-13_19-02-36_return_four_v2 --agent.load-checkpoint model_13994.pt --agent.run-name return_replay_v1
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_return_replay_v1/ | head -n 1)
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
export GENSONG_RETURN_CHECKPOINT="$checkpoint"
for spec in 'stationary 0 0 1234' 'forward 0.3 0 1234' 'backward -0.3 0 1234' 'turn_left 0 0.3 1234' 'turn_right 0 -0.3 1234' 'turn_left_seed2026 0 0.3 2026' 'turn_right_seed2026 0 -0.3 2026'; do
 read -r label vx wz seed <<< "$spec"
 .venv/bin/python scripts/gensong_modeswitch/evaluate_full_cycle_blend.py "logs/training/gensong_full_cycle_replay_v1_${label}.json" "$vx" "$wz" 25 "$seed"
done
