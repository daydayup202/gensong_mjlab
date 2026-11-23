#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-ReturnFour --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_two_wheel_v1 --agent.resume True --agent.load-run 2026-11-13_13-27-21_curriculum_stage3 --agent.load-checkpoint model_9996.pt --agent.run-name return_four
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_return_four/ | head -n 1)
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
.venv/bin/python scripts/gensong_modeswitch/evaluate_return_four.py "$checkpoint" logs/training/gensong_return_four_stationary.json 0 0
.venv/bin/python scripts/gensong_modeswitch/evaluate_return_four.py "$checkpoint" logs/training/gensong_return_four_forward.json 0.3 0
.venv/bin/python scripts/gensong_modeswitch/evaluate_return_four.py "$checkpoint" logs/training/gensong_return_four_backward.json -0.3 0
.venv/bin/python scripts/gensong_modeswitch/evaluate_return_four.py "$checkpoint" logs/training/gensong_return_four_turn.json 0 0.3
