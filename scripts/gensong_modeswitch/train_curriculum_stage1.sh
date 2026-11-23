#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-TwoWheelCurriculum --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_two_wheel_v1 --agent.resume True --agent.load-run 2026-11-11_11-34-09 --agent.load-checkpoint model_3999.pt --agent.run-name curriculum_stage1
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_curriculum_stage1/ | head -n 1)
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
.venv/bin/python scripts/gensong_modeswitch/evaluate_curriculum_initial.py "$checkpoint"
