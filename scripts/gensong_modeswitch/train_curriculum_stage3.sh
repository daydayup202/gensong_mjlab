#!/usr/bin/env bash
set -euo pipefail
cd /home/robot-zhao/work/gensong_mjlab
export PYTHONUNBUFFERED=1
.venv/bin/train Mjlab-Gensong-EasyWheel-TwoWheelCurriculum --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.save-interval 500 --agent.logger tensorboard --agent.experiment-name gensong_two_wheel_v1 --agent.resume True --agent.load-run 2026-11-13_07-30-45_curriculum_stage2 --agent.load-checkpoint model_7997.pt --agent.run-name curriculum_stage3
run_dir=$(ls -td logs/rsl_rl/gensong_two_wheel_v1/*_curriculum_stage3/ | head -n 1)
checkpoint=$(printf '%s\n' "${run_dir}"model_*.pt | sort -V | tail -n 1)
.venv/bin/python scripts/gensong_modeswitch/evaluate_curriculum_stage3.py "$checkpoint" logs/training/gensong_curriculum_stage3_stationary.json 0 0
.venv/bin/python scripts/gensong_modeswitch/evaluate_curriculum_stage3.py "$checkpoint" logs/training/gensong_curriculum_stage3_forward.json 0.3 0
.venv/bin/python scripts/gensong_modeswitch/evaluate_curriculum_stage3.py "$checkpoint" logs/training/gensong_curriculum_stage3_backward.json -0.3 0
.venv/bin/python scripts/gensong_modeswitch/evaluate_curriculum_stage3.py "$checkpoint" logs/training/gensong_curriculum_stage3_turn.json 0 0.3
