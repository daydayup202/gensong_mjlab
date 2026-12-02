#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

BERXEL_ROOT="${BERXEL_PYTHON_ROOT:-/home/robot-zhao/work/FoundationPose-camera_live/camera_calibration/berxel_recalibrate_yuuu/BerxelPython}"
export LD_LIBRARY_PATH="${BERXEL_ROOT}/BerxelSdkDriver/libs/linux:/home/robot-zhao/Drive/BerxelSDK/libs:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export DISPLAY="${DISPLAY:-:0}"

cd "${REPO_ROOT}"
exec uv run --no-sync python scripts/gensong_handv2/imitate_webcam.py --source berxel "$@"
