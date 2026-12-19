#!/usr/bin/env bash
set -eo pipefail
if [[ "${1:-}" != --inside ]]; then
  test -f "$1/command.npz" || { echo "Run simulate_mobile.py OUT first"; exit 1; }
  test ! -f "$1/wbc_mobile.npz" || { echo "Use a fresh OUT or remove wbc_mobile.npz"; exit 1; }
  : "${WBC:?set WBC to the Humble overlay workspace}"
  : "${WHEEL_DIR:?directory with mujoco 3.7.0 cp310 wheel}"
  BASE=${BASE:-$HOME/leju/kuavo-ros2}
  SCRIPT_DIR="$(realpath "$(dirname "$0")")"
  P5_DIR="$(realpath "$SCRIPT_DIR/../p5_cartesian")"
  test "$(git -C "$WBC" rev-parse HEAD)" = beadf6cc204690ed1dac147e0ad414376fef2afc
  python3 "$SCRIPT_DIR/../build_asset.py" --wbc "$WBC" --check
  docker image inspect --format '{{.Id}}' kuavo_ros2_humble_dev_env:local > "$1/image.txt"
  docker run --rm --network none --ipc private --cap-drop ALL --security-opt=no-new-privileges \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e ROS_DOMAIN_ID=224 -e ROS_LOCALHOST_ONLY=1 \
    -e P6_TASK_MODE="${P6_TASK_MODE:-tuned_soft_torso}" \
    -v "$BASE:/workspace:ro" -v "$WBC:/ws:ro" -v "$WHEEL_DIR:/wheels:ro" \
    -v "$P5_DIR:/p5:ro" -v "$SCRIPT_DIR:/p6:ro" -v "$(realpath "$1"):/out" \
    --entrypoint bash kuavo_ros2_humble_dev_env:local /p6/run_wbc_p6.sh --inside
  exit
fi
[[ -f /.dockerenv && "$ROS_DOMAIN_ID" = 224 && "$ROS_LOCALHOST_ONLY" = 1 && "$(ls /sys/class/net)" = lo ]]
cd /tmp
export PYTHONDONTWRITEBYTECODE=1 GENSONG_ASSET_ROOT=/ws/gensong_asseets
export OPENBLAS_NUM_THREADS=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
source /opt/ros/humble/setup.bash
source /workspace/install/local_setup.bash
source /ws/install_humble/local_setup.bash
export PYTHONPATH=/p6:/p5:/ws/gensong_asseets:/ws/src/humanoid_controllers/launch:$PYTHONPATH
python3 -m pip install --no-index --no-deps --target /tmp/mj /wheels/mujoco-3.7.0-cp310*.whl
export PYTHONPATH=/tmp/mj:$PYTHONPATH
python3 -c 'import mujoco;print(mujoco.__version__)'
sha256sum /ws/install_humble/{humanoid_controllers/lib/libhumanoid_controllers.so,humanoid_wheel_interface/lib/libhumanoid_wheel_interface.so,humanoid_wheel_wbc/lib/libhumanoid_wheel_wbc.so} \
  /ws/gensong_asseets/robots/unit00/{task.info,body_abs.urdf} \
  /ws/gensong_asseets/composed/unit00/bare_flange/{scene_friction.xml,tool_inertial.json} \
  /wheels/mujoco-3.7.0-cp310*.whl > /out/stack.sha256
python3 /p6/prepare_p6.py
export GENSONG_SIM_REAL_PARITY=1 GENSONG_SIM_LEG_PT_MASK=1,1,1,1,1 GENSONG_STICTION_COMP=1
export GENSONG_BODY_PT_KP=2200,2000,1600,1200,900 GENSONG_BODY_PT_KD=120,110,90,70,50
export GENSONG_ARM_PT_KP=750,650,500,360,150,120,120 GENSONG_ARM_PT_KD=25,20,15,10,8,6,6
export GENSONG_ARM_COULOMB_FF=0,0,0,0,0,0,0 GENSONG_ARM_PT_KI=0,0,0,0,0,0,0
sed -E 's@filename="[^"]*?/gensong_asseets/@filename="/ws/gensong_asseets/@g' \
  /ws/gensong_asseets/robots/unit00/body_abs.urdf > /tmp/body.urdf
TASK_EXTRA=()
if [[ "${P6_TASK_MODE:-tuned_soft_torso}" = "tuned_soft_torso" ]]; then
  python3 /p5/tune_task.py --keep-soft-torso /ws/gensong_asseets/robots/unit00/task.info /tmp/task_tuned.info
  cp /tmp/task_tuned.info /out/task_run.info
  TASK_EXTRA=(task_file:=/tmp/task_tuned.info)
elif [[ "${P6_TASK_MODE:-}" = "tuned" ]]; then
  python3 /p5/tune_task.py /ws/gensong_asseets/robots/unit00/task.info /tmp/task_tuned.info
  cp /tmp/task_tuned.info /out/task_run.info
  TASK_EXTRA=(task_file:=/tmp/task_tuned.info)
fi
ros2 launch /tmp/p6.launch.py robot_model:=unit00 ee:=bare_flange ee_mode:=passive \
  urdf_file:=/tmp/body.urdf lib_folder:=/tmp/libs mpc_control_mode:=3 \
  "${TASK_EXTRA[@]}" \
  gensong_initial_base_x:=0 gensong_initial_base_y:=0 use_joystick:=false \
  startup_home_enabled:=true start_motion_library:=false > /out/launch.log 2>&1 &
pid=$!
trap 'kill -INT "$pid" 2>/dev/null || true' EXIT
set -o pipefail
python3 -u /p6/capture_wbc_p6.py | tee /out/capture.log
