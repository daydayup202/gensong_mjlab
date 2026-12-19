# Unit00 P2 复现与接口

[中文实测报告和原始数据](../../../docs/benchmarks/unit00_p2/README.md)。所有命令从 RL 仓库根目录执行。本机使用已有项目环境，见归档 config.json。纯仿真，未接设备，未训练。P1 模型与原 handv2 任务均无需修改。

## 重算归档与测试

```bash
export PYTHONPATH="$PWD/src:$PWD"
P="$HOME/work/gensong_mjlab/.venv/bin/python"
S=scripts/gensong_unit00_bare_flange/benchmark
D=docs/benchmarks/unit00_p2
"$P" "$S/evaluate.py" "$D" --engines
"$P" "$S/plot.py" "$D"
FORCE_CPU=1 "$P" -m pytest -q tests/test_unit00_benchmark.py \
  tests/test_gensong_unit00_bare_flange.py tests/test_asset_zoo.py
```

重算只需 RL 环境和归档数据。绘图另用 matplotlib 和 Noto Sans CJK JP。评测器会覆盖同名汇总和 CSV。复测数据在 replicate/，共用主目录的 command.npz、reference.npz、pd.npz。可将这三个文件与 replicate/ 内的四份原始采集文件复制到新目录，运行 evaluate.py 新目录。

## 重新采集

本机依赖 Docker 镜像 kuavo_ros2_humble_dev_env:local、Humble 底层工作区 BASE（含 install、build 和符号链接指向的 third_party）、WBC 的 build_humble 和 install_humble。使用本机已有构建，overlay 源提交固定为 beadf6cc204690ed1dac147e0ad414376fef2afc。归档 image.txt 和 stack.sha256 提供镜像、动态库、模型与 wheel 的校验值。若换机器需要先恢复匹配的 Humble 构建，采集脚本不会改写或原地重建这些目录。

```bash
export WBC="$HOME/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test"
export BASE="$HOME/leju/kuavo-ros2"
export WHEEL_DIR="$HOME/.cache/unit00-p2-wheel"
mkdir -p "$WHEEL_DIR"
python3 -m pip download --no-deps --only-binary=:all: --platform manylinux_2_27_x86_64 \
  --python-version 310 -d "$WHEEL_DIR" mujoco==3.7.0
OUT=$(mktemp -d "$PWD/unit00-p2.XXXXXX")
"$P" "$S/../verify_asset.py" --wbc "$WBC"
"$P" "$S/simulate.py" "$OUT" --warp --contact-probe | tee "$OUT/simulation.log"
bash "$S/run_wbc.sh" "$OUT"
"$P" "$S/evaluate.py" "$OUT" --engines
"$P" "$S/plot.py" "$OUT"
```

无 CUDA 时去掉两个仿真选项，保留原生 NoSlip 开关对照。下载 wheel 只在容器启动前进行。run_wbc.sh 使用 network none、私有 IPC、无设备映射、ROS_DOMAIN_ID=224 和 ROS_LOCALHOST_ONLY=1。BASE、WBC、脚本与 wheel 均只读。只运行 SQP、target、WBC 和 Python MuJoCo 节点，禁用手柄、动作库和真实模式。采集检查节点集合、唯一的 joint_cmd 发布和订阅端。不要直接在宿主启动 capture.py。启动失败查看 OUT/launch.log 和终端异常，若配时失败或发现过期策略，整轮作废并在新目录重跑。

prepare.py 在容器临时目录生成控制专用 launch 和调度组件。复用 CMake 记录的编译参数、节点 main 和原动态库。lockstep.inc 等待精确 sensor_time，调用原始 update 后，Python 收到该拍 joint_cmd 才积分。没有覆盖控制算法。MPC 仍独立异步求解，已配时后每步 2 ms。启动 4 模式 100 拍用于获得有效时钟样本，随后通过 /mobile_manipulator_mpc_control 切换 5，第 600 拍请求暂存并激活。此时已越过原控制器最初 1 s 的目标锁定。原栈依据为 humanoidController_wheel_wbc.cpp 的 1401、2436、2768、2812、3060 行附近，以及 MobileManipulatorReferenceManager.cpp 的 3544、3749、4483、4556、4673、4716 行附近。

## 共用轨迹和评分

- command.npz 的 times、pos 是 4064 个时间点和 19 轴 rad 输入。时间先按 TimedPoint 的 float32 量化再扩展为 float64。位置为五次平滑过渡与有包络的变频余弦，4 ms 间隔，最后间隔 2 ms。首段含 250 ms 零位前缀。服务 /mobile_manipulator_stage_timed_joint_path 使用单条 planner_index=4、frame=1，/mobile_manipulator_activate_timed_joint_path 使用返回的 ticket。传输只接受位置。以右侧区间斜率计算速度，末点为零，线性插值位置，和 MPC 参考管理器一致。不会把内部优化目标替换为评分目标。
- reference.npz 的 t、q、dq、trajectory 是释放起 0 至 16 s 的 8001 帧原始参考、rad、rad/s 和窗口标识。仿真状态先采样后施力，最后一帧用于端点评分。固定底盘的 state、vel 为 [8001,23]，前四项是左右驱动轮和两随动轮，后 19 项顺序见 config.json。free_* 额外在最前面保留 x、y、yaw，只作引擎诊断。tau 为 [8001,19] 施加限幅后力矩 N·m。指令哈希覆盖实际传入节点的时间和位置，采用逐行拼接小端 float64 的 SHA-256。
- PD 使用上游 run_ssot_matrix_acceptance.sh 的 real_parity 本体与手臂增益，并与 WBC 每拍下发增益复核。公式为 clip(KP × (q_ref − q) + KD × (dq_ref − dq), ±limit)。KP、KD、限幅分别以 N·m/rad、N·m·s/rad、N·m 记录。无重力、摩擦、积分或其他前馈。WBC 的 drive 为 [8001,5,19]，依次是目标位置、速度、前馈力矩、KP、KD。仿真用相同的驱动力矩公式再加 WBC 前馈后一起限幅。GENSONG_SIM_LEG_PT_MASK 全 1，不另加 qfrc_bias。
- mrt.csv 无表头，列序为控制拍号 k、MPC 模式、quick、外部手臂轨迹使能、MPC 使能、当前策略起点秒数、19 个经过限制的 MRT 关节位置、配时有效位、时钟偏差秒数。wbc.npz 的 debug 记录 /hug/body_joint_reference_debug 的 initTime、epoch、路径总时长、终点 19 轴，origin 为释放拍号。相对时间为 k × 0.002 − epoch − 0.25。入口严格检查序列、零初态、票据、时钟覆盖、模式、非冻结输出、策略年龄、力矩以及同模型全程重放。动态重放最大允许分量差 1e-8，此阈值不用于放宽指标比较。
- 引擎对照以相同积分步和参考重算各自 PD，保留各后端原始时钟。off 表示原生 NoSlip=0，native 表示原生 NoSlip=1，固定底盘 native 共用 pd.npz。--contact-probe 另做固定底盘禁用接触的诊断，终端最后两行见 contact_probe.txt。

## 后续仿真策略接入

使用 protocol.plant(SCENE_XML) 和 mj.MjData 零初态。protocol.preview(ref, i) 提供 t 到 t+0.300 s 共 151 个网格点的 q、dq，末端保持。各方可用同一份原始路径，MPC 的 timeHorizon 为 0.3 s，纯 PD 只取当前点。RL 也应限制预览，不得从留出段调参。每拍缓存实际输入和积分前状态，并记录最终施加的力矩。以下保存约定中的 q_in、dq_in、ids 为策略调用端记录，state、vel、tau、t 为实测数组。

```python
import mujoco as mj
import numpy as np
from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import BODY_JOINTS
from scripts.gensong_unit00_bare_flange.benchmark.protocol import command_id

np.savez_compressed("candidate.npz", t=t, state=state, vel=vel, tau=tau,
    names=BODY_JOINTS, version=mj.__version__, command=command_id(times, pos),
    ref_q=q_in, ref_dq=dq_in, ref_trajectory=ids, preview_s=0.3)
```

在归档副本或新采集目录执行 `"$P" "$S/evaluate.py" "$OUT" --candidate candidate.npz`，查看 rl_vs_wbc.csv。必须逐帧完整覆盖相同网格，不插值补帧。输入声明不能替代对策略代码是否超范围预览的审计。这里只验证过导入接口，未训练或评测 RL 策略。
