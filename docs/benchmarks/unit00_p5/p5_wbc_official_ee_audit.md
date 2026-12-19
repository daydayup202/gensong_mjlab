# Unit00 V2.2 跨仓专项核查与同方法复测报告：MPC + WBC 末端测试口径审计 vs IK + 100 Hz RL 同台对比

> **核心结论摘要**：
> 1. **为什么用户印象中 MPC + WBC 末端误差在 `~0.4–2 mm`，而 P5 18 s 报告中为 `7.94 / 8.35 mm`、`2.94° / 2.20°`？** 跨仓只读核查 `kuavo-ros2` 官方末端验收体系并逐行审计 P5 采集代码后，原因被精确锁定为**“1 项实质性配置偏差 + 3 项口径与工况差异”**（不存在坐标/欧拉角/力矩律/时钟同步 Bug）：
>    - **实质性配置偏差（占 P5 误差的 ~35%）**：P5 `run_wbc_p5.sh` 加载了仓库默认未调优的 `unit00/task.info`（`endEffector.muWeights = [10, 10, 10, 120, 120, 120]`，且开启了 `armPostureTracking` / `eeJointBias` / `selfDistanceConstraint` 搬箱姿态偏置），而 `kuavo-ros2` 官方末端验收脚本 `run_ssot_matrix_acceptance.sh` 每次运行都会动态执行 `synthesize_tuned_task()` 将末端位置权重提高 **18×–22×**（`[180, 420] / [220, 500]`）、关闭姿态偏置约束并提高 WBC 加速度任务刚度 **1.4×–3×**。在 P5 18 s 轨迹上套用官方调优 `task.info` 重跑后，MPC + WBC 全段位置 RMSE 由 **`7.935 / 8.347 mm` 降至 `5.392 / 5.278 mm`**（下降 **32%–37%**），姿态 RMSE 由 **`2.941° / 2.199°` 降至 `2.161° / 1.482°`**（下降 **27%–33%**）。
>    - **官方“0.4–2 mm”的统计口径真相**：`kuavo-ros2` 官方四段验收（`gensong_handv2_acceptance_test.py`）中，`0.02 mm`（Ideal 无摩擦）或 `0.36–0.64 mm`（Real-Parity 摩擦）是 **10 s 静态定点保持（`HOLD`）** 误差；而动态段（`SINE` / `COMBO`）主指标 **`rmse_fit = 1.5–2.1 mm`** 是经 `fit_lag_gain_rmse()` **跳过瞬态 + 去均值 + 补偿 `110–150 ms` 纯延迟 `d` + 拟合幅值衰减增益 `g`（`0.85–1.06`）** 后的波形失真残差！就在同一份官方报告中，**不扣延迟的原始 3D RMSE (`raw_3D`) 实为 `28.90 mm`**（Ideal ±80 mm `unit00__bare_flange`）与 **`16.52 mm`**（Real-Parity ±40 mm `unit00__dexterous_hand_v2`）。此外，官方测试采用 `ArmOnly (mode=1)`、末端姿态全程锁定 `[0,0,0,1]` 且**不统计姿态误差**。
> 2. **严格按 `kuavo-ros2` 官方末端测试方法与 181.5 s 四段轨迹（Real-Parity `±40 mm / 0.75 Hz`, `lead=0.0`, 20 Hz 无前瞻流，`NoSlip=1`）三方同台实测结果**（三方原生 MuJoCo 重放误差均为 **`replay_max = 0.00e+00 <= 1e-8`**）：
>    - **真实 MPC + WBC（官方调优 `task.info` + `ArmOnly` 模式 1）**：精准复现 `kuavo-ros2` 官方 §7.1 水平——`HOLD abs_RMS = 0.394 / 0.395 mm`、`P2P max_end = 1.772 mm / overshoot = 5.110 mm / settle = 0.15 s`、`SINE fit (z/x/y) = 0.74 / 0.98 / 0.65 mm`（`lag = 130 / 115 / 110 ms`）、`COMBO 3D fit = 1.53 / 1.48 mm`、**`COMBO raw 3D = 14.79 / 14.78 mm`**，动态段固定姿态漂移达 **`1.598° / 1.590°`**（`SINE-z` 达 `2.42°`）。
>    - **零样本 IK + 100 Hz RL（`model_4750.pt`，严格因果无前瞻，同受 20 Hz 流驱动）在官方口径 A 与原始无时移口径 B 上全面胜出**：
>      - **官方口径 A**：`HOLD abs_RMS = 0.220 / 0.133 mm`（比 WBC 低 **1.8×–3.0×**，漂移 `0.008 / 0.015 mm` 低 **11×–30×**）、`P2P max_end = 0.212 mm`（低 **8.4×**）/ `overshoot = 0.096 mm`（低 **53×**）/ `settle = 0.15 s`、`SINE fit (z/x/y) = 0.22 / 0.10 / 0.13 mm`（低 **3.4×–9.8×**，增益 `0.995–1.007` 零衰减，延迟 `70 ms` 减半）、`COMBO 3D fit = 0.41 / 0.23 mm`（低 **3.7×–6.4×**）。
>      - **原始无时移口径 B**：`COMBO raw 3D = 8.126 / 8.240 mm`（比 WBC `14.816 / 14.810 mm` 低 **1.8×**）、动态段姿态保持 RMSE **`0.076° / 0.082°`**（比 WBC `1.598° / 1.590°` 低 **19.4×–21.0×**！）；误差拆解显示 `IK` 误差仅 `0.000001 mm`（1 nm），`RL` 底层动态位置跟踪误差仅 **`0.597 / 0.536 mm`**（其余 `8.66 mm` 纯粹源自 20 Hz 无前瞻流本身的因果平滑滞后）。
> 3. **修正后 P5 18 s 6-DoF 基准结论不变**：即使为 MPC + WBC 补齐官方调优 `task.info` 将其误差压低至 `5.392 / 5.278 mm` 与 `2.161° / 1.482°`，零样本 IK + 100 Hz RL（`1.231 / 1.226 mm`、`0.218° / 0.191°`）仍在全部窗口保持 **4.3×–4.4× 位置优势与 7.8×–9.9× 姿态优势**。

---

## 1. `kuavo-ros2` 官方末端测试脚本清单与精确方法（严格只读核查）

在 `/home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test`（固定提交 `beadf6cc204690ed1dac147e0ad414376fef2afc`，全程 `git status` 保持 100% 干净）中定位到全部末端测试与验收链路如下：

### 1.1 脚本与已有验收产物清单

| 类型 | 路径（`kuavo-ros2` 相对路径） | 作用与关键特征 |
| :--- | :--- | :--- |
| **官方主验收脚本** | `src/humanoid_controllers/scripts/gensong_handv2_acceptance_test.py` | 唯一现行 SSOT / 真机统一 4 段末端验收脚本（`PREFLIGHT / HOLD / P2P / SINE / COMBO`），20 Hz 发布 `/mm/two_arm_hand_pose_cmd` |
| **仿真矩阵启动脚本** | `src/humanoid_controllers/scripts/run_ssot_matrix_acceptance.sh` | 驱动 `unit00 / unit01 × 4 EE` 验收，含核心函数 `synthesize_tuned_task()` 动态覆写 `task.info`，支持 `SIM_MODE=ideal`（`±80 mm`, `scene.xml`）与 `SIM_MODE=real_parity`（`±40 mm`, `scene_friction.xml` + R15/4d PT） |
| **Unit-01 专项验收** | `src/humanoid_controllers/scripts/run_unit01_ssot_sim_acceptance.sh` | Exp A（原生 `task.info`）/ Exp B（Ideal 调优）/ Exp C（Real-Parity 调优）对照脚本 |
| **真机 5 轮稳定性** | `src/gensong_hal/scripts/run_handv2_5run_acceptance.sh` | 真机 HAL + MPC/WBC 5 轮连续调用 `gensong_handv2_acceptance_test.py`（`±40 mm, 0.75 Hz, lead=0`） |
| **验收报告与日志** | `docs/SSOT_12COMBO_EE_ACCEPTANCE_REPORT.md`、`outputs/ssot_12combo_acceptance/unit00__bare_flange/`、`outputs/ssot_develop_sync_2x3/real_parity/` | 含 `unit00__bare_flange` Ideal 验收（`HOLD 0.02 mm`, `COMBO fit 2.09/2.11 mm`, `COMBO raw 28.90 mm`）及 `develop 1683ddc9` 同步后 2×3 Real-Parity 验收（`unit00` `HOLD 0.36~0.64 mm`, `COMBO fit 1.60~1.76 mm`, `raw 16.52 mm`） |
| **GUI / 历史脚本** | `src/humanoid_controllers/scripts/gensong_mode_gui.py`、`gensong_acceptance_test.py`、`eef_ablation_online_v3.py`、`docs/eef_tracking_test_20261022/eef_sine_test.py` | 均采用 `mpc_control_mode = 1 (ArmOnly)` + `/mm/two_arm_hand_pose_cmd (frame=2)`，与主验收一致 |

### 1.2 官方 `gensong_handv2_acceptance_test.py` 精确方法拆解

| 维度 | `kuavo-ros2` 官方末端验收精确实现 | 源码依据 |
| :--- | :--- | :--- |
| **启动与模式** | 以 `mpc_control_mode:=3` 启动完成 `startup_home`，测试开始时调用 `/mobile_manipulator_mpc_control(1)` 切入 **`ArmOnly`（模式 1，底盘硬锁）**；**不调用** `focus_ee` / `focus_z` / `reset_torso` | `run_ssot_matrix_acceptance.sh:328`、`gensong_handv2_acceptance_test.py:694,811`、`MobileManipulatorReferenceManager.cpp:4400` |
| **动态权重调优** | 启动前由 `synthesize_tuned_task()` 将默认 `unit00/task.info` 覆写为 `task_run.info`：`endEffector.muWeights` `[10,120]→[180,420]`、`finalEndEffector` `[10,120]→[220,500]`、关闭 `eeJointBias` / `armPostureTracking` / `selfDistanceConstraint` / `selfCollision`、提高 `armAccelTask` / `lowJointAccelTask` / `torsoTracking` / `baseCost` 刚度、`sqpIteration=2` | `run_ssot_matrix_acceptance.sh:60-190` |
| **话题与坐标系** | **20 Hz** 发布 `kuavo_msgs/TwoArmHandPoseCmd` 至 `/mm/two_arm_hand_pose_cmd`，`frame = 2`（`LocalFrame` 底盘系），`header.frame_id = "base_link"`；链内经 `setArmControl()` 送入在线因果 Ruckig 插值器，**无未来前瞻（`lead = 0.0`）** | `gensong_handv2_acceptance_test.py:396,519-535`、`MobileManipulatorReferenceManager.cpp:5067-5125` |
| **目标姿态** | Unit-00 甜点 `L=[0.440, +0.200, 1.000]`、`R=[0.440, -0.200, 1.000]`，四元数 **`quat_xyzw = [0, 0, 0, 1]` 全程固定不变** | `gensong_asseets/robots/unit00/robot.yaml:127-134` |
| **4 段 23 子段轨迹（总计 181.5 s）** | Real-Parity 默认 `amp = 0.04 m (±40 mm)`、`freq = 0.75 Hz`、`hold_dur = 10 s`：① `PREFLIGHT`（1+12+6 s）；② `HOLD`（1.5+12+10+12 s）；③ `P2P` 6 段阶跃（`init→sweet` 12 s、`R+3cm z` / `back` / `L+3cm y` / `back` 各 4 s、`sweet→init` 12 s）；④ `SINE`（`z→x→y`，每轴 settle 12/4/4 s + 正弦 12 s）；⑤ `COMBO`（settle 4 s + 20 s `x-z` 圆 `r=24 mm` + `y` 慢正弦 `a=20 mm, 0.375 Hz`，1 s 余弦渐入 + 回位 7 s） | `gensong_handv2_acceptance_test.py:830-1178` |
| **读数与误差口径** | 订阅 `/humanoid_wheel/eePoses`（世界系）与 `/mobile_manipulator_wbc_observation/state`（底盘 `x, y, yaw`），反变换回 `base_link` 局部系；**仅评 XYZ 3D 位置误差（mm），不评姿态误差**。① `HOLD` / `P2P` 评稳态定点误差（`HOLD` 跳过首 1 s，`P2P` 取末 0.5 s 均值）；② `SINE`（跳过首 0.75 s）与 `COMBO`（跳过首 1.5 s）主指标 **`rmse_fit`** 由 `fit_lag_gain_rmse()` 去均值后在 10 ms 网格拟合 $y_{\text{dm}}(t) \approx g \cdot x_{\text{dm}}(t - d)$，扣除了延迟 $d$ 与幅值衰减 $g$；同步打印未扣延迟的 `raw_rmse` / `raw_3D`（report-only） | `gensong_handv2_acceptance_test.py:166-174,217-362` |

---

## 2. P5 18 s 中 MPC + WBC 误差偏大（`7.94 / 8.35 mm`、`2.94° / 2.20°`）的客观归因审计

逐行比对 [capture_wbc.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p5_cartesian/capture_wbc.py) / [run_wbc_p5.sh](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p5_cartesian/run_wbc_p5.sh) 与 `kuavo-ros2` 官方链路，审计结论如下：

### 2.1 已排除的疑似 Bug（验证 100% 无误）
- **坐标系与法兰偏置**：`frame=1`（`base_link` 局部系）在固定底盘零位与世界系重合至 `< 1e-6 m`，`left_tool_flange` / `right_tool_flange` 与 URDF 严格一致。
- **欧拉角编码与符号**：`[x, y, z, yaw, pitch, roll]` 内旋 ZYX 与 `MobileManipulatorReferenceManager` 的 `getQuaternionFromEulerAnglesZyx` 完全一致。
- **底层执行器力矩律**：`ff + kp*(q_cmd - q) + kd*(v_cmd - v)` 经 `actuator_ctrlrange` 限幅，与 `mujoco_node.cc:1825-1906` 在 `GENSONG_SIM_REAL_PARITY=1, GENSONG_SIM_LEG_PT_MASK=1,1,1,1,1` 下逐行等价。
- **时间对齐与前瞻截断**：`clock_offset_max = 0.0 s`，在 `single_arm` / `dual_wholebody` / `heldout_dynamic` 上的最佳互相关滞后仅 `+2 ~ +4 ms`（1–2 拍），且 `0.30 s` 前瞻完整无截断。

### 2.2 真实归因拆解（1 项实质性配置偏差 + 3 项方法学与工况差异）

1. **实质性配置偏差（P5 未应用官方 `synthesize_tuned_task()` 权重调优，导致 P5 误差被放大 ~1.5×）**：
   - P5 `run_wbc_p5.sh` 未传 `task_file:=...`，直接加载了仓库默认的 `gensong_asseets/robots/unit00/task.info`（兼容乐聚 s60 / 搬箱默认值），与官方末端验收 `task_run.info` 存在显著参数落差：

   | 参数项 | P5 原用默认 `unit00/task.info` | `kuavo-ros2` 官方末端验收 `task_run.info` | 影响机制 |
   | :--- | :--- | :--- | :--- |
   | `endEffector.muWeights` | `[10, 10, 10, 120, 120, 120]` | **`[180, 180, 180, 420, 420, 420]`** | 位置跟踪权重低 **18×**、姿态低 **3.5×** |
   | `finalEndEffector.muWeights` | `[10, 10, 10, 120, 120, 120]` | **`[220, 220, 220, 500, 500, 500]`** | 终端位置权重低 **22×**、姿态低 **4.2×** |
   | `armPostureTracking` / `eeJointBias` / `selfDistanceConstraint` | 全部 **`true`**（`posture w=2500`） | 全部 **`false`** | 搬箱姿态软代价持续把双臂拉离目标位姿 |
   | `armAccelTask.kp` (肩2/3, 腕5/6/7) | `64 / 70` | **`140 / 95`** | WBC 臂加速度跟踪刚度低 **1.4×–2.2×** |
   | `lowJointAccelTask.kp` / `kd` | `kp=[10,15,25,20,35]`, `kd=[1..5]` | **`kp=[30,30,30,30,20]`, `kd=[6.2..5.0]`** | 下肢加速度任务偏软，加剧躯干耦合迟滞 |
   | `torsoTracking.muWeights` | `[20, 20, 20, 10, 10, 10]` | **`[120, 120, 120, 240, 360, 120]`** | 配合 `focus_z=False` 导致 `static_hold` 期间躯干持续缓慢漂移（`0.9→3.0 s` 踝/膝仍在爬行 `4°→8° / 9.7°→12.2°`），触发 `WbcEeTrimController` 速度门控（`v_gate=0.06 rad/s`） |

   - 另有一处次要细节：P5 `capture_wbc.py` 的 `PREFIX = 0.25 s` 略小于 `timeHorizon = 0.30 s`，导致 `t = 0` 释放瞬态存在约 `2.6°–3.8°` 的预瞄初值差（但 0.2 s 内即衰减，对全段影响远小于 `task.info` 权重）。

2. **统计口径差异（最易引起直觉误解的因素）**：
   - 官方报告中 `0.02 mm`（Ideal）/`0.36–0.64 mm`（Real-Parity）是 **10 s 稳态静置**；动态段 `1.5–2.1 mm` 是**去均值 + 扣 110–150 ms 延迟 + 拟合幅值衰减增益后的 `rmse_fit`**；同一官方测试的**原始无时移 `raw_3D` 高达 `14.8–28.9 mm`**，甚至比 P5 原报告的 `7.94 / 8.35 mm` 更大（因为 P5 使用了带 `0.3 s` 前瞻的离线轨迹，消除了 ~120 ms 纯滞后）。

3. **轨迹与动力学工况差异**：
   - 官方表 1（`0.02 mm`）跑在 **Ideal 无摩擦 `scene.xml`** + 仿真臂积分上，而 P5 跑在带真实谐波减速器摩擦的 **Real-Parity `scene_friction.xml`**（无臂积分）；
   - 官方轨迹全程固定姿态 `[0,0,0,1]`、`ArmOnly` 锁躯干、仅做纯 3D 位置激励且含长时停顿；P5 18 s 是连续无停顿的 **6-DoF 大角度姿态变换（±14°–±22°）+ 19 轴全身大幅下蹲（`-17 cm`）/ 前伸（`+14 cm`）/ 转腰（`±14°`）+ 高动态扫频**。

---

## 3. P5 18 s 6-DoF 基准：修正 `task.info` 前后对比

我们已通过 [tune_task.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p5_cartesian/tune_task.py) 精确复现 `run_ssot_matrix_acceptance.sh` 的 `synthesize_tuned_task()`，并在 [run_wbc_p5.sh](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p5_cartesian/run_wbc_p5.sh) 中新增 `P5_TUNED_TASK=1`，在完全相同的 P5 18 s `command.npz` 上重跑真实 MPC + WBC（产物归档于 `docs/benchmarks/unit00_p5/wbc_tuned_p5/`，原生重放 `replay_max = 0.00e+00`，零饱和，峰值力矩 `87.5%`，SQP 更新 `1549` 次 / `86.1 Hz`）：

| P5 18 s 窗口 | 指标（左 / 右，原始无时移） | 原 P5 MPC+WBC（默认 `task.info`） | **修正后 MPC+WBC（官方调优 `task.info`）** | 修正降幅 | **IK + 100 Hz RL（零样本）** | RL 相对修正后 WBC 优势 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all` (0–18 s)** | Pos RMSE (mm) | `7.935 / 8.347` | **`5.392 / 5.278`** | **-32.0% / -36.8%** | **`1.231 / 1.226`** | **4.38× / 4.31× 更低** |
| **`all` (0–18 s)** | Pos Peak (mm) | `26.050 / 23.070` | **`16.362 / 18.903`** | **-37.2% / -18.1%** | **`5.174 / 3.476`** | **3.16× / 5.44× 更低** |
| **`all` (0–18 s)** | Rot RMSE (deg) | `2.941 / 2.199` | **`2.161 / 1.482`** | **-26.5% / -32.6%** | **`0.218 / 0.191`** | **9.91× / 7.76× 更低** |
| `static_pose` (0–3 s) | Pos RMSE (mm) | `5.472 / 5.531` | **`2.856 / 3.972`** | -47.8% / -28.2% | **`0.406 / 0.488`** | **7.03× / 8.14× 更低** |
| `static_hold_1_3s` | Pos RMSE (mm) | `4.328 / 3.741` | **`2.595 / 3.124`** | -40.0% / -16.5% | **`0.283 / 0.269`** | **9.17× / 11.61× 更低** |
| `static_hold_1_3s` | Rot RMSE (deg) | `0.742 / 0.853` | **`0.770 / 0.539`** | +3.8% / -36.8% | **`0.025 / 0.021`** | **30.8× / 25.7× 更低** |
| `single_arm` (3–7 s) | Pos RMSE (mm) | `7.403 / 7.239` | **`5.257 / 3.751`** | -29.0% / -48.2% | **`0.937 / 1.246`** | **5.61× / 3.01× 更低** |
| `single_arm` (3–7 s) | Rot RMSE (deg) | `3.611 / 1.334` | **`2.777 / 0.758`** | -23.1% / -43.2% | **`0.139 / 0.175`** | **20.0× / 4.33× 更低** |
| `dual_wholebody` (7–13 s) | Pos RMSE (mm) | `7.732 / 7.828` | **`5.944 / 5.191`** | -23.1% / -33.7% | **`1.126 / 1.163`** | **5.28× / 4.46× 更低** |
| `dual_wholebody` (7–13 s) | Rot RMSE (deg) | `1.969 / 2.049` | **`1.611 / 1.611`** | -18.2% / -21.4% | **`0.188 / 0.149`** | **8.57× / 10.81× 更低** |
| `heldout_dynamic` (13–18 s) | Pos RMSE (mm) | `9.650 / 10.816` | **`5.938 / 6.871`** | **-38.5% / -36.5%** | **`1.769 / 1.549`** | **3.36× / 4.44× 更低** |
| `heldout_dynamic` (13–18 s) | Rot RMSE (deg) | `3.949 / 3.207` | **`2.666 / 2.025`** | -32.5% / -36.9% | **`0.334 / 0.281`** | **7.98× / 7.21× 更低** |

> 注：我们也额外消融了“仅提高末端权重/WBC 刚度、保留软躯干权重”方案（`P5_TUNED_TASK=soft_torso`），全段位置 RMSE 为 `5.682 / 5.661 mm`、峰值力矩升至 `96.0%`，不如官方原版 `synthesize_tuned_task()`（`5.392 / 5.278 mm`、`87.5%`）。因此官方原版调优配置即为 P5 18 s 下最公平的强基线。

---

## 4. 按 `kuavo-ros2` 官方末端测试方法与轨迹（181.5 s）三方同台实测对比

在完全相同的原生 MuJoCo 3.7.0 固定底盘 Unit-00 裸法兰 Real-Parity 物理环境（`scene_friction.xml`, `NoSlip=1`, 500 Hz）上，按 `gensong_handv2_acceptance_test.py` 完整 23 段 **181.5 s**（90,750 物理拍 / 3,630 帧 20 Hz 指令，SHA-256 `command_id` 严格一致，`amp=0.04 m`, `freq=0.75 Hz`, `lead=0.0`, 固定四元数 `[0, 0, 0, 1]`）同台闭环实测三方控制器：
1. **真实 MPC + WBC**（[capture_wbc_official_ee.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p5_cartesian/capture_wbc_official_ee.py) + [run_wbc_official_ee.sh](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p5_cartesian/run_wbc_official_ee.sh)）：隔离容器内运行官方调优 `task_run.info` + `mpc_control_mode=1 (ArmOnly)` + 20 Hz `/mm/two_arm_hand_pose_cmd (frame=2)`，1.0× 实时锁步（SQP 更新 `15,577` 次 / `85.8 Hz`，策略年龄均值 `6.92 ms` / P95 `12.0 ms`）。
2. **IK + 纯 PD** 与 **IK + 100 Hz RL（零样本 `model_4750.pt`）**（[simulate_ik_official_ee.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p5_cartesian/simulate_ik_official_ee.py)）：接收**完全相同的 20 Hz 无前瞻流**（零未来偷看、零阶段标签提示），前端采用统一的严格因果临界阻尼二阶笛卡尔整形器（`wn=45 rad/s, v_max=0.45 m/s, a_max=6.0 m/s², w_rot_max=2.0 rad/s`，等价于 MPC 内置 Ruckig 在线限幅），RL 4 步前瞻槽位仅由当前已收指令做因果常值前推填充。

### 4.1 动力学一致性校验与 `kuavo-ros2` 官方基准对齐复核

| 校验项 | `kuavo-ros2` 官方报告 §7.1（`unit00__dexterous_hand_v2` Real-Parity 参考） | **本次复现 MPC+WBC (`unit00__bare_flange`)** | **IK + 纯 PD** | **IK + 100 Hz RL（零样本）** |
| :--- | :---: | :---: | :---: | :---: |
| 原生 MuJoCo 重放 `replay_max` | — | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00`** |
| 官方四段验收总评 | `PASS` | **`PASS`** | **`PASS`** | **`PASS`** |
| 瞬态力矩饱和样本（总计 `1,724,250` 关节拍） | — | `3` (`0.00017%`, `hip_roll`) | `16` (`0.00093%`, 腕部) | `29` (`0.00168%`, 腕部阶跃瞬态) |
| 躯干 5 轴活动幅度 `[踝,膝,髋俯,髋滚,腰]` (deg) | — | `[3.24, 6.83, 3.62, 1.48, 0.40]` | `[0.93, 1.24, 0.37, 0.37, 2.82]` | `[0.52, 1.07, 0.30, 0.50, 3.15]` |
| 对齐参考：`HOLD abs_RMS` / `COMBO fit` / `raw_3D` (mm) | `0.36 / 1.63 / 16.52` | **`0.395 / 1.505 / 14.79`**（与官方高度吻合） | `3.99 / 2.28 / 16.45` | **`0.177 / 0.321 / 8.18`** |

### 4.2 口径 A：严格按 `kuavo-ros2` 官方末端验收指标（20 Hz）三方对比

| 阶段与官方指标（L / R） | IK + 纯 PD（严格因果） | 真实 MPC + WBC（官方调优, `ArmOnly`） | **IK + 100 Hz RL（零样本, 严格因果）** | RL 相对 WBC 改善 |
| :--- | :---: | :---: | :---: | :---: |
| **`PREFLIGHT`** 末 5 帧误差 (mm) | `4.394 / 4.117` | `1.085 / 0.847` | **`0.211 / 0.134`** | **5.1× / 6.3× 更低** |
| **`HOLD`** 到位误差 (mm) | `4.392 / 4.100` | `0.291 / 0.367` | **`0.220 / 0.133`** | **1.3× / 2.8× 更低** |
| **`HOLD`** 10 s 稳态 `abs_RMS` (mm) | `3.887 / 4.088` | `0.394 / 0.395` | **`0.220 / 0.133`** | **1.8× / 3.0× 更低** |
| **`HOLD`** 10 s 保持期 `drift` (mm) | `1.103 / 0.618` | `0.243 / 0.170` | **`0.008 / 0.015`** | **30.4× / 11.3× 更低** |
| **`P2P`** 6 段最大终差 `max_end` (mm) | `6.565` | `1.772` | **`0.212`** | **8.36× 更低** |
| **`P2P`** 6 段最大超调 `max_overshoot` (mm) | `1.830` | `5.110` | **`0.096`** | **53.2× 更低** |
| **`P2P`** 6 段最大整定时间 `max_settle` (s) | `0.20` | `0.15` | **`0.15`** | **持平** |
| **`SINE-z`** `rmse_fit` (mm) | `1.16 / 1.03` | `0.74 / 0.73` | **`0.31 / 0.13`** | **2.4× / 5.6× 更低** |
| **`SINE-z`** `lag_rmse` / `raw_rmse` (mm) | `1.36/1.26` · `15.19/14.65` | `3.15/3.08` · `16.79/16.78` | **`0.31/0.21` · `8.98/9.29`** | `lag_rmse` 低 **10×–15×** |
| **`SINE-z`** `gain` / `lag_ms` | `1.025/1.026` · `110/110 ms` | `0.891/0.894` · `130/130 ms` | **`0.998/0.994` · `70/70 ms`** | 零衰减 + 延迟减半 |
| **`SINE-x`** `rmse_fit` (mm) | `1.16 / 1.16` | `0.99 / 0.96` | **`0.10 / 0.10`** | **9.9× / 9.6× 更低** |
| **`SINE-x`** `lag_rmse` / `raw_rmse` (mm) | `1.16/1.18` · `20.78/20.96` | `1.75/1.74` · `15.51/15.45` | **`0.22/0.19` · `9.29/9.25`** | `lag_rmse` 低 **8.0×–9.2×** |
| **`SINE-x`** `gain` / `lag_ms` | `1.003/0.992` · `160/160 ms` | `1.051/1.051` · `120/110 ms` | **`1.007/1.006` · `70/70 ms`** | 增益更准 + 延迟减半 |
| **`SINE-y`** `rmse_fit` (mm) | `2.30 / 2.31` | `0.63 / 0.66` | **`0.15 / 0.12`** | **4.2× / 5.5× 更低** |
| **`SINE-y`** `lag_rmse` / `raw_rmse` (mm) | `3.14/3.16` · `12.55/12.10` | `0.79/0.82` · `14.11/14.13` | **`0.23/0.20` · `9.30/9.26`** | `lag_rmse` 低 **3.4×–4.1×** |
| **`SINE-y`** `gain` / `lag_ms` | `0.924/0.923` · `100/90 ms` | `0.983/0.983` · `110/110 ms` | **`0.994/0.995` · `70/70 ms`** | 延迟降 36% |
| **`COMBO 3D`** `3D_RMSE (fit)` (mm) | `2.50 / 2.06` | `1.53 / 1.48` | **`0.41 / 0.23`** | **3.7× / 6.4× 更低** |
| **`COMBO 3D`** `lag_3D` (mm) | `6.11 / 5.57` | `1.78 / 1.68` | **`0.41 / 0.31`** | **4.3× / 5.4× 更低** |
| **`COMBO 3D`** `raw_3D` (mm) | `16.65 / 16.25` | `14.79 / 14.78` | **`8.12 / 8.25`** | **1.82× / 1.79× 更低** |

### 4.3 口径 B：统一原始无时移 500 Hz 位置与姿态 RMSE / P95 / Peak（含 IK vs RL 误差拆解）

#### (1) 位置原始无时移误差（mm，L / R）

| 评估段 | IK + 纯 PD (RMSE / P95 / Peak) | 真实 MPC + WBC (RMSE / P95 / Peak) | **IK + 100 Hz RL** (RMSE / P95 / Peak) | RL 相对 WBC RMSE |
| :--- | :---: | :---: | :---: | :---: |
| `hold_steady` (10 s) | `3.885/4.087` · `4.170/4.185` · `4.221/4.200` | `0.394/0.395` · `0.422/0.428` · `0.422/0.428` | **`0.220/0.133` · `0.222/0.136` · `0.223/0.137`** | **1.8× / 3.0× 更低** |
| `sine_z` (11.25 s) | `16.339/16.042` · `24.323/22.898` · `24.798/23.285` | `17.063/17.023` · `24.125/24.061` · `24.713/24.479` | **`9.140/9.404` · `13.262/13.528` · `13.870/14.017`** | **1.87× / 1.81× 更低** |
| `sine_x` (11.25 s) | `21.502/21.575` · `31.574/32.730` · `31.994/33.162` | `15.892/15.808` · `22.304/22.184` · `23.147/22.980` | **`9.291/9.269` · `13.371/13.299` · `13.796/13.747`** | **1.71× / 1.71× 更低** |
| `sine_y` (11.25 s) | `13.062/12.808` · `21.100/20.007` · `21.763/21.029` | `14.252/14.251` · `20.049/20.152` · `20.595/21.518` | **`9.363/9.299` · `13.454/13.355` · `14.099/13.815`** | **1.52× / 1.53× 更低** |
| `combo` (18.5 s) | `16.682/16.281` · `20.645/20.236` · `21.133/20.605` | `14.816/14.810` · `16.388/16.239` · `17.160/17.251` | **`8.126/8.240` · `8.847/8.838` · `9.161/9.156`** | **1.82× / 1.80× 更低** |
| **`dynamic_all`** | `17.097/16.876` · `26.342/26.384` · `31.994/33.162` | `15.444/15.414` · `22.573/22.509` · `24.713/24.479` | **`8.879/8.955` · `13.206/13.235` · `14.099/14.017`** | **1.74× / 1.72× 更低** |
| **`eval_all`** | `15.861/15.666` · `26.093/25.024` · `31.994/33.162` | `14.265/14.237` · `22.333/22.273` · `24.713/24.479` | **`8.201/8.271` · `13.131/13.166` · `14.099/14.017`** | **1.74× / 1.72× 更低** |

#### (2) 固定姿态保持误差（目标恒定 `[0,0,0,1]`；deg `[rad]`，官方脚本未统计但真实存在）

| 评估段 | IK + 纯 PD Rot RMSE (deg `[rad]`) | 真实 MPC + WBC Rot RMSE (deg `[rad]`) | **IK + 100 Hz RL** Rot RMSE (deg `[rad]`) | RL 相对 WBC |
| :--- | :---: | :---: | :---: | :---: |
| `hold_steady` | `1.350 / 1.157` (`0.0236 / 0.0202`) | `0.053 / 0.138` (`0.0009 / 0.0024`) | **`0.039 / 0.031`** (`0.0007 / 0.0005`) | **1.4× / 4.5× 更低** |
| `sine_z` | `1.256 / 1.145` (`0.0219 / 0.0200`) | `2.422 / 2.413` (`0.0423 / 0.0421`) | **`0.087 / 0.107`** (`0.0015 / 0.0019`) | **27.8× / 22.6× 更低** |
| `sine_x` | `1.255 / 1.234` (`0.0219 / 0.0215`) | `0.541 / 0.546` (`0.0094 / 0.0095`) | **`0.065 / 0.063`** (`0.0011 / 0.0011`) | **8.3× / 8.7× 更低** |
| `sine_y` | `0.681 / 0.882` (`0.0119 / 0.0154`) | `1.196 / 1.194` (`0.0209 / 0.0208`) | **`0.093 / 0.096`** (`0.0016 / 0.0017`) | **12.9× / 12.4× 更低** |
| `combo` | `1.091 / 1.072` (`0.0190 / 0.0187`) | `1.611 / 1.598` (`0.0281 / 0.0279`) | **`0.061 / 0.064`** (`0.0011 / 0.0011`) | **26.4× / 25.0× 更低** |
| **`dynamic_all`** | `1.095 / 1.088` (`0.0191 / 0.0190`) | `1.598 / 1.590` (`0.0279 / 0.0278`) | **`0.076 / 0.082`** (`0.0013 / 0.0014`) | **21.0× / 19.4× 更低** |

#### (3) IK + 100 Hz RL 误差精确拆解（20 Hz 因果整形滞后 vs IK 求解误差 vs RL 底层跟踪误差）

| 评估段 | 端到端原始 Pos RMSE (L/R, mm) | 20 Hz 因果整形滞后 `T_shaped vs T_raw` (mm) | **IK 求解误差** `FK(q_IK) vs T_shaped` (mm) | **RL 底层跟踪误差** `FK(q_act) vs FK(q_IK)` (L/R, mm) | RL 姿态控制误差 (deg) | 19 轴 `q_rmse` (mrad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hold_steady` | `0.220 / 0.133` | `0.000` | `0.000001` | **`0.220 / 0.133`** | `0.039 / 0.031` | `0.275` |
| `sine_z` | `9.140 / 9.404` | `9.054` | `0.000002` | **`0.735 / 0.576`** | `0.087 / 0.107` | `0.882` |
| `sine_x` | `9.291 / 9.269` | `9.054` | `0.000001` | **`0.488 / 0.466`** | `0.065 / 0.063` | `0.392` |
| `sine_y` | `9.363 / 9.299` | `9.054` | `0.000001` | **`0.625 / 0.580`** | `0.093 / 0.096` | `0.531` |
| `combo` | `8.126 / 8.240` | `7.882` | `0.000001` | **`0.544 / 0.522`** | `0.061 / 0.064` | `0.572` |
| **`dynamic_all`** | `8.879 / 8.955` | **`8.657`** | **`0.000001`** | **`0.597 / 0.536`** | **`0.076 / 0.082`** | **`0.614`** |

> 拆解一目了然：在 `kuavo-ros2` 官方 20 Hz 无前瞻测试流下，零样本 IK + 100 Hz RL 的端到端原始动态误差 `8.88 / 8.96 mm` 中，**约 97% 来自 20 Hz 无前瞻流本身的因果平滑滞后（`8.66 mm`）**；IK 求解残差仅 `1 nm`，**RL 底层动力学控制跟踪误差仅为 `0.597 / 0.536 mm`**（相比 IK + 纯 PD 的底层控制误差 `10.318 / 10.093 mm` 降低了 **17×–19×**）！

---

## 5. 对比图、产物清单与完整复现命令

### 5.1 对比图与产物路径
- 四联综合对比图：[p5_official_ee_compare.png](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p5/p5_official_ee_compare.png)
  - `(A)` 官方 `kuavo-ros2` 口径 A（`HOLD / P2P / SINE fit / COMBO 3D fit`）三方对比；
  - `(B)` 统一原始无时移口径 B（`HOLD / SINE / COMBO raw 3D` 与固定姿态保持误差）三方对比；
  - `(C)` 官方 `COMBO` Z 轴 4–10 s 放大波形（直观展示 WBC `140 ms` 滞后 vs IK+RL `70 ms` 滞后与零幅值衰减）；
  - `(D)` P5 18 s 6-DoF 基准修正 `task.info` 前后三方对比。
- 官方同方法实测数据：`docs/benchmarks/unit00_p5/official_ee/{summary_official_ee.json, official_ee_metrics.csv, wbc_official.npz, ik_pd_official.npz, ik_rl_official.npz, task_run.info}`
- P5 18 s 修正 `task.info` 重跑数据：`docs/benchmarks/unit00_p5/wbc_tuned_p5/{wbc.npz, task_run.info, launch.log, capture.log, mrt.csv}`

![Official kuavo-ros2 4-Stage EE Comparison & P5 Audit](p5_official_ee_compare.png)

### 5.2 完整可复现命令（从 `gensong_mjlab` 仓库根目录执行，严格只读 `kuavo-ros2`）

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD:scripts/gensong_unit00_bare_flange/p5_cartesian"
P="$HOME/work/gensong_mjlab/.venv/bin/python"
S="scripts/gensong_unit00_bare_flange/p5_cartesian"
WBC="$HOME/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test"
BASE="$HOME/leju/kuavo-ros2"
WHEEL_DIR="/tmp/unit-p2/wheels"

# 1. P5 18 s 轨迹上以官方调优 task.info 重跑真实 MPC + WBC
mkdir -p docs/benchmarks/unit00_p5/wbc_tuned_p5
cp docs/benchmarks/unit00_p5/command.npz docs/benchmarks/unit00_p5/wbc_tuned_p5/
WBC="$WBC" BASE="$BASE" WHEEL_DIR="$WHEEL_DIR" P5_TUNED_TASK=1 \
  bash "$S/run_wbc_p5.sh" docs/benchmarks/unit00_p5/wbc_tuned_p5

# 2. kuavo-ros2 官方 181.5 s 四段末端测试（真实 MPC + WBC，隔离容器只读挂载）
WBC="$WBC" BASE="$BASE" WHEEL_DIR="$WHEEL_DIR" \
  bash "$S/run_wbc_official_ee.sh" docs/benchmarks/unit00_p5/official_ee

# 3. 同一 181.5 s 官方 20 Hz 无前瞻测试流：严格因果 IK + 纯 PD 与零样本 IK + 100 Hz RL
"$P" -u "$S/simulate_ik_official_ee.py" docs/benchmarks/unit00_p5/official_ee

# 4. 双口径评测、原生 MuJoCo 重放校验与四联图生成
"$P" "$S/evaluate_official_ee.py" \
  --official-dir docs/benchmarks/unit00_p5/official_ee \
  --p5-dir docs/benchmarks/unit00_p5 \
  --plot docs/benchmarks/unit00_p5/p5_official_ee_compare.png
```
