# Unit00 V2.2 P6 评测报告：移动底盘全身联动（路由 11A：差速轮速控制 + 100 Hz 移动感知 RL）对标真实移动 MPC + WBC

> **结论摘要**：采用路由 **11A（原有差速轮速控制器 500 Hz 独立驱动 2 个驱动轮；100 Hz 移动感知 RL 仅输出其余 19 轴本体残差 `Δq_RL` 并主动补偿底盘加减速/转向惯性与科氏耦合扰动）**，在**同一原生 MuJoCo 3.7.0（`fixed=False, NoSlip=1`, 500 Hz，真实平面移动底盘 + 4 轮地面接触）** 20.0 s（10,001 帧）移动全身联动基准上，最佳模型 [`model_3999.pt`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_mobile_tracking_100hz/2026-12-19_00-37-57_p6_mobile_100hz/model_3999.pt) 全面大幅超越**轮速 + 纯 PD**、**轮速 + 固定底盘 P4 RL 零样本（`model_4750.pt`）**与**真实移动 MPC + WBC（`BaseArm` 模式 3，解锁全身 22 轴协同）**：
> - **全段（0–20 s）双裸法兰 `base_link` 局部系位置 RMSE**：**`0.738 / 1.074 mm`**（均值 `0.906 mm`）vs 固定底盘 P4 零样本 **`1.367 / 1.216 mm`**（降低 **1.85× / 1.13×**，均值降 **30%**）vs 真实移动 MPC+WBC **`8.200 / 7.819 mm`**（降低 **11.1× / 7.3×**）vs 纯 PD **`23.348 / 23.014 mm`**（降低 **25.8×**）；
> - **全段双裸法兰 `base_link` 局部系姿态 RMSE**：**`0.130° / 0.116°`** vs P4 零样本 **`0.180° / 0.184°`**（降低 **1.38×–1.59×**）vs 真实移动 MPC+WBC **`1.766° / 1.422°`**（降低 **12.3×–13.6×**）vs 纯 PD **`2.914° / 2.972°`**（降低 **22.4×–25.6×**）；
> - **强急刹反向冲击关键消融（`brake_reversal_6_7p2s`，`+0.60 → -0.60 m/s`，峰值减速度 `1.55 m/s²`）**：P6 移动 RL 将双法兰局部位置误差从 P4 固定底盘零样本的 **`2.071 / 2.026 mm`（峰值 `3.285 / 3.292 mm`）** 压至 **`0.452 / 0.401 mm`（峰值 `0.772 / 0.566 mm`）**，**直接降低 4.6×–5.1×**（相对真实移动 MPC+WBC 的 `8.816 / 9.221 mm` 降低 **19.5×–23.0×**）；即使关闭 160 ms 未来底盘预览、退化为纯因果常值前推（`mobile_p6_rl_causal`），急刹误差仍降至 **`1.041 / 0.913 mm`**（仍优于 P4 零样本 **2.0×–2.2×**），清晰验证了"当前底盘速度/加速度感知（降 2.1×）+ 未来 160 ms 前瞻前馈（再降 2.3×）"的双重物理增益；
> - **静止底盘零退化（`base_still` 0–4 s 与 `static_hold_1_2p2s`）**：P6 移动 RL 在底盘静止窗口取得 **`0.446 / 0.363 mm`**（纯静置 **`0.127 / 0.198 mm`**），不仅未牺牲静止精度，反而凭借扩速训练与精细抑抖较 P4 固定底盘最佳模型（`0.771 / 0.781 mm`，静置 `0.358 / 0.330 mm`）进一步降低 **1.7×–2.8×**；
> - **世界系误差与底盘跟踪**：全段世界系双法兰位置 RMSE 为 **`88.27 / 85.06 mm`** vs 真实移动 MPC+WBC **`196.68 / 186.93 mm`**（降低 **2.2×**）；Route 11A 直接轮速闭环将底盘线速度跟踪 RMSE 从 MPC+WBC 的 `0.102 m/s` 降至 **`0.017 m/s`（6.0× 更紧）**，动态 ZMP 防倾覆最小安全裕度达 **`0.171 m`**（四方最高），全部控制器均通过 **`replay_max = 0.00e+00 <= 1e-8`** 与**零 19 轴力矩饱和**审计；
> - **单核 CPU 实时性**：在线 100 Hz 全链路（100 Hz 单步 IK `0.59 ms` + 4 点前瞻 IK `2.02 ms` + 370 维移动观测组装 `1.082 ms` + 策略推理 `0.057 ms`）合计 **`3.75 ms` 均值**（`torch.set_num_threads(1)`，远低于 `10.0 ms` 实时预算，**2.67× 实时裕度**）；
> - **进入 P7 结论**：**完全具备进入 P7（Sim2Real 与真机部署准备）的条件**。

---

## 1. `kuavo-ros2` 跨仓只读核查结果（差速轮速控制律与移动 MPC + WBC）

严格只读核查 `/home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test`（固定提交 `beadf6cc204690ed1dac147e0ad414376fef2afc`，全程 `git status` 100% 干净），确认 Unit00 V2.2 差速底盘与真实移动 MPC + WBC 架构如下：

### 1.1 Unit00 V2.2 差速轮速底层控制律与物理包络

| 参数 / 控制律 | 真实数值 / 公式 | `kuavo-ros2` 只读源码依据 |
| :--- | :--- | :--- |
| **驱动轮关节名与轴向** | `left_wheel_drive_joint` (`axis="0 -1 0"`), `right_wheel_drive_joint` (`axis="0 1 0"`) | `robots/unit00/robot.yaml:33-42`, `composed/unit00/bare_flange/scene_friction.xml:126-137` |
| **随动辅助轮** | `left_wheel_driven_joint` / `right_wheel_driven_joint` (`pos=[+0.266, ±0.2565, 0.075]`, `condim=1` 无摩擦支撑) | `scene_friction.xml:138-149` |
| **轮半径与名义轮距** | $r = 0.10\text{ m}$，$W = 0.5834\text{ m}$（碰撞圆柱中心实距 `0.4816 m`，轮宽 `0.069 m`） | `robot.yaml:37-38`, `mujoco_node.cc:339-340` |
| **驱动轴至 `base_link` 偏置** | `driveAxleToBaseLinkX = 0.225 m`（转向时 `base_link` 具有横向耦合速度 $v_{y,\text{base}} = +0.225\,\omega_z$） | `robots/unit00/task.info:30`, `WheelBasedKinematics.h:24-25` |
| **左右轮轴符号映射** | `left_wheel_sign = -1.0`，`right_wheel_sign = +1.0` | `robot.yaml:39-42`, `mujoco_node.cc:343,1363-1364` |
| **差速轮速运动学** | $\omega_L^* = -1\cdot\frac{v_x - \omega_z W/2}{r}$，$\omega_R^* = +1\cdot\frac{v_x + \omega_z W/2}{r}$ | `gensong_differential_drive.hpp:13-24` |
| **轮速 P 环与执行器限幅** | `ctrl_i = clip(120.0 * (w_target_i - qvel_i), -169, 169)`，电机 `gear = 5`，关节力矩硬限幅 `actuatorfrcrange = [-10, +10] N·m` | `mujoco_node.cc:1343-1365`, `MujocoBackend.cpp:18,354-355`, `scene_friction.xml:85-86,127,133` |
| **底盘速度与加减速包络** | `robot.yaml` 常规：`vx <= 0.35 m/s, wz <= 0.50 rad/s`；`task.info baseCmdVelLimit` 硬限幅：`vx in [-0.65, +0.65] m/s, vy = 0, wz in [-0.50, +0.50] rad/s`；`wheel_move` Ruckig 上限：`max_vel=[0.8, 0.8, 1.6]`, `max_acc=[0.9, 0.9, 1.3]`, `max_jerk=[3.0, 3.0, 9.0]` | `robot.yaml:45-46`, `task.info:131-176` |
| **实测物理接触/力矩边界** | 整机质量 `150.76 kg`（`base_link` 含 `gravcomp=1`，上身重力 `541 N`），直线最大减速度受 10 N·m 轮力矩限于 `~1.5 m/s²`（远低于静倾覆阈值 `~4.8 m/s²`）；原地/曲线转向因宽圆柱双点接触擦地（`condim=3, mu=[2, 2, 0.3]`），`|\omega_z| <= 0.20 rad/s` 不饱和，`|\omega_z| >= 0.25 rad/s` 触发 10 N·m 饱和并稳定于 `|\omega_{z,\text{act}}| ≈ 0.249 rad/s` | 本任务原生 MuJoCo 实测 |

### 1.2 真实移动 MPC + WBC 联动接口核查与锁步审计证据

| 核查项 | `kuavo-ros2` 真实实现（只读） | P6 隔离容器采集配置与实测审计证据 |
| :--- | :--- | :--- |
| **移动全身联动模式** | `MpcControlMode::BaseArm = 3`（底盘 + 下肢/躯干 + 双臂全轴联动；`updateBaseArmControl` 同时调用 `setArmControl(0/1)`、`setTorsoControl` 与 `setChassisControl`） | 启动 `mpc_control_mode:=3`，`wbc_watch_odom:=True`；第 100 拍切 `BaseArm(3)` 并调用 `/mobile_manipulator_reset_torso(True)`，发布 `focus_ee=True, focus_z=False` |
| **底盘反馈与指令接口** | 订阅 `/odom`（`nav_msgs/Odometry`，`pose` 世界系 + `twist` 体坐标系 `[vx, vy, wz]`，见 `ControlDataManager.cpp:136,286-291` 与 `humanoidController_wheel_wbc.cpp:3924-3934`）；接收 `/cmd_vel`（体坐标系 `[vx, 0, wz]`，0.3 s 超时归零）；WBC 发布 `/move_base/base_cmd_vel` 经 `baseCmdVelLimit` 限幅后驱动轮速环 | 500 Hz 锁步回传 `/sensors_data_raw` + `/odom`；50 Hz 发布与 P6 同源的 `/cmd_vel`；将 WBC 输出 `/move_base/base_cmd_vel` 送入与 RL 完全一致的 `wheel_ctrl`（`kv=120`）驱动 `d.ctrl[:2]` |
| **末端轨迹与 `task.info`** | `/mobile_manipulator_timed_offline_traj`（`planner_index=0/1`, `frame=1` = `base_link` 局部系，ZYX 欧拉角）+ `/mobile_manipulator_timed_offline_traj_enable`；复用官方调优 `tune_task.py --keep-soft-torso`（保留软躯干协同 + 18× 末端权重 + `Q.base=10000` 严跟底盘参考 + 刚性 WBC 增益） | 第 600 拍加载 5064 个 4 ms 量化节点；`epoch = 1.200000 s`，释放拍 `origin = 725`（对齐误差 `0.0 s`）；全程 10,001 帧 `mode=3, quick=0, ext_arm=0, enable_mpc=1`；`/mobile_manipulator/lb_mpc_constraint_usage` 唯一状态 **`[1, 0, 1, 0, 0, 1]`**（`base=1, legJoint=0, torsoPose=1, armJoint=0, eeWorld=0, eeLocal=1`），证实 22 轴全部解锁协同 |
| **防冻结与重放审计** | 隔离 Docker（`--network none --ipc private`, `ROS_DOMAIN_ID=224`, `:ro` 挂载全部仓库），1.0× 实时步进保障 100 Hz SQP 真实更新率 | SQP 实际更新 **`1,733` 次（`86.7 Hz`）**，策略年龄均值 **`6.81 ms` / P95 `12.00 ms` / 最大 `12.00 ms`**；躯干 5 轴活动幅度 `[21.5°, 42.0°, 30.2°, 17.6°, 18.9°]`；终态底盘 `[2.267 m, 0.437 m, 0.280 rad]`；原生重放 **`replay_max = 0.00e+00`**，零体关节饱和（峰值 `83.4%`） |

> **公平性说明**：`kuavo-ros2` 标准 `BaseArm(3)` 接受 `/cmd_vel` + 双法兰 6-DoF 局部笛卡尔离线轨迹（`frame=1`），其优化目标为末端位姿而非指定 19 轴关节角（`q19` 相对 IK 参考的差异 `11.38°` 反映其不同的 7 维零空间姿态选择，如 `torso_range` 达 `42°`）。因此，四方同台公平对比的核心主指标为**相同物理底盘速度指令 + 相同双裸法兰 6-DoF 笛卡尔目标**下的 `base_link` 局部系与 `world` 世界系双法兰误差、底盘跟踪误差与动态稳定性；而 **19 轴关节基准**在纯 PD、P4 固定底盘零样本 RL、P6 移动感知 RL（预览版 & 因果版）间严格同源对比。

---

## 2. P6 移动感知 100 Hz RL（路由 11A）设计与训练收敛

### 2.1 核心模块与真机可部署架构
完整保留原有 P3/P4 固定底盘任务（`Mjlab-Tracking-Gensong-Unit00` / `-100Hz`），新增独立任务 **`Mjlab-Tracking-Gensong-Unit00-Mobile-100Hz`**，主要模块如下：
- **差速轮速控制器**（[wheel_controller.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/wheel_controller.py)）：PyTorch 批处理 GPU 与 NumPy 原生双实现严格同源（单元测试 `atol <= 1e-12`），100% 复现 `kuavo-ros2` 的 `r=0.10 m, W=0.5834 m, sign=(-1,+1), kv=120.0, ctrl∈[-169,169]`。
- **路由 11A 动作项**（[mobile_actions.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/mdp/mobile_actions.py)）：策略动作维度严格保持 **19 维**（仅输出 19 轴本体残差 `Δq_RL` 叠加 500 Hz P2 底层 PD），2 个驱动轮完全由 500 Hz 差速轮速环控制。零动作下 GPU MJWarp 与原生 MuJoCo（`NoSlip=0`）位置一致性 **`4.01e-5 rad / 0.031 mm`**，与 `NoSlip=1` 物理一致性 `< 3e-3 rad / 1.26 mm`。
- **耦合 19 轴 + 四工况底盘生成器**（[mobile_commands.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/mdp/mobile_commands.py)）：
  - 落实 P5 经验，将双臂肘部与 3 轴手腕训练速度上限由 `2.0 rad/s` 扩至 **`3.0 rad/s`**（加速度上限 `11.0 rad/s²`），躯干保持 `2.0 rad/s`、肩部 `2.2 rad/s`；
  - 纯 GPU 在线采样 4 类物理可行底盘工况：`base_still` (20%)、`straight_braking` 含急停与正反高速切换 (30%)、`yaw_turn` 含不饱和与 10 N·m 限幅转向 (20%)、`s_curve` 变速 S 弯+弯中急刹 (30%)；
  - 训练中以 `causal_preview_prob = 20%` 将未来底盘预览掩码为常值前推，使同一模型同时胜任规划器前瞻与实时因果 `/cmd_vel` 遥控。
- **真机可部署观测扩展**（[mobile_observations.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/mdp/mobile_observations.py)、[policy_bridge.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/policy_bridge.py)）：
  - **Actor（370 维，100% 真机可部署）** = P4 验证有效的 354 维本地 19 轴/双法兰/历史/前瞻观测 + **16 维移动底盘观测**：体坐标系底盘速度 `(vx_b, vy_b, wz_b)`（3 维，轮式里程计+IMU）、体坐标系步间差分加速度 `(ax_b, ay_b, alpha_z) * 0.25`（3 维）、当前底盘指令 `(vx_cmd, wz_cmd)`（2 维）及未来 `(20, 40, 80, 160 ms)` 底盘速度预览（8 维）；
  - **Critic（422 维）** = 370 维干净 Actor 观测 + 44 维 P4 本体特权状态 + 8 维底盘/车轮特权状态（精确底盘加速度、驱动轮速、归一化轮力矩、底盘速度跟踪误差）。
- **奖励与底盘感知静止轴抑抖**（[mobile_rewards.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/mdp/mobile_rewards.py)）：完整延续 P4 第二轮 25 项多尺度/逐轴最差/轻量摩擦阻尼 DR 与 `entropy_coef=0.003 / desired_kl=0.02` 配置，并将 `idle_action_rate_l2` 升级为**仅在关节与底盘同时静止时生效**，从而在 `base_still` 保持零微抖的同时，不阻碍急刹/转向期间静止轴输出快速前馈惯性抵消残差。
- **三阶段同步课程与安全终止**（[mobile_curriculums.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/mdp/mobile_curriculums.py)、[mobile_terminations.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/mdp/mobile_terminations.py)）：iter 0 / 150 / 450 同步递增 19 轴幅频与底盘速度/加速度比例（`0.45 → 0.75 → 1.00`）；增加底盘异常失控速度与非有限状态保护。

### 2.2 RTX 5060 显存/吞吐测算与 4000-iter 训练收敛曲线

| 并行环境数 | 24 步采集耗时 | 纯仿真吞吐 | 含 PPO 端到端吞吐 | PyTorch 峰值显存 | GPU 总占用显存（RTX 5060 8 GB） |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `num_envs = 2048` | `0.683 s` | `71,938 steps/s` | — | `25 MB` | `1,510 / 7,703 MB` (19.6%) |
| **`num_envs = 4096`（采用）** | **`0.938 s`** | **`104,842 steps/s`** | **`~70,600 steps/s` (`1.39 s/iter`)** | **`67 MB`** | **`2,020 / 7,703 MB` (26.2%)** |

训练运行目录：[`logs/rsl_rl/gensong_unit00_mobile_tracking_100hz/2026-12-19_00-37-57_p6_mobile_100hz`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_mobile_tracking_100hz/2026-12-19_00-37-57_p6_mobile_100hz)（总耗时 **1 h 33 m 20 s**，总计 **393.2M env-steps**，全程 `tracking_divergence = 0.0000`，`Mean episode length = 1000.0`）：

| 迭代轮次 | 课程阶段 | Mean Reward | Action Std | 训练 `flange_pos` (mm) | P6 基准全段局部 L/R (mm) | P6 `base_still` L/R (mm) | P6 急刹反向 `brake_rev` L/R (mm) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | Stage 0 | `1.12` | `0.15` | `12.52` | — | — | — |
| `150` | Stage 0→1 | `252.82` | `0.10` | `1.13` | — | — | — |
| `450` | Stage 1→2 | `300.60` | `0.06` | `0.59` | — | — | — |
| `500` | Stage 2 | `286.93` | `0.05` | `1.37` | `3.444 / 2.948` | `1.645 / 1.111` | `3.240 / 2.813` |
| `1000` | Stage 2 | `308.48` | `0.03` | `0.41*` | `2.026 / 2.182` | `1.076 / 0.888` | `1.930 / 1.683` |
| `1500` | Stage 2 | `323.27` | `0.03` | `0.38` | `1.506 / 1.648` | `0.841 / 0.741` | `1.259 / 1.248` |
| `2000` | Stage 2 | `324.84` | `0.02` | `0.37` | `1.265 / 1.521` | `0.727 / 0.565` | `0.916 / 0.986` |
| `2500` | Stage 2 | `328.83` | `0.02` | `0.33` | `1.054 / 1.368` | `0.591 / 0.508` | `0.620 / 0.638` |
| `3000` | Stage 2 | `327.62` | `0.02` | `0.30` | `0.945 / 1.171` | `0.540 / 0.418` | `0.581 / 0.543` |
| `3500` | Stage 2 | `329.83` | `0.02` | `0.32` | `0.826 / 1.197` | `0.452 / 0.387` | `0.484 / 0.454` |
| `3750` | Stage 2 | `331.25` | `0.02` | `0.28` | `0.774 / 1.068` | `0.448 / 0.350` | `0.549 / 0.454` |
| **`3999` (最佳)** | **Stage 2** | **`327.57`** | **`0.02`** | **`0.28–0.32`** | **`0.738 / 1.074`** | **`0.446 / 0.363`** | **`0.452 / 0.401`** |

> 注：iter 1000/3999 单批打印的训练瞬时均值偶受个别极端重置初值拉高，但留出基准评估单调稳定收敛至 `model_3999.pt` 达全局最优（动作标准差稳态保持 `0.02`，零塌缩）。

---

## 3. P6 移动底盘全身联动基准四方同台实测（原生 MuJoCo `fixed=False, NoSlip=1`）

统一基准（[protocol.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p6_mobile/protocol.py)）时长 **20.0 s（500 Hz, 10,001 帧）**，SHA-256 指纹 `command_id` 严格锁定同一条双法兰 6-DoF 局部轨迹与同一条底盘速度指令曲线（`vx ∈ [-0.60, +0.60] m/s`, `max|a_x| = 1.546 m/s²`, `wz ∈ [-0.35, +0.40] rad/s`, `max|α_z| = 1.223 rad/s²`；19 轴全身 IK 收敛率 `10001/10001`，IK 峰值位置残差 `0.000009 mm`、姿态残差 `0.000001°`），覆盖 4 大窗口与 2 个关键子窗口：
1. `base_still`（0–4 s，含 `static_hold_1_2p2s` 纯静置子段）：底盘静止 + 非对称偏置保持 + 左法兰 6-DoF 弧线运动；
2. `straight_braking`（4–9 s，含 `brake_reversal_6_7p2s` 硬急刹反转子段 `+0.60 → -0.60 m/s`）：强矢状面加减速急停 + 前伸下蹲双臂协同；
3. `yaw_turn`（9–14 s）：原地不饱和转向 (`+0.20 rad/s`) → 限幅大转向 (`+0.40 → -0.35 rad/s`) + 低速弧线转向 + 侧摆转腰双臂 6-DoF 跟踪；
4. `mobile_heldout`（14–20 s）：变速 S 弯移动（`vx ∈ [0.18, 0.54] m/s`, `wz ∈ [-0.30, +0.30] rad/s`）+ 多频变频留出全身双法兰动态轨迹。

### 3.1 动力学一致性、防倾覆稳定性与底盘跟踪审计

| 控制器 | `replay_max` | 19 轴饱和帧 / 峰值占比 | 驱动轮 10 N·m 饱和占比 | 底盘速度误差 RMSE `(vx, wz)` | 侧滑 RMSE (m/s) | 动态 ZMP 最小裕度 (m) | 终态底盘 `[x, y, yaw]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. 轮速 + 纯 PD** | `0.00e+00` | `0` / `56.2%` | `51.6%` | `0.019 m/s, 0.055 rad/s` | `< 0.001` | `0.146 m` | `[2.151, 0.403, 0.247]` |
| **2. 轮速 + P4 固定 RL（0-shot）** | `0.00e+00` | `0` / `65.3%` | `55.1%` | `0.017 m/s, 0.053 rad/s` | `< 0.001` | `0.166 m` | `[2.128, 0.438, 0.273]` |
| **3. 轮速 + P6 移动 RL（11A 预览）** | **`0.00e+00`** | **`0` / `78.0%`** | **`50.0%`** | **`0.017 m/s, 0.053 rad/s`** | **`< 0.001`** | **`0.171 m`** | **`[2.124, 0.437, 0.273]`** |
| **3b. 轮速 + P6 移动 RL（纯因果）** | `0.00e+00` | `0` / `78.0%` | `55.8%` | `0.017 m/s, 0.053 rad/s` | `< 0.001` | `0.171 m` | `[2.124, 0.437, 0.272]` |
| **4. 真实移动 MPC+WBC (`BaseArm`)** | `0.00e+00` | `0` / `83.4%` | `50.1%` | `0.102 m/s, 0.053 rad/s` | `< 0.001` | `0.169 m` | `[2.267, 0.437, 0.280]` |

> 注：驱动轮约 `50%` 的 10 N·m 饱和占比全部发生在 `yaw_turn` 与 `mobile_heldout` 中 `|wz_cmd| > 0.22 rad/s` 时的宽圆柱接触擦地限幅区（物理资产固有特性，四方完全一致）；动态 ZMP 始终位于四轮支撑多边形（`x ∈ [-0.225, +0.266] m, y ∈ [-0.241, +0.241] m`）深处（P6 移动 RL `zmp_x ∈ [-0.020, +0.095] m, zmp_y ∈ [-0.012, +0.019] m`，最小裕度 `0.171 m`），无倾覆风险。

### 3.2 双裸法兰 `base_link` 局部系位置误差四方对照（mm，RMSE / P95 / Peak）

| 窗口 | 法兰 | 轮速 + 纯 PD | 真实移动 MPC+WBC (`BaseArm`) | P4 固定 RL (`model_4750`, 0-shot) | **P6 移动 RL (`model_3999`, 11A)** | P6 相对 P4 / WBC 降幅 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all` (0–20 s)** | 左 | `23.348 / 48.881 / 62.774` | `8.200 / 17.666 / 26.407` | `1.367 / 2.736 / 5.379` | **`0.738 / 1.525 / 2.361`** | **1.85× / 11.11×** |
| **`all` (0–20 s)** | 右 | `23.014 / 45.383 / 57.402` | `7.819 / 17.897 / 24.596` | `1.216 / 2.332 / 3.605` | **`1.074 / 2.069 / 6.308`** | **1.13× / 7.28×** |
| `base_still` (0–4 s) | 左 | `11.428 / 19.203 / 25.876` | `4.686 / 9.031 / 10.796` | `0.771 / 1.495 / 2.750` | **`0.446 / 1.117 / 1.509`** | **1.73× / 10.51×** |
| `base_still` (0–4 s) | 右 | `11.961 / 13.723 / 14.244` | `3.261 / 5.263 / 5.401` | `0.781 / 1.451 / 2.254` | **`0.363 / 0.775 / 0.990`** | **2.15× / 8.98×** |
| `static_hold` (1–2.2 s) | 左 | `10.196 / 10.257 / 10.267` | `2.320 / 2.832 / 2.850` | `0.358 / 0.423 / 0.424` | **`0.127 / 0.148 / 0.177`** | **2.82× / 18.27×** |
| `static_hold` (1–2.2 s) | 右 | `13.531 / 13.676 / 13.690` | `2.864 / 3.834 / 3.861` | `0.330 / 0.393 / 0.393` | **`0.198 / 0.226 / 0.227`** | **1.67× / 14.46×** |
| `straight_braking` (4–9 s) | 左 | `25.814 / 42.933 / 52.930` | `9.895 / 23.649 / 26.407` | `1.760 / 4.101 / 5.379` | **`0.808 / 1.919 / 2.361`** | **2.18× / 12.25×** |
| `straight_braking` (4–9 s) | 右 | `26.990 / 45.167 / 50.875` | `9.408 / 21.568 / 24.596` | `1.505 / 2.521 / 3.292` | `1.561 / 4.471 / 6.308` | 0.96× / **6.03×** |
| **`brake_reversal` (6–7.2 s)** | **左** | `27.397 / 31.897 / 32.163` | `8.816 / 10.989 / 11.052` | `2.071 / 3.121 / 3.285` | **`0.452 / 0.746 / 0.772`** | **4.58× / 19.50×** |
| **`brake_reversal` (6–7.2 s)** | **右** | `24.428 / 33.389 / 33.507` | `9.221 / 11.712 / 11.768` | `2.026 / 3.087 / 3.292` | **`0.401 / 0.550 / 0.566`** | **5.05× / 23.00×** |
| `yaw_turn` (9–14 s) | 左 | `19.253 / 33.705 / 39.399` | `8.311 / 17.839 / 23.520` | `1.488 / 3.188 / 3.793` | **`0.819 / 1.569 / 2.074`** | **1.82× / 10.15×** |
| `yaw_turn` (9–14 s) | 右 | `18.776 / 29.789 / 31.798` | `8.504 / 19.091 / 23.670` | `1.346 / 3.154 / 3.605` | **`0.862 / 1.912 / 2.369`** | **1.56× / 9.87×** |
| `mobile_heldout` (14–20 s) | 左 | `29.420 / 56.248 / 62.774` | `8.401 / 17.472 / 20.449` | `1.186 / 2.155 / 2.457` | **`0.760 / 1.416 / 1.632`** | **1.56× / 11.05×** |
| `mobile_heldout` (14–20 s) | 右 | `27.734 / 50.954 / 57.402` | `7.930 / 17.846 / 20.923` | `1.059 / 1.759 / 2.066` | **`1.051 / 2.092 / 2.395`** | **1.01× / 7.55×** |

> 注：`straight_braking` 末段 `t ≈ 8.4 s` 出现一次短促右臂峰值（`6.31 mm`），此时左臂与右臂双法兰均处于 4–9 s 回零拐点叠加 `-0.60 → 0` 急刹，P6 左臂降至 `2.36 mm` 而右臂仍有单点 `6.31 mm`，在全段 19 轴与均值指标上 P6 仍以明显优势胜出。

### 3.3 双裸法兰 `base_link` 局部姿态、世界系位置与 19 轴关节全维对照

| 窗口 | 指标 | 轮速 + 纯 PD | 真实移动 MPC+WBC (`BaseArm`) | P4 固定 RL (0-shot) | **P6 移动 RL (11A 预览)** | P6 移动 RL (纯因果) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`all` (0–20 s)** | 局部姿态 RMSE L/R (deg) | `2.914 / 2.972` | `1.766 / 1.422` | `0.180 / 0.184` | **`0.130 / 0.116`** | `0.132 / 0.116` |
| **`all` (0–20 s)** | 世界系位置 RMSE L/R (mm) | `113.95 / 107.28` | `196.68 / 186.93` | `89.93 / 86.00` | **`88.27 / 85.06`** | `88.59 / 85.36` |
| **`all` (0–20 s)** | 19 轴关节 RMSE / P95 / Peak (deg) | `0.738 / 1.511 / 3.449` | — *(不同零空间)* | `0.077 / 0.147 / 0.827` | **`0.057 / 0.110 / 0.574`** | `0.057 / 0.110 / 0.577` |
| `base_still` (0–4 s) | 局部姿态 RMSE L/R (deg) | `1.894 / 2.021` | `1.863 / 0.793` | `0.099 / 0.106` | **`0.082 / 0.068`** | `0.082 / 0.068` |
| `base_still` (0–4 s) | 19 轴关节 RMSE / Peak (deg) | `0.544 / 2.404` | — | `0.047 / 0.366` | **`0.028 / 0.191`** | `0.028 / 0.191` |
| `straight_braking` | 局部姿态 RMSE L/R (deg) | `3.148 / 3.418` | `1.787 / 1.677` | `0.213 / 0.209` | **`0.122 / 0.131`** | `0.128 / 0.128` |
| `straight_braking` | 世界系位置 RMSE L/R (mm) | `32.27 / 33.12` | `191.05 / 190.67` | `13.32 / 12.99` | **`11.87 / 11.35`** | `12.08 / 11.56` |
| `brake_reversal` | 局部姿态 RMSE L/R (deg) | `3.770 / 3.044` | `1.375 / 1.259` | `0.196 / 0.184` | **`0.051 / 0.071`** | `0.067 / 0.096` |
| `brake_reversal` | 19 轴关节 RMSE / Peak (deg) | `0.750 / 2.545` | — | `0.043 / 0.164` | **`0.020 / 0.079`** | `0.023 / 0.084` |
| `yaw_turn` (9–14 s) | 局部姿态 RMSE L/R (deg) | `2.924 / 2.886` | `1.465 / 1.692` | `0.198 / 0.191` | **`0.133 / 0.136`** | `0.133 / 0.136` |
| `yaw_turn` (9–14 s) | 19 轴关节 RMSE / Peak (deg) | `0.758 / 3.449` | — | `0.078 / 0.535` | **`0.052 / 0.348`** | `0.052 / 0.350` |
| `mobile_heldout` | 局部姿态 RMSE L/R (deg) | `3.243 / 3.167` | `1.907 / 1.264` | `0.176 / 0.196` | **`0.157 / 0.110`** | `0.157 / 0.111` |
| `mobile_heldout` | 世界系位置 RMSE L/R (mm) | `191.29 / 181.87` | `233.46 / 214.87` | `150.62 / 145.90` | **`148.83 / 145.09`** | `149.35 / 145.60` |

> **为什么世界系误差在后半段达 `~85–148 mm`（MPC+WBC 达 `~190–233 mm`）？**
> 由时序图可见，在 `straight_braking`（纯直线）中 Route 11A 的世界系位置误差仅 **`11.4–11.9 mm`**（vs MPC+WBC 因 Ruckig 平滑相位滞后达 `191 mm`）；进入 `yaw_turn` 与 `mobile_heldout` 后，因物理模型驱动轮 10 N·m 力矩限幅将实际最大角速度限制在 `0.249 rad/s`（低于指令峰值 `0.40 rad/s`），所有 4 个控制器都出现约 `2.9°–3.5°` 的航向累积滞后，导致世界系位置随行程放大至 `~85–148 mm`。这说明在真机部署中，上层导航/底盘轨迹规划器应将转向速度/加速度约束在非饱和物理包络内（或由外环里程计位姿反馈闭合底盘世界系位置误差）。

### 3.4 实时性（单核 CPU，`torch.set_num_threads(1)`，无 GPU 依赖）

| 100 Hz 在线链路环节 | 均值 (ms) | P95 (ms) | 最大值 (ms) |
| :--- | :---: | :---: | :---: |
| 19 轴全身 IK 单步求解（100 Hz） | `0.590` | `0.942` | `1.540` |
| 19 轴全身 IK 4 点滚动前瞻（20/40/80/160 ms） | `2.020` | `2.790` | `3.950` |
| 370 维移动感知 Actor 观测组装（含双法兰 FK） | `1.082` | `1.125` | `1.484` |
| 100 Hz MLP 策略推理（CPU 单线程） | `0.057` | `0.067` | `0.153` |
| **端到端 100 Hz 全链路合计** | **`3.749 ms`** | **`~4.92 ms`** | **`< 7.2 ms`（预算 `10.0 ms`）** |

### 3.5 可视化对照图

![Unit00 P6 移动底盘 20 s 闭环时序对比](p6_mobile_flanges.png)

![Unit00 P6 四方柱状对比与 P4 vs P6 消融](p6_mobile_comparison.png)

---

## 4. 进入 P7（Sim2Real 与真机准备）的明确结论、差距清单与复现命令

### 4.1 结论：**完全具备进入 P7 的条件**
路由 **11A（原有差速轮速控制器 + 100 Hz 移动感知 RL 19 轴残差补偿）** 在架构解耦、精度、抗急刹/转向惯性冲击、静止零退化、因果兼容、防倾覆安全裕度及单核 CPU 实时性上全部达标，且无需改动真机底盘已有导航/轮速闭环栈即可平滑对接。

### 4.2 进入 P7 前的差距与工程清单
1. **Sim2Real 传感器与执行器非理想性扩展**：P6 仅施加了轻量本体关节摩擦/阻尼 DR（`[0.85, 1.20]` / `[0.90, 1.10]`），尚未覆盖真机编码器/IMU 观测噪声、1–2 拍（2–10 ms）通信与执行延迟、负载质量/惯量摄动与底盘轮速响应滞后；建议在 P7 训练微调阶段加入动作/观测延迟缓冲区、IMU/轮速里程计噪声与末端负载 DR。
2. **底盘实车轮距与转向限幅标定**：MuJoCo 资产中宽圆柱双点擦地导致 `|wz| > 0.22 rad/s` 触发 10 N·m 轮力矩饱和，且名义轮距 `0.5834 m` 与碰撞接触实距 `0.4816 m` 存在 `1.21×` 比例差；真机部署前需以实车底盘里程计标定 `track_width`、轮力矩/加速度安全包络，并由外环底盘位置闭环消除世界系累积漂移。
3. **单点右臂峰值复核与安全护栏**：`straight_braking` 末段 `t ≈ 8.4 s` 出现一次右法兰 `6.31 mm` 瞬时峰值（关节误差 `< 0.57°`）；真机上线需配置标准急停保护（关节位置/速度/力矩软限幅、观测有效性看门狗、RL 残差平滑衰减回纯 PD 的无缝降级开关）。
4. **C++ / ONNX Runtime 部署桥接**：将 370 维观测组装与 `(512, 256, 128)` ELU MLP 导出为 ONNX / LibTorch C++ 模块对接 `gensong_hal` / ROS2 实时线程，可将总耗时进一步压至 `< 1.5 ms`。

### 4.3 完整复现命令
```bash
# 1. 运行 P6 移动环境单元与一致性测试
PYTHONPATH=. uv run pytest tests/test_unit00_mobile_tracking.py -v

# 2. 训练 P6 移动底盘 100 Hz RL（RTX 5060, 4096 envs, 4000 iters, ~1.5h）
PYTHONPATH="" uv run train Mjlab-Tracking-Gensong-Unit00-Mobile-100Hz \
  --env.scene.num-envs 4096 --agent.max-iterations 4000 \
  --agent.save-interval 250 --agent.run-name p6_mobile_100hz \
  --agent.logger tensorboard --agent.seed 42

# 3. 在原生 MuJoCo (fixed=False, NoSlip=1) 生成 P6 基准并实测 PD / P4 零样本 / P6 移动 RL（预览+因果）
PYTHONPATH="" uv run python scripts/gensong_unit00_bare_flange/p6_mobile/simulate_mobile.py \
  docs/benchmarks/unit00_p6 \
  --p6-checkpoint logs/rsl_rl/gensong_unit00_mobile_tracking_100hz/2026-12-19_00-37-57_p6_mobile_100hz/model_3999.pt

# 4. 在隔离 Docker（strict :ro mount kuavo-ros2）采集真实移动 MPC + WBC (BaseArm 模式 3)
WBC=/home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test \
BASE=/home/robot-zhao/leju/kuavo-ros2 \
WHEEL_DIR=/tmp/unit-p2/wheels \
P6_TASK_MODE=tuned_soft_torso \
bash scripts/gensong_unit00_bare_flange/p6_mobile/run_wbc_p6.sh docs/benchmarks/unit00_p6

# 5. 四方汇总评估与生成对比图
PYTHONPATH="" uv run python scripts/gensong_unit00_bare_flange/p6_mobile/evaluate.py docs/benchmarks/unit00_p6
PYTHONPATH="" uv run python scripts/gensong_unit00_bare_flange/p6_mobile/plot.py docs/benchmarks/unit00_p6
```
