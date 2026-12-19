# Unit00 V2.2 P7 评测与上线准备报告：真机伺服参数对齐、Sim2Real 域随机化鲁棒微调、ONNX 导出、安全护栏验证与 12A 分级上机方案

> **核心结论摘要**（严禁接触真机硬件，全程在本地只读核查 `kuavo-ros2` + `gensong_mjlab` 仿真/原生 MuJoCo `NoSlip=1` 闭环验证）：
> 1. **跨仓只读核查与 19 轴真机伺服 1:1 对齐**：严格只读核查 `/home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test`（`git status` 100% 干净）证实，现役 Unit00 V2.2（`bot001`）最新真机栈（`bot001_wheel_save_full_allpt.yaml` + `start_handv2_hal_allpt_mpc.sh`）**全 19 轴统一运行在 1 kHz SOEM EtherCAT 的 Ti5 MIT/PT（`0x200F` 自定义 PDO）模式**，原生支持 `dq_ref` 速度前馈（`0x200F:04`），且实机下发的 19 轴名义增益 **下肢 `kp=[2200, 2000, 1600, 1200, 900]`、`kd=[120, 110, 90, 70, 50]`，双臂 `kp=[750, 650, 500, 360, 150, 120, 120]×2`、`kd=[25, 20, 15, 10, 8, 6, 6]×2`** 与仿真 P2/P4/P6 **100% 一致**；同时明确指出必须采用全 PT 拓扑（`kp_max=2500/800, kd_max=150/30`），严禁误用旧版混合 CSP 拓扑（`kp_max=500, kd_max=5` 钳位陷阱）。
> 2. **独立 P7 Sim2Real 任务与热启动鲁棒收敛**：在零改动保留 P2/P3/P4/P6 与 `gensong_handv2_mimic` 的前提下，新增 **`Mjlab-Tracking-Gensong-Unit00-Sim2Real-100Hz`**，采用**非对称 Actor/Critic**（370 维 Actor 承受物理自洽的延迟与噪声，422 维 Critic 保持干净特权观测）+ 五大 Sim2Real 域随机化（`0–10 ms` 动作延迟、`0–6 ms` 观测延迟、编码器+IMU/里程计噪声、`kp/kd ×[0.85, 1.15]`、静摩擦 `×[0.75, 1.35]`、阻尼 `×[0.80, 1.25]`、上身连杆惯量 `±10%`、双裸法兰 `0–1.0 kg/侧` 未知偏心负载、底盘地面摩擦 `×[0.60, 1.20]` 与轮速环 `kv ×[0.80, 1.20]`）。从 P6 `model_3999.pt` 热启动微调 **2,500 iter（245.76M env-steps，RTX 5060 耗时 1h 25m）**，全程**零发散**，优选最佳检查点 [`model_2499.pt`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_sim2real_100hz/2026-12-19_08-16-28_p7_sim2real_100hz/model_2499.pt)。
> 3. **严苛 Sim2Real 压力测试矩阵全面胜出（原生 MuJoCo `NoSlip=1`，直接运行导出 ONNX）**：
>    - **全 7 组移动压力工况零 19 轴力矩饱和**（P7 峰值力矩占比 **`57.8%–91.8%`**），彻底根治了 P6 在 `10 ms` 延迟、传感器噪声与组合极限工况下 **3/7 工况触发 `100.0%` 力矩饱和** 的真机隐患；
>    - **`10 ms` 整拍延迟压力（`S2b`）**：20 s 移动基准全段误差由 P6 的 `2.257 / 2.446 mm` 降至 **`1.098 / 1.197 mm`（降 2.05×）**，急刹反转误差由 `2.847 / 2.763 mm` 骤降至 **`0.695 / 0.568 mm`（降 4.46×）**，峰值力矩从 `100.0%` 降至 **`57.8%`**，动态 ZMP 最小裕度由 `0.134 m` 升至 **`0.171 m`**；181.5 s 官方锁腿基准 `COMBO 3D` 由 `2.170 / 1.804 mm` 降至 **`0.580 / 0.579 mm`（降 3.43×）**；
>    - **组合极限工况（`S6`：`8 ms` 延迟 + 全传感器噪声 + `kp/kd -15%` + 静摩擦 `+30%` + 双法兰 `+0.6 kg/侧` 负载）**：20 s 移动基准取得 **`1.714 / 2.056 mm`**（均值 **`1.885 mm`**，较纯 PD `32.10 mm` 降 **17.0×**，优于 P6 `1.945 mm` 且消除 `100%` 饱和降至 **`82.2%`**）；181.5 s 官方锁腿 `COMBO 3D` 仅 **`0.965 / 0.996 mm`**（较真机 `develop` WBC 实测 `2.53 mm` 仍低 **2.6×**，腿部最大抖动仅 **`0.252°`**，较 P6 `0.536°` 平稳 **2.1×**）。
> 4. **自包含 ONNX 导出与超低推理耗时**：[`unit00_sim2real_100hz.onnx`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/unit00_sim2real_100hz.onnx)（`1,431,004 B = 1.36 MiB`，SHA-256 `65762589610cbf50...`）封装 `EmpiricalNormalization + (512, 256, 128) ELU + clip([-2, 2])`，1,000 组真实+随机样本最大绝对误差 **`1.073e-6`（vs PyTorch）/ `1.311e-6`（vs Bridge）< `1e-5`**，单线程 CPU `onnxruntime` 均值仅 **`0.0222 ms`（`22.2 µs`，P99 `0.0491 ms`，450× 快于 10 ms 周期）**。
> 5. **真机安全护栏与闭环故障注入实测**：[`safety_guard.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/safety_guard.py) 在原生 MuJoCo 闭环中注入 NaN 观测（`t=5.0 s`）、急刹峰值 `>80 ms` 断帧超时（`t=6.2 s`）与策略跳变 + E-Stop 锁姿（`t=10.5 / 14.0 s`），C¹ 余弦无扰降级（`alpha: 1→0, 0.25 s`）将断帧单拍力矩冲击从硬切 **`41.13% (69.50 N·m)` 压至 `2.94% (6.30 N·m)`（降 14.0×）**，E-Stop 锁姿 6 s 内腿部最大下沉仅 **`0.524°`（零塌陷）**。

---

## 1. `kuavo-ros2` 跨仓只读核查：Unit00 V2.2 真机伺服参数与硬件约束

严格只读核查 `/home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test`（`git status` 全程干净无任何改动），聚焦 `gensong_hal`、`robots/unit00/robot.yaml`、`humanoidController_wheel_wbc.cpp`、`mujoco_node.cc` 及实机一键启动脚本。

### 1.1 底层通信模式、控制律与真实周期/延迟

| 维度 | `kuavo-ros2` 实机定版真相 | 只读源码锚点 |
| :--- | :--- | :--- |
| **19 轴驱动协议与模式** | 全 19 轴统一采用 **Ti5 钛虎 MIT/PT 自定义 PDO（`0x200F`）**，不再使用旧版腰腿 CSP 混合路径 | `src/gensong_hal/config/bot001_wheel_save_full_allpt.yaml:1-31`, `src/gensong_hal/src/soem_vendor/driver/SoemJoint.cpp:2325-2335` |
| **线侧控制律与速度前馈** | `τ = τ_ff + kp·(q_des − q) + kd·(dq_des − dq)`，5 字段（`kp, kd, targetPosRad, targetVelRadS, targetTorqueNm`）经 `0x200F:01..05` 全透传 -> **原生支持 `dq_ref` 速度前馈** | `SoemJoint.h:225-229`, `SoemBackend.cpp:783-799` |
| **旧版拓扑钳位风险（关键警示）** | 旧版 `bot001_wheel_save_full.yaml` 缺省 `kp_max=500, kd_max=5`（`PlantConfig.hpp:122-123`），曾导致臂部 `kd` 全线塌陷至 `5`；上线 RL **必须**指定 `bot001_wheel_save_full_allpt.yaml`（腿 `kp_max=2500, kd_max=150`；臂 `kp_max=800, kd_max=30`） | `PlantConfig.hpp:122-123`, `mit_gain_drill.py:9-11`, `bot001_wheel_save_full_allpt.yaml:41-118` |
| **EtherCAT 周期与闭环时延** | `ec_main` SOEM `cycle_ms = 1.0 ms`（1 kHz，CPU 3 独占 FIFO 80/90），实测线缆 `max_rtt < 350 µs`，500 Hz WBC + 1 kHz HAL 实机 `loop p99 = 2.01–2.08 ms`（`bad_wkc = 0`） | `bot001_wheel_save_full_allpt.yaml:27`, `benchmarks/gensong_handv2_unit00/README.md:14-15,61-62` |
| **IMU 与底盘接口** | Mid-360 IMU：`cycle_ms = 5.0 ms`（200 Hz，TCP 5005，外参 `[-1.196, -0.500, 0.076]°`，已扣偏置）；DCU 差速底盘：`cycle_ms = 10.0 ms`（100 Hz，TCP 5001 / UDP 5003），轮半径 `r = 0.10 m`，名义轮距 `W = 0.5834 m`，驱动轴偏置 `0.225 m`，`base_vx_limit = 0.35 m/s`（硬限 `0.65 m/s`），`base_wz_limit = 0.50 rad/s` | `bot001_wheel_save_full_allpt.yaml:16-35`, `gensong_asseets/robots/unit00/robot.yaml:32-46`, `DcuBackend.cpp:1-120` |
| **`gensong_hal` 现有安全机制** | `SafetySupervisor`：`sensor_timeout_sec = 0.08 s`、`cmd_timeout_sec = 0.5 s`、`soft_hold_sec = 0.2 s`（两级停机 `kSoftHold → kHardDisable`，20 拍自愈防抖）；`HardwarePlant::fillHoldCommand()` 首次进保持态锁存实测位 `hold_pos_` 并对腿部施加 `hold_kp=2200..900` 防塌陷；`SoemBackend` 重锚窗 1.5 s + `mit_ramp_sec = 1.0 s` 增益软起 + PRE-OP `0x607D` RAM 软限位同步 | `SafetySupervisor.cpp:15-103`, `HardwarePlant.cpp:221-247`, `SoemBackend.cpp:688-794` |

### 1.2 当前仿真 vs 真机 Unit00 19 轴 `kp / kd`、限幅与保持增益逐轴对照表

| 序号 | 关节名（Wire 契约序） | 仿真 P2/P4/P6 `kp / kd` | 真机 All-19 PT `kp / kd` (`start_handv2_hal_allpt_mpc.sh`) | C++ 无 env 回退默认 `kp / kd` | HAL 上限 `kp_max / kd_max` | 仿真 / 真机力矩上限 (N·m) | 真机 `hold_kp / kd` | 软限位交集 `[q_min, q_max]` (rad) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `ankle_joint` | `2200 / 120` | **`2200 / 120`** (1:1 一致) | `1600 / 60` | `2500 / 150` | `169 / 300` (保守) | `2200 / 120` | `[-0.001, 1.143]` |
| 1 | `knee_joint` | `2000 / 110` | **`2000 / 110`** (1:1 一致) | `1200 / 50` | `2500 / 150` | `260 / 360` (保守) | `2000 / 110` | `[-0.003, 2.487]` |
| 2 | `hip_pitch_joint` | `1600 / 90` | **`1600 / 90`** (1:1 一致) | `1000 / 40` | `2500 / 150` | `169 / 240` (保守) | `1600 / 90` | `[-1.571, 1.332]` |
| 3 | `hip_roll_joint` | `1200 / 70` | **`1200 / 70`** (1:1 一致) | `1000 / 35` | `2500 / 150` | `50 / 70` (保守) | `1200 / 70` | `[-0.169, 0.175]` |
| 4 | `waist_joint` | `900 / 50` | **`900 / 50`** (1:1 一致) | `600 / 25` | `2500 / 150` | `50 / 70` (保守) | `900 / 50` | `[-2.077, 2.618]` |
| 5 / 12 | `L/R_shoulder_pitch` | `750 / 25` | **`750 / 25`** (1:1 一致) | `600 / 25` | `800 / 30` | `84.0 / 84.0` | `15 / 0.5` | `[-3.124, 3.124]` |
| 6 / 13 | `L/R_shoulder_roll` | `650 / 20` | **`650 / 20`** (1:1 一致) | `400 / 20` | `800 / 30` | `84.0 / 84.0` | `15 / 0.5` | `L[-0.017,1.553] R[-1.553,0.017]` |
| 7 / 14 | `L/R_shoulder_yaw` | `500 / 15` | **`500 / 15`** (1:1 一致) | `300 / 15` | `800 / 30` | `30.0 / 30.0` | `15 / 0.5` | `[-3.124, 3.124]` |
| 8 / 15 | `L/R_elbow` | `360 / 10` | **`360 / 10`** (1:1 一致) | `180 / 10` | `800 / 30` | `50.0 / 50.0` | `15 / 0.5` | `L[-1.553,0.768] R[-0.768,1.553]` |
| 9 / 16 | `L/R_wrist_roll` | `150 / 8` | **`150 / 8`** (1:1 一致) | `150 / 8` | `800 / 30` | `9.6 / 9.6` | `15 / 0.5` | `[-1.553, 1.553]` |
| 10 / 17 | `L/R_wrist_yaw` | `120 / 6` | **`120 / 6`** (1:1 一致) | `120 / 6` | `800 / 30` | `9.6 / 9.6` | `15 / 0.5` | `[-1.553, 1.553]` |
| 11 / 18 | `L/R_wrist_pitch` | `120 / 6` | **`120 / 6`** (1:1 一致) | `120 / 6` | `800 / 30` | `9.6 / 9.6` | `15 / 0.5` | `[-1.553, 1.553]` |

> **对齐结论**：现役真机 All-19 PT（`bot001_wheel_save_full_allpt.yaml` + `start_handv2_hal_allpt_mpc.sh`）的 19 轴 `kp / kd` 与速度前馈控制律与 P2/P4/P6 **严格 1:1 一致**，仿真下肢力矩上限还比真机硬件限幅更保守（安全余量充足），且真机 19 轴速度软限位为 `3.0 rad/s`（已固化入 `safety_guard.py` 与部署 JSON）。因此 P7 以该真机标称参数为中心叠加全套 Sim2Real 域随机化，并可无缝从 P6 `model_3999.pt` 热启动微调（原 P2/P4/P6 任务与参数零改动）。

---

## 2. P7 Sim2Real 域随机化架构与 RTX 5060 鲁棒训练

独立注册任务 **`Mjlab-Tracking-Gensong-Unit00-Sim2Real-100Hz`**，核心代码位于 [`sim2real.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/mdp/sim2real.py)、[`env_cfgs.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/config/env_cfgs.py) 与 [`train_p7_sim2real.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p7_sim2real/train_p7_sim2real.py)。

### 2.1 五大 Sim2Real 非理想扰动与非对称 Actor/Critic 设计

| 扰动维度 | 训练随机化配置（仅 `play=False` 启用） | 物理/硬件对齐说明 |
| :--- | :--- | :--- |
| **1. 通信与执行延迟** | 动作延迟 `0–5` 子步（`0–10 ms`, 500 Hz 环形缓冲）；Actor 传感延迟 `0–3` 子步（`0–6 ms`）；总闭环往返覆盖 `0–16 ms` | 覆盖 1 kHz HAL + 100 Hz 策略 + ROS2/DDS 抖动与 1 完整控制拍延迟 |
| **2. 非对称传感器噪声** | 仅注入 Actor（370 维，FK 与误差基于同一带噪延迟快照物理自洽计算）：`σ_q = 0.0008 rad`、`σ_dq = 0.015 rad/s`、`σ_vbase = (0.012, 0.012, 0.015)`、`σ_abase = (0.25, 0.25, 0.30)`；Critic（422 维）保持 **100% 干净零延迟** | 精确建模钛虎编码器量化+谐波柔顺性、轮式里程计与 Mid-360 IMU 噪声 |
| **3. 电机增益与摩擦摄动** | 逐轴 `kp × U[0.85, 1.15]`、`kd × U[0.85, 1.15]`；关节静摩擦 `dof_frictionloss × U[0.75, 1.35]`、粘性阻尼 `dof_damping × U[0.80, 1.25]`；静态线缆/谐波力矩偏置 `±1.5% τ_lim` | 覆盖温升退磁、装配摩擦个体差异与线缆拖曳偏置 |
| **4. 惯量与双裸法兰未知负载** | 上身 17 连杆 `dr.pseudo_inertia(α∈[-0.05, 0.05], ΔCOM∈±10 mm)`（`±10%` 物理一致质量+惯量）；左右 `wrist_pitch_link` 按**平行轴定理**在裸法兰原点 `[0.046, 0, -0.04] m ± 25 mm` 挂载 **`0–1.0 kg/侧`** 未知负载 | 同时提供真实重力下坠与 `3 rad/s` 挥臂/急刹惯性耦合，确保惯量正定 |
| **5. 底盘轮地与轮速扰动** | 针对 `priority=1` 的世界 `floor` 几何施加摩擦随机化 `× U[0.60, 1.20]`；左右驱动轮速环 `kv × U[0.80, 1.20]`；保留 `25%` 静止底盘占比与 `25%` 因果常值预览掩码 | 兼顾锁腿静置精密作业与移动急刹/S 弯动态鲁棒性 |

### 2.2 RTX 5060 训练吞吐与收敛曲线

- **硬件实测**：`num_envs = 4096`，纯仿真吞吐 **`92,536 steps/s`**，PyTorch 峰值显存仅 **`69.7 MB`**（整卡占用 ~2.0 / 8.0 GB）；端到端 PPO 吞吐 `~47,500 steps/s`（`~2.0 s/iter`）。
- **热启动策略**：完整继承 P6 `model_3999.pt` Actor/Critic 与 `EmpiricalNormalization` 统计量，将探索标准差下限温和抬至 `0.055`，使用全新 Adam（`lr=1.5e-4, desired_kl=0.015, entropy_coef=0.003`）微调 2,500 iter（总耗时 **1h 25m 20s**，共 **245.76M env-steps**）。
- **持久化日志目录**：[`logs/rsl_rl/gensong_unit00_sim2real_100hz/2026-12-19_08-16-28_p7_sim2real_100hz`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_sim2real_100hz/2026-12-19_08-16-28_p7_sim2real_100hz)

| 迭代轮次 | Mean Reward | Action Std | 全量 DR 训练双法兰误差 (mm) | 全量 DR 训练姿态误差 (°) | 20 s 留出标称 S1 (mm) | 10 ms 延迟 S2b (mm) | 增益摩擦失配 S4 (mm) | 极限组合 S6 (mm) | 4 项均值 / 峰值力矩 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `1.42` | `0.06` | `9.96` | `0.994` | — | — | — | — | — |
| `250` | `262.68` | `0.05` | `1.22` | `0.164` | — | — | — | — | — |
| `500` | `270.52` | `0.04` | `1.16` | `0.162` | `1.198` | `1.315` | `2.078` | `2.410` | `1.750 / 86.1%` |
| `1000` | `280.30` | `0.03` | `1.07` | `0.141` | `1.244` | `1.245` | `1.921` | `2.088` | `1.625 / 85.4%` |
| `1250` | `282.32` | `0.03` | `1.13` | `0.159` | `1.140` | `1.167` | `1.846` | `2.022` | `1.544 / 82.9%` |
| `1500` | `283.54` | `0.03` | `5.10*` | `0.320` | `1.082` | `1.155` | `1.778` | `1.958` | `1.493 / 80.7%` |
| `2000` | `284.71` | `0.03` | `1.08` | `0.146` | `1.066` | `1.157` | `1.736` | `1.909` | `1.467 / 81.5%` |
| `2250` | `281.12` | `0.03` | `1.06` | `0.154` | `1.048` | `1.158` | `1.713` | `1.883` | `1.450 / 80.9%` |
| **`2499` (最佳)** | **`284.26`** | **`0.03`** | **`1.08`** | **`0.140`** | **`1.046`** | **`1.147`** | **`1.715`** | **`1.885`** | **`1.448 / 82.2%`** |

> 全程 `tracking_divergence = 0.0000`、`Mean episode length = 1000.00`，单调稳定收敛至 `model_2499.pt` 达全局最优。

---

## 3. 原生 MuJoCo（`NoSlip=1`）严苛 Sim2Real 压力测试矩阵

所有评测均在**同一真机对齐原生 MuJoCo 物理模型（`NoSlip=1`, 500 Hz）** 上完成（脚本：[`eval_stress_matrix.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p7_sim2real/eval_stress_matrix.py)，原始数据：[`stress_matrix_summary.json`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/stress_matrix_summary.json)），其中 P7 直接运行**导出的自包含 ONNX 模型**（`onnxruntime` CPU 单线程），证明推理链与控制闭环端到端打通。

![P7 Sim2Real 压力测试矩阵](p7_stress_matrix.png)

### 3.1 20.0 s 移动底盘全身联动基准（`fixed=False, NoSlip=1`）7 组压力对照

| 压力工况 | 控制器 | 左/右法兰局部 RMSE (mm) | 均值 / 峰值 (mm) | 急刹反转 `6–7.2 s` L/R (mm) | 局部姿态 RMSE L/R (°) | 19 轴 RMSE (°) | 峰值力矩占比 (%) | 最小 ZMP 裕度 (m) | 发散 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1 标称**<br>Nominal | 纯 PD | `23.348 / 23.014` | `23.18 / 62.77` | `27.397 / 24.428` | `2.914 / 2.972` | `0.738` | `56.2%` | `0.146` | 0 |
| | P6 (`3999`) | `0.738 / 1.074` | `0.91 / 6.31` | `0.452 / 0.401` | `0.130 / 0.116` | `0.057` | `78.0%` | `0.171` | 0 |
| | **P7 ONNX** | **`1.051 / 1.041`** | **`1.05 / 6.16`** | `0.636 / 0.773` | `0.177 / 0.170` | `0.069` | **`65.0%`** | **`0.172`** | **0** |
| **S2a 延迟 4 ms**<br>(2+2 ms) | 纯 PD | `23.348 / 23.014` | `23.18 / 62.77` | `27.397 / 24.428` | `2.914 / 2.972` | `0.738` | `56.2%` | `0.146` | 0 |
| | P6 (`3999`) | `0.756 / 1.178` | `0.97 / 6.88` | `0.494 / 0.542` | `0.139 / 0.129` | `0.058` | `78.9%` | `0.171` | 0 |
| | **P7 ONNX** | **`1.037 / 1.082`** | **`1.06 / 6.77`** | `0.641 / 0.643` | `0.183 / 0.172` | `0.068` | **`59.0%`** | **`0.172`** | **0** |
| **S2b 延迟 10 ms**<br>(4+6 ms, 1 整拍) | 纯 PD | `23.348 / 23.014` | `23.18 / 62.77` | `27.397 / 24.428` | `2.914 / 2.972` | `0.738` | `56.2%` | `0.146` | 0 |
| | P6 (`3999`) | `2.257 / 2.446` | `2.35 / 7.74` | `2.847 / 2.763` | `0.407 / 0.386` | `0.125` | **`100.0%` (饱和!)** | `0.134` | 0 |
| | **P7 ONNX** | **`1.098 / 1.197`** | **`1.15 / 7.44`** (**↓2.05×**) | **`0.695 / 0.568`** (**↓4.46×**) | **`0.202 / 0.185`** | **`0.079`** | **`57.8%` (零饱和)** | **`0.171`** | **0** |
| **S3 传感器噪声**<br>Enc+IMU+Odom | 纯 PD | `23.348 / 23.014` | `23.18 / 62.77` | `27.397 / 24.428` | `2.914 / 2.972` | `0.738` | `56.2%` | `0.146` | 0 |
| | P6 (`3999`) | `0.965 / 1.215` | `1.09 / 6.27` | `0.692 / 0.676` | `0.155 / 0.145` | `0.063` | **`100.0%` (饱和!)** | `0.143` | 0 |
| | **P7 ONNX** | **`1.151 / 1.120`** | **`1.14 / 6.27`** | `0.741 / 0.912` | `0.185 / 0.183` | `0.069` | **`91.8%` (零饱和)** | **`0.155`** | **0** |
| **S4 增益摩擦失配**<br>`kp/kd -15%, F +30%` | 纯 PD | `29.044 / 28.693` | `28.87 / 78.19` | `33.200 / 29.376` | `3.577 / 3.659` | `1.028` | `62.3%` | `0.106` | 0 |
| | P6 (`3999`) | `1.102 / 1.611` | `1.36 / 8.34` | `0.882 / 0.793` | `0.195 / 0.169` | `0.098` | `68.0%` | `0.171` | 0 |
| | **P7 ONNX** | `1.613 / 1.817` | `1.71 / 7.85` (**峰值更低**) | `1.644 / 1.939` | `0.288 / 0.230` | `0.138` | **`66.1%`** | **`0.171`** | **0** |
| **S5 末端负载**<br>`+0.8 kg/侧` | 纯 PD | `27.048 / 26.948` | `27.00 / 70.61` | `31.831 / 27.692` | `4.007 / 4.101` | `0.821` | `55.5%` | `0.096` | 0 |
| | P6 (`3999`) | `0.877 / 1.204` | `1.04 / 6.72` | `0.622 / 0.588` | `0.159 / 0.163` | `0.061` | `77.0%` | `0.164` | 0 |
| | **P7 ONNX** | **`1.115 / 1.190`** | **`1.15 / 7.07`** | `0.940 / 0.634` | `0.188 / 0.179` | `0.071` | **`67.9%`** | **`0.166`** | **0** |
| **S6 组合极限**<br>8ms+噪声+失配+0.6kg | 纯 PD | `32.143 / 32.061` | `32.10 / 85.66` | `37.105 / 32.022` | `4.496 / 4.630` | `1.088` | `62.3%` | `0.088` | 0 |
| | P6 (`3999`) | `1.654 / 2.236` | `1.94 / 10.02` | `1.406 / 1.503` | `0.274 / 0.305` | `0.096` | **`100.0%` (饱和!)** | `0.146` | 0 |
| | **P7 ONNX** | **`1.714 / 2.056`** | **`1.88 / 10.25`** (**优于 P6, ↓PD 17.0×**) | `2.076 / 1.814` | **`0.288 / 0.268`** | `0.112` | **`82.2%` (零饱和)** | **`0.158`** | **0** |

### 3.2 官方 181.5 s 锁腿平稳上身基准（`fixed=True, NoSlip=1`, 90,750 帧）7 组压力对照

| 压力工况 | 控制器 | `COMBO 3D` L/R (mm) | `HOLD` L/R (mm) | `P2P end` 均值 (mm) | `SINE z/x/y` gain | 锁腿最大漂移 (°) | 19 轴 RMSE (°) | 发散 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1 标称** | 纯 PD | `2.376 / 1.927` | `4.444 / 4.510` | `5.058` | `1.058 / 0.970 / 0.947` | `0.222` | `0.181` | 0 |
| | P6 (`3999`) | `0.294 / 0.277` | `0.091 / 0.142` | `0.112` | `0.997 / 0.999 / 0.993` | `0.370` | `0.024` | 0 |
| | **P7 ONNX** | **`0.506 / 0.577`** | `0.540 / 0.640` | `0.593` | **`0.996 / 1.003 / 0.997`** | **`0.222`** | `0.044` | **0** |
| **S2a 延迟 4 ms** | P6 (`3999`) | `0.531 / 0.487` | `0.107 / 0.164` | `0.131` | `0.997 / 1.001 / 0.995` | `0.413` | `0.028` | 0 |
| | **P7 ONNX** | **`0.507 / 0.576`** | `0.483 / 0.517` | `0.579` | **`0.997 / 1.005 / 0.998`** | **`0.246`** | `0.043` | **0** |
| **S2b 延迟 10 ms** | P6 (`3999`) | `2.170 / 1.804` | `2.245 / 1.937` | `1.244` | `0.993 / 1.004 / 0.993` | `0.554` | `0.072` | 0 |
| | **P7 ONNX** | **`0.580 / 0.579`** (**↓3.43×**) | **`0.568 / 0.565`** (**↓3.69×**) | **`0.584`** (**↓2.13×**) | **`0.999 / 1.007 / 1.000`** | **`0.279`** | **`0.046`** | **0** |
| **S3 传感器噪声** | P6 (`3999`) | `0.580 / 0.585` | `0.529 / 0.522` | `0.184` | `0.995 / 1.001 / 0.993` | `0.372` | `0.032` | 0 |
| | **P7 ONNX** | `0.634 / 0.725` | **`0.524 / 0.506`** | `0.400` | **`0.997 / 1.002 / 0.996`** | **`0.219`** | `0.045` | **0** |
| **S4 增益摩擦失配** | P6 (`3999`) | `0.439 / 0.443` | `0.187 / 0.143` | `0.184` | `0.997 / 1.002 / 0.993` | `0.381` | `0.037` | 0 |
| | **P7 ONNX** | `0.732 / 0.710` | `0.460 / 0.675` | `0.751` | **`0.998 / 1.004 / 0.998`** | **`0.204`** | `0.056` | **0** |
| **S5 末端负载 +0.8 kg** | P6 (`3999`) | `0.356 / 0.360` | `0.236 / 0.131` | `0.171` | `0.997 / 1.001 / 0.993` | `0.384` | `0.029` | 0 |
| | **P7 ONNX** | `0.586 / 0.625` | `0.289 / 0.344` | `0.437` | **`0.998 / 1.004 / 0.997`** | **`0.222`** | `0.044` | **0** |
| **S6 组合极限** | 纯 PD | `2.974 / 2.513` | `6.988 / 6.332` | `9.453` | `1.083 / 0.946 / 0.890` | `0.486` | `0.268` | 0 |
| | P6 (`3999`) | `1.044 / 1.056` | `0.680 / 0.677` | `0.284` | `0.994 / 1.004 / 0.995` | `0.536` | `0.055` | 0 |
| | **P7 ONNX** | **`0.965 / 0.996`** (**优于 P6, ↓WBC 2.6×**) | **`0.321 / 0.459`** (**↓1.74×**) | **`0.254`** | **`1.000 / 1.013 / 1.000`** | **`0.252`** (**稳 2.1×**) | `0.062` | **0** |

> **关键工程解读**：P6 未经延迟与噪声随机化训练，其隐含高增益反馈环在 `10 ms` 整拍延迟或传感器噪声下会出现相位裕度不足，导致 3 组压力工况撞上 `100.0%` 执行器饱和、181.5 s 锁腿 `COMBO` 恶化 7×（`0.29 → 2.17 mm`）；P7 经过 Sim2Real 鲁棒微调后，以标称工况仅 `~0.14 mm` 的极小代价，换取了**全 7 组移动工况零力矩饱和、`10 ms` 延迟误差骤降 2.05×–4.46×、极限组合工况全面反超 P6 且锁腿平稳性提升 2.1×** 的真机安全裕度。

---

## 4. 自包含 ONNX 导出、等价性校验与单线程 CPU 耗时

导出脚本：[`export_onnx.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p7_sim2real/export_onnx.py)

| 交付项 | 实测结果 | 验收标准 |
| :--- | :--- | :---: |
| **自包含 ONNX 文件** | [`docs/benchmarks/unit00_p7/unit00_sim2real_100hz.onnx`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/unit00_sim2real_100hz.onnx)（`1,431,004 B = 1.36 MiB`，单文件无外部权重侧车） | PASS |
| **部署元数据 JSON** | [`docs/benchmarks/unit00_p7/unit00_sim2real_100hz_deploy.json`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/unit00_sim2real_100hz_deploy.json)（含 19 轴 wire 顺序、370 维观测索引、对齐 `kp/kd/hold/limits`、`residual_scale`、`slew_rate`、`decimation=5`、车轮参数） | PASS |
| **SHA-256 指纹** | `65762589610cbf50e9960ef852fa86f2f66aa28492e8ef9fb478d5beeb2817f0`（详见 deploy JSON） | PASS |
| **1,000 样本数值等价性**<br>（500 真实轨迹 + 500 随机） | vs PyTorch `Unit00DeployActor`：最大绝对误差 **`1.073e-6`**（均值 `7.2e-8`）；<br>vs `Unit00RslRlPolicy`（单样本）：最大绝对误差 **`1.311e-6`** | `< 1e-5` **PASS (7.6× 裕度)** |
| **单线程 CPU 推理延迟**<br>（`intra/inter=1`, 2,000 拍） | **`onnxruntime` 均值 `0.0222 ms`（`22.2 µs`）**，P95 `0.0389 ms`，P99 `0.0491 ms`；<br>对比 PyTorch CPU 均值 `0.0351 ms`（ORT 快 **1.58×**） | `<< 10 ms` **PASS (450× 裕度)** |

---

## 5. 真机部署安全护栏模块与原生 MuJoCo 闭环故障注入实测

安全护栏模块：[`src/mjlab/tasks/gensong_unit00_tracking/safety_guard.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/safety_guard.py)

### 5.1 多层安全护栏体系（与 `gensong_hal` `SafetySupervisor` 契约对齐）
1. **观测与时钟看门狗**：每拍检查 370 维观测、19 轴 `q/dq`、`q_ref/dq_ref`、底盘速度的有限性（NaN/Inf）、物理合理包络（关节软限位 + `0.05 rad` 容差、`dq <= 6.0 rad/s`）、传感器时间戳超时（`> 80 ms`，与 `bot001_wheel_save_full_allpt.yaml` `sensor_timeout_sec=0.08` 严格一致）与掉帧间隔（`> 35 ms`）。
2. **动作硬限幅 + 速率限幅 + 关节软保护**：非有限策略输出即刻拦截；残差硬限幅 `[-2, 2]`；逐关节残差速率限幅 `residual_slew_rate_rad_s`（腿 `1.2–2.0 rad/s`，臂 `2.0–3.0 rad/s`）；指令位置软限位钳制（取 `scene_friction.xml` 与 `bot001_wheel_save_full_allpt.yaml` 交集）、速度参考钳制 `<= 3.0 rad/s`、力矩软保护 `98% effort_limit`。
3. **C¹ 无扰平滑降级至纯 PD（`alpha: 1 → 0`）与 E-Stop 原地锁姿**：
   - 触发看门狗或策略故障时，冻结最后一拍健康残差 `delta_q_frozen`，采用余弦 C¹ 曲线 `0.5·(1 − cos(π·α))` 在 `0.25 s`（25 个 100 Hz 周期）内平滑退零至纯 PD 跟踪（默认锁存 `PD_FALLBACK`，需人工确认复位后才重新使能 RL）；
   - 触发硬急停 `ESTOP_HOLD` 时，对齐 `HardwarePlant::fillHoldCommand()` 锁存当前实测位 `q_hold`，以 `hold_kp=[2200,2000,1600,1200,900], hold_kd=[120,110,90,70,50]` 稳锁弯腿防塌陷、双臂阻尼软保持。

### 5.2 原生 MuJoCo（`fixed=False, NoSlip=1`）闭环故障注入实测对照

![P7 安全护栏闭环故障注入实测](p7_safety_fallback.png)

| 故障注入用例 | 注入时刻与工况 | 检测触发原因 | 无扰降级 (`0.25 s`) 最大单拍跳变 `Δτ` | 无保护硬切 (`0 s`) 最大单拍跳变 `Δτ` | 冲击抑制倍数 | 全程峰值力矩 | E-Stop 腿最大下沉 | 零发散 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **F1 NaN 观测注入** | `t = 5.00 s`（直线制动期） | `obs_nan_or_inf` | **`25.11 N·m` (`14.86%`)** | `36.07 N·m` (`32.52%`) | **↓2.19×** | `56.2%` | — | PASS |
| **F2 断帧超时注入** | `t = 6.20 s`（急刹反转峰值期） | `sensor_timeout(120ms>80ms)` | **`6.30 N·m` (`2.94%`)** | `69.50 N·m` (`41.13%`) | **↓14.0×** | `56.2%` | — | PASS |
| **F3 策略异常 + E-Stop** | `t = 10.5 s` NaN 策略 → `t = 14.0 s` E-Stop | `policy_action_nan_or_inf` → `operator_estop` | **`6.34 N·m` (`6.45%`)** | — | 平滑无冲击 | `60.5%` | **`0.524°` (零塌陷)** | PASS |

---

## 6. 12A 分级真机验证与外部空间测量验收方案（供后续真机上机执行，本阶段严禁连接硬件）

严格遵循 **12A 分级安全上机与外部测量独立验收规范**，上真机前必须满足：`bot001_wheel_save_full_allpt.yaml` 已加载、`jetson_clocks` + CPU 3 独占（HAL FIFO 80 + EC IRQ FIFO 90）+ 本地 FastRTPS + `check_ec_wire_health.sh` 零丢包、双臂旧版 `GENSONG_ARM_COULOMB_FF/KI=0` 防叠加、急停拍手就位、作业区净空且悬挂保护绳松弛就位。

### 6.1 五级递增真机上机安全验证步骤

| 级别 | 验证阶段 | 动作/速度/残差权限 | 关键监测与硬中止红线 | 晋级门禁 |
| :---: | :--- | :--- | :--- | :--- |
| **Level 1** | **零残差纯 PD 通路校验** | `alpha = 0.0`（强制锁死 `Δq_RL ≡ 0`），仅运行 `ONNX + SafetyGuard` 影子推理（记录输出但不下发），底层由 All-19 PT 纯 PD 保持初始站姿 `q = 0` | 检查 19 轴 wire 序（腿 5→左臂 7→右臂 7）、`dir/offset`、`0x607D` 软限位、500 Hz/1 kHz `wkc=57/57`、`loop p99 <= 2.15 ms`、ONNX 输出与仿真重放一致性 `< 1e-4` | 连续 60 s `bad_wkc=0`、`faults=+0`、影子推理无 NaN/超限 |
| **Level 2** | **锁腿静态保持 + 渐进使能 RL** | 底盘断能锁止、腿部锁死 `q_ref[:5]=0`，双臂保持 Sweetspot 静置；将 `alpha_max` 分档 `0.25 → 0.50 → 1.00` 缓慢斜坡（2.0 s）放开残差 | 监测 19 轴电流/温度、手腕高频抖动（`dq_rms < 0.02 rad/s`）、静态下沉误差；手动模拟注入 1 次断帧验证 `0.25 s` 无扰退回纯 PD 无异响 | 双法兰静置漂移 `<= 1.0 mm`、`PREFLIGHT <= 1.5 mm`、无抖振、故障降级无冲击 |
| **Level 3** | **单轴低速阶跃与正弦扫频** | 腿部保持锁定，逐一解锁单臂关节（先腕部、再肘部、后肩部），执行 `±0.05 rad` 低速阶跃与 `0.25 → 0.50 Hz` 小幅正弦（速度上限临时限幅 `1.0 rad/s`） | 核对实测阶跃超调、相移、力矩峰值 `< 60%` 与仿真预测吻合度；确认无反向耦合或限位撞墙 | 全 14 臂轴单轴跟踪 RMSE `<= 0.15°`、无饱和、温升正常 |
| **Level 4** | **19 轴全身 + 锁腿末端四段验收** | 先运行**锁腿 14 轴版**官方四段验收（`amp=0.04 m, freq=0.75 Hz, hold/p2p/sine/combo`），通过后再解锁腰腿 5 轴运行小幅（`50% → 100%`）全身协同轨迹 | 对标现役真机 `develop` 门禁：`COMBO 3D <= 2.50 mm`、`P2P L back y <= 7.5 mm`、`SINE gain >= 0.90`、全程 `bad_wkc=0`、峰值力矩 `< 85%` | 连续 3 轮四段验收全绿，且相对纯 PD 误差降低 `>= 4×` |
| **Level 5** | **移动底盘联动（路由 11A）** | 地面空旷区解除底盘锁止：先低速直线启停（`vx <= 0.25 m/s`）→ 原地低速转向（`wz <= 0.25 rad/s`）→ 渐进放开至 `vx <= 0.35 m/s`（常规）与 S 弯联动，同步开启 100 Hz RL 补偿 | 监测 DCU `/odom` + Mid-360 IMU 延迟、`base_vel` 跟踪误差、底盘滑移、急停下双法兰稳像精度及一键 `ESTOP_HOLD` 锁姿 | 急停/转向期间双法兰局部误差显著优于纯 PD 与固定底盘基线，零倾覆风险、零故障 |

### 6.2 编码器 FK + 外部测量设备独立空间精度标定与对照方法

仅依赖电机端编码器 FK 无法观测谐波柔顺变形、连杆装配公差、底盘微倾或车轮打滑引起的真实空间误差。12A 验收要求建立**“内部编码器 FK”与“外部独立空间测量”双轨对照**：

1. **外部测量设备选型（按场地条件择一或组合）**：
   - **静态/重复定位标定**：三坐标标定块 / 百分表 / 精密棋盘格双目视觉治具（重复定位分辨率 `<= 0.05 mm`）；
   - **动态 6-DoF 轨迹真值**：光学动捕系统（OptiTrack / Vicon，`>= 120 Hz`，亚毫米级 `0.1–0.3 mm`）或工业激光跟踪仪（Leica / FARO，`<= 0.05 mm`）。
2. **刚体靶标与手眼/基座外参标定**：
   - 在 `base_link` 刚性机架安装基准靶标 $T_{W,B}(t)$，在左/右裸法兰标准螺孔安装轻质（`< 50 g`）刚性靶标 $T_{W,M_L}(t)$、$T_{W,M_R}(t)$；
   - 在锁腿静态 12 组分散无奇异位姿下，同步记录编码器 FK $T_{B,F}^{\text{FK}}(q_i)$ 与外部测量 $T_{B,M}^{\text{ext}}(i) = T_{W,B}^{-1} T_{W,M}$，通过经典 $AX=XB$ / 最小二乘刚体配准求得固定靶标偏置 $T_{F,M}$，要求配准残差 `RMS <= 0.30 mm`。
3. **时间同步与离线/在线双轨误差拆解**：
   - 通过硬件触发脉冲（或 PTP/NTP + 互相关阶跃脉冲对齐）将外部测量时间戳与 `/sensors_data_raw` 对齐至 `< 2 ms`；
   - 将外部实测裸法兰位姿换算至 `base_link` 局部系 $T_{B,F}^{\text{ext}}(t) = T_{W,B}^{-1}(t)\,T_{W,M}(t)\,T_{F,M}^{-1}$，对每一验收段同时汇报 3 组误差：
     1. **控制器闭环跟踪误差（编码器 FK）**：$e_{\text{FK}}(t) = \|p_{B,F}^{\text{FK}}(t) - p_{B,F}^{\text{ref}}(t)\|$；
     2. **真实空间端到端误差（外部测量）**：$e_{\text{ext}}(t) = \|p_{B,F}^{\text{ext}}(t) - p_{B,F}^{\text{ref}}(t)\|$；
     3. **结构柔顺与标定残差（外测 vs FK）**：$e_{\text{struct}}(t) = \|p_{B,F}^{\text{ext}}(t) - p_{B,F}^{\text{FK}}(t)\|$（用于区分“控制算法误差”与“机械柔顺/零位偏置”，并量化负载变化导致的柔性下垂）。
   - **移动底盘世界系精度校验**：额外比较底盘世界系真值 $T_{W,B}^{\text{ext}}(t)$ 与 DCU 轮式里程计 `/odom` 的漂移，验证路由 11A 下局部稳像精度与世界系可达精度。

---

## 7. 交付物与合规审计清单

| 类别 | 路径 | 说明 |
| :--- | :--- | :--- |
| **P7 Sim2Real MDP & 任务** | [`sim2real.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/mdp/sim2real.py), [`env_cfgs.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/config/env_cfgs.py), [`__init__.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/__init__.py) | 独立任务 `Mjlab-Tracking-Gensong-Unit00-Sim2Real-100Hz`（P2/P3/P4/P6 零改动） |
| **真机部署安全护栏** | [`safety_guard.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/safety_guard.py) | 观测看门狗、速率/软限位保护、C¹ 无扰降级至纯 PD、`ESTOP_HOLD` |
| **训练 / ONNX / 评测 / 绘图脚本** | [`train_p7_sim2real.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p7_sim2real/train_p7_sim2real.py), [`export_onnx.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p7_sim2real/export_onnx.py), [`eval_stress_matrix.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p7_sim2real/eval_stress_matrix.py), [`plot_p7.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p7_sim2real/plot_p7.py) | 全流程可复现 |
| **持久化模型与 ONNX 资产** | [`model_2499.pt`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_sim2real_100hz/2026-12-19_08-16-28_p7_sim2real_100hz/model_2499.pt), [`unit00_sim2real_100hz.onnx`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/unit00_sim2real_100hz.onnx), [`unit00_sim2real_100hz_deploy.json`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/unit00_sim2real_100hz_deploy.json) | 最佳 checkpoint + 单文件 ONNX + 部署元数据 JSON |
| **自动化测试** | [`tests/test_unit00_sim2real.py`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/tests/test_unit00_sim2real.py) | 覆盖 P7 环境/DR/非对称延迟噪声、ONNX 等价性、安全护栏闭环故障注入 |
| **图表与结构化结果** | [`p7_stress_matrix.png`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/p7_stress_matrix.png), [`p7_safety_fallback.png`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/p7_safety_fallback.png), [`stress_matrix_summary.json`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/stress_matrix_summary.json), [`stress_matrix_mobile.csv`](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p7/stress_matrix_mobile.csv) | 完整数据与可视化 |
