# Unit00 V2.2 P5 评测报告：19 轴全身 IK + 100 Hz RL 双裸法兰 6-DoF 末端位姿跟踪对标真实 MPC + WBC

> **结论摘要**：采用路由 **10A（末端 6-DoF 目标 → 19 轴全身 IK → 19 轴关节参考 → 零样本复用 P4 最佳 100 Hz RL `model_4750.pt` → 500 Hz 底层 PD）**，在固定底盘原生 MuJoCo 3.7.0（`NoSlip=1`, 500 Hz）18 s 全场景双裸法兰 6-DoF 笛卡尔基准上，**零样本（未微调）全面大幅超越真实 MPC + WBC（`BodyEeOnly` 模式 5，解锁全身下肢/躯干协同）与 IK + 纯 PD**：
> - **全段（18 s, 9001 帧）双裸法兰位置 RMSE**：**`1.231 / 1.226 mm`** vs MPC + WBC **`7.935 / 8.347 mm`**（降低 **6.4×–6.8×**）vs IK + 纯 PD **`23.936 / 23.628 mm`**（降低 **19.3×–19.4×**）；
> - **全段双裸法兰姿态 RMSE**：**`0.218° / 0.191°`（`0.0038 / 0.0033 rad`）** vs MPC + WBC **`2.941° / 2.199°`（`0.0513 / 0.0384 rad`）**（降低 **11.5×–13.5×**）vs IK + 纯 PD **`3.025° / 2.918°`**（降低 **13.9×–15.3×**）；
> - **全部 4 个窗口（`static_pose` / `single_arm` / `dual_wholebody` / `heldout_dynamic`）+ `static_hold_1_3s`、左右双法兰、RMSE / P95 / Peak 全部 100% 胜出**；三方均满足 `replay_max = 0.00e+00 <= 1e-8`、零力矩饱和、零底盘漂移；
> - **误差拆解**：19 轴全身 IK 位置最大残差仅 **`0.000012 mm`（12 nm）**、姿态最大残差 **`0.000002°`（2 µdeg）**，占端到端总误差 `< 0.001%`；端到端误差 **`> 99.999%`** 来自 100 Hz RL 底层跟踪残差（主要集中在高速动态腕关节 `left_wrist_yaw` / `left_wrist_pitch`），无任何 IK 求解瓶颈；
> - **实时性（单核 CPU，无 GPU 依赖）**：在线 100 Hz 全链路（单步 IK `0.766 ms` + 4 步前瞻 IK `2.212 ms` + RL 观测组装 `1.256 ms` + 100 Hz RL 推理 `0.068 ms`）合计 **`4.301 ms` 均值 / `5.493 ms` P95 / `8.117 ms` 峰值**，严格低于 `10.0 ms` 的 100 Hz 实时预算（GPU 上策略推理仅 `0.055 ms`）。
> - **进入 P6 结论**：**完全具备进入 P6（移动底盘全身联动）的条件**，无需先对 `model_4750.pt` 做 P5 定向微调（但在 P6 全身扩展训练时，建议将手腕关节速度采样上限由 `2.0 rad/s` 适当扩至 `2.8–3.0 rad/s` 以进一步压低高动态腕部峰值误差）。

> **补充专项核查（必读）**：关于 `kuavo-ros2` 官方末端验收脚本（`gensong_handv2_acceptance_test.py` + `synthesize_tuned_task()`）的跨仓只读核查、P5 18 s 补齐官方调优 `task.info` 后的修正对比（MPC+WBC 由 `7.94/8.35 mm` 降至 `5.39/5.28 mm`，零样本 IK+100 Hz RL 仍以 `4.3×–9.9×` 胜出），以及严格按官方 181.5 s 四段测试方法与双口径同台复测结果，详见 [p5_wbc_official_ee_audit.md](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p5/p5_wbc_official_ee_audit.md)。

---

## 1. WBC 真实末端笛卡尔控制链路核查与锁步验证证据

通过跨仓只读核查 `kuavo-ros2`（固定提交 `beadf6cc204690ed1dac147e0ad414376fef2afc`，严格只读未改动任何文件），确认 Unit00 V2.2 裸法兰模型在真实 MPC + WBC 中的双末端 6-DoF 笛卡尔跟踪链路如下：

| 核查项 | 真实实现与源码依据（`kuavo-ros2`，只读） | P5 采集配置与审计证据 |
| :--- | :--- | :--- |
| **MPC 控制模式** | `MpcControlMode::BodyEeOnly = 5`（固定底盘 + 19 轴全身腿/躯干/双臂协同；对比 `ArmEeOnly = 4` 在 WBC `humanoidController_wheel_wbc.cpp:2835` 会锁定下肢 5 轴） | 启动 `mpc_control_mode:=4` 跑 100 拍完成时钟对齐，第 100 拍经 `/mobile_manipulator_mpc_control` 切至模式 `5`（规避 P2 已记录的冷启动直切模式 5 冻结问题） |
| **解锁模式 4 遗留下肢锁定** | `MobileManipulatorReferenceManager.cpp:4449` 在模式 4 启动时会置位 `enableLegJointTrack=true`（`Q=600` 拉回零位）；切入模式 5 后调用 `/mobile_manipulator_reset_torso(True)` 触发 `torsoModeFlag_=true` 并将 `enableLegJointTrack` 清零（第 5556 行） | 审计 `/mobile_manipulator/lb_mpc_constraint_usage` 全程唯一状态为 **`[0, 0, 1, 0, 0, 1]`**（`base=0, legJoint=0, torsoPose=1, armJoint=0, eeWorld=0, eeLocal=1`），确认 MPC 释放全部 19 轴协同（实测躯干活动幅度 `[24.3°, 42.6°, 37.1°, 19.2°, 30.6°]`，较未解锁时姿态 RMSE 降低 2×） |
| **末端优先权重切换** | `task.info` 中 `endEffectorBox` 与 `torsoBoxSoftCost` 受 `focus_ee` 与 `focus_z` 切换控制；默认 `desiredFocusEe_=false` | 切入模式 5 后向 `/mobile_manipulator_focus_ee` 发布 `True`、向 `/mobile_manipulator_focus_z` 发布 `False`，使 MPC 启用 `endEffectorBox.focus_barrier`（`delta=0.001`）并放开躯干 Z/X/Pitch 协同（`launch.log` 实证 `focus_ee: [ 1 ]` 与 `use_focus_z: [ 0 ]`） |
| **双末端轨迹接口与坐标系** | `/mobile_manipulator_timed_offline_traj`（`LbMultiTimedOfflineTraj`）+ `/mobile_manipulator_timed_offline_traj_enable`（`SetBool`）；`planner_index=0` 左裸法兰、`planner_index=1` 右裸法兰，`frame=1` 为 `base_link` 局部系（固定底盘零位与世界系严格重合，`< 1e-6 m`）；6D 向量为 `[x, y, z, yaw, pitch, roll]`（内旋 ZYX 欧拉角，`getQuaternionFromEulerAnglesZyx`） | 第 600 拍加载 4564 个 4 ms 量化节点（含 `PREFIX=0.25 s` 零位前缀）并使能；`timeHorizon = 0.3 s` 前瞻由 OCS2 `updateTimedOfflineTraj` 直接线性采样，与 IK+RL 的 0.3 s 前瞻窗口完全公平对等 |
| **锁步对齐与防冻结验证** | 复用 P2 `prepare.py` + `lockstep.inc` 隔离容器（`--network none --ipc private`，`ROS_DOMAIN_ID=224`，挂载全部仓库 `:ro`）；通过 `/hug/ee_reference_debug` 获取精确 `epoch = isofflineTrajUpdateStartTime_` | `epoch = 1.200000 s`，释放拍 `release_tick = 725`（对齐误差 `0.0 s`）；9001 帧全程 `mode=5, quick=0, ext_arm=0, enable_mpc=1`；`clock_offset_max = 0.0 s`；SQP 实际更新 **`1549` 次**，最大策略年龄 **`14.0 ms`**；原生重放 **`replay_max = 0.00e+00`**，零力矩饱和（峰值 `89.7%`） |

---

## 2. 19 轴全身 IK 算法、精度、平滑性与实时耗时

独立于 WBC 实现于 [ik.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/tasks/gensong_unit00_tracking/ik.py)，直接基于 P1 固定底盘 Unit00 V2.2 MuJoCo 模型（`SCENE_XML` + `fix_base_spec`），零 ROS / WBC 依赖。

### 2.1 算法要点
- **精确任务空间**：使用 `mj_jacBody` 获取双裸法兰 `left_tool_flange` / `right_tool_flange` 精确 12×19 几何雅可比与测地旋转向量误差 $\log(R^* R^\top)$，位置/姿态行尺度比 `rot_scale = 0.25 m/rad`。
- **精确 Schur 补 KKT 零空间优化**：每步迭代求解等式约束二次规划
  $$\min_{\Delta q:\; J\Delta q = r} \;\frac{1}{2}\Delta q^\top H \Delta q + g_{\text{null}}^\top \Delta q$$
  通过 19×19 + 12×12 双 Cholesky 精确求解并结合主动集（Active-Set）盒约束裁剪，保证**零空间正则绝不引入末端稳态偏置**，同时在 7 维冗余零空间内联合优化：
  1. **矢状静力学平衡流形**：`knee ≈ 2 * ankle`、`hip_pitch ≈ knee - ankle`（与 P3/P4 平衡流形一致），将全段静态重力力矩压在 `<= 41.2%` 限幅内；
  2. **横向重力保护**：提高 `hip_roll_joint`（50 N·m 限幅）正则权重，由 `waist_joint` 与双 7 轴臂主导侧向伸展；
  3. **舒适零位与时间连续平滑**：平滑惩罚 `q - q_prev` 消除分支跳变；
  4. **单臂过伸保护**：当肩-腕距离超过 `0.615 m`（低于 MPC `0.63 m` 阈值）时激活软排斥。
- **在线因果与前瞻生成**：`OnlineWholeBodyIKTracker` 支持逐帧在线求解 `q_ref(t), dq_ref(t)` 及滚动热启动前瞻窗口 `(t + 20, 40, 80, 160 ms)`，严格仅消费当前及 `<= 0.30 s` 笛卡尔前瞻窗口。

### 2.2 精度、平滑性与实时耗时（实测 `timing.json`）

| 指标 | 实测值 | 目标 / 预算 | 状态 |
| :--- | :---: | :---: | :---: |
| 全段 9001 帧收敛率 | **9001 / 9001 (100%)** | 100% | 通过 |
| 500 Hz 迭代次数（均值 / 最大） | **2.13 / 6 次** | — | 通过 |
| IK 位置残差（全段 RMSE / Peak） | **0.000004 mm / 0.000012 mm** | `< 0.05 mm` | 超标 **4000×** |
| IK 姿态残差（全段 RMSE / Peak） | **0.0000006° / 0.000002°** | `< 0.01°` | 超标 **5000×** |
| 19 轴越限 / 自碰接触 / 静态重力峰值 | **0 rad / 0 次 / 41.2%** | 0 / 0 / `< 75%` | 通过 |
| 500 Hz 单步 IK 耗时（单核 CPU 均值 / P95） | **0.424 ms / 0.591 ms** | — | 通过 |
| 100 Hz 单步 IK 耗时（单核 CPU 均值 / P95 / Max） | **0.766 ms / 1.123 ms / 1.872 ms** | — | 通过 |
| 100 Hz 4 点前瞻 IK 耗时（单核 CPU 均值 / P95） | **2.212 ms / 3.063 ms** | — | 通过 |
| 100 Hz RL 观测组装（CPU 均值 / P95） | **1.256 ms / 1.338 ms** | — | 通过 |
| 100 Hz RL 策略推理（CPU 均值 / P95；GPU 均值 / P95） | **0.068 ms / 0.086 ms**（GPU: **0.055 / 0.062 ms**） | — | 通过 |
| **100 Hz 在线全链路总耗时（单核 CPU 均值 / P95 / Max）** | **4.301 ms / 5.493 ms / 8.117 ms** | **`<= 10.0 ms`** | **满足实时部署** |

---

## 3. P5 双裸法兰 6-DoF 笛卡尔基准与三方同台闭环对照

基准套件（[protocol.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p5_cartesian/protocol.py)）时长 **18.0 s（500 Hz, 9001 帧）**，同一指令指纹 SHA-256 `command_id` 校验，覆盖 4 个连续 $C^2$ 过渡窗口：
1. `static_pose`（0–3 s）：由零位平滑过渡至非对称非零工作空间偏置位姿并静态保持（`static_hold_1_3s` 为 1–3 s 纯静置子段）；
2. `single_arm`（3–7 s）：左裸法兰 6-DoF 空间 8 字 + 三轴姿态变化，右裸法兰严格定点保持（检验双臂解耦）；
3. `dual_wholebody`（7–13 s）：前伸 `+14 cm`、下蹲 `-17 cm`、侧摆 `±10 cm`、转腰 `±14°` 叠加双臂差动 6-DoF 轨迹（强迫 19 轴全身协同）；
4. `heldout_dynamic`（13–18 s）：`0.32–0.64 Hz` 多频变频扫频双法兰 6-DoF 留出动态轨迹。

### 3.1 动力学一致性与安全审计

| 控制器 | MuJoCo 原生重放误差 `replay_max` | 力矩饱和帧数 | 峰值力矩占比 | 底盘漂移 `(xy, yaw)` | 躯干 5 轴活动幅度 `[踝, 膝, 髋俯仰, 髋横滚, 腰]` (deg) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **IK + 纯 PD** | `0.00e+00` | `0` | `66.9%` | `(0.0 m, 0.0 rad)` | `[10.96, 35.95, 7.05, 8.41, 17.78]` |
| **真实 MPC + WBC (`BodyEeOnly`)** | `0.00e+00` | `0` | `89.7%` | `(0.0 m, 0.0 rad)` | `[24.26, 42.63, 37.09, 19.18, 30.55]` |
| **IK + 100 Hz RL (`model_4750.pt`, 零样本)** | `0.00e+00` | `0` | `75.4%` | `(0.0 m, 0.0 rad)` | `[12.45, 33.18, 7.66, 7.82, 18.21]` |

### 3.2 端到端双裸法兰位置误差三方对照（mm，原始无时移）

| 窗口 | 法兰 | IK + 纯 PD (RMSE / P95 / Peak) | 真实 MPC + WBC (RMSE / P95 / Peak) | **IK + 100 Hz RL** (RMSE / P95 / Peak) | RL 相对 WBC RMSE 降幅 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`all` (0–18 s)** | 左 | `23.936 / 60.061 / 70.225` | `7.935 / 15.338 / 26.050` | **`1.231 / 2.556 / 5.174`** | **6.45× 更低** |
| **`all` (0–18 s)** | 右 | `23.628 / 57.339 / 72.483` | `8.347 / 16.246 / 23.070` | **`1.226 / 2.382 / 3.476`** | **6.81× 更低** |
| `static_pose` (0–3 s) | 左 | `10.380 / 11.078 / 11.119` | `5.472 / 9.467 / 10.721` | **`0.406 / 0.840 / 0.895`** | **13.47× 更低** |
| `static_pose` (0–3 s) | 右 | `13.613 / 14.646 / 14.697` | `5.531 / 10.495 / 11.784` | **`0.488 / 1.000 / 1.017`** | **11.33× 更低** |
| `static_hold` (1–3 s 子段) | 左 | `10.954 / 11.065 / 11.092` | `4.328 / 7.222 / 9.465` | **`0.283 / 0.341 / 0.342`** | **15.30× 更低** |
| `static_hold` (1–3 s 子段) | 右 | `14.398 / 14.639 / 14.672` | `3.741 / 7.661 / 9.492` | **`0.269 / 0.373 / 0.376`** | **13.89× 更低** |
| `single_arm` (3–7 s) | 左 | `14.149 / 22.059 / 26.802` | `7.403 / 12.178 / 16.509` | **`0.937 / 1.789 / 2.019`** | **7.90× 更低** |
| `single_arm` (3–7 s) | 右(定点) | `11.715 / 14.868 / 16.278` | `7.239 / 11.924 / 13.164` | **`1.246 / 2.030 / 2.640`** | **5.81× 更低** |
| `dual_wholebody` (7–13 s) | 左 | `36.628 / 66.306 / 70.225` | `7.732 / 13.905 / 26.050` | **`1.126 / 1.709 / 3.307`** | **6.86× 更低** |
| `dual_wholebody` (7–13 s) | 右 | `36.124 / 67.252 / 72.483` | `7.828 / 14.043 / 23.070` | **`1.163 / 1.896 / 3.213`** | **6.73× 更低** |
| `heldout_dynamic` (13–18 s) | 左 | `15.097 / 23.059 / 23.853` | `9.650 / 19.051 / 21.635` | **`1.769 / 3.291 / 5.174`** | **5.46× 更低** |
| `heldout_dynamic` (13–18 s) | 右 | `14.937 / 23.268 / 24.546` | `10.816 / 20.576 / 22.983` | **`1.549 / 3.000 / 3.476`** | **6.98× 更低** |

### 3.3 端到端双裸法兰姿态误差三方对照（deg `[rad]`，原始无时移）

| 窗口 | 法兰 | IK + 纯 PD (RMSE / P95 / Peak) | 真实 MPC + WBC (RMSE / P95 / Peak) | **IK + 100 Hz RL** (RMSE / P95 / Peak) | RL 相对 WBC RMSE 降幅 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`all` (0–18 s)** | 左 | `3.025 / 6.954 / 7.550` (`0.0528 rad`) | `2.941 / 5.342 / 7.895` (`0.0513 rad`) | **`0.218 / 0.501 / 0.733`** (`0.0038 rad`) | **13.52× 更低** |
| **`all` (0–18 s)** | 右 | `2.918 / 6.463 / 8.282` (`0.0509 rad`) | `2.199 / 3.788 / 6.086` (`0.0384 rad`) | **`0.191 / 0.410 / 0.622`** (`0.0033 rad`) | **11.50× 更低** |
| `static_pose` (0–3 s) | 左 | `2.017 / 2.273 / 2.292` (`0.0352 rad`) | `0.868 / 1.749 / 1.819` (`0.0151 rad`) | **`0.041 / 0.085 / 0.091`** (`0.0007 rad`) | **21.16× 更低** |
| `static_pose` (0–3 s) | 右 | `2.136 / 2.344 / 2.348` (`0.0373 rad`) | `1.047 / 1.734 / 1.897` (`0.0183 rad`) | **`0.050 / 0.125 / 0.139`** (`0.0009 rad`) | **21.02× 更低** |
| `static_hold` (1–3 s 子段) | 左 | `2.253 / 2.270 / 2.279` (`0.0393 rad`) | `0.742 / 1.408 / 1.682` (`0.0130 rad`) | **`0.025 / 0.033 / 0.034`** (`0.0004 rad`) | **29.97× 更低** |
| `static_hold` (1–3 s 子段) | 右 | `2.318 / 2.343 / 2.346` (`0.0405 rad`) | `0.853 / 1.167 / 1.192` (`0.0149 rad`) | **`0.021 / 0.024 / 0.024`** (`0.0004 rad`) | **41.06× 更低** |
| `single_arm` (3–7 s) | 左 | `2.092 / 3.131 / 3.413` (`0.0365 rad`) | `3.611 / 5.185 / 7.104` (`0.0630 rad`) | **`0.139 / 0.268 / 0.309`** (`0.0024 rad`) | **26.00× 更低** |
| `single_arm` (3–7 s) | 右(定点) | `2.070 / 2.763 / 2.892` (`0.0361 rad`) | `1.334 / 2.272 / 2.426` (`0.0233 rad`) | **`0.175 / 0.344 / 0.394`** (`0.0030 rad`) | **7.63× 更低** |
| `dual_wholebody` (7–13 s) | 左 | `4.407 / 7.204 / 7.550` (`0.0769 rad`) | `1.969 / 3.131 / 4.124` (`0.0344 rad`) | **`0.188 / 0.319 / 0.704`** (`0.0033 rad`) | **10.48× 更低** |
| `dual_wholebody` (7–13 s) | 右 | `4.226 / 7.651 / 8.282` (`0.0738 rad`) | `2.049 / 3.088 / 4.348` (`0.0358 rad`) | **`0.149 / 0.255 / 0.349`** (`0.0026 rad`) | **13.72× 更低** |
| `heldout_dynamic` (13–18 s) | 左 | `1.920 / 3.076 / 3.475` (`0.0335 rad`) | `3.949 / 7.091 / 7.895` (`0.0689 rad`) | **`0.334 / 0.651 / 0.733`** (`0.0058 rad`) | **11.82× 更低** |
| `heldout_dynamic` (13–18 s) | 右 | `1.749 / 2.864 / 3.273` (`0.0305 rad`) | `3.207 / 5.757 / 6.086` (`0.0560 rad`) | **`0.281 / 0.489 / 0.622`** (`0.0049 rad`) | **11.41× 更低** |

> **为什么真实 MPC + WBC 存在约 5–10 mm 与 1°–4° 跟踪误差？**
> 直接对应 `unit00/task.info` 的架构设计：`endEffectorBox` 设有 `±1 mm` 位置死区与 `±0.1 rad`（`±5.73°`）姿态软屏障死区，`endEffector.muWeights = [10, 10, 10, 120, 120, 120]` 与 `torsoTracking` / `baseCost.R` 共同折中，且 SQP 以 `dt = 20 ms`、2 次迭代在线滚动优化。相比之下，IK + 100 Hz RL 将几何求逆与动力学补偿解耦，IK 无任何死区（精度达纳米级），RL 在 100 Hz 以 19 轴残差直接补偿重力与动力学滞后。

---

## 4. 误差精确拆解与零样本短板归因（IK 误差 vs RL 控制误差）

对 **IK + 100 Hz RL (`model_4750.pt`)** 按 `FK(q_actual)` vs `T*`（端到端）、`FK(q_ref_IK)` vs `T*`（IK 求解误差）、`FK(q_actual)` vs `FK(q_ref_IK)`（RL 底层控制误差）三项严格拆解如下（完整 CSV 见 [decomposition.csv](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p5/decomposition.csv)）：

| 窗口 | 法兰 | 端到端 Pos RMSE (mm) | IK 求解 Pos RMSE (mm) | RL 控制 Pos RMSE (mm) | IK 占比 / RL 占比 | 端到端 Rot RMSE (deg) | IK 求解 Rot RMSE (deg) | RL 控制 Rot RMSE (deg) | 19 轴 `q_rmse` (mrad) | 19 轴 `dq_rmse` (rad/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all`** | 左 | `1.231` | `4.34e-6` | `1.231` | `0.0004% / 100.0%` | `0.218` | `5.90e-7` | `0.218` | `1.572` | `0.0167` |
| **`all`** | 右 | `1.226` | `3.58e-6` | `1.226` | `0.0003% / 100.0%` | `0.191` | `4.65e-7` | `0.191` | `1.572` | `0.0167` |
| `static_pose` | 左 / 右 | `0.406 / 0.488` | `2.2e-6 / 4.8e-7` | `0.406 / 0.488` | `<0.001% / 100.0%` | `0.041 / 0.050` | `2.8e-7 / 1.1e-7` | `0.041 / 0.050` | `0.322` | `0.0020` |
| `static_hold_1_3s` | 左 / 右 | `0.283 / 0.269` | `2.5e-6 / 5.3e-7` | `0.283 / 0.269` | `<0.001% / 100.0%` | `0.025 / 0.021` | `3.1e-7 / 1.2e-7` | `0.025 / 0.021` | `0.233` | `0.0004` |
| `single_arm` | 左 / 右 | `0.937 / 1.246` | `4.5e-6 / 5.1e-7` | `0.937 / 1.246` | `<0.001% / 100.0%` | `0.139 / 0.175` | `6.3e-7 / 1.2e-7` | `0.139 / 0.175` | `1.142` | `0.0108` |
| `dual_wholebody` | 左 / 右 | `1.126 / 1.163` | `6.0e-6 / 6.0e-6` | `1.126 / 1.163` | `<0.001% / 100.0%` | `0.188 / 0.149` | `7.6e-7 / 7.6e-7` | `0.188 / 0.149` | `1.332` | `0.0140` |
| `heldout_dynamic` | 左 / 右 | `1.769 / 1.549` | `2.4e-6 / 1.6e-6` | `1.769 / 1.549` | `<0.001% / 100.0%` | `0.334 / 0.281` | `4.3e-7 / 2.6e-7` | `0.334 / 0.281` | `2.379` | `0.0259` |

### 4.1 零样本短板与分布外（OOD）诚实归因
尽管 `model_4750.pt` 零样本已在全部 4 个窗口以 **5.5×–26×** 优势全面碾压真实 MPC + WBC，但对比其在 P2 关节基准上的 `0.254 / 0.227 mm` 表现，本测试仍如实暴露了两个轻微的分布外放大区间：
1. **`heldout_dynamic` 窗口（RMSE `1.769 / 1.549 mm`，Peak `5.174 / 3.476 mm`）**：逐轴误差拆解显示最大来源为 `left_wrist_yaw_joint`（`4.93 mrad`）、`left_wrist_pitch_joint`（`3.67 mrad`）与 `right_wrist_yaw_joint`（`2.90 mrad`）。原因是 `heldout_dynamic` 的 6-DoF 扫频在局部将 `left_wrist_yaw` 的参考角速度推至 **`2.471 rad/s`**，略超出 P4 训练采样上限 `max_joint_vel = 2.0 rad/s`（且 `elbow` 同步达到 `1.86 rad/s`）。
2. **`single_arm` 右法兰定点保持（RMSE `1.246 mm`）与 `dual_wholebody` 俯仰过渡**：当左臂快速运动诱导躯干/腰部小幅伴随运动时，右臂需要反向微调以维持绝对定点，RL 策略在 `right_wrist_yaw`（`1.83 mrad`）与 `left_wrist_pitch`（`3.50 mrad`）上略受跨臂耦合及非零偏置工作空间姿态影响。
3. **微调建议**：当前零样本表现已远超 P5 验收标准与真实 MPC+WBC 基线（全部窗口 RMSE `< 1.8 mm`、`< 0.34°`），**无需为 P5 单独微调**；进入 P6（移动底盘全身联动）重新训练/微调策略时，建议将手腕/肘部训练速度范围扩至 `2.8–3.0 rad/s` 并混入一定比例的 IK 衍生跨臂耦合轨迹，即可将高动态峰值进一步压缩至 `< 2 mm`。

---

## 5. 对比图表、复现命令、测试与进入 P6 结论

### 5.1 对比图表
- 18 s 双裸法兰端到端位置/姿态误差时序图：[p5_ee_flanges.png](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p5/p5_ee_flanges.png)
- 分窗口三方柱状对比 + IK/RL 误差对数拆解图：[p5_error_decomposition.png](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p5/p5_error_decomposition.png)

![Dual Bare-Flange Time Series](p5_ee_flanges.png)

![Three-Way Summary and Error Decomposition](p5_error_decomposition.png)

### 5.2 复现命令（从 `gensong_mjlab` 仓库根目录执行）

```bash
export PYTHONPATH="$PWD/src:$PWD"
P="$HOME/work/gensong_mjlab/.venv/bin/python"
S="scripts/gensong_unit00_bare_flange/p5_cartesian"
D="docs/benchmarks/unit00_p5"

# 1. 重算已归档三方评测与图表（无需 Docker / WBC）
"$P" "$S/evaluate.py" "$D"
"$P" "$S/plot.py" "$D"

# 2. 完整重新运行（含隔离 Docker 内真实 MPC + WBC 采集，严格只读 WBC）
OUT=$(mktemp -d "$PWD/unit00-p5.XXXXXX")
"$P" "$S/simulate_ik.py" "$OUT"
WBC="$HOME/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test" \
BASE="$HOME/leju/kuavo-ros2" \
WHEEL_DIR="/tmp/unit-p2/wheels" \
bash "$S/run_wbc_p5.sh" "$OUT"
"$P" "$S/evaluate.py" "$OUT"
"$P" "$S/plot.py" "$OUT"

# 3. 自动化测试
FORCE_CPU=1 "$P" -m pytest -q tests/test_unit00_ik_tracking.py
```

### 5.3 进入 P6（移动底盘全身联动）的明确结论
**结论：明确通过 P5，具备进入 P6 的全部技术条件。**
- 路由 10A（**19 轴全身 IK + 100 Hz RL + 底层 PD**）已在完全不依赖 WBC、零微调的前提下，在双裸法兰 6-DoF 静态保持、单臂解耦、19 轴全身大范围协同、高动态留出扫频四类工况全面超越真实 MPC + WBC（位置精度提升 **5.5×–15.3×**，姿态精度提升 **7.6×–41.1×**），且单核 CPU 全链路耗时仅 **`4.30 ms`（P95 `5.49 ms`）**。
- 下一步 P6 可直接将本模块扩展为移动底盘（`base_x, base_y, base_yaw` + 2 轮驱动 + 19 轴本体）的全身联动控制与基准评测。
