# Gensong 轮足人形 Sim2Real 协作指南（Stage 1: 4W 速度轮）

> 适用仓库：`gensong_mjlab`（本仓，远端 `origin`）↔ `robotframework_ros2`（双人共享主仓，远端 `gsgit`）
> 目标平台：83.34 kg 轮足人形机器人（22 钛虎 EtherCAT 关节 + 2 SteadyWin CAN 后驱轮 + WIT USB IMU；板端 `jetson@10.81.4.48` Orin Nano Super，ROS 2 Humble）
> 本文档所有路径与命令均按 `feature/gensong-sim2real @ f17b9a9e` 核对；`leg_5` 坐标/审计草稿尚在审查分支 `wip/sim2real-leg5-review`，**未合入、未授权上机**。

---

## 1. 项目概览与双仓协作契约

### 1.1 职责边界（D1）

| 角色 | 负责目录/模块 | 主要内容 |
|---|---|---|
| **算法 / RL 与上层控制（本仓主导）** | `gensong_mjlab`；`robotframework_ros2` 的 `gsrobot_control/`、`gsrobot_deploy/`、`gsrobot_description/`、`tools/sysid_collect/` | 建模、SysID 拟合、PPO 训练、原子导出、Sim2Sim/SIL/Real2Sim 门禁；状态机、斜坡过渡、ONNX 推理与采集脚本 |
| **系统层 / 底层硬件（同事）** | `robotframework_ros2` 的 `gsrobot_hw_real/`、板端 HAL 控制台、`ecConfig.json` 与 RT/udev 运维 | 1 kHz SOEM Ti5 PT、双轮 CAN 线程、WIT IMU、`Ti5Bus/BusLease`、硬件 fail-closed、标定与物理限位真源 |

### 1.2 仓库、远端与分支

| 仓库 | 远端 | 分支 | 用途 / 规则 |
|---|---|---|---|
| `gensong_mjlab` | **`origin`**（`git@github.com:daydayup202/gensong_mjlab.git`） | `feature/gensong-sim2real` | 仿真/训练共享主分支，保持可读、可测 |
| `gensong_mjlab` | `origin` | `wip/sim2real-leg5-review` | 临时审查交接分支：`leg_5` 坐标/审计/导出草稿 + `docs/review_handoff_20261224_leg5.md`（含 C1–C3/H1–H3/M1–M3/L1） |
| `robotframework_ros2` | **`gsgit`**（`ssh://git@gsgit.ustc.run:6888/zhaojie/gensong_leghal.git`） | `feature/hm/RealHardware` | 双人共享集成分支；**严禁推送 `origin`**（服务端异常），一律仅推 `gsgit` |
| `robotframework_ros2` | `gsgit` | `wip/hw-ti5-safety-review` | 硬件侧临时交接分支：`Ti5Bus/BusLease` 改动、`hal-pp.patch` 归档、独立审查清单 |
| `robotframework_ros2` | `gsgit` | `feature/hw-hal-safety` / `feature/rl-control-deploy` | 系统层同事 / 算法与控制日常子分支，验证后合回 `feature/hm/RealHardware` |

### 1.3 四项冻结接口契约（D2）

1. **配置单一真源（SSOT）**：全系统只认一份生产版 `ecConfig.json` + `ecConfig.json.review.json`（位于 `robotframework_ros2` 指定权威路径），板端 HAL 控制台、ROS 2、Jetson 共用并由启动/审计脚本校验 SHA-256；禁止在板端直接手改未入仓配置。
2. **24 轴 `ros2_control` + 传感器接口**：24 轴名称/顺序/符号与 `gs_sim2real.xml` 一致；上行 `position/velocity/torque`（85D `/observation`），下行 `position/velocity/kp/kd/ff`；EtherCAT `bad_wkc`/故障码、IMU 超时（>80 ms）或掉线、CAN 轮反馈丢失/指令超时一律 **fail-closed** 并安全停机；10 Hz `/gsrobot/hw_diag` 暴露 `cycle_p99_us / bad_wkc / overruns / slave_faults / imu_age_ms / can_age_ms / lease_owner`。
3. **总线互斥与安全停机（BusLease）**：同一时刻仅允许 HAL 控制台（PP）或 ROS 2 控制器（PT）独占 `enP8p1s0` 与 `can_wheel`；故障只锁存并逐轴失能回读，禁止自动清错/再使能；所有 CAN 运动接口纳入同一授权与停机路径。
4. **策略发布包契约**：每次策略更新以 `releases/<tag>/` 目录交付，至少包含 `policy.onnx`、`ros2_policy.yaml`、`deploy.yaml`、`compiled_scene.xml`，并记录训练 commit SHA、`sysid_params.yaml` 版本与适配的 `ecConfig.json` SHA-256（Stage 1C 补 `SHA256SUMS`）。

### 1.4 安全红线

- **禁止 `--force` / `--force-with-lease` 强推**；禁止把 `.codegraph/`、`data/`、`outputs/`、`artifacts/`、`__pycache__/`、checkpoint 或大体积临时文件提交入库。
- **禁止上机/上电/总线操作**：离线脚本的 `hardware_ready` 语义仅为离线一致性，**不等于**可部署；未完成 L0-3 实测与 Gate G2 拍板前不得部署或上机。
- **板端禁止直接改代码**：Jetson `10.81.4.48` 只是部署目标，一切上板通过 `tools/deploy_to_jetson.sh` 同步（自动备份 + 记录 `git HEAD` + SHA-256 校验）；编译/测试阶段严禁上电使能电机。
- **现场实测**（L0-3/SysID/联调）必须由授权人员执行：龙门架可靠吊挂 + 人员清场 + 硬件急停在手，并先确认 `BusLease` 总线独占。

### 1.5 阶段总览

`Stage 0` 文档与 WIP 分支共享 → `Stage 1A` 双仓离线并行修复阻塞项 → `Gate G1` 离线全绿合入共享基线 → `Stage 1B` 现场 L0-3 实测与 `leg_5` 拍板（`Gate G2`）→ `Stage 1C` 分层真机 SysID 采集 + 拟合/4W 重训/导出/门禁 → `Gate G3` 新策略门禁全绿 → `Stage 1D` 4W 真机分级验收（L1 悬空 → L2 静立 60 s → L3 低速 + Real2Sim → L4 全幅耐力）→ 冻结 `v1.0-4w-sim2real`。

---

## 2. 当前状态（以仓库实际内容为准）

### 2.1 已提交的稳定基线（`feature/gensong-sim2real @ f17b9a9e`）

- **模型与任务**：6 节轮足模型 `src/mjlab/asset_zoo/robots/gensong_gs/xmls/gs_sim2real.xml`、物理参数单一真源 `src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml`（当前 `source: prior`，**尚未有真机 SysID 数据**）、4W/2W RL 任务 `src/mjlab/tasks/gensong_sim2real/`。
- **先验 4W 发布包**：`releases/4w_omni_standby_dr/` 已通过离线门禁：
  - `gate_report.json`：`M1–M6 all_passed: true`（M4 10 episodes 存活率 1.0，leg5 max τ 5.597 Nm < 11.5 Nm 红线，wheel1 max τ 18.0 Nm；M5 0–50 ms 延迟扫描存活率 1.0；M6 ramp-in/soft-stop 通过）。
  - `eval_media/endurance_35s_report.json`：35 s 多段耐力 `survived: true`（`delay_ms=20`）。
  - `outputs/sil_ros2_validation/sil_ros2_report.json`：`SIL1–SIL4 all_passed: true`（含 C++/Python 648D 观测一致性、看门狗超时、倾角保护、ONNX 零回退）。
- **已修复的 5 项训练-部署对齐**（commit `f17b9a9e`）：
  1. `delay_update_period` 50 → 500（对齐真实 500-step 延迟更新）；
  2. 训练侧 `encoder_bias` 以 `biased=True` 减偏置，使观测/动作随机偏置自洽；
  3. 4W/2W 轮动作按 `wheel_vel_clip` 限幅；
  4. `env_cfgs` 增加 `wheel_1` 域随机化；
  5. deploy/audit 支持非对称 `min_cmd_vx/max_cmd_vx`，修正 `audit_model.py` 模型路径。

### 2.2 待办 / 阻塞项（未完成，禁止越过）

| 项 | 状态 | 说明 |
|---|---|---|
| 真机 SysID | **未开始** | `sysid_params.yaml` 仍为 `source: prior`；需 L1-EC / L1-CAN / Latency / L2 / L3 现场采集并拟合 |
| L0-3 现场实测 | **未开始** | 编码器模式 `0x2016`、`0x607D`、物理零位、`leg_5` 真实机械止挡与承力、极性/fail-closed 均待实测 |
| Gate G2 `leg_5` 路线 | **待拍板** | 路线 A（改站姿离止挡重训）或路线 B（机械止挡低力矩靠位保护）二选一 |
| `wip/sim2real-leg5-review` | **待修审查分支** | 含 `leg_5` 坐标/审计/导出草稿 + 交接文档；阻塞项 C1–C3 / H1–H3 / M1–M3 / L1 未修完，**禁止直接导出部署上机或合入主分支** |
| R 侧硬件安全 | **并行修复中** | `wip/hw-ti5-safety-review` 含 `Ti5Bus/BusLease` 改动，F-02–F-10 待系统层同事修完；当前无生产 `ecConfig.json.review.json` |
| Stage 2 / Stage 3 | **未启动** | 2W 倒立摆训练与 4W↔2W 切换均仅预留配置/接口 |

---

## 3. 坐标与标定对齐契约（HAL ↔ ROS ↔ MuJoCo）

### 3.1 唯一配置真源与换算公式

- 设备输出轴角 `d`、板端 HAL 关节角 `h`、ROS/URDF/MuJoCo 关节角 `q`（单位 rad）；`s = orien`，`b = offset`：
  - 通式：`d = s·joint + b`，`joint = s·(d − b)`；
  - 两侧 `orien s = −1`（`oriPos = 0` 不另加），故 `h = −d`，`q = b_ROS − d = h + b_ROS`，`h = q − b_ROS`；
  - 速度与同轴力矩仅乘方向 `s`，不做平移。
- **`leg_5` 平移关系**（同一设备角、同一圈数、同一机械装配假设下，斜率均为 +1）：
  - 左 `joint_left_leg_5`：`q_ROS = h_HAL − 1.311964`，`b_ROS = −1.311964`，HAL 范围 `[0, 1.396263]`，ROS/模型范围 `[−1.311964, 0]`；
  - 右 `joint_right_leg_5`：`q_ROS = h_HAL + 1.311964`，`b_ROS = +1.311964`，HAL 范围 `[−1.396263, 0]`，ROS/模型范围 `[0, +1.311964]`；
  - 行程 `A = 1.311963998724138 rad`（75.17°）；模型 `ref = 0`，左/右局部轴 `±Y` 反号；Standby 默认 `q = ∓1.3119 rad`。
  - **策略与 ROS 已使用同一关节定义，禁止在两者之间再做这次平移或再乘方向**；该换算只用于 HAL↔ROS 对照。

### 3.2 编码器计数与安全余量（当前 Critical 阻塞）

- 计数口径（位置等效，非 PT 发包记录）：
  - mode 0（外圈）：`262144 counts/turn`，计数步长 `2.396845e-5 rad`；
  - mode 1/2（内圈）：`65536 × 81 = 5,308,416 counts/turn`；
  - 实际模式必须先只读回读 `0x2016`，禁止回退假定外圈。
- Mode 0 下 `leg_5`：ROS 限位左 `[−54737, 0]` / 右 `[0, 54737]`，Standby `±1.3119` 对应 `−3/+3 counts`，距端点仅 3 counts。
- `Ti5Bus::accepts` 为严格内部判定：`count > min + margin && count < max − margin`，`margin = clearance + uncertainty + 1 ≥ 3`；`load()` 还要求存在生产 `ecConfig.json.review.json`、`review.calibration == ecConfig`、`peer_calibration` 一致、`policy.yaml` 与 `ros2_policy.yaml` 默认值一致。
- **现状矛盾（C1）**：当前 `default_q = ±1.3119` 距设备端点仅 3 counts，严格内部拒绝；无生产 review 时 `load()` 直接抛错；控制器限幅端点为 `±1.311964`，经 `EtherDriver::doWrite` 会被判 `invalidCommand_` 触发 trip/stop。修复前 4W 链路不可合法加载/运行。
- 策略动作契约：`q* = q0 + 0.1·clip(a, −10, 10)`；左腿原始目标 `[−2.3119, −0.3119]`，右腿 `[+0.3119, +2.3119]`；左 `a ≤ −0.00063998724` 或右 `a ≥ +0.00063998724` 已触/越展开端。ROS 控制器再按 YAML `joints_low/high` 裁剪（Walking 另有 1 s 起步插值）。

### 3.3 代码实现位置

- 主分支模型/配置常量：`src/mjlab/asset_zoo/robots/gensong_gs/gensong_sim2real_cfg.py`（`ECCONFIG_EXPECTED_ORIEN`、`DEFAULT_Q_SIM2REAL_4W`、动作 scale、`get_gensong_sim2real_robot_cfg`）。
- 离线审计：`scripts/sim2real/audit_model.py`（主分支支持 `--xml/--sysid/--ecconfig/--save-json/--check-strict`；WIP 分支新增 `--hal-ecconfig/--policy/--urdf/--require-hardware-ready` 与 `leg5_audit`，仍待 H1 修复）。
- WIP 分支 `leg_5` 坐标模块：`src/mjlab/asset_zoo/robots/gensong_gs/leg5_coordinates.py`（`Leg5Frame` 双向转换、计数换算、`read_leg5_frames`、`validate_leg5_policy`）与 `leg5_audit.py`（URDF 独立 FK 对比、关节轴/限位/ref 检查、wheelbase/轮底高差报告）。

### 3.4 Gate G2：`leg_5` 两条技术路线（L0-3 实测后二选一）

| 路线 | 方案 | 关键代价 / 决策依据 |
|---|---|---|
| **路线 A：改站姿重训离止挡** | 调整髋/膝/踝 4W 站姿，使双侧 `leg_5` 离开止挡 ≥ 0.03 rad，保持四轮接地与合理载荷分配，重训 4W 策略 | 离线反例：向内移动 δ 使前辅轮由高于主轮（+3.08 mm）变为低于主轮（δ=0.02 → −0.28 mm；δ=0.10 → −12.81 mm），轮距缩短；小 δ 离止挡需约 19.6 Nm（> 模型 13.5 Nm 上限）；大 δ 改变 pitch/载荷/跟踪 |
| **路线 B：机械止挡低力矩靠位保护** | 确认机构设计允许止挡承力，限制主动推力/降低 `kp`，增加止挡反力与控制器保护，重评/重训 | 需书面确认机构对 44–50 Nm 止挡载荷的允许性、热/疲劳/回差；需现场实测真实止挡位置与预载；不能假设“~0 Nm” |

**结论**：仅坐标变换/向内参考/目标裁剪不能产出实际关节安全余量；坐标层只保留一致性、单位转换与契约校验职责。未完成 L0-3 实测并拍板 G2 前，不得合入 WIP 分支或上机。

---

## 4. 分层真机 SysID 流程与拟合命令

> 安全前提：授权人员执行、龙门架悬空/四轮秤就绪、`BusLease` 独占、急停在手；原始数据统一归档到 `data/sysid/real_<date>/`（不入库）。所有命令在 `gensong_mjlab` 根目录执行，使用 `.venv/bin/python`。

### 4.1 L1-EC：钛虎 22 轴谐波关节（龙门悬空）

1. 采集（脚本位于 `robotframework_ros2/tools/sysid_collect/collect_l1_joints.py`）：
   - `--mode const_vel`（多速恒速正反转，测库仑摩擦/粘滞阻尼）与 `--mode chirp`（0.2–8 Hz multi-sine/chirp，测等效转子惯量）；
   - 例：`collect_l1_joints.py --joint joint_left_leg_3 --mode const_vel --out-npz <data/sysid/...npz>`、`--mode chirp`。
2. 拟合写回 `sysid_params.yaml`：
   ```bash
   .venv/bin/python scripts/sim2real/sysid/fit_l1_actuators.py \
     --const-vel-npz data/sysid/l1_const_vel.npz \
     --chirp-npz data/sysid/l1_chirp.npz \
     --joint-group leg_3 \
     --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
   ```
   若动态力矩拟合相对 RMSE > 8%，脚本会输出二阶 ARX 系数并提示升级 `LearnedMlpActuatorCfg`。

### 4.2 L1-CAN：SteadyWin `wheel_1` 主驱轮毂 + 轮胎接触

- 悬空 5 cm：CAN MIT 模式注入斜坡与 0.2–8 Hz 力矩扫频 → 等效惯量/启动死区 `D_c`/粘滞阻尼 `D_v`；
- 四轮着地滑行（Coast-down）：加速至 0.5 / 1.0 m/s 断力矩自由滑行 → 滚动阻力 `mu_roll`；
- 两轮着地静态下沉量（单轮 408.8 N）→ 胎体刚度与 `solref`。
- 拟合：
  ```bash
  .venv/bin/python scripts/sim2real/sysid/fit_l1_wheel.py \
    --air-npz data/sysid/l1_wheel_air.npz \
    --coast-npz data/sysid/l1_wheel_coast.npz \
    --tire-defl-mm 4.2 \
    --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
  ```

### 4.3 Latency：端到端纯延迟（双轨）

- 轨 1：`robotframework_ros2` 主控 `CLOCK_MONOTONIC` 全链路软件耗时；轨 2：向 EtherCAT 典型关节（`leg_3/4`）与 CAN 轮毂注入 PRBS / 0.5–15 Hz Chirp，500 Hz 采集，互相关提取有效纯滞后并写回（超裕度规则 `max(50 ms, 2·L_p99)`）：
  ```bash
  .venv/bin/python scripts/sim2real/sysid/fit_latency_xcorr.py \
    --prbs-npz data/sysid/latency_ethercat.npz \
    --bus ethercat --sample-hz 500 \
    --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml

  .venv/bin/python scripts/sim2real/sysid/fit_latency_xcorr.py \
    --prbs-npz data/sysid/latency_can_wheel.npz \
    --bus can_wheel --sample-hz 500 \
    --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
  ```

### 4.4 L2：整机质量、质心与 IMU 外参（四轮平面称重台）

1. 用 R 侧 `tools/sysid_collect/collect_l2_static_poses.py` 生成/采集稳态姿态：`--preset quick8`（8 组高可观测姿态，约 10 min 手工读数）→ `--preset full48`（48 组自动记录）；严格记录实测稳态 `q_meas` 与四秤反力：
   ```bash
   # 在 robotframework_ros2 仓库中执行采集
   python tools/sysid_collect/collect_l2_static_poses.py \
     --preset quick8 --out-npz <data/sysid/l2_quick8.npz>
   python tools/sysid_collect/collect_l2_static_poses.py \
     --preset full48 --out-npz <data/sysid/l2_full48.npz>
   ```
2. IMU 水平基准静态标定（四轮静置精密水平地面，10 s 加速度均值解 `R_mount`；另录长时静止数据评估零偏/噪声）。
3. 拟合写回 `body_inertial_override`：
   ```bash
   .venv/bin/python scripts/sim2real/sysid/fit_l2_com_inertia.py \
     --poses-npz data/sysid/l2_static_poses.npz \
     --imu-level-npz data/sysid/l2_imu_level.npz \
     --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
   ```
   可选 `--total-weight-kg`、`--use-imu-quat`（默认使用四轮地面平面运动学求躯干姿态）。
4. 离线验证（E1 quick8 理想 / E2 q_cmd 偏差 / E3 quick8 实验室噪声 / E4 full48 实验室噪声）：
   ```bash
   .venv/bin/python scripts/sim2real/sysid/sim_validate_l2_scales.py \
     --out-dir outputs/l2_scale_sim_validation --mc-trials 12
   ```

### 4.5 L3：四轮载荷分配与 `leg_5` 硬止挡/分载

- 在四轮称重台采集不同蹲姿与 4W↔2W 起落瞬间的四轮压力与 `leg_5` 电流；同步复用 L2 数据核验前万向轮分载。
- 拟合：
  ```bash
  .venv/bin/python scripts/sim2real/sysid/fit_l3_leg5_contact.py \
    --l3-npz data/sysid/l3_leg5_load.npz \
    --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
  ```

### 4.6 开环盲验证与状态确认

```bash
.venv/bin/python scripts/sim2real/sysid/sim_validate_l1.py --out-dir outputs/sysid_sim_validation
.venv/bin/python scripts/sim2real/sysid/sim_validate_latency.py --out-dir outputs/sysid_sim_validation
.venv/bin/python scripts/sim2real/sysid/sim_validate_l3_inertia.py --out-dir outputs/sysid_sim_validation
```

全部完成后确认 `src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml` 顶层 `source` 由 `prior` 切换为实测标记，并记录 `calibrated_at` 与数据来源；重新跑第 5 节全部门禁。

---

## 5. Stage 1（4W）训练、导出与离线门禁

### 5.1 PPO 训练

- 任务：`Mjlab-Gensong-Sim2Real-4W`（注册于 `src/mjlab/tasks/gensong_sim2real/__init__.py`）；环境配置 `config/env_cfgs.py`，PPO 配置 `config/rl_cfg.py`（Actor/Critic `512-256-128` ELU，`obs_dim = 81 × 8 = 648`，`action_dim = 12`，50 Hz 控制：`physics_dt=0.002 × decimation=10`，`clip_actions=10`，`max_iterations` 默认 800）。
- 训练命令（GPU 节点执行；Gate G2 拍板后按路线 A/B 调整站姿/配置再启动）：
  ```bash
  .venv/bin/python scripts/sim2real/train_sim2real.py \
    --phase 4w \
    --num-envs 4096 \
    --max-iterations 1500 \
    --sysid-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml \
    --run-name 4w_sysid_real_v1
  ```
  常用参数：`--no-dr`、`--init-ckpt <model.pt>`、`--seed`、`--device`、`--wheel-mode velocity`。日志输出到 `logs/rsl_rl/gensong_sim2real_4w/<timestamp>_<run-name>/`。

### 5.2 原子导出

- 每次发布新建独立 `releases/<tag>/`，不要覆盖既有 release（禁止提交 checkpoint/大数据目录）：
  ```bash
  .venv/bin/python scripts/sim2real/export_deployment.py \
    --out-dir releases/4w_sysid_real_v1 \
    --phase 4w \
    --checkpoint logs/rsl_rl/gensong_sim2real_4w/<run>/model_XXXX.pt \
    --sysid-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
  ```
- 导出产物（现有 exporter 实际写出）：`compiled_scene.xml`、`policy.onnx`、`deploy.yaml`、`ros2_policy.yaml`（ONNX 内嵌归一化器与 metadata，并做数值 parity 校验）；门禁产物写入 `gate_report.json` 与 `eval_media/`。`--untrained-smoke` 仅用于 CI/流水线冒烟，不可发布。
- **主分支现状**：导出器仅做布局/构建校验，完整 `leg_5`/URDF/ecConfig/review 门禁与精确 git commit 绑定属于 WIP 分支 H2 待修项；在修完前不得把导出结果视为可部署。

### 5.3 离线门禁（纯 CPU，不接触硬件）

1. **单元测试**：
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 FORCE_CPU=1 CUDA_VISIBLE_DEVICES="" \
     .venv/bin/python -m pytest -q -p no:cacheprovider \
     tests/test_gensong_sim2real_model.py \
     tests/test_gensong_sim2real_task.py \
     tests/test_sysid_pipeline.py \
     tests/test_sim2sim_gate_contract.py \
     tests/test_l2_scale_sim_validation.py \
     tests/test_sil_and_l1_l3_sim_validation.py
   ```
2. **模型/硬件契约静态审计**（主分支参数；可选 `--ecconfig` 指定 `robotframework_ros2/gsrobot_hw_real/cfg/ecConfig.json`，也可用 `GENSONG_ECCONFIG_PATH` 或自动发现）：
   ```bash
   .venv/bin/python scripts/sim2real/audit_model.py --check-strict --save-json outputs/audit.json
   ```
   说明：主分支仅校验 `orien` 与静态模型契约；`leg_5` 全字段/HAL/URDF/policy 交叉审计在 `wip/sim2real-leg5-review`（含 `--hal-ecconfig/--policy/--urdf/--require-hardware-ready`，尚待 H1 修复）。离线审计通过 ≠ `hardware_ready`。
3. **Sim2Sim 门禁 M1–M6**（写回 `releases/<tag>/gate_report.json`）：
   ```bash
   .venv/bin/python scripts/sim2real/gate_sim2sim.py \
     --release-dir releases/4w_omni_standby_dr \
     --episodes 10 --steps 250 --target-delay-ms 50 --strict
   ```
   - M1 ONNX I/O 维度/metadata/有限值检查；M2 24-DoF 观测与 12-DoF 动作顺序/极性；M3 编译 XML 的 kp/kv/forcerange 与 `deploy.yaml` 一致性（<1e-6）；M4 软限位/谐波速度/轮力矩（≤18 Nm）与 leg5 红线（≤11.5 Nm）；M5 0–50 ms 延迟扫描；M6 1.0 s ramp-in 与 1.0 s soft-stop（kp→0、安全 kd）。
4. **35 s 耐力测试**：
   ```bash
   .venv/bin/python scripts/sim2real/eval_sim2sim_endurance.py \
     --release-dir releases/4w_omni_standby_dr --delay-ms 20
   ```
   产出 `releases/<tag>/eval_media/endurance_35s_report.json` 与视频/遥测图。
5. **C++ ROS 2 SIL1–SIL4**（需与 `robotframework_ros2` 离线 C++ SIL harness 配套）：
   ```bash
   .venv/bin/python scripts/sim2real/sim_sil_ros2_closed_loop.py \
     --release-dir releases/4w_omni_standby_dr \
     --out-dir outputs/sil_ros2_validation
   ```
   SIL1 名义 ramp vs 无 ramp、SIL2 看门狗超时、SIL3 倾角保护、SIL4 ONNX 零回退；输出 `sil_ros2_report.json`，失败退出码 1。
6. **可选演示渲染**：
   ```bash
   .venv/bin/python scripts/sim2real/render_sim2sim_demo.py \
     --release-dir releases/4w_omni_standby_dr --delay-ms 20
   ```

### 5.4 Real2Sim 双轨回放（真机日志排障）

- 真机 50 Hz 遥测采集使用 `robotframework_ros2/tools/sysid_collect/record_telemetry_50hz.py`；离线回放对比 Track-1（C++/Python 策略推理一致性）与 Track-2（物理/延迟复现）：
  ```bash
  .venv/bin/python scripts/sim2real/replay_real2sim.py \
    --release-dir releases/<tag> \
    --telemetry-npz <real_telemetry_50hz.npz> \
    --delay-ms 20 \
    --save-json outputs/real2sim_report.json
  ```
- 判定参照：`q_rmse < 0.05` 且（如有 pitch）`pitch_rmse < 1.5` 判定 Good physical fidelity；否则按脚本提示回查 L1 摩擦/armature、L2 CoM 或 latency。

### 5.5 交付到 `robotframework_ros2/gsrobot_deploy/policy/`

- 4W 策略交接目录：`robotframework_ros2/gsrobot_deploy/policy/w4_sim2real/`，现有文件为 `policy.onnx`、`policy.yaml`、`ros2_policy.yaml`（后两者内容一致，对应本仓 `ros2_policy.yaml`）。
- 交接前必须满足：本仓 M1–M6 + 35 s 耐力 + SIL1–SIL4 全绿；真实 `sysid_params.yaml` 与 `ecConfig.json`/URDF/review 指纹一致；Gate G2 已拍板；一切通过 `tools/deploy_to_jetson.sh` 同步到板端并核对 SHA-256。

### 5.6 Stage 1D 真机分级验收（L1–L4，两人联合签核）

| 级别 | 安全防护 | Go/No-Go 门禁 |
|---|---|---|
| **L1 悬空闭环** | 龙门架完全悬空 | 1 kHz `bad_wkc=0 / overruns=0 / faults=0`；`/policy_debug_obs` 50 Hz 零 NaN；方向正确无自激；断流/急停 1 s 平滑卸力并逐轴失能 |
| **L2 触地静立** | 龙门架保护绳微松 | `Standby` 15 s + `Walking` 零速 60 s；躯干 `max|roll/pitch| < 5°`；`leg_5` 无 `0x2310` 过流且在拍板阈值内；ORT `p99 < 1.0 ms`；4 轮平稳接地 |
| **L3 低速行走 + Real2Sim** | 龙门架随行保护 | `vx ≤ 0.30 m/s, wz ≤ 0.30 rad/s` 直线/原地转；零摔倒零急停；Real2Sim Track-1/Track-2 误差收敛 |
| **L4 全幅耐力** | 场地安全员 + 急停 | `vx ∈ [−0.50, +0.60] m/s, wz ∈ ±0.60 rad/s` 连续 35 s 多段 + 轻推扰动；100% 存活、总线零错；归档报告并打标签 `v1.0-4w-sim2real` |

---

## 6. Git 共享与分支操作指南

```bash
# 共享主分支日常更新（non-force fast-forward）
git checkout feature/gensong-sim2real
git pull --ff-only origin feature/gensong-sim2real

# 拉取审查分支核对 leg_5 草稿与交接清单（只读审查，勿直接合入）
git fetch origin
git log --oneline origin/wip/sim2real-leg5-review -n 3
git show origin/wip/sim2real-leg5-review:docs/review_handoff_20261224_leg5.md

# 主分支提交前本地门禁
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 FORCE_CPU=1 \
  .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_gensong_sim2real_model.py tests/test_gensong_sim2real_task.py
.venv/bin/python scripts/sim2real/audit_model.py --check-strict
```

- `wip/sim2real-leg5-review` 的合入条件：修完 H1–H3（审计/导出门禁/测试），完成 Stage 1A 修复与 L0-3 实测、Gate G2 拍板，并跑通全部离线门禁；合入前不得删除该分支。
- 禁止提交本地产物目录：`.codegraph/`、`data/`、`outputs/`、`artifacts/`、`__pycache__/`、`logs/`；已存在目录保留在磁盘、不纳入 git。
- `robotframework_ros2` 的同步/推送规则见第 1.2 节：**只推 `gsgit`，严禁推 `origin`**。

---

## 7. Stage 2（2W）与 Stage 3（4W↔2W 切换）路线图

### Stage 2：2W 倒立摆平衡与行走（未启动，接口已预留）

- 任务 `Mjlab-Gensong-Sim2Real-2W`（`src/mjlab/tasks/gensong_sim2real/`）；配置 `gensong_sim2real_2w_env_cfg`：默认 2W 姿态 `leg_5 = 0`、`leg_3 = ±21°`、`leg_4 = ±45°`，轮为直接力矩模式 `SIM2REAL_2W_WHEEL_TORQUE_SCALE = 18.0 Nm`。
- 训练/导出命令与 4W 同构：`train_sim2real.py --phase 2w --wheel-mode torque`、`export_deployment.py --out-dir releases/2w_<tag> --phase 2w ...`；复用 Stage 1 实测 `sysid_params.yaml`。
- 硬件/控制预留：SteadyWin 双轮切纯力矩 `MODE_MIT`（±18 Nm）、IMU 保持 ≥200 Hz 低延迟、控制器倾角保护阈值按策略 YAML 动态配置。

### Stage 3：4W ↔ 2W 模态切换（未启动）

- 预留 `gsrobot_control` 多策略加载与切换状态机（`4W ↔ Transition ↔ 2W`）；
- 预留 `leg_5` 在 2W 站起/4W 落地过渡中的软限位包络切换契约（需与系统层共同冻结后再实现）。

---

## 8. 关键路径速查

| 路径 | 说明 |
|---|---|
| `src/mjlab/asset_zoo/robots/gensong_gs/gensong_sim2real_cfg.py` | 24 轴契约、默认姿态、动作 scale、模型/硬件配置构建 |
| `src/mjlab/asset_zoo/robots/gensong_gs/xmls/gs_sim2real.xml` | 6 节轮足清理模型 |
| `src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml` | 物理参数单一真源（当前 `source: prior`） |
| `src/mjlab/tasks/gensong_sim2real/config/{env_cfgs,rl_cfg}.py` | 4W/2W 环境与 PPO 配置 |
| `src/mjlab/tasks/gensong_sim2real/mdp/` | 命令、观测、奖励、动作、终止项 |
| `scripts/sim2real/train_sim2real.py` | 分阶段训练入口 |
| `scripts/sim2real/export_deployment.py` | 原子导出 `compiled_scene.xml / policy.onnx / deploy.yaml / ros2_policy.yaml` |
| `scripts/sim2real/audit_model.py` | 静态模型/硬件一致性审计 |
| `scripts/sim2real/gate_sim2sim.py` | M1–M6 Sim2Sim 门禁 |
| `scripts/sim2real/eval_sim2sim_endurance.py` | 35 s 多段耐力评测 |
| `scripts/sim2real/sim_sil_ros2_closed_loop.py` | C++ ROS 2 SIL1–SIL4 闭环 |
| `scripts/sim2real/replay_real2sim.py` | Real2Sim 双轨回放排障 |
| `scripts/sim2real/sysid/fit_*.py` | L1-EC / L1-CAN / Latency / L2 / L3 拟合与写回 |
| `releases/4w_omni_standby_dr/` | 当前先验 4W 发布包（离线门禁全绿，真机未验证） |
| `docs/review_handoff_20261224_leg5.md` | 仅在 `wip/sim2real-leg5-review` 分支：C1–C3 / H1–H3 / M1–M3 / L1 审查交接 |
