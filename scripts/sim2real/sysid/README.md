# Gensong 83.3 kg 实验室分层参数辨识（SysID）实操手册

本目录提供与 [sysid_params.yaml](../../../src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml) 直接对接的完整实机辨识工具链，适配现有实验室条件（**龙门架 + 四轮平面称重台**，无需示波器/逻辑分析仪）。

## 推荐执行顺序（严禁跳步）

### Step 1 — L1 悬空异构执行器辨识（龙门刚性悬空，四肢离地 ≥ 15 cm）
1. **钛虎 22 轴谐波关节（EtherCAT PT 模式）**：
   - 运行 `ros2_ws/src/robotframework_ros2/tools/sysid_collect/collect_l1_joints.py`：
     - 阶段 A（多速恒速正反转）：`0.02, 0.05, 0.12, 0.30, 0.60, 1.0 rad/s`，记录 `(t, q, dq, current_a)`。
     - 阶段 B（Multi-sine + Chirp 0.2–8.0 Hz）：小幅 `0.05 rad` + 中幅 `0.25 rad`，记录 `(t, q_des, q, dq, current_a)`。
   - 离线拟合并写回 `sysid_params.yaml`：
     ```bash
     uv run python scripts/sim2real/sysid/fit_l1_actuators.py \
       --const-vel-npz data/sysid/l1_const_vel.npz \
       --chirp-npz data/sysid/l1_chirp.npz \
       --joint-group leg_3 \
       --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
     ```
   - 若动态力矩拟合相对 RMSE > 8%，脚本自动输出二阶 ARX 系数并提示升级至 `LearnedMlpActuatorCfg`。

2. **稳赢 `wheel_1` 主驱轮毂 + 轮胎交互（CAN MIT 模式）**：
   - 悬空 5 cm：`mit_control(0, 0, 0, 0, t_ff)` 注入斜坡与 `0.2–8.0 Hz` 力矩扫频 → 标定等效惯量、启动死区 $D_c$（目标精度 `±0.02 Nm`）、粘滞阻尼 $D_v$；
   - 四轮着地滑行（Coast-down）：加速至 `0.5 / 1.0 m/s` 断力矩自由滑行 → 分离滚动阻力 $\mu_{\text{roll}}$；
   - 两轮着地静态下沉量 $\Delta z$（单轮 408.8 N）→ 换算真实胎体刚度与 MuJoCo `solref`：
     ```bash
     uv run python scripts/sim2real/sysid/fit_l1_wheel.py \
       --air-npz data/sysid/l1_wheel_air.npz \
       --coast-npz data/sysid/l1_wheel_coast.npz \
       --tire-defl-mm 4.2 \
       --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
     ```

### Step 2 — 无示波器双轨端到端延迟辨识（龙门悬空）
- 轨 1：统计 `ros2_ws` 主控 `CLOCK_MONOTONIC` 全链路软件耗时（`response_times.csv` 或遥测日志）；
- 轨 2：分别向 EtherCAT 典型关节（`leg_3/4`）与 CAN 轮毂（`wheel_1`）注入 PRBS / `0.5–15 Hz` Chirp，用互相关 $R_{uy}(\tau)$ 提取包含伺服内部滤波在内的有效纯滞后 $L_{\text{meas}}$，自动按超裕度准则 $\max(50\,\text{ms},\, 2 L_{p99})$ 写回 `sysid_params.yaml`：
  ```bash
  uv run python scripts/sim2real/sysid/fit_latency_xcorr.py \
    --prbs-npz data/sysid/latency_ethercat.npz \
    --bus ethercat \
    --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
  ```

### Step 3 — L2 整机质量、质心与 IMU 外参辨识（四轮平面称重台）
1. **IMU 水平基准静态标定**：四轮静置精密水平地面（< 0.05°），采集 10 s 加速度均值求解 $R_{\text{mount}}$；另录 2 小时静止数据评估 Allan 方差。
2. **40–60 组四轮稳态姿态 Constrained QP 质心辨识**：
   - 运行 `ros2_ws/.../tools/sysid_collect/collect_l2_static_poses.py` 遍历 40–60 组安全四轮姿态，每姿静置 2 s 记录关节角与四台称重台反力 $F_{z,1..4}$。
   - 离线求解并写回 `body_inertial_override`：
     ```bash
     uv run python scripts/sim2real/sysid/fit_l2_com_inertia.py \
       --poses-npz data/sysid/l2_static_poses.npz \
       --imu-level-npz data/sysid/l2_imu_level.npz \
       --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
     ```

### Step 4 — L3 四轮载荷分配与 `leg_5` 机械硬止挡刚度标定
- 在四轮称重台上采集不同蹲姿与四轮↔两轮起落瞬间的四轮压力和 `leg_5` 电流，校验 `leg_5` 硬止挡承载比例与限位刚度 `solreflimit`：
  ```bash
  uv run python scripts/sim2real/sysid/fit_l3_leg5_contact.py \
    --l3-npz data/sysid/l3_leg5_load.npz \
    --write-yaml src/mjlab/asset_zoo/robots/gensong_gs/sysid_params.yaml
  ```
