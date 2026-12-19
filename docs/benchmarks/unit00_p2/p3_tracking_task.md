# Unit00 V2.2 19 轴全身跟踪强化学习任务与 P2 原生评测桥接（P3 交付报告）

2026-12-18 · 工作区 `gensong_mjlab/feature-gensong-handv2-mimic` · MuJoCo 3.7.0 / MJWarp 3.6.0 / RTX 5060 (8 GB)

## 1. 任务注册与架构总览

严格保留原有 `Mjlab-UpperMimic-Gensong-Handv2` 任务不变，新增独立任务包 `src/mjlab/tasks/gensong_unit00_tracking/`，在 `mjlab.tasks.registry` 注册两个固定底盘全身跟踪任务：

| 任务注册名 (`task_id`) | 仿真频率 | 策略频率 (`decimation`) | 默认并行环境数 | 用途 |
|---|---:|---:|---:|---|
| `Mjlab-Tracking-Gensong-Unit00` | 500 Hz (`dt=0.002`) | 50 Hz (`10`) | 4096 | P4 主训练与基线任务 |
| `Mjlab-Tracking-Gensong-Unit00-100Hz` | 500 Hz (`dt=0.002`) | 100 Hz (`5`) | 4096 | P4 高频控制率对比变体 |

关键实现约束核对：
- **资产与底盘**：严格调用 P2.5 修复后的 `get_unit00_scene_cfg(mjwarp=True, fixed_base=True)` 与 `get_unit00_sim_cfg()`（`nq=23, nv=23, nu=21`，仅禁用 4 个车轮地面碰撞 geom，保留全局及自碰接触检测，`nconmax=16, njmax=64`）。
- **底层 PD 与残差动作**：严格对齐 P2 `protocol.py` / `simulate.py` 的 19 轴顺序 `BODY_JOINTS`、增益 `KP` / `KD` 与力矩限幅 `BODY_EFFORT_LIMITS`（肩 84 Nm / 腕 9.6 Nm），驱动轮力矩输入恒为 0：
  - `Δq_RL = action_scale_mult * residual_scale * clip(a, -2.0, 2.0)`（策略周期内保持）
  - 每个 500 Hz 物理子步 `k = 0..decimation-1` 精确采样 `q_ref(t_k), dq_ref(t_k)`（`substep_ref_update=True`）：
    `tau(t_k) = clip(KP * (q_ref(t_k) + Δq_RL - q) + KD * (dq_ref(t_k) - dq), -limit, limit)`
  - 零动作（`a = 0`）在 500 Hz 子步上与 P2 纯 PD 数学完全等价，无 50 Hz 降采样引起的基准滞后。
- **在线轨迹生成器与课程接口**：`Unit00TrackingCommand` 在 GPU 上纯解析生成 $C^2$ 平滑五次多项式包络 + 变频（chirp）+ 二次谐波 19 轴轨迹，按构造严格满足机械限位（且始终包含零位）、速度上限（默认 2.0 rad/s）与加速度上限（默认 8.0 rad/s²），**严禁且未混入任何 P2 测试/留出轨迹**。覆盖三阶段课程：
  - Stage 1 (`static`)：静态姿态保持（含 35% 零位保持 + 65% 随机可行静态姿态）
  - Stage 2a (`single`)：单轴随机平滑往返运动
  - Stage 2b (`multi`)：全身多关节耦合变频运动（50% 全 19 轴同步 + 50% 随机多轴子集）
  - 暴露可调课程参数：`stage_probs`、`amplitude_scale`、`freq_scale`、`action_scale_mult` 及 `CurriculumManager` 调度项 `tracking_difficulty`（默认 `enabled=False`，P4 可按需开启或通过 CLI 分阶段指定）。

---

## 2. 观测、动作、奖励与 PPO 超参明细

### 2.1 观测空间（Actor 354 维真机可部署 / Critic 398 维含特权项）

| 序号 | 项名 | 维度 | 说明 | 所属组 |
|---:|---|---:|---|---|
| 0 | `joint_pos` | 19 | 当前 19 轴关节位置 `q` (rad) | Actor + Critic |
| 1 | `joint_vel` | 19 | 当前 19 轴关节速度 `0.2 * dq` | Actor + Critic |
| 2 | `q_ref` | 19 | 当前参考位置 `q_ref(t)` (rad) | Actor + Critic |
| 3 | `dq_ref` | 19 | 当前参考速度 `0.2 * dq_ref(t)` | Actor + Critic |
| 4 | `q_err_history` | 76 (`4×19`) | 位置跟踪误差 `q_ref - q` 4 帧短历史（`CircularBuffer` 按 env 独立 reset 回填，时间序 oldest→newest，末帧为瞬时误差） | Actor + Critic |
| 5 | `dq_err` | 19 | 瞬时速度误差 `0.2 * (dq_ref - dq)` | Actor + Critic |
| 6 | `future_q_delta` | 76 (`4×19`) | 未来相对参考位置 `q_ref(t + δ) - q_ref(t)`，`δ ∈ {20, 40, 80, 160} ms` | Actor + Critic |
| 7 | `future_dq` | 76 (`4×19`) | 未来参考速度 `0.2 * dq_ref(t + δ)`，`δ ∈ {20, 40, 80, 160} ms` | Actor + Critic |
| 8 | `flange_pos_err` | 6 (`2×3`) | 左右裸法兰目标-当前位置误差 `p_ref - p_curr` (m) | Actor + Critic |
| 9 | `flange_rot_err` | 6 (`2×3`) | 左右裸法兰测地旋转向量误差 `log(R_ref R_curr^T)` (rad) | Actor + Critic |
| 10 | `last_action` | 19 | 上一帧限幅后残差动作 `a_{t-1}` | Actor + Critic |
| 11 | `joint_acc` | 19 | 仿真关节加速度 `0.05 * clip(ddq, -50, 50)` | 仅 Critic |
| 12 | `actuator_torque_norm` | 19 | 归一化实际 PD 力矩 `tau / effort_limit` | 仅 Critic |
| 13 | `flange_pos_curr` | 6 | 当前左右裸法兰世界系位置 (m) | 仅 Critic |

Actor 观测仅依赖 19 轴编码器 `(q, dq)`、参考轨迹（当前及 `20/40/80/160 ms` 预览）、解析双法兰正运动学与上一帧动作，无任何不可在真机获取的信息。

### 2.2 动作空间（19 维）

- 19 维残差动作 `a ∈ [-2.0, 2.0]^19`，按 `BODY_JOINTS` 顺序映射。
- 默认 `residual_scale` 按 `~0.6 * effort_limit / kp` 逐轴配置：`[0.05, 0.08, 0.06, 0.04, 0.05] + [0.08, 0.08, 0.05, 0.10, 0.06, 0.08, 0.08] * 2` rad（`|a|=1` 约占 60% 力矩裕度，`|a|=2` 覆盖满额力矩，避免初始化即饱和）。

### 2.3 多尺度精度与安全奖励（18 项，均可独立记录与调权）

所有跟踪奖励均严格与 `decimation` 结束后的状态时刻 `t_post = t + step_dt` 对齐（消除 1 个策略步的奖励相位滞后），当前双法兰位姿通过同步缓存的 GPU 批量 FK 计算（消除 MuJoCo `mj_step` 1 子步 `xpos/xquat` 陈旧量）：

| 类别 | 项名 | 尺度 / 参数 | 默认权重 |
|---|---|---|---:|
| 关节位置多尺度 | `track_q_5deg` / `track_q_1deg` / `track_q_0p2deg` | `5° / 1° / 0.2°` (`0.0873 / 0.0175 / 0.00349 rad`) | `2.0 / 3.0 / 4.0` |
| 双法兰位置多尺度 | `track_flange_pos_50mm` / `10mm` / `2mm` | `50 mm / 10 mm / 2 mm` | `1.5 / 2.5 / 3.5` |
| 双法兰姿态多尺度 | `track_flange_rot_10deg` / `2deg` / `0.5deg` | `10° / 2° / 0.5°` (`0.1745 / 0.0349 / 0.00873 rad`) | `1.0 / 2.0 / 3.0` |
| 关节速度跟踪 | `track_dq_coarse` / `track_dq_fine` | `0.15 rad/s` / `0.03 rad/s` | `2.0 / 1.5` |
| 动作正则与平滑 | `action_l2` / `action_rate_l2` / `action_acc_l2` | reset 后前 1/2 步掩码防首步尖峰 | `-0.005 / -0.05 / -0.02` |
| 力矩与饱和 | `torque_l2` / `torque_saturation` | 限幅归一化平方 / 超 95% 限幅二次惩罚 | `-0.02 / -2.0` |
| 限位与稳定 | `joint_pos_limits` / `joint_acc_l2` | 真实机械限位越界惩罚（零位惩罚为 0）/ 加速度平方 | `-20.0 / -1e-4` |

### 2.4 PPO 首版超参（`gensong_unit00_tracking_ppo_runner_cfg`）

- Actor / Critic：`[512, 256, 128]`、激活函数 `elu`、`obs_normalization=True`、初始动作标准差 `init_std=0.15`（标量高斯分布）
- PPO 算法：`learning_rate=3e-4`、`schedule="adaptive"`、`desired_kl=0.01`、`clip_param=0.2`、`gamma=0.99`、`lam=0.95`、`entropy_coef=0.001`、`num_learning_epochs=5`、`num_mini_batches=4`、`num_steps_per_env=24`、`max_grad_norm=1.0`

---

## 3. GPU 批量双法兰正运动学（FK）精度验证

`Unit00FlangeKinematics`（`src/mjlab/tasks/gensong_unit00_tracking/kinematics.py`）直接从编译后的固定底盘 `MjModel` 解析共享躯干链（5 关节）与并行双臂链（7+1 节），纯 PyTorch GPU 向量化执行，零 CPU 往返。

在 19 轴全机械限位内随机采样 256 组位形（含零位与上下限极端位形），与 MuJoCo 3.7.0 原生 `mj_kinematics` 对比双裸法兰（`left_tool_flange`, `right_tool_flange`）世界系位姿：

| 精度模式 | 位置最大误差 (m) | 位置均值误差 (m) | 姿态最大测地角误差 (rad) | 姿态均值误差 (rad) | 验收阈值 |
|---|---:|---:|---:|---:|---|
| GPU `float32`（训练与评测默认） | **7.90 × 10⁻⁷** | 2.21 × 10⁻⁷ | **7.14 × 10⁻⁷** | 3.04 × 10⁻⁷ | `< 1e-5 m` / `< 1e-5 rad`（通过） |
| GPU `float64` | **2.07 × 10⁻¹⁵** | 5.38 × 10⁻¹⁶ | **1.10 × 10⁻¹⁵** | 4.31 × 10⁻¹⁶ | IEEE-754 机器精度（通过） |

---

## 4. 零动作（`Δq_RL = 0`）vs P2 纯 PD 对齐验证

### 4.1 原生 MuJoCo（`NoSlip=1`）16 s / 8001 帧闭环（`eval_tracking.py --zero-action`）

| 指标 | RL 零动作 (`eval_tracking.py --zero-action`) | P2 归档纯 PD (`pd.npz`) | 最大逐帧绝对差 / 备注 |
|---|---:|---:|---|
| 19 轴状态 `state` / 速度 `vel` / 力矩 `tau` | 8001 帧 | 8001 帧 | **`0.0` / `0.0` / `0.0`**（比特等价） |
| 原生动力学重放误差 `replay_max` | `0.0` | `0.0` | 阈值 `<= 1e-8`（通过） |
| 全程 19 轴合并 `q_rmse_rad` | `0.008033` | `0.008033` | 差值 `~2e-18` |
| 全程 19 轴合并 `dq_rmse_rad_s` | `0.025541` | `0.025541` | 差值 `0.0` |
| 左 / 右法兰位置 RMSE (mm) | `16.013 / 14.411` | `16.013 / 14.411` | 完全一致 |
| 左 / 右法兰姿态 RMSE (rad) | `0.03254 / 0.03608` | `0.03254 / 0.03608` | 完全一致 |
| 84 项（RMSE+P95）通过数 vs WBC (`all/static/single/multi/heldout`) | `5 / 57 / 49 / 5 / 5` | `5 / 57 / 49 / 5 / 5` | 完全一致 |
| 126 项（含 peak）通过数 vs WBC (`all/static/single/multi/heldout`) | `9 / 88 / 73 / 8 / 8` | `9 / 88 / 73 / 8 / 8` | 完全一致 |

### 4.2 GPU `ManagerBasedRlEnv`（50 Hz, `decimation=10`）16 s 零动作 vs 原生 `NoSlip=0` 纯 PD

| 模式 | 全程 19 轴 `max |Δq|` vs 原生 `NoSlip=0` | 全程 19 轴 `max |Δdq|` vs 原生 `NoSlip=0` | 全程 `q_rmse` vs 参考 (rad) |
|---|---:|---:|---:|
| **`substep_ref_update=True`（默认）** | **`6.316 × 10⁻⁶ rad`** | **`1.221 × 10⁻⁴ rad/s`** | **`0.008131`** |
| `substep_ref_update=False`（50 Hz 零阶保持参考对照） | `5.760 × 10⁻³ rad`（恶化 912×） | `4.631 × 10⁻² rad/s`（恶化 379×） | `0.008817` |

数据量化证实：在每个 500 Hz 物理子步解析更新 `(q_ref(t_k), dq_ref(t_k))` 完全消除了 50 Hz 策略降采样引入的基准滞后。

---

## 5. RTX 5060 (8 GB) 显存占用与吞吐实测

实测环境：NVIDIA GeForce RTX 5060（总可用显存 7702.9 MiB，桌面基线占用 ~865 MiB，CUDA 12.9/13.0，Driver 580.196.07），每组独立进程实测 40 步环境仿真与 2 轮完整 RSL-RL PPO（`num_steps_per_env=24`，Actor/Critic `[512, 256, 128]`）：

| 配置 (`num_envs` @ 策略频率) | 仅环境显存增量 (MiB) | 完整 PPO 显存增量 (MiB) | 总 GPU 显存占用 (MiB / 7703) | PyTorch 峰值分配 (MiB) | 纯仿真 RL 吞吐 (steps/s) | 物理步吞吐 (steps/s) | 完整 PPO 吞吐 (steps/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `256` @ 50 Hz | 99.6 | 224.8 | 1084.6 (14.1%) | 83.1 | 10,852 | 108,519 | 6,574 |
| `1024` @ 50 Hz | 150.9 | 466.9 | 1334.3 (17.3%) | 248.1 | 37,647 | 376,467 | 22,551 |
| `2048` @ 50 Hz | 197.0 | 742.2 | 1611.6 (20.9%) | 462.9 | 63,506 | 635,056 | 37,283 |
| **`4096` @ 50 Hz（推荐默认）** | **313.9** | **1315.3** | **2183.6 (28.3%)** | **892.4** | **90,257** | **902,565** | **53,417** |
| `4096` @ 100 Hz | 325.9 | 1340.6 | 2200.0 (28.6%) | 892.4 | 135,247 | 676,233 | 67,387 |
| `8192` @ 50 Hz | 614.0 | 2475.9 | 3343.6 (43.4%) | 1729.6 | 109,874 | 1,098,745 | 66,122 |

**P4 并行数建议**：默认设为 **`num_envs = 4096`**（50 Hz 与 100 Hz 均仅占总显存 ~28.5%，保留 > 5.5 GiB 显存余量，每轮 98,304 transitions，稳态训练速度 ~62k steps/s / ~1.58 s/iter，3000 轮训练仅需约 80 分钟）。

---

## 6. 短步 PPO 冒烟训练 + P2 原生闭环全链路验证

在 `/tmp/unit00_p3_ppo_smoke` 执行 5 轮端到端 PPO 冒烟训练（`num_envs=4096`，总计 491,520 RL steps，耗时 8 s，稳态 **62,120 steps/s**，0 NaN，0 divergence），并将临时产物 `/tmp/unit00_p3_ppo_smoke/model_4.pt` 直接输入 `eval_tracking.py` 跑完原生 MuJoCo（`NoSlip=1`）16 s / 8001 帧闭环并调用 `evaluate.py --candidate` 打分（结果写 `/tmp/unit00_p3_smoke_eval`，不污染仓库）：

| 控制器 | `replay_max` | `q_rmse_rad` | `dq_rmse_rad_s` | 左/右法兰位置 RMSE (mm) | 左/右法兰姿态 RMSE (rad) | 84 项通过 (`all/static/single/multi/heldout`) | 126 项通过 (`all/static/single/multi/heldout`) |
|---|---:|---:|---:|---:|---:|---|---|
| MPC + WBC（P2 基准） | `0.0` | `0.004989` | `0.014625` | `5.529 / 5.314` | `0.01620 / 0.01368` | 基准 | 基准 |
| 纯 PD（P2 基准） | `0.0` | `0.008033` | `0.025541` | `16.013 / 14.411` | `0.03254 / 0.03608` | `5 / 57 / 49 / 5 / 5` | `9 / 88 / 73 / 8 / 8` |
| RL 5-iter 冒烟 (`model_4.pt`) | `0.0` | `0.008493` | `0.027071` | `17.895 / 17.083` | `0.02977 / 0.04090` | `4 / 42 / 29 / 4 / 4` | `7 / 66 / 39 / 7 / 7` |

验证结论：从训练 checkpoint 加载（含 `EmpiricalNormalization` 统计量）、354 维观测构造（`20/40/80/160 ms` 预览 + 4 帧历史缓冲 + 双法兰位姿误差）、50 Hz 残差 + 500 Hz PD 原生仿真到 `evaluate.py` 严格校验与 84/126 项打分全链路畅通无阻。

---

## 7. 文件清单与复现命令

### 7.1 新增文件清单
- `src/mjlab/tasks/gensong_unit00_tracking/__init__.py`（注册 50 Hz 与 100 Hz 两个任务）
- `src/mjlab/tasks/gensong_unit00_tracking/kinematics.py`（纯 PyTorch GPU 批量双法兰 FK 与测地旋转误差）
- `src/mjlab/tasks/gensong_unit00_tracking/policy_bridge.py`（与训练 1:1 对齐的独立 354 维观测构造器、RSL-RL 推理器与 50/100 Hz 原生控制器）
- `src/mjlab/tasks/gensong_unit00_tracking/config/__init__.py`
- `src/mjlab/tasks/gensong_unit00_tracking/config/env_cfgs.py`（环境、观测、奖励、课程、P2.5 固定底盘场景配置）
- `src/mjlab/tasks/gensong_unit00_tracking/config/rl_cfg.py`（PPO 首版超参配置）
- `src/mjlab/tasks/gensong_unit00_tracking/mdp/__init__.py`
- `src/mjlab/tasks/gensong_unit00_tracking/mdp/commands.py`（纯 GPU 解析轨迹生成器与三阶段课程接口）
- `src/mjlab/tasks/gensong_unit00_tracking/mdp/actions.py`（500 Hz 子步参考对齐残差 PD 动作）
- `src/mjlab/tasks/gensong_unit00_tracking/mdp/observations.py`（Actor 真机可部署观测与 Critic 特权观测）
- `src/mjlab/tasks/gensong_unit00_tracking/mdp/rewards.py`（18 项多尺度精度与安全稳定性奖励）
- `src/mjlab/tasks/gensong_unit00_tracking/mdp/terminations.py`（发散与非有限值终止）
- `src/mjlab/tasks/gensong_unit00_tracking/mdp/curriculums.py`（阶段化课程调度器）
- `scripts/gensong_unit00_bare_flange/eval_tracking.py`（P2 同口径原生闭环评测入口脚本）
- `tests/test_unit00_tracking_env.py`（7 项自动化单元测试与零动作/FK/观测桥接一致性测试）
- `docs/benchmarks/unit00_p2/p3_tracking_task.md`（本交付报告）

### 7.2 复现命令
```bash
# 1. 运行新增测试与 P1/P2/P2.5/asset_zoo/handv2 全套回归测试
PYTHONPATH=. uv run pytest \
  tests/test_unit00_tracking_env.py \
  tests/test_gensong_unit00_bare_flange.py \
  tests/test_unit00_benchmark.py \
  tests/test_unit00_mjwarp_parity.py \
  tests/test_asset_zoo.py -v

# 2. 格式、Lint 与类型检查
uv run ruff check src/mjlab/tasks/gensong_unit00_tracking scripts/gensong_unit00_bare_flange/eval_tracking.py tests/test_unit00_tracking_env.py
uv run ty check src/mjlab/tasks/gensong_unit00_tracking scripts/gensong_unit00_bare_flange/eval_tracking.py tests/test_unit00_tracking_env.py

# 3. 零动作 P2 原生闭环等价验证
PYTHONPATH=. uv run python scripts/gensong_unit00_bare_flange/eval_tracking.py \
  --zero-action --output-dir /tmp/unit00_p3_zero_eval

# 4. 评测任意训练 checkpoint（50 Hz 默认 decimation=10；100 Hz 传 --decimation 5）
PYTHONPATH=. uv run python scripts/gensong_unit00_bare_flange/eval_tracking.py \
  --checkpoint /path/to/model_3000.pt --output-dir /tmp/unit00_eval_out

# 5. P4 正式训练启动建议命令（50 Hz，4096 并行环境，开启阶段课程）
PYTHONPATH=. uv run python src/mjlab/scripts/train.py Mjlab-Tracking-Gensong-Unit00 \
  --env.curriculum.tracking-difficulty.params.enabled True \
  --agent.max-iterations 3000
```
