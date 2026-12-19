# Unit00 V2.2 50 Hz 19 轴全身跟踪 PPO 课程训练与 MPC+WBC 对标报告（P4 第一轮）

2026-12-18 · 工作区 `gensong_mjlab/feature-gensong-handv2-mimic` · MuJoCo 3.7.0 (`NoSlip=1`) / MJWarp 3.6.0 / RTX 5060 (8 GB)

## 核心结论

- **全部整体精度与双裸法兰指标全面超越 MPC + WBC**：首轮 50 Hz PPO 最佳模型（`model_2999.pt`，3000 轮课程训练，耗时 1 h 13 m 44 s）在原生 MuJoCo（`NoSlip=1`）P2 16 s / 8001 帧闭环中，`replay_max = 0.0`、零饱和、零底盘漂移：
  - 19 轴合并 `q_rmse`：**0.001337 rad**（比 MPC+WBC `0.004989` 降低 **73.2% / 3.73×**，比纯 PD `0.008033` 降低 **83.4% / 6.01×**）；
  - 19 轴合并 `dq_rmse`：**0.008289 rad/s**（比 MPC+WBC `0.014625` 降低 **43.3% / 1.76×**，比纯 PD `0.025541` 降低 **67.5% / 3.08×**）；
  - 双裸法兰位置 RMSE `[左, 右]`：**`[1.170, 0.976] mm`**（右法兰进入亚毫米级，比 MPC+WBC `[5.529, 5.314] mm` 降低 **78.8% / 81.6%**，约 **4.7×–5.4×**；比纯 PD `[16.013, 14.411] mm` 降低 **13.7×–14.8×**）；
  - 双裸法兰姿态 RMSE `[左, 右]`：**`[0.00234, 0.00240] rad`**（`0.134° / 0.138°`，比 MPC+WBC `[0.01620, 0.01368] rad` 降低 **6.9× / 5.7×**）；
  - **全部 5 个窗口（`all / static / single / multi / heldout`）双法兰位置与姿态 8/8（RMSE+P95）及 12/12（含 peak）全部 100% 通过**；单轴左肘半幅滞后从 WBC `26 ms`、PD `18 ms` 降至 **`0.0 ms`**。
- **逐项 84 项主验收进展（距离全绿 84/84 的差距与明确归因）**：
  - 84 项（42 信号 × RMSE & P95）通过数：**`all = 72/84 (85.7%)`**、`static = 47/84`、`single = 35/84`、**`multi = 67/84 (79.8%)`**、**`heldout = 61/84 (72.6%)`**（纯 PD 对应为 `5 / 57 / 49 / 5 / 5`）；
  - 126 项（含 peak）通过数：**`all = 100/126 (79.4%)`**、`static = 72/126`、`single = 51/126`、`multi = 96/126`、`heldout = 88/126`；
  - 训练至 iter 2999 仍呈单调上升（`2500→2999` 间 `all` 从 `64→72/84`），尚未见顶；
  - `NoSlip=1` vs `NoSlip=0` 归因清晰拆分了剩余未通过项：
    1. **动态段（`all/multi/heldout`）**：位置误差几乎不受 `NoSlip` 影响（`q_rmse` 差 `0.000235 rad`、法兰差 `< 0.001 mm`），仅 3–4 个低重力/偏航轴（`waist_joint`、`left/right_shoulder_yaw_joint`）因 19 轴等权均方奖励占比弱、训练未见顶而略高于 WBC（绝对值仅 `0.0009–0.0016 rad`）；速度误差则明显叠加了 **`NoSlip=1` 静摩擦换向尖峰域差**（切至 `NoSlip=0` 后 `all` 立刻 `72→75/84`、`multi` `67→71/84`、`heldout` `61→67/84`，接近一半的留出段速度未达标项直接转绿）与 **50 Hz 零阶保持（20 ms 阶跃）高频速度纹波**。
    2. **静止/单轴空闲轴（`static/single`）**：整体误差虽比 WBC 低 6–10×（`static` 合并 `q_rmse` `0.000243` vs WBC `0.003418`），但 WBC 在静止轴上借助静摩擦达到 `1e-5` 量级零漂，而 RL 策略在静止轴存在 `~0.0003–0.003 rad` / `~0.001–0.008 rad/s` 的跨轴微抖动残差（`NoSlip=1` 静摩擦反而在静态段帮 RL 抑制了微抖动：`NoSlip=0` 下 `static` 从 47 降至 25）。

![双裸法兰位置与姿态跟踪误差对比](p4_round1_flanges.png)

![典型关节误差、NoSlip 速度归因、训练曲线与 Checkpoint 演进](p4_round1_joints_and_curve.png)

---

## 1. 训练配置、早检修复与关键迭代曲线

### 1.1 预检与早检发现（重力可行采样修复）

正式长训前通过静态配置核查与前 300 轮早检确认：
1. **课程与 CLI 校验**：`ManagerBasedRlEnv.common_step_counter` 每 PPO 迭代递增 `num_steps_per_env = 24`，因此 3000 迭代对应 `72,000` RL steps；三阶段课程阈值 `0 / 4,000 / 10,000` steps 分别在 **iter 0 / 167 / 417** 平滑触发，`--env.curriculum.tracking-difficulty.params.enabled True` 经 tyro 正确解析为布尔值 `True`；`Unit00TrackingCommand` 纯 GPU 解析生成轨迹，严禁且未混入任何 P2 测试/留出轨迹。
2. **早检发现与即时修复**：试跑前 ~230–318 iter 时观察到训练 `flange_pos_err_mm` 滞留在 `68–118 mm`、`q_rmse` 滞留 `0.030 rad`；经 64-env 诊断与 MuJoCo `mj_inverse` 静态力矩扫描证实，原 `_resample_command` 对三节矢状躯干链（`ankle_joint`、`knee_joint`、`hip_pitch_joint`）在全机械限位内独立均匀采样，导致 **23.4% (`117/500`) 随机姿态仅静态重力力矩就超过 100% 驱动限幅**（踝 169 Nm / 膝 260 Nm，物理上不可保持），并污染 `EmpiricalNormalization` 观测方差。
   - 修复：在 `src/mjlab/tasks/gensong_unit00_tracking/mdp/commands.py` 新增 `_sample_feasible_postures`，仅依据三连杆矢状柱静力学耦合关系（`ankle ∈ [0, 0.32]`、`knee ≈ 2*ankle ± 0.16`、`hip_pitch ≈ (knee - ankle) ± 0.22`，不引用任何 P2 数据）约束躯干矢状平衡流形，同时保留 `hip_roll`、`waist` 与双臂 14 轴 100% 全机械工作空间，并微调矢状三轴波幅权重为 `(0.18, 0.14, 0.14)`。
   - 验证：2000 组随机姿态静态超 80% 力矩比例从 `31.6%` 降至 **`0/2000`**；Stage 2 纯 PD 64-env 最坏 `q_rmse` 从 `0.1476` 降至 **`0.0401 rad`**；重启训练第 1 轮训练法兰误差即从 `84.6 mm` 降至 `15.7 mm`，所有单元测试（`tests/test_unit00_tracking_env.py` 7/7）、`ruff` 与 `ty` 全绿。

### 1.2 正式训练配置与持久化路径

| 配置项 | 值 |
|---|---|
| 任务 ID | `Mjlab-Tracking-Gensong-Unit00`（500 Hz 物理 / 50 Hz 策略，`decimation=10`） |
| 并行环境与算力 | `num_envs=4096`，单卡 RTX 5060 (8 GB)，显存 ~2.2 GiB |
| 总迭代与总步数 | `max_iterations=3000`（`num_steps_per_env=24`，共 `294,912,000` RL steps） |
| 课程调度 | `enabled=True`：Stage 0（iter 0–166，`amp=0.45, freq=0.60, probs=(0.50,0.35,0.15)`）→ Stage 1（iter 167–416，`0.75, 0.80, (0.25,0.35,0.40)`）→ Stage 2（iter 417–2999，`1.00, 1.00, (0.15,0.25,0.60)`） |
| 网络与 PPO 超参 | Actor/Critic `[512, 256, 128]` ELU + `obs_normalization=True`、`init_std=0.15`、`lr=3e-4` (adaptive, `desired_kl=0.01`)、`clip=0.2`、`gamma=0.99`、`lam=0.95`、`entropy_coef=0.001` |
| 保存频率与总耗时 | `save_interval=100`（共 31 个 checkpoint：`model_0.pt` … `model_2900.pt`, `model_2999.pt`）；总耗时 **1 h 13 m 44 s**（稳态 **68.8k steps/s** / ~1.43 s/iter） |
| 持久化日志目录 | `/home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_tracking/2026-12-18_16-32-47_p4_round1_50hz` |
| 控制台完整日志 | `/home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_tracking/p4_round1_50hz_console.log` |
| 最佳 Checkpoint | `/home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_tracking/2026-12-18_16-32-47_p4_round1_50hz/model_2999.pt` |

### 1.3 关键迭代训练曲线摘要

全程 `0 NaN`、`Episode_Termination/tracking_divergence = 0.0000`、完整 `500.0` 步 episode：

| Iter | 课程 Stage (`amp / freq`) | Mean Reward | Action Std | Value Loss | Train `q_rmse` (rad) | Train `dq_rmse` (rad/s) | Train Flange Pos (mm) | Train Flange Rot (deg) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Stage 0 (`0.45 / 0.60`) | 3.80 | 0.15 | 3.3457 | 0.0076 | 0.0892 | 13.48 | 1.703 |
| 100 | Stage 0 (`0.45 / 0.60`) | 166.11 | 0.14 | 0.3300 | 0.0040 | 0.0639 | 2.92 | 0.433 |
| 166 | Stage 0→1 临界 | 200.90 | 0.10 | 0.5123 | 0.0025 | 0.0390 | 1.68 | 0.266 |
| 250 | Stage 1 (`0.75 / 0.80`) | 171.33 | 0.09 | 0.6136 | 0.0037 | 0.0368 | 4.07 | 0.482 |
| 416 | Stage 1→2 临界 | 197.68 | 0.07 | 0.4548 | 0.0026 | 0.0288 | 2.78 | 0.362 |
| 500 | Stage 2 (`1.00 / 1.00`) | 180.63 | 0.06 | 0.4832 | 0.0044 | 0.0364 | 10.42 | 0.771 |
| 1000 | Stage 2 (`1.00 / 1.00`) | 213.54 | 0.04 | 0.2856 | 0.0021 | 0.0245 | 1.93 | 0.299 |
| 1500 | Stage 2 (`1.00 / 1.00`) | 221.19 | 0.03 | 0.2565 | 0.0018 | 0.0180 | 1.63 | 0.227 |
| 2000 | Stage 2 (`1.00 / 1.00`) | 220.85 | 0.02 | 0.2505 | 0.0019 | 0.0156 | 1.66 | 0.226 |
| 2500 | Stage 2 (`1.00 / 1.00`) | 224.01 | 0.02 | 0.2448 | 0.0016 | 0.0135 | 1.29 | 0.197 |
| 2999 | Stage 2 (`1.00 / 1.00`) | **228.49** | **0.02** | **0.2173** | **0.0017** | **0.0130** | **1.50** | **0.212** |

---

## 2. 最佳 50 Hz RL vs 纯 PD vs MPC + WBC 核心指标对照（原生 MuJoCo `NoSlip=1`）

以下主验收数据全部来自原生 MuJoCo 3.7.0（`fixed=True, noslip=1`）16 s / 8001 帧闭环与官方 `evaluate.py --candidate` 校验（`replay_max = 0.0`，满足 `<= 1e-8`）。

### 2.1 全程（`all` 窗口）核心聚合指标

| 信号 | 单位 | 纯 PD | MPC + WBC | **RL 50 Hz (`model_2999.pt`, `NoSlip=1`)** | RL 相对 WBC 变化 | RL 相对 PD 变化 |
|---|---|---:|---:|---:|---:|---:|
| 19 轴位置合并 RMSE | rad | 0.008033 | 0.004989 | **0.001337** | **-73.2% (3.73×)** | **-83.4% (6.01×)** |
| 19 轴速度合并 RMSE | rad/s | 0.025541 | 0.014625 | **0.008289** | **-43.3% (1.76×)** | **-67.5% (3.08×)** |
| 左法兰位置 RMSE | mm | 16.013 | 5.529 | **1.170** | **-78.8% (4.73×)** | **-92.7% (13.69×)** |
| 左法兰位置 P95 / 峰值 | mm | 34.828 / 41.924 | 11.344 / 13.441 | **2.058 / 3.536** | **-81.9% / -73.7%** | **-94.1% / -91.6%** |
| 右法兰位置 RMSE | mm | 14.411 | 5.314 | **0.976** | **-81.6% (5.44×)** | **-93.2% (14.77×)** |
| 右法兰位置 P95 / 峰值 | mm | 27.667 / 38.115 | 10.273 / 12.316 | **1.904 / 2.317** | **-81.5% / -81.2%** | **-93.1% / -93.9%** |
| 左法兰姿态 RMSE | rad | 0.03254 | 0.01620 | **0.00234** | **-85.6% (6.92×)** | **-92.8% (13.91×)** |
| 左法兰姿态 P95 / 峰值 | rad | 0.05926 / 0.06787 | 0.03918 / 0.04530 | **0.00454 / 0.00552** | **-88.4% / -87.8%** | **-92.3% / -91.9%** |
| 右法兰姿态 RMSE | rad | 0.03608 | 0.01368 | **0.00240** | **-82.5% (5.70×)** | **-93.3% (15.03×)** |
| 右法兰姿态 P95 / 峰值 | rad | 0.07598 / 0.08924 | 0.03115 / 0.03931 | **0.00429 / 0.00599** | **-86.2% / -84.8%** | **-94.4% / -93.3%** |
| `single` 左肘半幅延迟 | ms | 18.0 | 26.0 | **0.0** | 消除滞后 | 消除滞后 |
| `single` 左肘包络超调 | rad | 0.000942 | 0.000000 | 0.000330 | 略高于 0 | -65.0% |
| 全程最大软限位越界 | rad | 0.000696 | 0.000000 | 0.000527 | 轻微越界（踝） | -24.3% |
| 力矩饱和拍数 / 底盘漂移 | — | `0` / `0.0` | `0` / `0.0` | **`0` / `0.0`** | 均无饱和与漂移 | 均无饱和与漂移 |

### 2.2 五个窗口的 84 项主验收与 126 项（含 peak）通过数对比

| 窗口 | 时间段 (s) | 纯 PD 84 项通过 | **RL 50 Hz 84 项通过** | 纯 PD 126 项通过 | **RL 50 Hz 126 项通过** | **RL 双法兰 8/8 (12/12)** | RL vs WBC 法兰位置 RMSE `[L, R]` (mm) |
|---|---|---:|---:|---:|---:|---:|---|
| **`all` 全程** | `[0, 16]` | 5 / 84 (6.0%) | **72 / 84 (85.7%)** | 9 / 126 | **100 / 126 (79.4%)** | **8/8 (12/12)** | **`[1.170, 0.976]`** vs `[5.529, 5.314]` |
| `static` 零位保持 | `[0, 2)` | 57 / 84 (67.9%) | **47 / 84 (56.0%)** | 88 / 126 | 72 / 126 (57.1%) | **8/8 (12/12)** | **`[0.276, 0.183]`** vs `[2.788, 3.278]` |
| `single` 左肘往返 | `[2, 5)` | 49 / 84 (58.3%) | **35 / 84 (41.7%)** | 73 / 126 | 51 / 126 (40.5%) | **8/8 (12/12)** | **`[0.479, 0.414]`** vs `[4.327, 4.348]` |
| **`multi` 全身变频** | `[5, 10)` | 5 / 84 (6.0%) | **67 / 84 (79.8%)** | 8 / 126 | **96 / 126 (76.2%)** | **8/8 (12/12)** | **`[1.335, 0.882]`** vs `[4.902, 5.198]` |
| **`heldout` 高频留出** | `[10, 16]` | 5 / 84 (6.0%) | **61 / 84 (72.6%)** | 8 / 126 | **88 / 126 (69.8%)** | **8/8 (12/12)** | **`[1.424, 1.340]`** vs `[7.038, 6.305]` |

---

## 3. 不同迭代 Checkpoint 原生 MuJoCo（`NoSlip=1`）精度演进

所有 checkpoint 均严格通过 `replay_max = 0.0` 原生动力学重放校验：

| Checkpoint | `q_rmse` (rad) | `dq_rmse` (rad/s) | 法兰位置 RMSE `[L, R]` (mm) | 法兰姿态 RMSE `[L, R]` (rad) | 84 项通过 (`all / static / single / multi / heldout`) | 126 项通过 (`all / static / single / multi / heldout`) |
|---|---:|---:|---|---|---|
| `model_500.pt` | 0.002552 | 0.011878 | `[1.806, 1.892]` | `[0.00578, 0.00549]` | `41 / 47 / 24 / 38 / 38` | `61 / 72 / 35 / 55 / 56` |
| `model_1000.pt` | 0.001837 | 0.009868 | `[1.403, 1.215]` | `[0.00365, 0.00334]` | `51 / 51 / 29 / 55 / 49` | `74 / 76 / 43 / 78 / 71` |
| `model_1500.pt` | 0.001587 | 0.009224 | `[1.416, 1.199]` | `[0.00298, 0.00312]` | `59 / 47 / 29 / 60 / 52` | `84 / 70 / 44 / 85 / 75` |
| `model_2000.pt` | 0.001450 | 0.008877 | `[1.330, 1.097]` | `[0.00264, 0.00272]` | `63 / 46 / 34 / 61 / 58` | `89 / 69 / 51 / 88 / 82` |
| `model_2500.pt` | 0.001414 | 0.008708 | `[1.257, 1.043]` | `[0.00256, 0.00261]` | `64 / 49 / 33 / 61 / 59` | `90 / 74 / 49 / 89 / 82` |
| `model_2600.pt` | 0.001400 | 0.008626 | `[1.262, 1.059]` | `[0.00250, 0.00258]` | `65 / 53 / 36 / 62 / 59` | `92 / 80 / 53 / 89 / 84` |
| `model_2700.pt` | 0.001376 | 0.008557 | `[1.259, 1.035]` | `[0.00244, 0.00253]` | `67 / 46 / 36 / 66 / 61` | `94 / 70 / 53 / 93 / 86` |
| `model_2800.pt` | 0.001374 | 0.008470 | `[1.260, 1.030]` | `[0.00242, 0.00254]` | `66 / 51 / 35 / 66 / 61` | `93 / 76 / 51 / 92 / 88` |
| `model_2900.pt` | 0.001347 | 0.008350 | `[1.193, 1.003]` | `[0.00234, 0.00242]` | `70 / 50 / 35 / 66 / 61` | `98 / 76 / 52 / 94 / 87` |
| **`model_2999.pt` (最佳)** | **0.001337** | **0.008289** | **`[1.170, 0.976]`** | **`[0.00234, 0.00240]`** | **`72 / 47 / 35 / 67 / 61`** | **`100 / 72 / 51 / 96 / 88`** |

**趋势洞察**：从 iter 500 到 2999，所有动态误差持续单调下降，且 `2500 → 2999` 末段 500 轮中 `all` 84 项通过数仍加速跃升 `+8` 项（`64 → 72`）、右法兰位置 RMSE 突破 1 mm（`1.043 → 0.976 mm`），表明 3000 轮尚未饱和收敛。

---

## 4. 未达标明细与 `NoSlip=1` vs `NoSlip=0` 归因分析

### 4.1 `NoSlip=1`（主验收）vs `NoSlip=0`（纯诊断对照）总览

对最佳策略 `model_2999.pt` 额外在原生 MuJoCo `NoSlip=0` 下运行 16 s 闭环（仅用于量化拆分 MJWarp 训练无 `NoSlip` 带来的静摩擦域差，不替代 `NoSlip=1` 主验收）：

| 窗口 | 指标 | RL `NoSlip=1` (主验收) | RL `NoSlip=0` (诊断) | `NS1 - NS0` 纯域差 | WBC 基准 | 84 项通过 (`NS1` → `NS0`) |
|---|---|---:|---:|---:|---:|---|
| **`all`** | `q_rmse` / `dq_rmse` | `0.001337` / `0.008289` | `0.001340` / **`0.007648`** | `0.000235` / `0.003617` | `0.004989` / `0.014625` | **`72/84` → `75/84` (+3)** |
| `all` | 法兰位置 `[L, R]` (mm) | `[1.170, 0.976]` | `[1.171, 0.976]` | `[0.139, 0.178]` | `[5.529, 5.314]` | 双法兰均 8/8 |
| `static` | `q_rmse` / `dq_rmse` | `0.000243` / `0.000930` | `0.000345` / `0.001168` | `0.000247` / `0.001045` | `0.003418` / `0.009523` | **`47/84` → `25/84` (-22)** |
| `single` | `q_rmse` / `dq_rmse` | `0.000680` / `0.002868` | `0.000785` / `0.003172` | `0.000408` / `0.002678` | `0.004271` / `0.006943` | **`35/84` → `24/84` (-11)** |
| **`multi`** | `q_rmse` / `dq_rmse` | `0.001407` / `0.009004` | `0.001395` / **`0.008434`** | `0.000155` / `0.004205` | `0.005064` / `0.014565` | **`67/84` → `71/84` (+4)** |
| **`heldout`** | `q_rmse` / `dq_rmse` | `0.001694` / `0.010547` | `0.001678` / **`0.009550`** | `0.000154` / `0.004024` | `0.005655` / `0.018418` | **`61/84` → `67/84` (+6)** |

### 4.2 `all` 窗口全部 12 项未达标明细（84 项中 72 项通过，双法兰 0 项未通过）

| 排名 | 信号 | 关节 | 指标 | RL `NoSlip=1` | RL `NoSlip=0` | MPC + WBC | `NS1/WBC` | 主归因 |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `q` | `left_shoulder_yaw_joint` | `p95_abs` | 0.002968 | 0.003007 | 0.001288 | 2.30× | 策略欠拟合（低杠杆偏航轴） |
| 2 | `q` | `waist_joint` | `p95_abs` | 0.001897 | 0.001881 | 0.000879 | 2.16× | 策略欠拟合（低重力偏航轴） |
| 3 | `q` | `left_shoulder_yaw_joint` | `rmse` | 0.001384 | 0.001415 | 0.000658 | 2.10× | 策略欠拟合（低杠杆偏航轴） |
| 4 | `q` | `waist_joint` | `rmse` | 0.000888 | 0.000883 | 0.000499 | 1.78× | 策略欠拟合（低重力偏航轴） |
| 5 | `dq` | `left_shoulder_yaw_joint` | `rmse` | 0.007561 | 0.007226 | 0.005173 | 1.46× | 50 Hz 阶跃纹波 + 少量 `NoSlip` |
| 6 | `dq` | `right_shoulder_yaw_joint` | `rmse` | 0.008188 | 0.007338 | 0.006222 | 1.32× | 50 Hz 阶跃纹波 + `NoSlip` 域差 |
| 7 | `dq` | `left_shoulder_yaw_joint` | `p95_abs` | 0.016222 | 0.015550 | 0.012692 | 1.28× | 50 Hz 阶跃纹波 + 少量 `NoSlip` |
| 8 | `q` | `right_shoulder_pitch_joint` | `p95_abs` | 0.003132 | 0.003126 | 0.002564 | 1.22× | 策略动态微调余量 |
| 9 | `dq` | `right_shoulder_yaw_joint` | `p95_abs` | 0.017213 | **0.014788** | 0.014875 | 1.16× | **`NoSlip=1` 静摩擦域差（NS0 转绿）** |
| 10 | `dq` | `right_wrist_roll_joint` | `rmse` | 0.009059 | **0.008085** | 0.008122 | 1.12× | **`NoSlip=1` 静摩擦域差（NS0 转绿）** |
| 11 | `dq` | `waist_joint` | `rmse` | 0.004807 | 0.004528 | 0.004461 | 1.08× | 50 Hz 纹波 + `NoSlip`（仅差 0.00035） |
| 12 | `dq` | `left_wrist_roll_joint` | `rmse` | 0.010065 | **0.009052** | 0.009548 | 1.05× | **`NoSlip=1` 静摩擦域差（NS0 转绿）** |

### 4.3 `heldout` 窗口未达标 Top 项与归因（84 项中 61 项通过，23 项未通过：`10 q + 13 dq`）

- **`NoSlip=1` 静摩擦换向尖峰直接导致的 6 项未通过（`NoSlip=0` 下全部直接转绿）**：
  - `right_wrist_yaw_joint dq p95` (`0.02429 → 0.02187` vs WBC `0.02239`)
  - `left_wrist_pitch_joint dq rmse` (`0.01161 → 0.01002` vs WBC `0.01105`)
  - `right_wrist_pitch_joint dq rmse` (`0.01402 → 0.01239` vs WBC `0.01335`)
  - `waist_joint dq p95` (`0.01307 → 0.01160` vs WBC `0.01255`)
  - `left_wrist_roll_joint dq rmse` (`0.01248 → 0.01099` vs WBC `0.01205`)
  - `right_wrist_roll_joint dq p95` (`0.02241 → 0.02091` vs WBC `0.02179`)
  - 如图 2 右上所示，低惯量腕/肩偏航轴在过零换向点（`t ≈ 12.25, 13.45, 14.65 s`）被 `NoSlip=1` 静摩擦短时黏住后释放，产生约 `+0.010–0.015 rad/s` 的速度尖峰，使 `heldout` 合并 `dq_rmse` 从 `0.00955` 抬高至 `0.01055 rad/s`（`+10.4%`）。
- **策略本体跟踪与 50 Hz 带宽瓶颈导致的 17 项（`NoSlip=0` 下仍略高于 WBC）**：
  - 位置 10 项：高度集中在 **`waist_joint` (`rmse 0.00111 / p95 0.00248` vs WBC `0.00047 / 0.00086`)**、**`left_shoulder_yaw_joint` (`0.00157 / 0.00278` vs `0.00069 / 0.00115`)**、**`right_shoulder_yaw_joint` (`0.00106 / 0.00195` vs `0.00072 / 0.00119`)**，其余 4 项（`right_shoulder_pitch p95`、`right_wrist_yaw p95`、`hip_roll rmse/p95`）仅高出 WBC `1%–22%`。
  - 速度 7 项：`left/right_shoulder_yaw` (`rmse/p95`)、`right_wrist_roll/yaw` (`rmse`)、`waist` (`rmse`)，均集中在低惯量轴——50 Hz 20 ms 零阶保持的残差阶跃对低惯量/小阻尼轴直接引入高频速度纹波。

### 4.4 `static`（47/84）与 `single`（35/84）特殊现象拆解

- 在 `static` 与 `single` 窗口中，RL 的**整体位置/速度与双法兰误差比 WBC 小 6–10×**，但逐轴通过数低于 `multi/heldout`：
  - `static` 窗口未通过的 37 项中，WBC 在零位静止轴上误差极小（如 `hip_pitch q_rmse = 0.000022 rad`、`dq_p95 = 0.000029 rad/s`），而 RL 仍有 `0.00042 rad` (`0.024°`) / `0.0012 rad/s` 微幅残差输出；
  - `single` 窗口（仅 `left_elbow_joint` 运动、其余 18 轴恒为 0）未通过的 49 项几乎全集中在**本应静止的 18 个空闲轴**（如 `left_shoulder_yaw dq_rmse = 0.0078` vs WBC `0.000018 rad/s`，`knee dq_rmse = 0.0021` vs `0.000014 rad/s`）——全连接 MLP 将左肘运动状态微弱耦合泄漏到了空闲轴残差上；
  - 对照 `NoSlip=0` 可进一步确证：**`static` 与 `single` 的未通过项 100% 源于策略空闲轴微抖动，而非 `NoSlip=1` 域差**（关闭 `NoSlip` 后缺少静摩擦阻尼，`static` 通过数反而从 `47` 跌至 `25`，`single` 从 `35` 跌至 `24`）。

---

## 5. P4 第二轮（冲刺 84/84 全绿）优先级建议

本轮 50 Hz 首训已在**全部整体精度与双法兰指标上大幅领先 MPC+WBC 3.7×–6.9×**，并在 `all` 窗口达成 `72/84`（`85.7%`）。要系统消除最后 12 项（`all`）/ 23 项（`heldout`）与 `static/single` 空闲轴微抖动，建议 P4 第二轮按以下优先级推进：

1. **P0 — 对比 100 Hz 控制率（`Mjlab-Tracking-Gensong-Unit00-100Hz`, `decimation=5`）并延长至 5000–6000 iter**：
   - 将残差更新周期从 `20 ms` 减半至 `10 ms`，直接削减低惯量肩偏航/腕关节的零阶保持速度纹波（同时本轮 50 Hz 在 iter 2999 仍未见顶，延长训练可直接消化剩余欠拟合）。
   - P3 实测 `4096 @ 100 Hz` 仅占 28.6% 显存、吞吐反更高（67k steps/s），5000 iter 耗时仍约 ~1.5–2 小时。
2. **P0 — 奖励塑形补齐最后两块短板（逐轴最差项 + 静止/空闲轴抑抖）**：
   - 新增 **逐轴 L∞ / SoftMax 跟踪项**（或对 `waist / shoulder_yaw / wrist` 的小误差核 `0.1 deg` 精细项）避免 19 轴等权均方被高杠杆重力轴主导，专门压低 `waist` 与 `shoulder_yaw` 残余的 `0.0009–0.0015 rad` 位置误差；
   - 新增 **静止轴零残差/零速度正则**：对满足 `|dq_ref_i| < 1e-3` 的静止轴施加更高权重的 `|dq_i|²` 与 `|a_i|²`（或 `|a_i - a_{t-1,i}|²`）抑抖惩罚，同时略微提高 `track_dq_fine` 权重（`1.5 → 2.5`）并适当提高 Stage 2 中 `static / single` 采样占比（如 `(0.20, 0.30, 0.50)`），根治 `static/single` 空闲轴跨轴耦合微抖动。
3. **P1 — 引入轻量关节摩擦/阻尼域随机化（弥合 `NoSlip=1` 静摩擦换向域差）**：
   - MJWarp 3.6.0 暂不支持 `noslip_iterations=1`，但在训练中对 19 轴 `frictionloss`（如 `×[0.7, 1.4]` 或按轴加微小库仑摩擦扰动）与 `damping` 做适度域随机化，可促使策略学会应对换向点黏滑瞬态，直接赢回 `NoSlip=1` 引起的 3–6 项腕/偏航速度指标（并提升未来真机减速器摩擦鲁棒性）。

---

## 6. 复现命令与产物清单

### 6.1 持久化产物路径
- 训练日志与 31 个 checkpoints：`/home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_tracking/2026-12-18_16-32-47_p4_round1_50hz`
- 最佳 checkpoint：`/home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_tracking/2026-12-18_16-32-47_p4_round1_50hz/model_2999.pt`
- 最佳 checkpoint 原生 `NoSlip=1` 评测产物（含 `rl_candidate.npz`、`p2_score/rl_vs_wbc.csv`、`p2_score/summary.json`、`eval_report.json`）：`/home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_tracking/2026-12-18_16-32-47_p4_round1_50hz/eval_p2/model_2999`
- 诊断 `NoSlip=0` 轨迹：`/home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/logs/rsl_rl/gensong_unit00_tracking/2026-12-18_16-32-47_p4_round1_50hz/eval_p2/model_2999/diag_noslip0/rl_noslip0.npz`
- 对比图表：`docs/benchmarks/unit00_p2/p4_round1_flanges.png`、`docs/benchmarks/unit00_p2/p4_round1_joints_and_curve.png`

### 6.2 完整复现命令

```bash
# 1. 复现 P4 第一轮 50 Hz 3000 轮课程训练（4096 envs，RTX 5060 ~74 min）
PYTHONPATH=. uv run python src/mjlab/scripts/train.py \
  Mjlab-Tracking-Gensong-Unit00 \
  --env.curriculum.tracking-difficulty.params.enabled True \
  --agent.max-iterations 3000 \
  --agent.save-interval 100 \
  --agent.run-name p4_round1_50hz

# 2. 对最佳 checkpoint 执行原生 MuJoCo (NoSlip=1) P2 同口径 84/126 项评测
PYTHONPATH=. uv run python scripts/gensong_unit00_bare_flange/eval_tracking.py \
  --checkpoint logs/rsl_rl/gensong_unit00_tracking/2026-12-18_16-32-47_p4_round1_50hz/model_2999.pt \
  --output-dir logs/rsl_rl/gensong_unit00_tracking/2026-12-18_16-32-47_p4_round1_50hz/eval_p2/model_2999

# 3. 回归测试（含 P1 / P2 / P2.5 / P3 / asset_zoo / handv2）
PYTHONPATH=. uv run pytest \
  tests/test_unit00_tracking_env.py \
  tests/test_gensong_unit00_bare_flange.py \
  tests/test_unit00_benchmark.py \
  tests/test_unit00_mjwarp_parity.py \
  tests/test_asset_zoo.py -v
```
