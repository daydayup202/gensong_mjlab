# Gensong Omni 统一全身强化学习训练与复现指南

> **分支**：`feature/gensong-omni-unified`  
> **最新推荐发布权重**：[`releases/gensong_omni_v13/`](releases/gensong_omni_v13/)（34 场景 Level 4 评估：**Nominal 97.79%** / **Full-DR 94.49%**，支持 4W/2W 最高 3.0+ m/s 冲刺、坡道驻车、双轮上下楼梯与单轮原地平衡）

本项目基于 `mjlab`（MuJoCo Warp GPU 仿真 + RSL-RL PPO）为轮足人形机器人 **Gensong** 训练单一统一的全身强化学习策略，在不切换底层控制器的前提下，实现：

- **四种模态在线平滑切换**：四轮行驶（`4W`）、双轮自平衡（`2W`）、左单轮平衡（`1W-L`）、右单轮平衡（`1W-R`）
- **连续变高与高速运动**：4W/2W 支持连续身高调节与 3.0+ m/s 冲刺、急加减速与原地急停防漂移
- **全地形泛化**：平地、随机崎岖、碎石离散台阶、波浪起伏、上下斜坡（含坡道驻车）、双轮上下楼梯
- **Sim2Real 鲁棒性与精确对称**：全量动力学/延迟/外力域随机化，结合训练期 2× 左右镜像增强与部署期精确镜像等变包装

---

## 1. 环境准备与快速校验

### 1.1 软硬件要求
- **系统**：Ubuntu 22.04 / 24.04（原生 Linux 或 WSL2）
- **GPU**：NVIDIA GPU（已验证：RTX 4060 Ti 16 GB，4096 并行环境约占显存 10–13 GB；显存较小可调低 `--num-envs`）
- **Python 与依赖**：通过 [`uv`](https://docs.astral.sh/uv/) 管理虚拟环境（`mujoco==3.7.0` + `mujoco-warp` + `rsl-rl`）

### 1.2 安装与分支切换
```bash
git checkout feature/gensong-omni-unified
uv sync
```

> 若使用 WSL2 或无显示器服务器，无头渲染需要设置 `MUJOCO_GL=egl`（`train_omni.py` 与 `render_demos.py` 内部已自动设置，其他脚本可手动前置 `MUJOCO_GL=egl`）。

### 1.3 运行单元测试校验环境
开始训练前，先运行任务配置与镜像对称性测试，确认环境与资产完整：
```bash
.venv/bin/pytest -q tests/test_gensong_omni_task.py
```

---

## 2. 目录结构导航

| 路径 | 职责说明 |
| :--- | :--- |
| `src/mjlab/tasks/gensong_omni/__init__.py` | 注册 Gym 环境：`Mjlab-Gensong-Omni`（多地形全量 DR）与 `Mjlab-Gensong-Omni-Flat`（平地 Stage 1） |
| `src/mjlab/tasks/gensong_omni/config/env_cfgs.py` | 核心环境配置：8 列多地形、4 模态高度流形、577D/214D 观测、奖励权重与全量 Sim2Real DR |
| `src/mjlab/tasks/gensong_omni/config/rl_cfg.py` | RSL-RL PPO 超参、Actor/Critic `(512, 512, 256)` 网络结构与对称增强配置 |
| `src/mjlab/tasks/gensong_omni/mdp/` | 动作流形（`actions.py`）、模态指令（`commands.py`）、速度/地形课程（`curriculums.py`）、DR 与外推事件（`events.py`）、观测（`observations.py`）、奖励（`rewards.py`）、镜像对称（`symmetry.py`）、终止条件（`terminations.py`） |
| `scripts/gensong_omni/train_omni.py` | 三阶段训练主入口（支持热启动、`--reheat-std`、`--max-std`、`--wheel-max-std`、`--lr` 等） |
| `scripts/gensong_omni/evaluate.py` | 34 场景闭环基准评测（支持 `--with-dr`、`--level`、`--flat-only`、`--save-json`） |
| `scripts/gensong_omni/export_policy.py` | 导出 `policy.onnx`、`policy_jit.pt` 与 `deploy_spec.yaml`（默认带精确左右镜像等变包装） |
| `scripts/gensong_omni/build_web_assets.py` | 构建浏览器 MuJoCo WASM 仿真资产至 `web/assets/` |
| `scripts/gensong_omni/play_gamepad.py` | 实时交互遥操作（Linux 手柄 / 键盘 / UDP 接收 Windows XInput） |
| `scripts/gensong_omni/win_gamepad_bridge.py` | Windows PowerShell 零依赖 XInput → WSL2 UDP（`127.0.0.1:19527`）手柄桥接 |
| `scripts/gensong_omni/render_demos.py` | 自动渲染多模态/斜坡/楼梯演示视频 |
| `releases/gensong_omni_v13/` | 已验证的 `v13` 发布包（`policy.onnx`、`policy_jit.pt`、`deploy_spec.yaml`） |
| `web/` | 浏览器端 MuJoCo WASM + ONNX Runtime 交互仿真台 |

---

## 3. MDP、观测/动作空间与网络架构

### 3.1 基础仿真与控制参数
- **物理步长**：`dt = 0.005 s`（200 Hz），`decimation = 4` → **策略控制频率 50 Hz**
- **回合长度**：训练 `20.0 s`，评估 `35.0 s`
- **默认并行环境与随机种子**：`num_envs = 4096`，`seed = 42`

### 3.2 四种运动模态与高度范围

| 模态 (`omni_mode`) | 4D One-Hot 编码 | 踝部前轮角 (`leg_5`) | 高度命令范围 `h_cmd` | 典型用途 |
| :--- | :--- | :--- | :--- | :--- |
| `MODE_4W`（四轮） | `[1, 0, 0, 0]` | `∓75°`（前辅轮着地） | `1.18 – 1.31 m`（标称 `1.305 m`） | 高速巡航/冲刺（3.0+ m/s）、陡坡、碎石/波浪 |
| `MODE_2W`（双轮） | `[0, 1, 0, 0]` | `0°`（辅轮收起） | `1.00 – 1.34 m`（标称 `1.314 m`，楼梯 `1.20 – 1.30 m`） | 双轮自平衡、大幅蹲起、双轮上下楼梯、高速冲刺 |
| `MODE_1W_L`（左单轮） | `[0, 0, 1, 0]` | `0°` | 固定 `1.315 m` | 左轮着地原地平衡，右轮抬起约 `225 mm` |
| `MODE_1W_R`（右单轮） | `[0, 0, 0, 1]` | `0°` | 固定 `1.315 m` | 右轮着地原地平衡，左轮抬起约 `225 mm` |

### 3.3 观测空间（Asymmetric Actor-Critic）
- **Actor 输入（577 维，无任何特权真值，可直接 Sim2Real 部署）**：
  - `actor`（79D）：`base_ang_vel * 0.25` (3) + `projected_gravity` (3) + `joint_pos_rel` (23) + `joint_vel_rel * 0.05` (25) + `last_action` (25)
  - `obsHistory`（395D）：最近 5 步 `actor` 观测历史（`5 × 79D`）
  - `perception`（94D）：`stair_regime` (1) + `gait_phase` (2，楼梯周期 `0.72 s`) + `height_scan` (91 射线，`7 × 13` 网格，`1.8 m × 0.9 m`，分辨率 `0.15 m`，缩放 `×0.5`)
  - `commands`（9D）：`[vx, vy, wz, m_4w, m_2w, m_1w_l, m_1w_r, h_cmd, stair_override]`
- **Critic 输入（214 维，含特权信息）**：包含 `base_lin_vel`、全关节位置与速度、`wheel_clearance` (4)、`wheel_contacts` (4)、`wheel_pos_b` (12)、`com_rel_wheels` (3) 及 `commands` (9)。

### 3.4 25 维混合动作空间
按 `releases/gensong_omni_v13/deploy_spec.yaml` 中定义的 `GENSONG_OMNI_POS_JOINTS` + `GENSONG_WHEEL_1_JOINTS` 顺序：
1. **前 23 维（动态流形残差位置控制，`OmniWholeBodyPositionActionCfg`）**：  
   `head(1) + waist(2) + left_arm(5) + right_arm(5) + left_leg(5) + right_leg(5)`，在随模态、高度与楼梯相位平滑滤波（`ref_filter_tau_s = 0.35 s`）的参考流形上叠加残差。
2. **后 2 维（左右主驱动轮速度控制）**：  
   `joint_left_wheel_1`、`joint_right_wheel_1`，`scale = 10.0`，限幅 `±45.0 rad/s`（支持 3.0+ m/s 线速度）。

### 3.5 PPO 网络与精确左右镜像对称
- **网络**：Actor 与 Critic 均为 3 层 MLP `(512, 512, 256)` + `ELU` 激活，开启 `obs_normalization = True`，`init_std = 0.75`，`clip_actions = 10.0`。
- **PPO 通用参数**：`num_steps_per_env = 24`，`num_learning_epochs = 5`，`num_mini_batches = 8`，`clip_param = 0.2`，`gamma = 0.99`，`lam = 0.95`，`schedule = "adaptive"`。
- **双重对称保障**：
  1. **训练期**：使用 `gensong_omni_symmetry_augmentation` 进行原生 2× 镜像数据增强与对称损失约束（Stage 1/2 `mirror_coeff = 1.0`，Stage 3 `mirror_coeff = 1.5`）。
  2. **评估与导出期**：默认包装精确等变算子 $\pi_{\text{sym}}(o) = \frac{1}{2}\big(\pi(o) + M_a\,\pi(M_o(o))\big)$，保证左右转向、单轮平衡与直行零偏置（可用 `--no-symmetrize` 关闭对比）。

---

## 4. 三阶段强化学习复现流程

所有命令均在仓库根目录（`~/gensong_mjlab`）执行。训练日志与权重自动保存在：
```text
logs/rsl_rl/gensong_omni/<YYYY-MM-DD_HH-MM-SS>_<run_name>/model_<iter>.pt
```

> **关于 `--init-ckpt`**：`train_omni.py` 使用 `--init-ckpt` 热启动时，仅加载策略/评论家/观测归一化权重，并将迭代计数清零，确保跨阶段（Stage 1 → 2 → 3）切换任务配置时无需复用旧优化器状态。

> **从零开始训练高速课程的提示**：当前分支 `src/mjlab/tasks/gensong_omni/config/env_cfgs.py` 已针对 `v13f` 高速精调阶段将 `omni_velocity_curriculum` 默认设为 `init_max_vx = 3.55, target_max_vx = 3.55`（配合 `frontier_speed_prob = 0.52`）。如果**完全从零开始跑 Stage 1** 且希望从低速渐进解锁到高速，可在 Stage 1/2 时将 `env_cfgs.py` 中 `omni_velocity_curriculum` 的 `init_max_vx` 调回 `1.25`（保留 `target_max_vx = 3.55`），待速度课程升满后再进入 Stage 3 精调。

---

### Stage 1：平地多模态、变高与单轮平衡基础

- **任务环境**：`Mjlab-Gensong-Omni-Flat`（纯平地、关闭观测噪声与全量 DR）
- **默认超参**：`lr = 3e-4`，`entropy_coef = 0.0025`，`desired_kl = 0.01`，`mirror_coeff = 1.0`
- **训练命令**：
```bash
.venv/bin/python scripts/gensong_omni/train_omni.py \
  --stage 1 \
  --num-envs 4096 \
  --max-iterations 1000 \
  --save-interval 200 \
  --run-name stage1_omni_flat
```
- **预期结果**：约 600–1000 迭代后，平地 4W/2W 起停转向、连续变高、`1W-L/1W-R` 单轮平衡及 `4W ↔ 2W ↔ 1W` 模态切换均达到接近 100% 存活率。可用平地快评确认：
```bash
.venv/bin/python scripts/gensong_omni/evaluate.py \
  --checkpoint logs/rsl_rl/gensong_omni/<STAGE1_RUN_DIR>/model_1000.pt \
  --flat-only
```

---

### Stage 2：8 列多地形课程学习

- **任务环境**：`Mjlab-Gensong-Omni`（开启 8 列多地形与轻度观测噪声，关闭重度 Sim2Real DR）
- **默认超参**：`lr = 2.5e-4`，`entropy_coef = 0.0020`，`desired_kl = 0.01`，`mirror_coeff = 1.0`
- **8 列多地形网格（`GENSONG_OMNI_TERRAINS_CFG`，10 行难度 × 8 列，每块 `10 m × 10 m`）**：

| 地形列 | 占比 | 难度梯度（Level 0 → Level 9） | 重点训练能力 |
| :--- | :---: | :--- | :--- |
| `flat` | 28% | 平地 | 高速巡航/冲刺、急停、模态切换、单轮平衡 |
| `stairs_up` | 15% | 台阶高 `4 – 15 cm`，踏宽 `0.34 m` | 2W 交替跨步上楼与楼梯驻停 |
| `wave_crests` | 14% | 波幅 `6 – 26 cm` | 4W/2W 连续起伏吸收与抗俯仰冲击 |
| `cobble_rough` | 12% | 离散块高度 `1.2 – 4.4 cm` | 4W/2W 碎石/不平路面稳定行驶 |
| `slope_up` | 10% | 坡度 `6% – 30%`（最高约 `17°`） | 4W/2W 爬坡与坡道原地驻车 |
| `random_rough` | 8% | 随机起伏 `1.0 – 4.5 cm` | 高频不规则扰动鲁棒性 |
| `slope_down` | 7% | 坡度 `6% – 28%`（最高约 `16°`） | 4W/2W 下坡制动与防前倾 |
| `stairs_down` | 6% | 台阶高 `4 – 14 cm`，踏宽 `0.34 m` | 2W 缓冲下楼梯 |

- **训练命令**（承接 Stage 1 权重）：
```bash
.venv/bin/python scripts/gensong_omni/train_omni.py \
  --stage 2 \
  --num-envs 4096 \
  --max-iterations 1000 \
  --save-interval 200 \
  --init-ckpt logs/rsl_rl/gensong_omni/<STAGE1_RUN_DIR>/model_1000.pt \
  --run-name stage2_omni_multiterrain
```

---

### Stage 3：全量 Sim2Real 域随机化 + 3.0 m/s 高速精调

- **任务环境**：`Mjlab-Gensong-Omni`（`enable_full_dr = True`，开启全量动力学随机化、执行延迟与模态感知外力推扰）
- **Stage 3 自动收紧的姿态与平滑奖励（在 `train_omni.py` 中配置）**：
  - `upright_orientation = -14.5`，`ang_vel_xy_l2 = -0.95`，`ang_vel_z_err_l2 = -1.10`
  - `action_rate_l2 = -0.12`，`action_smoothness = -0.04`
  - `lr = 1.5e-4`，`entropy_coef = 0.0003`，`desired_kl = 0.008`，`mirror_coeff = 1.5`
- **全量 Sim2Real 域随机化范围（`env_cfgs.py`）**：

| 随机化项 | 参数范围 |
| :--- | :--- |
| 驱动轮 `wheel_1` 摩擦系数 / 滚动自旋缩放 | 摩擦 `[0.30, 1.45]`，滚/旋缩放 `[0.50, 2.00]` |
| 辅助前轮 `wheel_2` 摩擦系数 | `[0.005, 0.08]` |
| 躯干（`body`, `waist2`）惯量与质心偏移 | 伪惯量 `α ∈ [-0.08, 0.08]`；CoM `x ±3.5 cm, y ±2.0 cm, z ±3.0 cm` |
| 四肢惯量扰动 | 伪惯量 `α ∈ [-0.05, 0.05]` |
| 关节力矩上限 / 阻尼 / 摩擦 / PD 增益 | 力矩 `[0.85, 1.15]`，阻尼 `[0.75, 1.35]`，摩擦 `[0.60, 1.50]`，Kp/Kd `[0.82, 1.18]` |
| 编码器零偏与动作执行延迟 | 零偏 `±0.015 rad`；延迟 `0 – 40 ms`（50 Hz 下 `0–2` 步，`hold_prob = 0.10`） |
| 模态感知外部推力与速度冲量 | 4W `90–220 N`、2W `80–240 N`、1W `20–65 N`（持续 `0.20–0.36 s`）；速度冲击 `Δvx 0.50, Δvy 0.30, Δωz 0.35` |

#### 3A. Stage 3 主训练（承接 Stage 2，适度重热探索标准差）
```bash
.venv/bin/python scripts/gensong_omni/train_omni.py \
  --stage 3 \
  --num-envs 4096 \
  --max-iterations 1000 \
  --save-interval 200 \
  --init-ckpt logs/rsl_rl/gensong_omni/<STAGE2_RUN_DIR>/model_1000.pt \
  --reheat-std 0.35 \
  --run-name stage3_omni_sim2real_dr
```

#### 3B. Stage 3 低噪高速精调（复现 `v13` / `v13f` 发布权重）
在主训练收敛后，压低探索噪声上限（尤其是驱动轮速度维度 `wheel-max-std`）并从难度 Level 4 起步进行低学习率精调，即可复现 `releases/gensong_omni_v13/` 的最终表现：
```bash
.venv/bin/python scripts/gensong_omni/train_omni.py \
  --stage 3 \
  --num-envs 4096 \
  --max-iterations 260 \
  --save-interval 40 \
  --init-ckpt logs/rsl_rl/gensong_omni/<STAGE3_RUN_DIR>/model_1000.pt \
  --lr 9.0e-5 \
  --entropy-coef 0.0002 \
  --max-std 0.35 \
  --wheel-max-std 0.25 \
  --init-terrain-level 4 \
  --run-name stage3_omni_v13f_speed3ms_allterrain
```
> 实际 `v13` 发布权重取自该精调阶段的第 `160` 轮（`model_160.pt`），在 Nominal 与 Full-DR 34 场景评估上综合得分最高。

---

### 历史版本演进参考（`releases/`）
仓库 `releases/` 目录保留了迭代里程碑以便回溯对照：
- `v1` – `v4`：早期平地与初步多地形原型
- `v5`：首个全量 4W/2W/1W + 坡道/楼梯 Sim2Real 统一版本
- `v8`：引入精确左右镜像对称增强与等变包装（注：`v8` 仍使用旧关节顺序；若从 `v8` checkpoint 迁移至当前代码，请附加 `--remap-legacy-action-order` 无损重排权重）
- `v10b` / `v12c`：统一为 `GENSONG_OMNI_POS_JOINTS` 动作序、强化原地急停防漂移、4W 前辅轮防抬轮及 2W 坡道驻车
- `v13`（当前推荐）：驱动轮限幅提升至 `±45 rad/s` + 高速课程 `3.55 m/s` + 低噪精调（`stage3_omni_v13f_speed3ms_allterrain/model_160.pt`）

---

## 5. 34 场景闭环评估与 `v13` 基准结果

### 5.1 运行评估脚本
默认每场景并行评估 `32` 个环境、单回合最长 `35 s`，可通过 `--level` 指定地形难度（推荐 `4`），通过 `--with-dr` 开启全量 Sim2Real 域随机化压力测试：

```bash
# 1) Nominal 基准评估（Level 4，34 场景）
.venv/bin/python scripts/gensong_omni/evaluate.py \
  --checkpoint logs/rsl_rl/gensong_omni/<RUN_DIR>/model_160.pt \
  --num-envs 32 \
  --level 4 \
  --save-json logs/rsl_rl/gensong_omni/eval_l4_nominal.json

# 2) Full-DR 压力测试（Level 4，34 场景，开启全量域随机化+延迟+外推）
.venv/bin/python scripts/gensong_omni/evaluate.py \
  --checkpoint logs/rsl_rl/gensong_omni/<RUN_DIR>/model_160.pt \
  --num-envs 32 \
  --level 4 \
  --with-dr \
  --save-json logs/rsl_rl/gensong_omni/eval_l4_dr.json
```

### 5.2 `v13` 实测基准（Level 4，34 场景）
对应来源：`2026-11-27_19-43-31_stage3_omni_v13f_speed3ms_allterrain/model_160.pt`（即 `releases/gensong_omni_v13/`）：

- **总平均存活率**：**Nominal 97.79%**（27/34 场景达到 100.0%） / **Full-DR 94.49%**（20/34 场景达到 100.0%）

| 场景分类 | 代表测试场景 | Nominal 存活率 | Full-DR 存活率 | 关键实测指标（Nominal） |
| :--- | :--- | :---: | :---: | :--- |
| **静止与急停** | `flat_4w_standstill` / `flat_2w_standstill` | 100.0% / 100.0% | 100.0% / 100.0% | `vx_mae` 0.023 / 0.018 m/s，4W `w2_liftoff` 0.0% |
| | `flat_4w_stop_after_drive` / `flat_2w_stop_after_drive` | 100.0% / 100.0% | 100.0% / 100.0% | 停稳漂移 `5.5 cm` / `2.1 cm` |
| | `flat_4w_multi_start_stop_rev` / `flat_2w_...` | 100.0% / 100.0% | 100.0% / 100.0% | 停稳漂移 `1.8 cm` / `0.7 cm` |
| **高速与抗推** | `flat_4w_sprint_3ms` / `flat_2w_sprint_3ms` | 100.0% / 93.8% | 87.5% / 93.8% | 单回合推进 `10.96 m` / `10.20 m` |
| | `flat_4w_push_standstill` / `flat_2w_push_standstill` | 100.0% / 100.0% | 100.0% / 100.0% | 抗外力冲击全部稳住 |
| **变高与单轮** | `flat_4w_lower_height` / `flat_2w_lower_height` | 100.0% / 100.0% | 100.0% / 100.0% | 2W 下蹲行程 `38.3 cm` |
| | `flat_1w_left_balance` / `flat_1w_right_balance` | 100.0% / 100.0% | 100.0% / 100.0% | 悬空轮离地 `91.4 mm` / `166.4 mm` |
| | `flat_switch_4w_2w_1w_4w` | 100.0% | 96.9% | 全流程四模态平滑切换 |
| **斜坡与驻车** | `slope_up_4w` / `slope_up_2w` | 100.0% / 100.0% | 100.0% / 93.8% | 爬升 `Δz = +0.39 m` / `+0.27 m` |
| | `slope_down_4w` / `slope_down_2w` | 96.9% / 100.0% | 100.0% / 93.8% | 下降 `Δz = -0.46 m` / `-0.45 m` |
| | `slope_up_4w_hill_hold` / `slope_up_2w_hill_hold` | 100.0% / 100.0% | 100.0% / 100.0% | 坡道驻停漂移 `3.2 cm` / `4.8 cm` |
| **碎石与波浪** | `cobble_4w` / `cobble_2w` | 100.0% / 96.9% | 100.0% / 96.9% | `vx_mae` 0.014 / 0.112 m/s |
| | `wave_4w` / `wave_2w` | 100.0% / 100.0% | 100.0% / 93.8% | 4W `w2_liftoff` 0.02% |
| **双轮楼梯** | `stairs_up_2w` / `stairs_up_2w_turn` / `..._standstill` | 100.0% / 96.9% / 93.8% | 81.2% / 78.1% / 81.2% | 上楼爬升 `Δz = +0.75 m`，楼梯驻停漂移 `3.1 cm` |
| | `stairs_down_2w` | 100.0% | 93.8% | 下楼推进 `5.74 m`，`Δz = -1.04 m` |
| **极端随机崎岖** | `rough_4w` / `rough_2w` | 90.6% / 56.2% | 71.9% / 53.1% | Level 4 高频碎坎，当前已知最难场景 |

---

## 6. 策略导出、演示渲染、手柄联调与 Web 仿真

### 6.1 导出 ONNX / TorchScript 部署包
默认自动包含观测归一化与精确左右镜像等变包装；加上 `--single-file` 可将 ONNX 权重内联为单文件，便于浏览器端或真机 C++/Python ORT 直接加载：
```bash
.venv/bin/python scripts/gensong_omni/export_policy.py \
  --checkpoint logs/rsl_rl/gensong_omni/<RUN_DIR>/model_160.pt \
  --out-dir releases/gensong_omni_custom \
  --single-file
```
输出文件：`policy.onnx`、`policy_jit.pt`、`deploy_spec.yaml`。

### 6.2 构建并运行浏览器 MuJoCo WASM 仿真台
```bash
# 将导出的 ONNX 策略与机器人场景打包进 web/assets/
.venv/bin/python scripts/gensong_omni/build_web_assets.py \
  --onnx-src releases/gensong_omni_v13/policy.onnx \
  --out-dir web/assets

# 启动静态服务并在浏览器打开 http://localhost:8000
python3 -m http.server 8000 --directory web
```

### 6.3 渲染多地形展示视频
```bash
.venv/bin/python scripts/gensong_omni/render_demos.py \
  --checkpoint logs/rsl_rl/gensong_omni/<RUN_DIR>/model_160.pt \
  --out-dir demos/omni_v13 \
  --level 4
```
可使用 `--only all_modes,4w_slope,2w_slope_up,2w_slope_down,2w_stairs_up,2w_stairs_down` 仅渲染指定片段。

### 6.4 手柄 / 键盘实时交互遥操作
- **原生 Linux / 键盘模式**：
```bash
.venv/bin/python scripts/gensong_omni/play_gamepad.py \
  --checkpoint logs/rsl_rl/gensong_omni/<RUN_DIR>/model_160.pt \
  --terrain all
```
- **WSL2 下接入 Windows Xbox / XInput 手柄**：  
  在 Windows PowerShell 中运行桥接脚本（默认转发至 `127.0.0.1:19527`），同时在 WSL2 中启动 `play_gamepad.py`：
```powershell
python \\wsl.localhost\Ubuntu-24.04\home\lairz\gensong_mjlab\scripts\gensong_omni\win_gamepad_bridge.py
```

---

## 7. 复现常见问题与注意事项

1. **显存不足（CUDA OOM）**：将 `--num-envs 4096` 调整为 `2048` 或 `1024`，并相应按比例观察收敛步数（默认 4096 约需 10–13 GB 显存）。
2. **仅需基于 `v13` 做新特性微调**：无需重跑 Stage 1/2，可直接将 Stage 3 精调命令的 `--init-ckpt` 指向已有 Stage 3 checkpoint，配合较低 `--lr`（`5e-5 – 1.2e-4`）与 `--max-std 0.35` 微调 100–300 迭代。
3. **旧版 `v8` 权重迁移**：若使用早于 `v10b` 的 checkpoint，在 `train_omni.py`、`evaluate.py`、`export_policy.py` 中统一加上 `--remap-legacy-action-order` 以无损重排动作/历史动作维度。
4. **评估分数轻微波动**：开启 `--with-dr` 时，32 个环境的随机动力学采样存在约 `±1%–2%` 统计方差，建议以多组随机采样或提升 `--num-envs 64` 确认最终发布模型。
