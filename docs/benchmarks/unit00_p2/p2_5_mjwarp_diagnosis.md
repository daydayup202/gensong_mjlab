# Unit00 P2.5：MJWarp 固定底盘仿真器一致性排查与修复报告

2026-12-18 · 仓库分支 `feature/gensong-handv2-mimic` · MuJoCo 3.7.0 / MJWarp 3.6.0 / Warp 1.12.0 / RTX 5060

## 1. 结论摘要

- **确切根因**：固定底盘仅删除了 `base_x`、`base_y`、`base_yaw` 将 `base_link` 焊死到世界坐标系，却保留了 4 个轮子圆柱碰撞体与地面的接触。底盘锁死后，轮体平移逆惯量 `body_invweight0[0]` 骤降约 `1.73 × 10^7` 倍（由 `1.01 × 10^{-2}` 塌缩至 `5.85 × 10^{-10}`），导致接触约束刚度 `D = 1/R` 飙升至 `8.125 × 10^8 ~ 4.061 × 10^{10}`，在 `t = 0` 即产生 **`8.55 × 10^9 N` 伪接触力**与无法通过关节运动消除的 **`4.502 × 10^{10}` 常量约束代价**。上游 `mujoco-warp` 3.6.0 在单精度（`float32`）下无 island 分解、全局耦合求解，`4.502 × 10^{10}` 的 `float32` 最小精度单位（1 ULP）高达 **`4096.0`**，彻底淹没了 19 个身体关节 `frictionloss` 约束（代价量级 `10^{-7} ~ 10^2`）在线搜索与收敛判定中的数值变化，造成 `qacc` 长期冻结在 `qacc_warmstart` 并引发 `t ≈ 2.410 s` 左肘迟滞与阶跃超调。
- **训练链路隐患**：在 `mjlab` 默认并行线搜索（`ls_parallel=True`）下，同一问题更严重，固定底盘 16 s 误差恶化至 **`q = 1.260 rad`（72.2°）**。此外，在 `mjlab` 的 `TerrainEntityCfg` 场景中，地面几何挂在独立刚体 `terrain` 而非 `world` 上，仅排除 `(world, wheel)` 接触对无法覆盖 `TerrainEntityCfg`。
- **修复方案**：在 `mjlab` 资产配置与 P2 基准构建函数中，固定底盘锁定 `base_link` 时**仅关闭 4 个轮地接触几何的 `contype`/`conaffinity`**（`WHEEL_COLLISION_GEOMS`）。不全局关闭 `mjDSBL_CONTACT`，不改动 `scene_friction.xml`，不削弱任何自碰撞或后续上身/手臂/环境碰撞，不破坏 P1 资产一致性与 P2 归档原生基准。
- **修复效果**：16 s（8001 帧）固定底盘原生 `NoSlip=0` vs MJWarp 峰值误差由 `q = 0.089603 rad`、`dq = 1.97845 rad/s`、`法兰位置 = 27.680 mm`、`姿态 = 0.09881 rad` 降至 **`q = 4.28 × 10^{-7} rad`（降幅 2.09 × 10^5 倍）**、**`dq = 4.47 × 10^{-5} rad/s`**、**`法兰位置 = 0.000107 mm`**、**`姿态 = 5.8 × 10^{-7} rad`**；`mjlab` GPU（`ls_parallel=True`）固定底盘误差由 `1.260 rad` 降至 **`5.30 × 10^{-6} rad` / `0.00680 mm`**。
- **P3/P4 准入结论**：**可安全进入 P3/P4。** 固定底盘与平面底盘的 MJWarp / `mjlab` 仿真链路均已与原生 `NoSlip=0` 达到 `float32` 数值极限一致，剩余与原生 `NoSlip=1` 的差异（`q = 0.00802 rad`、`3.44 mm`）完全等同于原生自身开关 `NoSlip` 的已知差异。

---

## 2. 根因定位与数据证据

### 2.1 固定底盘 vs 原平面底盘的接触与约束诊断（`t = 0`）

首先排除了 MJWarp 缓冲区截断：两种配置下激活接触数均为 `ncon = 6`、总约束行数均为 `nefc = 39`（21 个 `mjCNSTR_FRICTION_DOF` + 16 个驱动轮锥面 `mjCNSTR_CONTACT_PYRAMIDAL` + 2 个随动轮 `mjCNSTR_CONTACT_FRICTIONLESS`），远低于 `nconmax = 32`、`njmax = 128`。`scene_friction.xml` 中除 `floor` 与 4 个轮子圆柱碰撞体外，其余身体与手臂网格均为视觉几何（`contype=0, conaffinity=0`），全程无自碰撞。

真正的差异出在约束阻抗与接触力数量级（`t = 0`，零初态，`NoSlip=0`）：

| 物理量（`t = 0`） | 固定底盘（旧，`wheel_contacts=True`） | 原平面移动底盘（`free`） | 差异倍数 / 说明 |
|---|---:|---:|---|
| `body_invweight0[base_link]` | `[0, 0]` | `[5.74e-3, 4.18e-2]` | 焊死底盘无基座逆惯量 |
| `body_invweight0[left_wheel_drive_link][0]` | `5.846 × 10^{-10}` | `1.011 × 10^{-2}` | **塌缩 1.73 × 10^7 倍**（仅剩 `5e-6 m` 质心偏心贡献） |
| `body_invweight0[left_wheel_driven_link][0]` | `2.438 × 10^{-9}` | `1.121 × 10^{-2}` | **塌缩 4.60 × 10^6 倍** |
| 驱动轮 `efc_diagApprox` / `efc_R` / `efc_D` | `2.34e-8` / `1.23e-9` / **`8.125e8`** | `4.05e-1` / `2.13e-2` / `4.70e1` | `D` 增大 **1.73 × 10^7 倍** |
| 随动轮 `efc_diagApprox` / `efc_R` / `efc_D` | `2.44e-9` / `2.46e-11` / **`4.061e10`** | `1.12e-2` / `1.13e-4` / `8.83e3` | `D` 增大 **4.60 × 10^6 倍** |
| 驱动轮单点法向力（4 接触点，margin=1 mm） | **`8.554 × 10^9 N`** | `494.5 N` | 85.5 亿牛顿伪力 |
| 随动轮单点法向力（2 接触点，dist≈-9.2e-8 m） | **`1.480 × 10^8 N`** | `32.17 N` | 1.48 亿牛顿伪力 |
| 18 行接触总代价 `conCost` | **`4.502 × 10^{10}`** | `2.60 × 10^3` | 固定底盘不可消除的常量底噪 |
| 19 个身体关节 `frictionloss` 总代价 | `~10^{-7} ~ 10^2` | `~10^{-7} ~ 10^2` | 与 `conCost` 相差 8–17 个数量级 |
| `conCost` 在 `float32` 下的 1 ULP | **`4096.0`** | `2.44 × 10^{-4}` | 彻底淹没身体关节代价变化 |

**为什么原生 MuJoCo 未出现上身失真，却在 P2 归档中留下隐藏伪象？**
1. 原生 MuJoCo 使用 `float64`（`ulp(4.5e10) ≈ 7.6 × 10^{-6}`，仍远小于身体关节代价），且开启了约束岛分解（`nisland = 5`：4 个轮子各占 1 个 island，19 轴上身位于独立的 Island 4），上身牛顿求解完全不受轮地伪代价干扰。
2. 然而轮子自身在原生固定底盘中同样承受了 `1.48 × 10^8 N` 伪法向力，在 `2.4 × 10^{-6} m` 质心偏心下形成巨大伪力矩：核查 P2 归档 `wbc.npz` 与 `pd.npz` 可见，零输入下两只随动轮被加速到 **`61.405 rad/s`（约 600 RPM）**、`state = 1.996 rad`。

### 2.2 `mujoco-warp` 3.6.0 源码级数值失效链路

`mujoco_warp/_src/solver.py` 无 island 分解，全部 39 行约束在单精度 `float32` 下全局求和，引发三处连锁失效：

1. **迭代线搜索（`linesearch_iterative`，`solver.py:1189, 1322`）**：
   `initial_converged = wp.abs(lo_in[1]) < gtol and lo_in[0] < p0[0]` 与 `improved = lo[0] < p0[0] or hi[0] < p0[0]`。由于 `p0[0] = 4.502e10`（1 ULP = `4096.0`），只要身体关节更新带来的总代价降幅小于半个 ULP（`2048.0`），`lo[0]` 在 `float32` 舍入后严格等于 `p0[0]`，`improved` 恒为 `False`，线搜索返回 **`alpha = 0.0`**，`qacc` 纹丝不动。
2. **并行线搜索（`linesearch_parallel_best_alpha`，`solver.py:470-478`，`mjlab` 默认 `ls_parallel=True`）**：
   所有 `ls_iterations` 个对数步长候选代价均舍入到同一 `float32` 常量 `4.502e10`，严格小于比较 `cost < best_cost` 永不更新 `bestid`，恒定输出 `bestid = 0`（`alpha = 1e-6`），导致整个上身在 `mjlab` 默认设置下几乎完全僵死（16 s 峰值 `q` 误差达 **`1.260 rad`**）。
3. **全局收敛终止（`solve_done`，`solver.py:3177-3179`）**：
   `improvement = _rescale(nv, meaninertia, ctx_prev_cost_in[worldid] - ctx_cost_in[worldid])`，因 `prev_cost - cost == 0.0 < tolerance`，求解器在 **`solver_niter = 1`** 即刻退出。

### 2.3 `t ≈ 2.410 s` 左肘迟滞与超调逐帧剖析

在固定底盘（旧 `wheel_contacts=True`，`ls_parallel=False`）下，追踪 `left_elbow_joint`（`frictionloss = 3.31 N·m`）的逐帧物理状态：

| 步号 | 时间 (s) | `q_native` (rad) | `q_warp` (rad) | `dq_native` (rad/s) | `dq_warp` (rad/s) | `tau_native` (N·m) | `tau_warp` (N·m) | `qacc_native` (rad/s²) | `qacc_warp` (rad/s²) | `wp_niter` | 现象机制 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.000 | +0.000 | -0.6860 | **+0.0000** | 1 | 首步即因代价淹没冻结在 `qacc=0` |
| 1 | 0.002 | -0.00000 | +0.00000 | -0.00134 | +0.00000 | +0.014 | +0.000 | -0.5560 | **+0.0000** | 1 | `dq_diff > 1e-3` 首次出现 |
| 1000 | 2.000 | -0.00734 | +0.00000 | -0.00158 | +0.00000 | +2.658 | -0.000 | +0.0012 | **+0.0000** | 1 | 静态段结束，左肘单轴起步 |
| 1100 | 2.200 | -0.01535 | +0.00000 | -0.20862 | +0.00000 | -2.820 | -10.433 | -3.0940 | **+0.0000** | 1 | 力矩远超静摩擦 3.31 N·m 仍完全冻结 |
| 1180 | 2.360 | -0.07916 | +0.00000 | -0.53995 | +0.00000 | -4.157 | **-38.054** | -1.3911 | **+0.0000** | 1 | 高斯代价降幅仍 `< 2048`，继续冻结 |
| 1190 | 2.380 | -0.09025 | -0.00088 | -0.56561 | -0.29719 | -4.244 | **-39.100** | -1.2226 | **-78.0246** | 1 | 突破 1 ULP 阈值，骤跳至 `-78.02 rad/s²` |
| 1204 | 2.408 | -0.10656 | -0.04111 | -0.59575 | -2.42414 | -4.317 | -9.593 | -0.9609 | **-78.0246** | 1 | 连续 ~16 步冻结在 `warmstart=-78.02` |
| **1205** | **2.410** | **-0.10775** | **-0.04626** | **-0.59762** | **-2.57607** | **-4.305** | **-6.656** | **-0.9107** | **+16.5769** | **2** | **速度差达峰值 `1.97845 rad/s`**，再次突跳 |
| 1206 | 2.412 | -0.10895 | -0.05135 | -0.59939 | -2.54401 | -4.323 | -5.612 | -0.9231 | **+16.5769** | 1 | 冻结在新 `warmstart=+16.58` |

---

## 3. 最小消融对照表（16 s / 8001 帧）

下表均为 16 s 闭环 PD 实测（原生 `NoSlip=0` vs GPU MJWarp RTX 5060，19 轴最大绝对差）：

| 编号与配置 | `ncon` | `nefc` | 最大接触力 (N) | `conCost` (`t=0`) | `off vs Warp` `q` (rad) | `off vs Warp` `dq` (rad/s) | 原生相对原固定底盘 `q` 差 (rad) | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **A0**: 固定基线 (`ls_iter`) | 6 | 39 | `8.55e9` | `4.50e10` | `8.960e-2` | `1.978e0` | `0` | 复现 P2 偏差 |
| **A1**: 固定基线 (`ls_parallel=True`, `mjlab` 默认) | 6 | 39 | `8.55e9` | `4.50e10` | **`1.260e0`** | `8.419e-1` | `0` | `mjlab` 默认配置更严重（72°） |
| **A2**: 固定 + `solver=CG` | 6 | 39 | `8.55e9` | `4.50e10` | `3.249e-1` | `6.383e-1` | `4.58e-7` | 换求解器无效 |
| **A3**: 固定 + `cone=ELLIPTIC` | 6 | 35 | `8.55e10` | `4.50e11` | `3.249e-1` | `3.000e0` | `5.55e-17` | `conCost` 增 10×，误差更恶化 |
| **A4**: 固定 + 禁用 `WARMSTART` | 6 | 39 | `8.55e9` | `4.50e10` | `1.096e-2` | `1.719e-1` | `5.55e-17` | 仍有显著误差，无法根治 |
| **A4b**: 固定 + 禁用原生 `ISLAND` | 6 | 39 | `8.55e9` | `4.50e10` | `8.960e-2` | `1.978e0` | `8.12e-10` | `float64` 无 island 仍收敛，确认核心是 `float32` 淹没 |
| **A9**: 固定 + 仅驱动轮 `margin=0` | 4 | 31 | `1.48e8` | `5.36e5` | `1.171e-4` | `2.976e-3` | `5.55e-17` | 仅剩随动轮 `5.36e5` 代价，误差随 ULP 同步下降 |
| **A5**: 固定 + 全局禁用接触 (`mjDSBL_CONTACT`) | 0 | 21 | `0` | `0` | `4.280e-7` | `4.468e-5` | `5.55e-17` | 仅作诊断探针（不可作为修复方案） |
| **A6**: 固定 + `exclude(world, 4 wheels)` (`ls_iter`) | 0 | 21 | `0` | `0` | `4.280e-7` | `4.468e-5` | `5.55e-17` | 有效，但对 `TerrainEntityCfg` 的 `terrain` body 失效 |
| **A7**: 固定 + `exclude(world, 4 wheels)` (`ls_parallel`) | 0 | 21 | `0` | `0` | `5.296e-6` | `9.192e-5` | `5.55e-17` | 同上 |
| **A8**: **固定 + 关闭 4 轮碰撞几何 (`contype=conaffinity=0`)** | **0** | **21** | **`0`** | **`0`** | **`4.280e-7`** | **`4.468e-5`** | **`5.55e-17`** | **最终方案：物理严谨，同时覆盖 `world/floor` 与 `TerrainEntityCfg`** |
| **B0**: 原平面移动底盘 (`ls_iter`) | 6 | 39 | `4.95e2` | `2.60e3` | `7.043e-6` | `1.898e-4` | — | 原生与 Warp 本身一致 |
| **B1**: 原平面移动底盘 (`ls_parallel=True`) | 6 | 39 | `4.95e2` | `2.60e3` | `2.489e-5` | `3.925e-4` | — | 原生与 Warp 本身一致 |

注：A8 方案下原生 `NoSlip=1` 16 s 闭环 PD 与原固定底盘 19 轴位置最大差仅 `6.96 × 10^{-17} rad`、速度差 `4.05 × 10^{-15} rad/s`、力矩差 `4.48 × 10^{-13} N·m`（`float64` 机器精度完全等价），同时彻底消除了随动轮 `61.4 rad/s` 伪旋转。

---

## 4. 修复设计与 `mjlab` 训练链路覆盖

1. **`src/mjlab/asset_zoo/robots/gensong_unit00_bare_flange/__init__.py`**：
   - 新增常量 `WHEEL_COLLISION_GEOMS` 与共享辅助函数 `fix_base_spec(spec, disable_wheel_contacts=True)`：删除 `base_x`/`base_y`/`base_yaw` 并仅将 4 个轮子碰撞圆柱的 `contype`、`conaffinity` 设为 `0`。
   - 为 `get_unit00_robot_cfg(*, fixed_base=False)` 与 `get_unit00_scene_cfg(*, mjwarp=False, fixed_base=False)` 增加 `fixed_base` 参数；默认保持 `fixed_base=False`（平面底盘），P1 资产与校验完全无改动。
   - **关键兼容性**：因 `mjlab` 的 `TerrainEntityCfg` 会把平面几何挂在名为 `terrain` 的独立刚体下，直接在轮子碰撞几何上置 `contype=0, conaffinity=0` 可同时覆盖 `get_unit00_scene_cfg(fixed_base=True)`（`floor` 在 `world`）与 `SceneCfg(terrain=TerrainEntityCfg(...), entities={"robot": get_unit00_robot_cfg(fixed_base=True)})`（`terrain` 在 `terrain` body）；同时全局 `mjDSBL_CONTACT` 保持开启，`floor`/`terrain` 碰撞属性与后续新增的自碰撞/上身碰撞完全不受影响。
2. **`scripts/gensong_unit00_bare_flange/benchmark/protocol.py`、`simulate.py`、`evaluate.py`**：
   - `plant(path, fixed=True, noslip=1, wheel_contacts=None)` 在 `fixed=True` 时默认 `wheel_contacts=False`（自动关闭 4 轮碰撞几何）；保留 `wheel_contacts=True` 参数用于回放 P2 历史归档。
   - `simulate.py` 将 `config.json["fixed"]` 记为 `"remove planar joints and wheel contacts"`。
   - `evaluate.py` 自动识别历史归档的 `"fixed": "remove planar joints"`（用 `wheel_contacts=True` 精确回放已归档 `wbc.npz` 与 `pd.npz`，确保零改动字节级一致），同时对新仿真目录与后续 RL `--candidate` 使用修复后的 `plant(SCENE_XML)`。
   - 保持 `protocol.py` 零 `mjlab` 依赖，确保 Humble Docker 采集脚本 `capture.py` 独立运行不受影响。

---

## 5. 修复前后 16 s（8001 帧）量化复测

### 5.1 基准引擎对照（`simulate.py --warp` + `evaluate.py --engines`，全程 19 轴与双法兰峰值绝对差）

| 底盘 | 对照 | 阶段 | `q` (rad) | `dq` (rad/s) | 法兰位置 (mm) | 法兰姿态 (rad) |
|---|---|---|---:|---:|---:|---:|
| 固定 | `off` vs `Warp` | 修复前（P2） | `0.089603` | `1.978450` | `27.680` | `0.098810` |
| **固定** | **`off` vs `Warp`** | **修复后（P2.5）** | **`0.00000043`** | **`0.00004468`** | **`0.000107`** | **`0.00000058`** |
| 固定 | `native` vs `Warp` | 修复前（P2） | `0.089565` | `1.978000` | `26.165` | `0.092160` |
| **固定** | **`native` vs `Warp`** | **修复后（P2.5）** | **`0.008020`** | **`0.077798`** | **`3.443248`** | **`0.014210`** |
| 固定 | `native` vs `off` | 修复后（不变） | `0.008020` | `0.077799` | `3.443308` | `0.014210` |
| 原平面 | `off` vs `Warp` | 修复后（不变） | `0.00000704` | `0.00018984` | `0.003704` | `0.00000724` |
| 原平面 | `native` vs `Warp` | 修复后（不变） | `0.008022` | `0.077786` | `3.430453` | `0.014145` |
| 原平面 | `native` vs `off` | 修复后（不变） | `0.008022` | `0.077798` | `3.430582` | `0.014145` |

### 5.2 `mjlab.sim.Simulation` GPU 训练链路 16 s（8001 帧）一致性验证（vs 原生 `NoSlip=0`）

| `mjlab` 配置（CUDA RTX 5060） | 阶段 | `q` (rad) | `dq` (rad/s) | 法兰位置 (mm) | 法兰姿态 (rad) |
|---|---|---:|---:|---:|---:|
| 固定底盘 + `ls_parallel=True`（默认） | 修复前 | `1.260` | `0.8419` | —（冻结失真） | —（冻结失真） |
| **固定底盘 + `ls_parallel=True`（默认）** | **修复后** | **`0.00000530`** | **`0.00009192`** | **`0.006797`** | **`0.00001389`** |
| **固定底盘 + `ls_parallel=False`** | **修复后** | **`0.00000043`** | **`0.00004468`** | **`0.000107`** | **`0.00000058`** |
| 平面底盘 + `ls_parallel=True`（默认） | 验证通过 | `0.00002437` | `0.00037623` | `0.092414` | `0.00005848` |
| 平面底盘 + `ls_parallel=False` | 验证通过 | `0.00000704` | `0.00018984` | `0.003704` | `0.00000724` |

### 5.3 P3/P4 安全性评估

- **固定底盘 GPU 训练**：经 P2.5 修复后，`mjlab` 默认 `ls_parallel=True` 在 16 s 闭环中与原生 `NoSlip=0` 仅差 `5.30 × 10^{-6} rad`（`0.0068 mm`），与 `ls_parallel=False` 仅差 `4.28 × 10^{-7} rad`（`0.0001 mm`）；P3 若使用固定底盘环境，务必通过 `get_unit00_robot_cfg(fixed_base=True)` / `get_unit00_scene_cfg(mjwarp=True, fixed_base=True)` 构建，不可自行仅删除 `base_x/y/yaw`。
- **平面移动底盘 GPU 训练**：`mjlab` 默认配置与原生 `NoSlip=0` 峰值差 `2.44 × 10^{-5} rad`（`0.092 mm`），无数值淹没风险。
- **已知残差边界**：MJWarp 3.6.0 未实现 `NoSlip` 后处理迭代，训练环境（`NoSlip=0`）与原生验收环境（`NoSlip=1`）之间在纯 PD 下存在约 `0.00802 rad` / `3.44 mm` 的静摩擦平滑差异（与 P1/P2 已知结论一致）。该残差可控，且 P3 阶段策略最终均在原生 MuJoCo（`NoSlip=1`）闭环验收。**可以安全进入 P3。**

---

## 6. 修改文件清单与回归测试

### 修改与新增文件
- [__init__.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/src/mjlab/asset_zoo/robots/gensong_unit00_bare_flange/__init__.py)：新增 `WHEEL_COLLISION_GEOMS`、`fix_base_spec()`，为 `get_unit00_robot_cfg()` / `get_unit00_scene_cfg()` 增加 `fixed_base` 选项。
- [protocol.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/benchmark/protocol.py)：新增 `WHEEL_COLLISION_GEOMS`，`plant()` 在固定底盘默认关闭 4 个轮地碰撞几何并保留 `wheel_contacts` 选项。
- [simulate.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/benchmark/simulate.py)：更新 `config.json["fixed"]` 描述。
- [evaluate.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/benchmark/evaluate.py)：支持依据 `config.json` 自动回放 P2 历史归档，并对 `--candidate` 与新目录使用修复后模型。
- [test_unit00_benchmark.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/tests/test_unit00_benchmark.py)：在 `test_archived_controller_evidence` 中显式以 `wheel_contacts=True` 校验 P2 历史归档零误差回放。
- [test_unit00_mjwarp_parity.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/tests/test_unit00_mjwarp_parity.py)：新增 6 项 P2.5 自动化测试（根因复现、仅禁轮地接触且保留自碰撞、平面底盘轮地接触保持、原生 19 轴等价性、`mjlab` `Scene`/`TerrainEntityCfg` 兼容、固定与平面底盘 `mjlab Simulation` 一致性）。
- [p2_5_mjwarp_diagnosis.md](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p2/p2_5_mjwarp_diagnosis.md)：本排查与验证报告。

### 回归测试与校验结果
1. **CPU 全量测试**（P1 + P2 + P2.5 + `asset_zoo` + 原 `gensong_handv2_mimic` 冒烟）：`17 passed`（`FORCE_CPU=1`）。
2. **GPU 专项测试**（`tests/test_unit00_mjwarp_parity.py`，CUDA RTX 5060）：`6 passed`。
3. **P1 资产一致性**（`verify_asset.py --wbc ~/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test`）：123 采样全部 `max_abs = 0.0` 通过。
4. **P2 归档无损复算**（在临时副本执行 `evaluate.py --engines`）：`summary.json` 与 `engines.csv` 与归档字节级完全一致，`wbc` 与 `pd` `replay_max = 0.0`。
5. **WBC 仓库状态**：`kuavo-ros2` 工作区保持干净未修改。

---

## 7. 完整复现命令

```bash
export PYTHONPATH="$PWD/src:$PWD"
P="$HOME/work/gensong_mjlab/.venv/bin/python"

# 1. P1 + P2 + P2.5 + asset_zoo + handv2 自动化测试（CPU）
FORCE_CPU=1 "$P" -m pytest -q \
  tests/test_unit00_benchmark.py \
  tests/test_unit00_mjwarp_parity.py \
  tests/test_gensong_unit00_bare_flange.py \
  tests/test_asset_zoo.py

# 2. P2.5 CUDA 一致性专项测试（RTX 5060）
"$P" -m pytest -q tests/test_unit00_mjwarp_parity.py

# 3. P1 资产只读一致校验
"$P" scripts/gensong_unit00_bare_flange/verify_asset.py \
  --wbc "$HOME/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test"

# 4. 修复后 16 s 8001 帧固定与平面底盘全引擎复测（写入新目录，不覆盖 P2 归档）
OUT=$(mktemp -d /tmp/unit00-p2-5.XXXXXX)
"$P" scripts/gensong_unit00_bare_flange/benchmark/simulate.py "$OUT" --warp --contact-probe
"$P" -c "from pathlib import Path; from scripts.gensong_unit00_bare_flange.benchmark.evaluate import engines; from scripts.gensong_unit00_bare_flange.benchmark.protocol import reference; engines(Path('$OUT'), reference())"
```
