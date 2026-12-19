# Unit00 末端跟踪专项核查与差异对比报告：为什么 `kuavo-ros2` 原生 MPC 任务中上身与腿部更平稳？

> **核心结论摘要**（针对用户问题：“*你去 mpc 那个任务里面看看其末端跟踪的效果，上身没有这么剧烈的运动，腿部关节也没有剧烈运动，对比差异*”）：
>
> 1. **用户的直觉判断完全准确**：跨仓只读核查 `kuavo-ros2` 与 `kuavo-develop` 中的原生 MPC 末端验收 GIF（`unit00__bare_flange_acceptance.gif`、`unit00__dexterous_hand_v2_acceptance.gif`、`gensong_handv2_acceptance.gif`）及 20 Hz 原始轨迹（含真机 R18a）证实，原生 MPC 末端任务在动态段（`SINE + COMBO`）下的腿部 5 轴总活动幅度仅 **`3.0°–14.0°`**，躯干竖直起伏仅 **`0.5–2.6 mm`**、俯仰/横滚倾角仅 **`0.1°–1.1°`**，视觉上非常平稳。
> 2. **我们刚生成的 3 组对比 GIF 显得“上身与腿部剧烈运动”，精确归因于 4 个独立因素（按视觉贡献度排序）**：
>    - **首要原因（GIF 2 / GIF 3 最刺眼的来源）——MPC 模式切出 `ArmOnly` 并 50× 放软躯干屏障**：`kuavo-ros2` 原生末端验收运行在 **`ArmOnly (mode=1)` + `desiredFocusEe_=false` + `use_focus_z=true`**，躯干被 `focus_barrier (mu=0.8, delta=0.001)` 紧锁在 `±10 mm` 刚性盒内；而 P5（GIF 2）切到 **`BodyEeOnly (mode=5)`**、P6（GIF 3）切到 **`BaseArm (mode=3)`** 且两者均显式下发 **`reset_torso(True)` + `focus_ee=True, focus_z=False`**，使躯干软屏障放软 **50×（`delta: 0.001 → 0.05`）**。这导致 **MPC+WBC 的腿部 5 轴总幅直接暴涨 9×–15×（从 `15.6°` 飙升至 P5 `140.0°` / P6 `130.3°`）**——甚至在**完全不需要下蹲**的窗口也出现剧烈多余“泵腿”（例如 `P5 heldout_dynamic` 中 WBC 腿 5 轴总幅 **`89.7°`、膝 `33.5°`、躯干 Z 上下跳 `48.1 mm`**，而同轨迹下 IK+RL 仅 **`13.8°`、膝 `2.7°`、躯干 Z `0.9 mm`**，WBC 多余躯干起伏高达 RL 的 **53×**！）。
>    - **第二原因（GIF 2 / GIF 3 的客观任务难度差）——P5/P6 轨迹本身刻意要求全身大幅下蹲与 6-DoF 联动**：`kuavo-ros2` 官方末端测试只在甜点做 **`±40 mm`（Real-Parity）/`±80 mm`（Ideal）纯 3D 平移、姿态全程锁死 `[0,0,0,1]`（0° 旋转）** 且夹杂大量 10–12 s 静置；而 P5 18 s 是连续无停顿的 **282 mm 竖直 / 218 mm 横向 / 38.7° 6-DoF** 全身轨迹（`dual_wholebody` 刻意下达 `-17 cm` 下蹲 + `+14 cm` 前伸 + `±14°` 转腰），P6 20 s 叠加了 `-9 cm` 下蹲与 `1.5 m/s²` 急刹反转，物理上强制所有控制器（含 IK+RL）都必须屈膝转腰。
>    - **第三原因（GIF 1 细节与 IK 峰值速度，客观不回避）**：
>      - 在 GIF 1（官方 181.5 s 四段 `±40 mm`）中，复现的 `ArmOnly` MPC+WBC（动态段腿总幅 `9.16°`，膝 `4.44°`）与 `kuavo-ros2` 原生 Real-Parity（`10.1°`，膝 `4.81°`）及真机 R18a（`14.0°`，膝 `6.07°`）完全一致；**全身 IK + 100 Hz RL** 总体腿动反而比 `ArmOnly` WBC 更小（动态段总幅 `5.38°` vs `9.16°`，膝/踝小 **4×–6×**），但因默认全身 IK 零空间对腰部惩罚较轻（`w_waist=3.0`），在 `SINE-Y` 中让 **`waist` 转动了 `3.15°`**（WBC 仅 `0.17°`）且 `Torso X/pitch` 轻微前倾 `16.9 mm / 1.47°`（WBC `9.77 mm / 0.56°`）。
>      - 在 P5 `dual_wholebody` 与 P6 `straight_braking` 从下蹲快速回正的瞬间，IK+RL 因无 WBC 滞后衰减且释放 `0.615 m` 臂长保护，其瞬时膝关节峰值速度（`1.03 / 1.48 rad/s`）与双臂峰值速度（`2.42 / 2.13 rad/s`）高于 WBC（`0.67 / 0.89` 与 `1.28 / 0.83 rad/s`），视觉上动作更“干脆利落”。
>    - **第四原因（GIF 构图与倍速差异）**：`kuavo-ros2` 原生 `unit00__bare_flange_acceptance.gif` 仅从 181.5 s 均匀抽 120 帧、镜头贴近上身（`distance=1.65 m` 切掉小腿/踝关节）；而我们的 GIF 1 跳过长停顿并把 `SINE/COMBO` 加速至 **`1.30×–1.35×`**、镜头拉远至 **`distance=2.24 m`** 露出整条腿（GIF 3 亦为 `1.15×` 跟随相机），放大了腿部/躯干动态的视觉观感。
> 3. **直接消融验证（“锁腿平稳上身”类 `ArmOnly` IK + 100 Hz RL vs 官方 `ArmOnly` MPC + WBC）**：
>    - 保持零样本策略 `model_4750.pt` **一行权重不改**，仅在前端 IK 中把下肢/躯干 5 轴硬锁在 `0°`（纯 14 轴双臂 IK，`q_ref[:5] ≡ 0°`），在完全相同的 `kuavo-ros2` 官方 181.5 s 四段测试上闭环实测（`NoSlip=1`, `replay_max=0.0`, 全项 `PASS`）：
>      - **下肢 5 轴实际活动幅度骤降至 `[0.08°, 0.10°, 0.10°, 0.11°, 0.13°]`（动态段总幅 `0.52°`，全程 `0.94°`）**——比官方 `ArmOnly` MPC+WBC（动态 `9.16°` / 全程 `15.57°`）平稳 **16.6×–17.6×**，甚至比 `kuavo-develop` Ideal 仿真（`3.0°`）还平稳 **5.8×**！
>      - **上身躯干动态晃动降至 `X=1.65 mm / Y=0.40 mm / Z=0.02 mm`、倾角 `≤ 0.13°`**（对比 WBC `X=9.77 mm / Z=1.89 mm`、`pitch 0.56°`）。
>      - **末端精度丝毫不降反略升**：`HOLD RMS = 0.178 / 0.121 mm`（优于 WBC `0.394 / 0.395 mm` **2.2×–3.3×**）、`P2P end/超调 = 0.221 / 0.101 mm`（优于 WBC **8.0× / 50.6×**）、`COMBO 3D fit = 0.47 / 0.26 mm`（优于 WBC **3.3×–5.6×**）、`dynamic_all` 原始无时移位置 RMSE **`8.70 / 8.78 mm`**（优于 WBC `15.44 / 15.41 mm` **1.77×**）、固定姿态保持 RMSE **`0.091° / 0.070°`**（优于 WBC `1.598° / 1.590°` **17.5×–22.7×**）！
>    - 配套生成 4 联量化对比图 [torso_leg_motion_compare.png](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p5/torso_leg_motion_compare.png) 与 **1.0× 原速同视角对比 GIF** [official_ee_calm_torso_compare.gif](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_gifs/official_ee_calm_torso_compare.gif)（`2.87 MB`, `16.0 s @ 12 fps`）。

---

## 1. `kuavo-ros2` 原生 MPC 末端任务核查（严格只读）

在 `/home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test`（及只读对照 `/home/robot-zhao/leju/kuavo-develop`）中核查了全部原生末端验收 GIF、原始轨迹 `.npz`、渲染脚本与 C++ MPC 模式控制代码（两仓 `git status` 全程 100% 干净未改）。

### 1.1 已有原生 MPC 末端验收 GIF 与日志清单

| 产物 / 数据源 | 确切路径（只读） | 分辨率 / 帧数 / 时长 / 帧率 / 大小 | 相机与播放特征 |
| :--- | :--- | :--- | :--- |
| **`unit00__bare_flange` 官方 GIF** | [unit00__bare_flange_acceptance.gif](file:///home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test/outputs/ssot_12combo_acceptance/gifs/unit00__bare_flange_acceptance.gif) | `900×494`, `120` 帧, `9.60 s @ 12.5 fps`, `3.91 MB` | 从 181.5 s 按 4 阶段（20/26/40/34 帧）均匀抽帧；`distance=1.65 m` 近景缓速环绕上身与双臂（**小腿/踝关节被画幅裁掉**） |
| **`unit00__dexterous_hand_v2` Real-Parity GIF** | [unit00__dexterous_hand_v2_acceptance.gif](file:///home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test/outputs/ssot_develop_sync_2x3/real_parity/gifs/unit00__dexterous_hand_v2_acceptance.gif) | `900×494`, `120` 帧, `9.60 s @ 12.5 fps`, `4.11 MB` | 同上（Real-Parity `±40 mm`, `scene_friction.xml`, `develop 1683ddc9` 同步定版） |
| **`kuavo-develop` `handv2` 验收 GIF** | [gensong_handv2_acceptance.gif](file:///home/robot-zhao/leju/kuavo-develop/outputs/gensong_handv2_acceptance.gif) | `920×540`, `270` 帧, `21.60 s @ 12.5 fps`, `26.39 MB` | 左 3/4 全身 + 右正面双手特写；Ideal `±80 mm`（早期 `task_handv2.info` 标定模型） |
| **原生 GIF 渲染脚本** | [render_ssot_acceptance_gifs.py](file:///home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test/src/humanoid_controllers/scripts/render_ssot_acceptance_gifs.py) | `L211-346`: `_select_stage_indices(120)` + `dist=1.65, lookat=[0.22,0,1.02]` | 仅渲染 20 Hz 采样后的稀疏帧 + 侧边栏曲线 |
| **原生 20 Hz 验收原始轨迹** | `outputs/ssot_12combo_acceptance/unit00__bare_flange/traces.npz`、`outputs/ssot_develop_sync_2x3/real_parity/unit00__dexterous_hand_v2/traces.npz`、`kuavo-develop/.../benchmarks/gensong_handv2_unit00/{01_mujoco_sim,04_real_r18a}_*_traces.npz` | 各 `3,630` 帧（20 Hz, `181.5 s`），含 `joint_q (19)`、`cmd_l/r`、`ee_l/r`、`ee_l/r_rpy`、`stage` | 覆盖 Ideal `±80 mm`、Real-Parity `±40 mm`、**Unit-00 真机 R18a `±40 mm`** 全链路 |

### 1.2 `kuavo-ros2` MPC 控制模式与躯干/腿部约束源码机制对比

逐行核查 [MobileManipulatorReferenceManager.h](file:///home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test/src/humanoid_wheel_interface/include/humanoid_wheel_interface/reference_manager/MobileManipulatorReferenceManager.h#L53-L60)、[MobileManipulatorReferenceManager.cpp](file:///home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test/src/humanoid_wheel_interface/src/reference_manager/MobileManipulatorReferenceManager.cpp#L4365-L4507)、[TorsoTrackingBoxSoftCost.cpp](file:///home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test/src/humanoid_wheel_interface/src/cost/TorsoTrackingBoxSoftCost.cpp#L106-L160) 与 `task_run.info`（`L593-695`），4 种 MPC 模式的本质差异如下：

| 配置维度 | `kuavo-ros2` 原生末端验收 & GIF 1 (`official_ee`) | `kuavo-ros2` 搬箱任务 (`ArmEeOnly`) | GIF 2 (`P5 18 s`) | GIF 3 (`P6 20 s`) |
| :--- | :--- | :--- | :--- | :--- |
| **MPC 控制模式** | **`ArmOnly (mode=1)`**（`setEnableBaseTrack(false)`） | `ArmEeOnly (mode=4)` | **`BodyEeOnly (mode=5)`** | **`BaseArm (mode=3)`** |
| **下肢关节跟踪 `enableLegJointTrack`** | `false`（走 `setTorsoControl` 躯干盒 + `torsoTracking`） | `true`（`holdGensongTransportSupportTargets`，锁定准备态下肢角） | `false`（`reset_torso(True)` 显式清零旧锁存） | `false`（`reset_torso(True)` + 底盘速度耦合） |
| **`desiredFocusEe_`（是否放开躯干优先保末端）** | **`false`（默认值，未发布 `/mobile_manipulator_focus_ee`）** | 视阶段切换 | **显式发布 `focus_ee = True`** | **显式发布 `focus_ee = True`** |
| **`use_focus_z`（躯干 Z 向硬屏障）** | **`true`（`focus_z_barrier: mu=0.4, delta=0.001`）** | `true` | **显式发布 `focus_z = False`** | **显式发布 `focus_z = False`** |
| **`torsoBoxSoftCost` 实际生效屏障** | **`focus_barrier`**：位置 `mu=0.8, delta=0.001`（`±10 mm` 盒外极陡峭）；姿态 `mu=0.8, delta=0.001` | 依 `isFocusEe_` 切换 | **`unFocus_barrier`**：位置 `mu=0.3, delta=0.05`（**放软 50×！**）；姿态 `mu=0.3, delta=0.01`（**放软 10×！**） | **`unFocus_barrier`**：位置 `delta=0.05`（**放软 50×！**）；姿态 `delta=0.01`（**放软 10×！**） |
| **目标轨迹空间范围 & 姿态激励** | 甜点附近 `±40 mm`（RP）/`±80 mm`（Ideal）纯平移，**姿态全程锁定 `[0,0,0,1]`（0°）**，含大量 4–12 s 静置 | 搬箱分段轨迹 | **连续 18 s 6-DoF**：最大行程 `X 212 / Y 218 / Z 282 mm`、姿态 **`38.7°`**（`63.2°/s`），含 `-17 cm` 下蹲 + `+14 cm` 前伸 | **连续 20 s 移动 6-DoF**：行程 `X 130 / Y 210 / Z 198 mm`、姿态 **`32.1°`**（`69.5°/s`）+ `±0.60 m/s` 急刹反转（`1.5 m/s²`） |

> **关键源码发现**：在 [MobileManipulatorReferenceManager.h](file:///home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test/src/humanoid_wheel_interface/include/humanoid_wheel_interface/reference_manager/MobileManipulatorReferenceManager.h#L408) 中 `desiredFocusEe_` 默认为 **`false`**。因此 `kuavo-ros2` 官方末端验收（不发 `focus_ee` / `focus_z` 话题）天然运行在 **`focus_barrier (delta=0.001)` 刚性躯干盒**下——只要躯干偏离零位超过 `±10 mm`，MPC 的对数屏障代价会以 `50×` 陡峭梯度把躯干顶回盒内；而 P5/P6 为了让 MPC 能完成 `-17 cm / -9 cm` 全身下蹲，必须下发 `focus_ee=True, focus_z=False`，这把躯干盒屏障整体放软了 **50 倍**，直接导致 MPC 在高权重末端代价（`muWeights=[180, 420]`）驱动下把大量本该由双臂消化的动态波动全倾倒到了腿部 5 轴上！

---

## 2. 全场景“下肢 5 轴 + 上身躯干 + 双臂 + 末端精度”逐项量化对比

下表汇总全部 4 大场景的实测数据（为保证与 20 Hz 原生 `kuavo-ros2` 日志口径完全可比，峰值角速度/角加速度统一列出 **20 Hz 统一下采样口径**，括号内补充 500 Hz 原生瞬态峰值；躯干位移与倾角由 Unit-00 `waist_link` 相对 `base_link` 的精确 MuJoCo 正运动学算出）。

### 2.1 总表：原生 `kuavo-ros2` MPC 任务 vs GIF 1 / GIF 2 / GIF 3 vs 锁腿消融

| 场景与控制器 | 播放倍速 / 镜头距离 | 下肢 5 轴活动幅度 `[踝, 膝, 髋俯, 髋滚, 腰]` (deg) | 5 轴幅度和 (deg) | 腿峰值角速度 20Hz `(500Hz)` (rad/s) | 腿峰值角加速度 20Hz `(500Hz)` (rad/s²) | 躯干 `waist_link` 位移幅度 `[X, Y, Z]` (mm) | 躯干倾角幅度 `[Roll, Pitch, Yaw]` (deg) | 双臂峰值速度 20Hz (rad/s) | 末端动态/全程位置 RMSE L/R (mm) | 末端姿态 RMSE L/R (deg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`kuavo-dev` Ideal ±80mm** (`handv2` 原生, 动) | 1.0x~抽帧 / 远+近 | `[0.79, 1.58, 0.56, 0.03, 0.05]` | **`3.0`** | `0.13` | `0.9` | `[2.5, 0.1, 0.5]` | `[0.0, 0.4, 0.1]` | `3.02` | fit `4.82/4.90` · raw `25.4` | — |
| **`kuavo-ros2` Ideal ±80mm** (`bare_flange` 原生, 动) | 120 帧抽帧 / `1.65 m` | `[4.62, 10.09, 5.48, 0.12, 0.87]` | **`21.2`** | `0.68` | `4.8` | `[11.1, 0.4, 5.1]` | `[0.1, 0.2, 0.9]` | `2.08` | fit `2.09/2.11` · raw `28.9` | — |
| **`kuavo-ros2` RP ±40mm** (`handv2` 原生, 动 / 全) | 120 帧抽帧 / `1.65 m` | 动 `[2.31, 4.81, 2.58, 0.12, 0.26]`<br>全 `[4.20, 7.22, 2.78, 1.42, 0.39]` | 动 **`10.1`**<br>全 `16.0` | 动 `0.23`<br>全 `1.01` | 动 `1.6`<br>全 `10.5` | 动 `[9.7, 0.4, 2.1]`<br>全 `[9.7, 5.1, 2.3]` | 动 `[0.1, 0.6, 0.3]`<br>全 `[1.4, 3.5, 0.4]` | 动 `1.01`<br>全 `1.65` | fit `1.66/1.60` · raw `16.5` | — |
| **`kuavo-dev` 真机 R18a ±40mm** (实机, 动 / 全) | 真机无 GIF | 动 `[2.78, 6.07, 3.41, 0.14, 1.59]`<br>全 `[3.71, 7.77, 4.37, 0.16, 1.59]` | 动 **`14.0`**<br>全 `17.6` | 动 `0.30`<br>全 `0.68` | 动 `1.9`<br>全 `6.8` | 动 `[10.6, 0.5, 2.6]`<br>全 `[13.7, 0.6, 3.0]` | 动 `[0.2, 0.9, 1.6]`<br>全 `[0.2, 1.1, 1.6]` | 动 `1.08`<br>全 `1.34` | fit `3.78/3.80` · raw `25.0` | — |
| **GIF 1: 官方 `ArmOnly` MPC+WBC** (`official_ee`, 动 / 全) | 1.0–1.35x / `2.24 m` | 动 `[2.10, 4.44, 2.41, 0.04, 0.17]`<br>全 `[3.24, 6.83, 3.62, 1.48, 0.40]` | 动 **`9.16`**<br>全 `15.57` | 动 `0.21 (0.23)`<br>全 `0.21 (0.27)` | 动 `1.57 (2.8)`<br>全 `2.09 (15.2)` | 动 `[9.77, 0.13, 1.89]`<br>全 `[9.77, 5.32, 2.33]` | 动 `[0.04, 0.56, 0.17]`<br>全 `[1.48, 0.56, 0.40]` | `1.00` | fit `1.53/1.48` · **raw `15.44/15.41`** | **`1.598 / 1.590`** |
| **GIF 1: 全身 IK + 100 Hz RL** (`official_ee`, 动 / 全) | 1.0–1.35x / `2.24 m` | 动 `[0.49, 1.06, 0.30, 0.38, 3.15]`<br>全 `[0.52, 1.07, 0.30, 0.50, 3.15]` | 动 **`5.38`**<br>全 `5.54` | 动 `0.16 (0.20)`<br>全 `0.16 (0.20)` | 动 `0.62 (12.0)`<br>全 `1.05 (12.0)` | 动 `[16.88, 1.37, 0.11]`<br>全 `[16.88, 1.77, 0.11]` | 动 `[0.54, 1.47, 3.15]`<br>全 `[0.55, 1.47, 3.15]` | 动 `1.12`<br>全 `1.88` | fit `0.41/0.23` · **raw `8.88/8.96`** | **`0.076 / 0.082`** |
| **消融: 锁腿平稳 IK + 100 Hz RL** (`official_ee`, 动 / 全) | **1.0x 原速** / `2.24 m` | 动 **`[0.08, 0.10, 0.10, 0.11, 0.13]`**<br>全 **`[0.14, 0.20, 0.29, 0.13, 0.18]`** | 动 **`0.52`**<br>全 **`0.94`** | 动 **`0.009 (0.044)`**<br>全 `0.035 (0.083)` | 动 **`0.15 (4.5)`**<br>全 `0.68 (8.4)` | 动 **`[1.65, 0.40, 0.02]`**<br>全 `[3.64, 0.44, 0.05]` | 动 **`[0.11, 0.09, 0.13]`**<br>全 `[0.13, 0.34, 0.18]` | 动 `1.27`<br>全 `1.89` | fit **`0.47/0.26`** · **raw `8.70/8.78`** | **`0.091 / 0.070`** |
| **GIF 2: P5 调优 MPC+WBC** (`BodyEeOnly` 模式 5) | 1.0x / `2.24 m` | **`[22.26, 48.43, 28.82, 18.16, 22.33]`** | **`140.0`** | `1.22 (1.23)` | `9.8 (55.5)` | **`[153.8, 64.9, 79.2]`** | **`[17.7, 14.2, 22.1]`** | `1.28` | **`5.39 / 5.28`** | **`2.161 / 1.482`** |
| **GIF 2: P5 IK + 100 Hz RL** (18 s 全身 6-DoF) | 1.0x / `2.24 m` | `[12.45, 33.18, 7.66, 7.82, 18.21]` | **`79.3`** | `1.01 (1.03)` | `5.8 (40.4)` | `[122.3, 28.0, 43.4]` | `[8.5, 16.8, 18.2]` | `2.42` | **`1.23 / 1.23`** | **`0.218 / 0.191`** |
| **GIF 3: P6 移动 MPC+WBC** (`BaseArm` 模式 3) | 1.15x / `2.75 m` 跟随 | **`[21.55, 42.04, 30.21, 17.59, 18.89]`** | **`130.3`** | `0.88 (0.89)` | `3.7 (57.1)` | **`[161.0, 62.8, 63.1]`** | **`[18.2, 30.3, 18.9]`** | `0.83` | 局部 **`7.92 / 8.11`** | **`1.47 / 1.70`** |
| **GIF 3: P6 移动 100 Hz RL** (`路由 11A model_3999`) | 1.15x / `2.75 m` 跟随 | `[9.94, 24.04, 8.18, 5.27, 15.27]` | **`62.7`** | `1.32 (1.48)` | `10.5 (55.1)` | `[71.9, 18.9, 21.7]` | `[5.5, 9.4, 15.3]` | `2.13` | 局部 **`0.91 / 0.91`** | **`0.12 / 0.12`** |

*(注：P5 原未调优默认 `wbc.npz` 躯干运动更剧烈——下肢 5 轴幅度 `[24.26°, 42.63°, 37.09°, 19.18°, 30.55°]`、总幅 `153.7°`、躯干 Pitch 倾角高达 `48.7°`；GIF 2 展示的已是套用官方调优 `task_run.info` 后的 `wbc_tuned_p5/wbc.npz`。)*

### 2.2 P5 18 s 与 P6 20 s 逐窗口拆解：清晰区分“任务所需下蹲”与“多余泵腿”

| 基准与窗口 | 轨迹是否要求大幅下蹲？ | MPC+WBC 下肢 5 轴幅度和 (deg) | IK+RL 下肢 5 轴幅度和 (deg) | **WBC / RL 腿幅比** | WBC 躯干 Z 起伏 (mm) | RL 躯干 Z 起伏 (mm) | **WBC 躯干 R/P/Y (deg)** | **RL 躯干 R/P/Y (deg)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P5 static_pose` (0–3 s) | 否（仅偏置静置） | `20.0°`（膝 `7.0°`） | **`6.0°`**（膝 `1.4°`） | **3.3×** | `2.3` | **`0.2`** | `3.5 / 4.4 / 3.3` | **`0.8 / 1.3 / 3.6`** |
| `P5 single_arm` (3–7 s) | **否（仅左臂 ±75mm）** | **`51.1°`**（膝 `17.2°`, 滚 `10.2°`） | **`13.6°`**（膝 `2.5°`, 踝 `0.1°`） | **3.8×** | **`16.9`** | **`1.3`** | **`10.2 / 7.6 / 6.3`** | **`3.3 / 2.8 / 7.0`** |
| `P5 dual_wholebody` (7–13 s) | **是（刻意 `-17cm` 下蹲+转腰）** | `117.2°`（膝 `38.5°`, 髋俯 `24.6°`） | **`79.3°`**（膝 `33.2°`, 髋俯 `7.7°`） | **1.5×** | `73.1` | **`43.4`** | `17.7 / 8.1 / 22.1` | `8.5 / 14.7 / 18.2` |
| **`P5 heldout_dynamic` (13–18 s)** | **否（高频 6-DoF，无下蹲）** | **`89.7°`**（膝 `33.5°`, 踝 `17.3°`） | **`13.8°`**（膝 `2.7°`, 踝 `1.3°`） | **6.5×** | **`48.1`** | **`0.9`**（**低 53×**） | **`11.5 / 14.2 / 8.5`** | **`2.3 / 4.9 / 6.2`** |
| `P6 base_still` (0–4 s) | **否（底盘静止单臂弧）** | **`49.2°`**（膝 `15.6°`） | **`8.9°`**（膝 `1.9°`, 踝 `0.05°`） | **5.5×** | **`14.0`** | **`0.6`**（**低 23×**） | **`8.7 / 11.3 / 4.3`** | **`2.0 / 1.9 / 4.5`** |
| `P6 straight_braking` (4–9 s) | 是（`-9cm` 下蹲 + 急刹反转） | `66.7°`（膝 `24.5°`） | **`35.1°`**（膝 `18.0°`） | **1.9×** | `43.0` | **`14.7`** | `10.6 / 27.3 / 5.5` | **`2.8 / 9.3 / 4.8`** |
| **`P6 yaw_turn` (9–14 s)** | **否（小幅摇摆 + 转向）** | **`89.3°`**（膝 `28.7°`, 滚 `15.1°`） | **`28.7°`**（膝 `7.4°`, 踝 `1.2°`） | **3.1×** | **`42.4`** | **`3.7`**（**低 11×**） | **`15.3 / 17.2 / 18.9`** | **`5.0 / 6.5 / 13.8`** |
| `P6 mobile_heldout` (14–20 s) | 中等（S 弯 + 中幅下探） | `97.3°`（膝 `36.4°`, 髋俯 `23.0°`） | **`55.0°`**（膝 `24.0°`, 髋俯 `7.7°`） | **1.8×** | `56.8` | **`21.7`** | `12.2 / 25.2 / 8.3` | **`3.7 / 7.7 / 10.2`** |

---

## 3. 视觉上“上身与腿部剧烈运动”的 4 层精确归因（客观不回避）

![Torso and 5-Axis Leg Motion Comparison](torso_leg_motion_compare.png)

结合上表与四联对比图 [torso_leg_motion_compare.png](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_p5/torso_leg_motion_compare.png)，用户在看完 3 组对比 GIF 后产生“上身与腿部运动远比 `kuavo-ros2` MPC 任务剧烈”的观感，由以下 4 项可量化机制共同造成：

1. **机制一（GIF 2 & GIF 3 最显著）：MPC 模式切到 `BodyEeOnly / BaseArm` 并放软躯干盒屏障 50×，引发 WBC 剧烈多余泵腿**
   - 在 `kuavo-ros2` 原生末端测试中，`ArmOnly (mode=1)` 保持默认 `desiredFocusEe_=false, use_focus_z=true`，躯干被锁死在 `±10 mm / delta=0.001` 刚性盒内；因此在 `±40 mm` Real-Parity 下，MPC 膝关节仅动 `4.44°–4.81°`，躯干 Z 起伏仅 `1.9–2.1 mm`。
   - 而在 GIF 2（P5）与 GIF 3（P6）中，为了完成全身下蹲，`capture_wbc.py` / `capture_wbc_p6.py` 切入 `BodyEeOnly (mode=5)` / `BaseArm (mode=3)` 并下发 `focus_ee=True, focus_z=False, reset_torso(True)`，将 `torsoBoxSoftCost` 切至 `unFocus_barrier (delta=0.05)`（刚度降为原来的 **1/50**）。
   - 结果是：**即便在完全不需要下蹲的窗口，调优后的 MPC+WBC 也在大幅甩腿弯腰**——在 `P5 heldout_dynamic` 中 WBC 膝关节剧烈摆动 `33.5°`、躯干上下起伏 `48.1 mm`（而同轨迹 IK+RL 膝仅动 `2.7°`、躯干 Z 仅 `0.9 mm`）；在 `P5 single_arm` 中仅左臂动 `±75 mm`，WBC 却把膝弯了 `17.2°`、髋滚歪了 `10.2°`（IK+RL 膝仅 `2.5°`）；在 `P6 yaw_turn` 中 WBC 躯干上下起伏 `42.4 mm`、滚/俯仰晃 `15.3° / 17.2°`（IK+RL 仅 `3.7 mm`、`5.0° / 6.5°`）。因此在 GIF 2 和 GIF 3 里，**反而是左侧/中间的 MPC+WBC 躯干与腿部摇晃最剧烈（幅度是同轨迹 IK+RL 的 2×–6.5×）！**

2. **机制二（GIF 2 & GIF 3 任务本质差异）：P5/P6 轨迹本身远超 `kuavo-ros2` 官方固定姿态平移工况**
   - `kuavo-ros2` 官方四段验收在甜点做 `±40 mm`（RP）/`±80 mm`（Ideal）纯平移，**姿态变化量 = `0.0°`**，且 181.5 s 中超过 65% 是静置或 4–12 s 慢速 settle；
   - P5 18 s 轨迹全程无停顿，位置跨度达 `282 mm`、姿态跨度达 `38.7°`（峰值角速 `63.2°/s`），其中 `dual_wholebody` 刻意叠加了 `-17 cm` 双臂整体下蹲 + `+14 cm` 前伸 + `±14°` 转腰，物理上超出了双臂单独可达范围，**必然驱动两方（包括 IK+RL）都下蹲 `33°` 膝、转腰 `18°`**。P6 20 s 同理加入了 `-9 cm` 下蹲与 `1.5 m/s²` 急刹反转。把 P5/P6 的全身 6-DoF GIF 与 `kuavo-ros2` 的固定姿态平移 GIF 直接对比，本身就存在量级不同的任务激励。

3. **机制三（GIF 1 细节与 IK 零空间 / 瞬态速度，不回避问题）**：
   - **GIF 1 中全身 IK+RL 的 `waist` 转动与微前倾**：在完全相同的 `official_ee` 181.5 s 轨迹上，虽然全身 IK+RL 的下肢 5 轴总幅（动态 `5.38°`）已比 `ArmOnly` WBC（`9.16°`）小 `41%`，且踝/膝/髋俯仰分别仅 `0.49° / 1.06° / 0.30°`（比 WBC `2.10° / 4.44° / 2.41°` 小 **4×–8×**），但因为 `Unit00WholeBodyIK` 的默认全身零空间权重（`w_waist=3.0`）允许腰部顺应横向目标，在 `SINE-Y` 段出现了 **`3.15°` 的周期性左右扭腰**（WBC 仅 `0.17°`），且未加绝对躯干俯仰硬约束导致 `Torso X` 晃动 `16.9 mm` / `pitch 1.47°`（WBC 靠 `torsoTracking` 压在 `9.77 mm / 0.56°`）——在全身正面 3/4 视角下，这个 `3.15°` 扭腰和 `1.5°` 俯仰微晃是肉眼可见的！
   - **P5/P6 起身段 IK+RL 的更高瞬时峰值角速度**：在 `P5 dual_wholebody`（`t=11.11 s`）与 `P6 straight_braking`（`t=8.38 s`）从下蹲快速回直时，因 IK+RL 紧跟指令无幅值衰减，且 `arm_max_reach_m = 0.615 m` 臂长保护在起身窗口迅速退出，膝关节出现 `1.03 / 1.48 rad/s` 的短时峰值速度（高于 WBC 的 `0.67 / 0.89 rad/s`），双臂峰值速度也达到 `2.42 / 2.13 rad/s`（高于 WBC `1.28 / 0.83 rad/s`），让 RL 在高动态窗口视觉上显得更“凌厉敏捷”。

4. **机制四（渲染配速与镜头取景差异）**：
   - `kuavo-ros2` 原生 `unit00__bare_flange_acceptance.gif` 将 181.5 s 稀疏抽帧为 120 帧（`9.6 s @ 12.5 fps`），且采用 **`distance=1.65 m` 近景镜头聚焦上身与双手**，小腿与踝部根本不在画面里；
   - 我们的 GIF 1（`official_ee_wbc_vs_rl.gif`）为了在 21.6 s 内完整展示 4 个阶段，跳过了所有长停顿并将 `SINE / COMBO` **加速至 `1.30×–1.35×`**（把 0.75 Hz 正弦加快到 ~1.0 Hz），同时把镜头拉远到 **`distance=2.24 m`** 露出从底盘到头顶的全貌，进一步强化了上身与双腿的运动视觉冲击。

---

## 4. 直接消融实测：“锁腿平稳上身（类 `ArmOnly`）”IK + 100 Hz RL vs 官方 `ArmOnly` MPC + WBC

为了正面回应用户的核心诉求——**“如果 IK + 100 Hz RL 也像 `kuavo-ros2` `ArmOnly` 那样把上身和腿部稳住，真实效果到底如何？”**——我们在**完全不重训策略**（沿用零样本 `model_4750.pt`）的前提下，仅将前端 `Unit00WholeBodyIK` 的下肢/躯干 5 轴锁定在 `0°`（`q_lo[:5] = q_hi[:5] = 0.0`，纯 14 轴双臂 IK），在**完全相同的 181.5 s `kuavo-ros2` 官方四段 Real-Parity `±40 mm` 20 Hz 无前瞻测试流**上完成了闭环实测（脚本 [audit_torso_leg_motion.py](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/scripts/gensong_unit00_bare_flange/p5_cartesian/audit_torso_leg_motion.py)，产物归档于 `docs/benchmarks/unit00_p5/official_ee/ik_rl_locked_leg_official.npz`，原生 MuJoCo 重放误差 **`replay_max = 0.00e+00`**，IK 100% 收敛且最大求解残差 `0.000003 mm / 0.000001°`）。

### 4.1 三方同台实测总表（181.5 s 官方四段 Real-Parity `±40 mm / 0.75 Hz`, `NoSlip=1`）

| 评估维度与指标（L / R） | 官方调优 MPC + WBC (`ArmOnly` 模式 1) | 全身 IK + 100 Hz RL（默认零空间） | **锁腿平稳 IK + 100 Hz RL（类 `ArmOnly` 消融）** | **锁腿 RL 相对官方 WBC** |
| :--- | :---: | :---: | :---: | :---: |
| **原生重放校验 `replay_max` / 验收总评** | `0.00e+00` / **PASS** | `0.00e+00` / **PASS** | **`0.00e+00` / PASS** | 100% 物理保真 |
| **动态段 5 轴幅度 `[踝,膝,髋俯,髋滚,腰]` (deg)** | `[2.10, 4.44, 2.41, 0.04, 0.17]` | `[0.49, 1.06, 0.30, 0.38, 3.15]` | **`[0.08, 0.10, 0.10, 0.11, 0.13]`** | **膝低 44×，踝低 26×** |
| **下肢 5 轴总幅（动态段 / 全程 181.5 s）** | `9.16° / 15.57°` | `5.38° / 5.54°` | **`0.52° / 0.94°`** | **17.6× / 16.6× 更稳** |
| **动态段腿部峰值角速度 20Hz / RMS 速度 (rad/s)** | `0.214 / 0.077` | `0.156 / 0.048` | **`0.009 / 0.009`** | **23.8× / 8.6× 更稳** |
| **动态段躯干位移 `[X, Y, Z]` (mm)** | `[9.77, 0.13, 1.89]` | `[16.88, 1.37, 0.11]` | **`[1.65, 0.40, 0.02]`** | **X 低 5.9×，Z 低 94.5×** |
| **动态段躯干倾角 `[Roll, Pitch, Yaw]` (deg)** | `[0.04, 0.56, 0.17]` | `[0.54, 1.47, 3.15]` | **`[0.11, 0.09, 0.13]`** | **俯仰低 6.2×，全轴 ≤0.13°** |
| **口径 A · `HOLD` 10 s `abs_RMS` / `drift` (mm)** | `0.394/0.395` · `0.243/0.170` | `0.220/0.133` · `0.008/0.015` | **`0.178/0.121` · `0.008/0.012`** | **RMS 低 2.2×–3.3×** |
| **口径 A · `P2P` `max_end` / `overshoot` / `settle`** | `1.772 mm / 5.110 mm / 0.15 s` | `0.212 mm / 0.096 mm / 0.15 s` | **`0.221 mm / 0.101 mm / 0.15 s`** | **终差低 8.0×，超调低 50.6×** |
| **口径 A · `SINE-z/x/y` `rmse_fit` (L/R, mm)** | `0.74/0.73` · `0.99/0.96` · `0.63/0.66` | `0.31/0.13` · `0.10/0.10` · `0.15/0.12` | **`0.53/0.11` · `0.17/0.30` · `0.10/0.10`** | **1.4×–6.6× 更准（零衰减 70ms）** |
| **口径 A · `COMBO 3D` `fit` / `raw_3D` (mm)** | `1.53/1.48` · `14.79/14.78` | `0.41/0.23` · `8.12/8.25` | **`0.47/0.26` · `7.94/8.12`** | **fit 低 3.3×–5.6×，raw 低 1.8×** |
| **口径 B · `dynamic_all` 原始位置 RMSE (mm)** | `15.444 / 15.414` | `8.879 / 8.955` | **`8.699 / 8.777`** | **1.77× / 1.76× 更低** |
| **口径 B · `dynamic_all` 固定姿态漂移 RMSE (deg)** | `1.598 / 1.590` | `0.076 / 0.082` | **`0.091 / 0.070`** | **17.5× / 22.7× 更低** |

> **工程启示**：在末端工作空间仅需双臂即可覆盖的典型工位操作中（如 `kuavo-ros2` 官方 `±40 mm` 末端作业、轻载抓取与装配），**只需在前端 IK 按任务模式一键锁定下肢/躯干 5 轴（类似 MPC 的 `ArmOnly` 模式），同一份零样本 100 Hz RL 策略即可实现“雕像级平稳上身（5 轴总动 < 0.52°、躯干 Z 起伏 0.02 mm）”+“全面领先官方 `ArmOnly` MPC+WBC 的双法兰精度”**；而在需要大幅下蹲/前伸/移动底盘的全身大空间任务（如 P5/P6）中，再解锁全身 IK 零空间即可自然协同 19 轴（且仍比 `BodyEeOnly`/`BaseArm` MPC+WBC 的多余躯干晃动低 2×–6.5×）。

### 4.2 新增 1.0× 实速同视角平稳上身对比 GIF

为了消除此前 GIF 1 的 `1.30×–1.35×` 加速观感，我们额外渲染了严格 **1.0× 原速、同全身视角（`distance=2.24 m`）** 的对照 GIF：
- **GIF 路径**：[official_ee_calm_torso_compare.gif](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_gifs/official_ee_calm_torso_compare.gif)（`1000×556`, `192` 帧, `12.0 fps`, `16.0 s`, **`2.87 MB < 7.5 MB`**）
- **关键帧预览**：[official_ee_calm_torso_compare_keyframe.png](file:///home/robot-zhao/orca/workspaces/gensong_mjlab/feature-gensong-handv2-mimic/docs/benchmarks/unit00_gifs/official_ee_calm_torso_compare_keyframe.png)
- **内容与实时 HUD**：左屏为**官方 `ArmOnly` MPC+WBC**，右屏为**锁腿平稳 IK + 100 Hz RL**，覆盖 `HOLD / P2P / SINE-Z / SINE-Y / COMBO` 全程 1.0× 实速；底部实时并列显示**双臂平均位置误差**与**实时下肢 5 轴最大偏角（`max |q_leg - q_hold|`）**，一眼看清在 `SINE-Z`（`t=108.5 s`）中左屏 WBC 腿偏 `1.50°` / 末端误差 `21.1 mm` 时，右屏锁腿 RL 腿偏仅 `0.05°`、末端误差仅 `12.3 mm`（姿态 `0.16°` vs WBC `0.95°`）。

---

## 5. 完整可复现命令

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD:scripts/gensong_unit00_bare_flange/p5_cartesian"
P="$HOME/work/gensong_mjlab/.venv/bin/python"

# 运行锁腿平稳上身消融 + 生成 4 联对比图 + 渲染 1.0x 原速对比 GIF（严格只读 kuavo-ros2 / kuavo-develop）
"$P" -u scripts/gensong_unit00_bare_flange/p5_cartesian/audit_torso_leg_motion.py --run-ablation
```
