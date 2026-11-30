# Gensong 2W 花样滑冰与全身模仿强化学习（Video → GMR → Sim2Real RL → Web WASM）

> **分支**：`feature/gensong-2w-skate-imitation`  
> **在线网页端仿真（GitHub Pages）**：[`https://daydayup202.github.io/gensong_mjlab/?mode=skate`](https://daydayup202.github.io/gensong_mjlab/?mode=skate)（顶部可一键切换 **Omni 全地形** 与 **2W 滑冰模仿**）  
> **已发布统一多动作权重**：[`releases/gensong_skate_2w_multi_v1/`](releases/gensong_skate_2w_multi_v1/)（单一无特权 Sim2Real 策略，6 个花滑与舞蹈曲目闭环完成率全部 **100.0%**，且在浏览器 WASM 中 50 Hz 实时运行）

本项目为轮足人形机器人 **Gensong（2W 双轮模式）** 构建了从**单目花样滑冰视频 / 动捕 BVH** 到 **GMR 运动重定向**、**单动作与多动作统一 Sim2Real 强化学习模仿**，再到 **浏览器 MuJoCo WASM + ONNX Runtime Web 实时仿真部署**的完整闭环工具链。

---

## 1. 环境准备与单元测试

### 1.1 RL 训练与 Web 导出环境（`mjlab`）
- **系统与硬件**：Ubuntu 22.04 / 24.04（原生 Linux 或 WSL2），NVIDIA GPU（RTX 4060 Ti 16 GB 实测 `num_envs=2048` 训练顺畅）
- **安装与校验**：
```bash
git checkout feature/gensong-2w-skate-imitation
uv sync
.venv/bin/pytest -q tests/test_gensong_skate_tracking_task.py
```

### 1.2 视频抽帧与 GMR 重定向环境（独立 venv）
视频姿态提取与 GMR IK 求解使用独立的 Python 环境（避免与 `mjlab` 的依赖冲突）：
- 解释器：`~/motion_pipeline/gmr_venv/bin/python`（含 `mediapipe`、`opencv-python`、`mujoco`、`daqp` 及 GMR 源码）
- MediaPipe 姿态模型权重（免登录、无 SMPL 协议限制）：`~/motion_pipeline/models/pose_landmarker_heavy.task`

---

## 2. 目录结构导航

| 路径 | 职责说明 |
| :--- | :--- |
| `scripts/gmr/video_to_gensong_2w.py` | **单目视频 → MediaPipe Heavy 3D → GMR 2W 重定向**（输出 `.pkl` + 对比 `.mp4`/关键帧图） |
| `scripts/gmr/retarget_bvh_to_gensong_2w.py` | LAFAN1 BVH 动捕 → GMR 2W 重定向，提供 `map_ik_qpos_to_full_gs`（贴地与轮速积分） |
| `scripts/gmr/build_gs_2w_ik_xml.py` | 从规范 `gs.xml` 生成 2W 锁轮 IK XML（`scripts/gmr/assets/gs_2w_ik.xml`） |
| `scripts/gmr/configs/video3d_to_gensong_2w.json` | 视频 3D 骨骼 → Gensong 2W 的两阶段 GMR IK 权重配置 |
| `src/mjlab/scripts/gensong_retarget_to_npz.py` | 将 GMR `.pkl` 平滑、重采样至 50 Hz、逐帧贴地并执行 FK，生成 `mjlab` 训练 `.npz` |
| `src/mjlab/tasks/gensong_skate_tracking/` | 4 个滑冰/动作模仿任务注册、`WheeledMotionCommand`（多片段隔离+自适应失败分桶）、奖励与终止条件 |
| `scripts/gmr/eval_rl_policy.py` | 单动作 RL 策略闭环评测与三联对比视频渲染（原视频 \| 参考动作 \| RL 闭环物理） |
| `scripts/gmr/eval_multi_policy.py` | 多动作统一 RL 策略批量评测（4 Seen + 1 Zero-Shot Unseen）与拼接展示图生成 |
| `scripts/gmr/build_skate_web_assets.py` | 导出单文件 `policy_skate_multi.onnx`、`scene_skate.xml`、二进制动作曲目 `.bin` 并执行 1:1 闭环自检 |
| `web/js/skate_controller.js` | 浏览器端 1:1 复刻 492D 观测流水线与 23D 混合动作的 MuJoCo WASM 控制器 |
| `releases/gensong_skate_2w_multi_v1/` | 归档的统一多动作 Sim2Real ONNX 策略与 `deploy_spec.yaml` |

---

## 3. 数据制备流水线：视频 / BVH → GMR `.pkl` → RL `.npz`

### 3.1 路径 A：任意单目视频 → GMR 2W 重定向（`.pkl`）
[video_to_gensong_2w.py](scripts/gmr/video_to_gensong_2w.py) 的核心处理步骤：
1. **按帧率抽帧 + 3D 姿态估计**：OpenCV 按 `--start-sec / --duration-sec / --target-fps` 抽帧，经 MediaPipe `PoseLandmarker`（`RunningMode.VIDEO`）提取 33 点世界坐标与 2D 图像坐标；
2. **坐标对齐与平滑**：将 MediaPipe 世界系映射到 GMR Z-up（`[x, z, -y]`），用 Savitzky-Golay 滤波去抖，并将人体身高统一归一化至 `1.70 m`；
3. **滑行根轨迹与 2W 双轮物理约束**：结合 2D 髋部横向位移与表观尺度变化恢复平滑水平滑行轨迹 `(root_x, root_y)`，通过 `--max-foot-lift`（默认 `0.04 m`）压缩不可平衡的单脚过高抬腿，通过 `--min-foot-sep`（默认 `0.24 m`）防止交叉旋转时双轮穿模；
4. **构建 24 根 GMR 标准骨骼字典**：逐帧计算与 `bvh_lafan1` 兼容的骨骼位置与 `wxyz` 四元数；
5. **GMR 两阶段 IK + 轮速积分**：使用锁轮模型 `gs_2w_ik.xml` 和 `daqp` 求解 21-DoF IK，再映射回完整 27-DoF `gs.xml`、将主轮底对齐 `z = 0`，并按前进速度 `v_fwd / 0.107` 积分生成 `wheel_1` 滚动角速度。

```bash
LD_LIBRARY_PATH=~/motion_pipeline/local_libs/usr/lib/x86_64-linux-gnu \
~/motion_pipeline/gmr_venv/bin/python scripts/gmr/video_to_gensong_2w.py \
  --video /path/to/figure_skating.mp4 \
  --out-pkl motions/retargeted/my_skate_2w.pkl \
  --out-mp4 motions/renders/my_skate_2w_gmr.mp4 \
  --out-sheet motions/renders/my_skate_2w_gmr.png \
  --start-sec 0.0 \
  --duration-sec 6.8 \
  --target-fps 30.0 \
  --glide-scale 0.6 \
  --max-foot-lift 0.04 \
  --min-foot-sep 0.24
```

### 3.2 路径 B：LAFAN1 BVH 动捕 → GMR 2W 重定向（`.pkl`）
```bash
~/motion_pipeline/gmr_venv/bin/python scripts/gmr/build_gs_2w_ik_xml.py

~/motion_pipeline/gmr_venv/bin/python scripts/gmr/retarget_bvh_to_gensong_2w.py \
  --bvh motions/lafan1/dance2_subject4.bvh \
  --out motions/retargeted/simple_dance_2w.pkl \
  --start-frame 5880 --num-frames 180
```

### 3.3 GMR `.pkl` → 50 Hz `mjlab` 强化学习数据（`.npz`）
将 `.pkl` 进行可选时间缩放、角度解卷绕 + 高斯低通滤波、四元数 SLERP 重采样至 50 Hz、软限位裁剪、`joint_*_leg_5 = 0.0` 锁定、逐帧轮底贴地与 MuJoCo 正运动学速度计算：
```bash
.venv/bin/python src/mjlab/scripts/gensong_retarget_to_npz.py \
  --input-file motions/retargeted/my_skate_2w.pkl \
  --output-file motions/npz/my_skate_2w.npz \
  --output-fps 50.0 \
  --time-scale 0.75 \
  --smooth-sigma 2.0
```

---

## 4. 强化学习任务设计与架构

### 4.1 已注册的 4 个任务
| 任务 ID | 状态估计 | 网络结构 | 适用场景 |
| :--- | :---: | :---: | :--- |
| `Mjlab-Tracking-Skate-Gensong-2W` | 含 `anchor_pos` + `lin_vel` | `(512, 256, 128)` | 单片段快速验证可行性（Stage 1） |
| `Mjlab-Tracking-Skate-Gensong-2W-NoStateEst` | **无特权**（4 帧历史 492D） | `(512, 256, 128)` | 单片段 Sim2Real 部署（Stage 2） |
| `Mjlab-Tracking-Skate-Gensong-2W-Multi` | 含 `anchor_pos` + `lin_vel` | `(512, 512, 256)` | 多片段快速预研 |
| `Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst` | **无特权**（4 帧历史 492D） | `(512, 512, 256)` | **推荐主力：单策略统一模仿多曲目（Sim2Real + Web）** |

### 4.2 Sim2Real 观测与混合动作空间（`NoStateEst`）
- **控制频率**：50 Hz（`dt = 0.005 s`，`decimation = 4`）
- **Actor 输入（492 维 = 4 帧 term-major 历史 × 单帧 123 维，无任何特权真值）**：
  - `command`（`4 × 44 = 176D`）：参考帧 21 维非轮关节位置 + 23 维关节/驱动轮速度
  - `motion_anchor_ori_b`（`4 × 6 = 24D`）：参考躯干朝向在当前躯干系下的旋转矩阵前两列
  - `proj_gravity`（`4 × 3 = 12D`）+ `base_ang_vel * 0.25`（`4 × 3 = 12D`）
  - `joint_pos_rel`（`4 × 21 = 84D`）+ `joint_vel_rel * 0.05`（`4 × 23 = 92D`）+ `last_action`（`4 × 23 = 92D`）
- **Critic 输入（264 维）**：额外包含 15 个追踪刚体的局部位置/朝向、`motion_anchor_pos_b` 与 `base_lin_vel`。
- **混合动作空间（23 维）**：21 维关节位置残差（基于 `DEFAULT_Q_2W` 与关节专属缩放）+ 2 维 `joint_*_wheel_1` 速度指令（`scale = 10.0`，限幅 `±45.0 rad/s`）；`joint_*_leg_5` 刚性锁定为 `0.0 rad` 且关闭 `wheel_2` 碰撞。
- **多片段采样隔离与域随机化**：`MultiMotionLoader` 严格隔离不同曲目边界，每片段独立划分 1 秒失败感知采样桶并保留 `adaptive_uniform_ratio = 0.25` 等权保底；训练期开启随机推力脉冲（每 2–4 秒）、驱动轮摩擦随机化 `[0.5, 1.4]`、躯干 CoM 偏移与观测噪声。

---

## 5. 训练与评估复现命令

### 5.1 单曲目训练（Stage 1 / Stage 2 Sim2Real）
```bash
# Stage 1（含状态估计，快速验证）
.venv/bin/python -m mjlab.scripts.train Mjlab-Tracking-Skate-Gensong-2W \
  --env.commands.motion.motion-file motions/npz/nina_skate_2w_v3.npz \
  --env.scene.num-envs 2048 \
  --agent.max-iterations 1000 \
  --agent.run-name nina_skate_2w_v3

# Stage 2（无状态估计 Sim2Real）
.venv/bin/python -m mjlab.scripts.train Mjlab-Tracking-Skate-Gensong-2W-NoStateEst \
  --env.commands.motion.motion-file motions/npz/nina_skate_2w_v3.npz \
  --env.scene.num-envs 2048 \
  --agent.max-iterations 1200 \
  --agent.run-name nina_skate_2w_sim2real
```

### 5.2 统一多曲目 Sim2Real 策略训练（推荐）
将所有 `.npz` 路径写入 JSON 清单（如 `motions/npz/multi_skate_dance_cxk_v3.json`），直接传给 `--env.commands.motion.motion-file`：
```bash
.venv/bin/python -m mjlab.scripts.train Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst \
  --env.commands.motion.motion-file motions/npz/multi_skate_dance_cxk_v3.json \
  --env.scene.num-envs 2048 \
  --agent.max-iterations 1600 \
  --agent.save-interval 200 \
  --agent.run-name multi_skate_dance_cxk_v3
```
> 若已有先前多动作权重，可通过 `--agent.resume True --agent.load-run <PREV_RUN> --agent.load-checkpoint model_XXXX.pt` 热启动增量加入新曲目，通常 600–800 轮即可全部收敛至 100%。

### 5.3 闭环评估与对比视频渲染
```bash
# 统一多动作策略 6 曲目批量评估
.venv/bin/python scripts/gmr/eval_multi_policy.py \
  --task Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst \
  --checkpoint logs/rsl_rl/gensong_2w_skate_multi/<RUN_DIR>/model_2199.pt \
  --out-dir motions/renders/multi_eval_v3

# 单动作策略 3 联对比视频渲染
.venv/bin/python scripts/gmr/eval_rl_policy.py \
  --task Mjlab-Tracking-Skate-Gensong-2W-NoStateEst \
  --checkpoint logs/rsl_rl/gensong_2w_skate_tracking/<RUN_DIR>/model_1199.pt \
  --motion-file motions/npz/nina_skate_2w_v3.npz \
  --gmr-video motions/renders/nina_skate_2w_v3_gmr.mp4 \
  --out-mp4 motions/renders/nina_eval_3panel.mp4 \
  --out-sheet motions/renders/nina_eval_3panel.png
```

### 5.4 实测基准结果

#### 统一 6 曲目 Sim2Real 策略（`Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst`，`multi_skate_dance_cxk_v3/model_2199.pt`）
| 曲目 | 来源 | `mjlab` 闭环完成率 | 刚体平均位置误差 | 躯干朝向误差 | 网页导出 ONNX 独立验证 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nina 2025 花滑** (`nina_skate_2w_v3`) | 单目视频 | **100.0%** (212/212) | 11.61 cm | 8.02° | **100.0%** (7.86°) |
| **谢尔巴科娃冰演** (`shcherbakova_skate_2w`) | 单目视频 | **100.0%** (283/283) | 9.99 cm | 6.73° | **100.0%** (6.23°) |
| **Jason Brown 短节目** (`jason_brown_skate_2w`) | 单目视频 | **100.0%** (211/211) | 10.21 cm | 9.14° | **100.0%** (9.50°) |
| **冰上节奏舞 Dance2** (`dance2_2w_clean`) | LAFAN1 BVH | **100.0%** (398/398) | 4.24 cm | 2.98° | **100.0%** (3.09°) |
| **活力律动舞** (`simple_dance_2w`) | LAFAN1 BVH | **100.0%** (397/397) | 10.84 cm | 6.76° | **100.0%** (6.53°) |
| **蔡徐坤·鸡你太美** (`cxk_jinitaimei_2w`) | 1080p 视频 | **100.0%** (451/451) | 8.82 cm | 6.55° | **100.0%** (6.97°) |

> 单曲目独立 Sim2Real 策略参考：`nina_skate_2w_sim2real` 达到 **100.0%** / 6.23 cm / 3.56°；`shcherbakova_skate_2w` **100.0%** / 7.38 cm；`jason_brown_skate_2w` **100.0%** / 8.23 cm。

---

## 6. 网页端 MuJoCo WASM + ONNX 部署

### 6.1 一键构建并验证网页端资产
该脚本会将训练权重导出为纯前向单文件 `web/assets/policy_skate_multi.onnx`（2.63 MB，`obs[1,492] -> actions[1,23]`，PyTorch 与 ONNX 最大数值误差 `~2e-6`），生成精确物理冰场场景 `web/assets/scenes/scene_skate.xml` 与紧凑二进制动作文件 `web/assets/skate_motions/*.bin`，并自动运行独立 MuJoCo + ONNX Runtime 闭环验证：
```bash
.venv/bin/python scripts/gmr/build_skate_web_assets.py \
  --checkpoint logs/rsl_rl/gensong_2w_skate_multi/<RUN_DIR>/model_1199.pt \
  --out-dir web/assets \
  --release-dir releases/gensong_skate_2w_multi_v1
```

### 6.2 本地浏览器运行
```bash
python3 -m http.server 8000 --directory web
```
浏览器打开：
- **花滑模仿模式直达**：`http://localhost:8000/?mode=skate`
- **全地形 Omni 模式**：`http://localhost:8000/`（顶部栏可随时在 `Omni 全地形` 与 `2W 滑冰模仿` 之间一键切换）

支持实时切换 6 个曲目（快捷键 `1`–`6`）、暂停/继续（`P`）、时间轴任意拖拽起播、循环开关、复位（`Space`）、视角切换（`V`）与中段外力推搡抗扰测试（`推搡` 按钮）。

### 6.3 GitHub Pages 自动部署
[`.github/workflows/deploy-web.yml`](.github/workflows/deploy-web.yml) 已配置监听 `main`、`feature/gensong-omni-unified` 与 `feature/gensong-2w-skate-imitation` 分支的 `web/**` 变更，推送至远端后将自动发布至 GitHub Pages。
