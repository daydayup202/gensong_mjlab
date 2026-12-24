# `leg_5` 坐标对齐 WIP 审查交接（2026-12-24）

> **WIP / 待修审查分支：禁止直接导出部署、禁止上机，禁止在修完 H1–H3 且完成 L0-3 实测与 Gate G2 拍板前合入 `feature/gensong-sim2real`。**
>
> 本分支仅用于保存第六轮本地未提交的 `leg_5` 坐标/审计/导出草稿并交接独立审查阻塞项。离线 `pytest` 通过不等于可部署；`hardware_ready` 恒为 `false`。

- 基线：`feature/gensong-sim2real @ f17b9a9e844fca5b9b9e89a05d3e5d6635a2da2b`
- 分支：`wip/sim2real-leg5-review`
- 独立审查报告：`/home/robot-zhao/review-leg5-independent-20261224/leg5_independent_review.md`
- 审查证据目录：`/home/robot-zhao/review-leg5-independent-20261224/evidence/`
- 关联本地说明：`docs/gensong_leg5_alignment.md`（未纳入本分支提交，保留在本工作区）

## 1. 本分支改动摘要

| 文件 | 改动 | 目的 |
|---|---|---|
| `src/mjlab/asset_zoo/robots/gensong_gs/leg5_coordinates.py` | 新增 | HAL/ROS `leg_5` 坐标帧、设备角/计数换算、策略 YAML 布局校验（纯离线约定，无标定/命令权） |
| `src/mjlab/asset_zoo/robots/gensong_gs/leg5_audit.py` | 新增 | URDF 独立 FK 与 MuJoCo 轮心对比、leg5 关节轴/限位/ref/默认值检查、wheelbase/轮底高差报告 |
| `scripts/sim2real/audit_model.py` | 修改 | 新增 `--hal-ecconfig/--policy/--urdf/--require-hardware-ready`，接入 `audit_leg5`，输出 `hardware_ready=false` 与 blockers；ecConfig 结构错误或 `orien` 不匹配改为 error |
| `scripts/sim2real/export_deployment.py` | 修改 | 4W 导出时调用 `validate_leg5_policy`，返回 `hardware_ready: false` |
| `src/mjlab/asset_zoo/robots/gensong_gs/gensong_sim2real_cfg.py` | 修改 | `build_sim2real_spec(..., xml_path=...)` 使审计编译传入的 XML，避免自定义路径只影响部分检查 |
| `tests/test_gensong_leg5.py` | 新增 | 正反变换/量化/边界/混用配置/FK/动作限位离线单测 |
| `tests/test_gensong_sim2real_model.py` | 修改 | 增加 `hardware_ready=false`、`leg5_coordinates` 未跑 ROS 配置断言与空 ecConfig 拒绝测试 |

关键坐标公式（同一设备角、同一圈数、同一装配假设下）：

- 通式：`d = orien·joint + offset`，`joint = orien·(d − offset)`；两侧 `orien = −1`。
- HAL 关节角 `h` 与 ROS/URDF/MJ 关节角 `q`：左 `q = h − 1.311964`，右 `q = h + 1.311964`（斜率 +1）。
- 模型行程 `A = 1.311963998724138 rad`（75.17°）；Standby `q = ±1.3119` 距端点仅 `6.4e-5 rad`（mode 0 下 3 counts）。
- 计数假设：mode 0 外圈 `262144 counts/turn`，mode 1/2 内圈 `65536×81 = 5,308,416 counts/turn`；实际编码器模式须现场读回 `0x2016` 核实。
- `_config(hal=True)` 与 ROS 配置仅平移不同；直接把模型 `q` 下发给 HAL 会落到 `+54734/−54734` counts，属坐标误用。策略与 ROS 已使用同一关节定义，禁止在两者之间再做平移或乘方向。

## 2. 独立审查发现清单（全部待修 / 待拍板）

### Critical

- **C1 — Ti5Bus `accepts/load/margin` 与当前 4W 策略/默认姿态冲突（R 侧，部署链路阻断）**
  - `Ti5Bus::accepts` 使用严格不等式 `count > min+margin && count < max−margin`，`margin = clearance + uncertainty + 1 ≥ 3`。
  - 当前无 `ecConfig.json.review.json`，`load()` 直接抛错；即使补 review，`default_q = ±1.3119` 距设备端点 `±1.311964` 仅 3 counts，严格内部必然拒绝；端点/越界目标经 `EtherDriver::doWrite` 触发 `invalidCommand_` → trip/stop。
  - 待办：现场确认权威标定/编码器模式/真实止挡，产出实测 review（禁止伪造或缩小 margin）；策略默认值与全部可达目标必须落入 `accepts` 严格内部；控制器/插件显式拒绝越界目标而非依赖总线 trip。
  - 回归：真实 config + 合法 review 通过 `load()`；`default_q=±1.3119` 或端点目标必须失败并给出具体原因；任意 raw action ∈ [−10, 10] 经换算后全部满足 `accepts`。

- **C2 — 4W 默认姿态/目标贴止挡，实际关节全程在止挡（M 改动 + 既有资产/策略联动）**
  - 默认距模型软限位仅 `6.4e-5 rad`；ONNX 零状态/vx 边界原始目标越外止挡（如左 −1.317224、vx=−0.5 时左 −1.343815 / 右 +1.361401）；ROS YAML 仅裁到止挡端点，裁剪后目标等于止挡。
  - 离线动态闭环：`actAtStop = 1.00`、`actMargin ≈ −0.00020 rad`、止挡总反力均值约 `44–50 Nm`（约 22–25 Nm/leg），leg5 执行器力矩最大 `1.98–5.08 Nm`；与配置注释“~0 Nm / 40%”不一致。静态保持止挡反力约 `19.6 Nm/leg`、aux share `31%`。
  - 待办：重定义默认姿态与可达目标包络，使其处于实测复核余量内部；修正 `gensong_sim2real_cfg.py:119-123` 注释（区分执行器力矩/止挡反力、模型软限位/实物止挡、静态/动态口径）；插件/控制器层增加目标包络校验。实物止挡位置与允许载荷需现场核实，本离线数值不是真机阈值。
  - 回归：分别记录并断言 `raw target`、`YAML-clipped target`、`actual joint` 三层；实际关节在全场景位于复核余量内部；静态/动态止挡反力、leg5 力矩、aux 份额、pitch/tilt、速度跟踪满足授权评审界。

- **C3 — 仅坐标变换/向内参考/目标余量不能产出实际关节余量（本次 M 改动核心假设被反例否定）**
  - 向内移动 δ 使前辅轮由高于主轮接触面变为低于主轮（δ=0 +3.08 mm → δ=0.02 −0.28 mm → δ=0.10 −12.81 mm），轮距由 339.28 mm 缩至 316.85 mm。
  - 静态保持下 `in=0.01..0.10` 仍钉在止挡；`kp=2000` 饱和 13.5 Nm 仍无法离开；放开 forcerange 反事实显示 `in=0.01` 需约 19.62 Nm（超模型上限），大 δ 显著改变 pitch/载荷/机身位置。
  - 动态闭环中 inward/margin 方案 `actAtStop` 仍为 0.95–1.00，active 最小值仍触边，且 tilt/速度跟踪/tau 变差（如 `fwd_0.4` active tilt `2.26° → 4.46°`）。
  - 待办：下一阶段必须二选一或组合——重新评估/训练策略（含实际关节余量、辅轮接地/载荷、速度跟踪多目标）或调整机构/止挡/控制增益/传动；坐标层只保留一致性/单位转换/契约校验职责。

### High

- **H1 — `audit_model.py` / `leg5_audit.py` 审计漏检与误判（本次 M 引入）**
  - ecConfig 仅查 `orien`，不查 `offset/ratio/negLimit/posLimit/slaveNo`；真实 R 文件下误报 `passed=True`。
  - FK 偏差仅 warning；`leg5_audit.py` 对右侧 `[0, −0.001, 0]` 1 mm 差异静默豁免。
  - 宽泛 `except` 把文件缺失/格式错误/坐标契约失败统一成 `Coordinate contract failed`；缺失 ecConfig 仍可 `passed=True`。
  - 待办：全字段三方核对；删除或显式 waiver 右 leg5 1 mm 豁免；拆分异常并保留文件/字段/轴上下文；加入 Ti5Bus `accepts/load` 等价离线检查。
  - 回归：真实 R ecConfig/B 快照差异必须 `passed=False` 且含精确 joint/field；只改 ratio/offset/limit 必须失败；删除/破坏输入时报具体文件与原因。

- **H2 — `export_deployment.py` 4W 导出缺完整门禁与可复现元数据（本次 M 引入）**
  - 仅浅校验 policy 布局，不跑 `audit_leg5`/URDF/ecConfig/HAL/review 门禁；`hardware_ready: false` 不影响导出成功；ONNX metadata `git_commit=20dedc4` 与当前 HEAD/未提交文件不一致。
  - 待办：4W 导出前强制运行完整离线门禁并 fail-closed；记录 HEAD、dirty 列表、全部输入/产物 SHA256、R 基线/策略/URDF/ecConfig 指纹；明确输出 blockers。
  - 回归：当前真实 R 文件（缺 review、default ±1.3119、ecConfig 与 B 不一致）导出必须失败并列 blockers；提供完整合法输入后成功且元数据完全一致；覆盖 4w/2w 分支。

- **H3 — 测试覆盖漏洞（本次 M 引入测试）**
  - `test_mixed_config_rejected` 第二个断言对 `_config(True)` 以 `"ros"` 读取，永远因 offset 错误通过，与变异字段无关。
  - `validate_leg5_policy` 允许非 leg5 限位全 0、`action_scale` 全 0.1、`default_q` 越界/无余量仍通过（真实控制器会把其他关节裁到 0）；未校验 wheel clip、`deploy.yaml`/ONNX metadata 一致性。
  - 缺真实 R 文件契约测试、ONNX 三阶段与静态/动态闭环测试、导出失败/成功门禁测试。
  - 待办：修复错误原因测试并对 `pytest.raises` 断言 `match=`/具体字段；收紧 policy 全 24 维校验；补真实文件/门禁/闭环回归。

### Medium

- **M1 — 训练偏置随机化 ±0.02 rad 与 leg5 3 counts 接受余量冲突**
  - `env_cfgs.py` `dr_encoder_bias ±0.02 rad`、reset ±0.02 rad；`actions.py` 目标减 bias，R 插件无对应偏置估计。mode0 下 0.02 rad ≈ 834 counts，远超 standby 3 counts。
  - 待办：明确真实零位/标定不确定度预算，与 review `clearance_counts/uncertainty_counts`、默认余量、训练 DR 闭环；未满足前不部署；增加偏置/零位一致性检查。
  - 回归：`default_q` 到接受区间余量 > 实测不确定度 + clearance + 裕度；断言模拟偏置路径与插件路径不会让 leg5 进入止挡。

- **M2 — R `ecConfig.json` 与板端 B 快照/URDF 不一致**
  - ROS vs 板端差异：arm offset/限位、leg4 offset `±0.058817`、leg5 offset `±1.311964` 与限位 `1.311964` vs `1.396263`；板端 B 快照 SHA `aa51ad...` vs ROS `349fd7...`。
  - URDF leg5 限位 `±3.14`、effort `100`、velocity `1` 与 policy/model（±1.311964 / 13.5 Nm）不一致；右 leg5 1 mm FK 差需定位来源。
  - 待办：由 L0-3 现场只读回读/授权台架确认唯一权威 ecConfig（板端/ROS/peer 完全一致）并签核；统一或显式分层管理 URDF 与软限位；审计报告差异并要求 waiver。
  - 回归：全字段比对输出精确差异表，无 waiver 即 fail；实机 `0x607D:1/2`、peer 字节相等、`Ti5Bus::load()` 通过（离线仅列验收项）。

- **M3 — R 插件/控制器链路行为风险**
  - `fallbackPolicy()` 返回零 → 保持贴止挡 `default_q`；`onStandbyCommand` 依赖 `kp_offset_` 默认 0；Walking 1 s ramp 终点仍是 clip 后目标；三层限幅语义不一致。
  - 待办：明确并记录 Standby/Walking 的 kp/kd 来源与启动顺序；推理失败回退改为经评审的安全目标；目标包络/review 校验下移到控制器或统一策略校验；补 ROS mock/离线节点回放验证观测/历史/动作映射。
  - 回归：fallback 注入测试；Standby/Walking 启动顺序测试；任意 raw action 经插件+controller+accepts 无“controller 输出被总线拒绝”。

### Low

- **L1 — 版本/指纹可复现性**
  - ONNX metadata `git_commit=20dedc4` 与 M HEAD `f17b9a9`/未提交文件不一致；`.codegraph/`、`data/`、`outputs/` 未跟踪；R 工作区含未提交 `Ti5Bus/BusLease` 改动。
  - 待办：导出/报告强制记录 HEAD + dirty 文件列表 + 全部输入/产物 SHA256；metadata 与源码一致；清理或显式忽略本地产物。
  - 回归：HEAD 与 metadata 不一致或 dirty 时失败/显式标记；验收脚本校验 manifest SHA256。

## 3. Stage 1A / Stage 1B 与 Gate G2 行动计划

### Stage 1A（离线并行修复，不上机）

1. 修复 H1：`audit_model.py` 全字段 ecConfig/HAL/URDF/policy 校验、去静默 1 mm 豁免、拆异常；增加 Ti5Bus `accepts/load` 等价离线检查。
2. 修复 H2：`export_deployment.py` 4W 导出串联完整门禁并 fail-closed，绑定精确 git commit 与指纹。
3. 修复 H3：补测试断言原因、收紧 `validate_leg5_policy`、增加真实 R 文件/导出门禁/ONNX 三阶段/闭环回归。
4. 修复 M1/M3：标定不确定度与 DR 预算闭环；控制器/插件目标包络与安全回退；Standby/Walking kp 来源与启动校验。
5. 预研 C2/C3：在仿真中分别准备路线 A（调整 4W 站姿使 leg5 离止挡 ≥ 0.03 rad 且保持四轮接地、主动力矩 < 10 Nm 并重训）与路线 B（确认机械止挡承力设计、低主动推力/低 kp 约束与保护）的验证脚本与指标。
6. 离线验收：`pytest` 全绿；`audit_model.py --check-strict` 严门禁通过（但 `hardware_ready=false` 保持）；M1–M6 Sim2Sim、35 s 耐力、SIL1–SIL4 全绿。

### Stage 1B（现场 L0-3 实测与 Gate G2 拍板，需授权人员执行）

安全红线：龙门架可靠吊挂 + 人员清场 + 硬件急停在手；逐项先确认 `BusLease` 总线独占。

1. 编码器模式与清错：逐轴读回 `0x2016`、核对 22 轴固件模式/序列号、`0x607D` 软限位与 `ALcode=0x0012` 成因。
2. 物理零位与 `leg_5` 机械止挡：实测双侧 leg5 真实机械止挡角度、零位标定误差；书面确认 4W 是否设计为靠止挡承受 44–50 Nm 载荷。
3. 方向与极性：龙门架悬空小幅低增益点动，确认 22 轴方向与 `gs_sim2real.xml` 一致、双轮左 `+dq` / 右 `−dq` 向前滚动、`0xF0` 量程匹配。
4. fail-closed 实测：悬空拔/停策略（看门狗软停）、模拟 IMU 断线、模拟 CAN 断帧、手柄急停与 `SIGINT` 逐轴失能回读 `sw&0x6f==0x40` → `INIT`。
5. 签核唯一配置真源：产出唯一生产版 `ecConfig.json` + `ecConfig.json.review.json` 提交入仓，清理 ROS/板端分叉；`Ti5Bus::load()` 与全轴 `accepts`、`default_q` 及所有可达目标满足 `margin ≥ 3` 严格内部。

### Gate G2：`leg_5` 技术路线二选一（拿到 L0-3 实测后再拍板）

| 路线 | 内容 | 决策所需实测/评审依据 |
|---|---|---|
| **路线 A（改站姿重训离止挡）** | 调整髋/膝/踝 4W 站姿使 leg5 离开止挡 ≥ 0.03 rad，保持四轮接地与载荷分配，重训 4W 策略 | 真实止挡/零位；辅轮接地点与载荷份额；离止挡所需力矩（模型显示小 δ 需 > 13.5 Nm） |
| **路线 B（机械止挡低力矩靠位保护）** | 明确机构设计允许止挡承力，限制主动推力/kp，增加止挡反力与控制器保护，重评/重训 | 机构设计书面确认止挡允许载荷；实测 44–50 Nm 载荷可行性、热/疲劳/回差；控制器保护与审查签字 |

未完成 Gate G2 前：**不得将 `wip/sim2real-leg5-review` 合入 `feature/gensong-sim2real`，不得用当前 4W release 上机。**

## 4. 离线测试记录与复现

本分支提交前离线 CPU 验证命令与结果见提交说明；审查报告基线为 `22 passed`（隔离副本）。注意：测试全绿不代表 C1–C3/H1–H3/M1–M3 已解决，`hardware_ready` 恒为 `false`。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 FORCE_CPU=1 \
  .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_gensong_leg5.py tests/test_gensong_sim2real_model.py
```
