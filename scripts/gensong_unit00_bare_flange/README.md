# Unit00 V2.2 双裸法兰

资产目录为 `src/mjlab/asset_zoo/robots/gensong_unit00_bare_flange/`。从完整 RL 仓库运行，运行时不读取 WBC。原 handv2 的任务、数据和默认配置保持独立。

## 复现

在 RL 根目录的项目 Python 环境中执行。可用 `uv sync --locked --extra cpu` 准备环境。以下验证使用 MuJoCo 3.7.0、mujoco-warp 3.6.0、Warp 1.12.0，跨仓校验也使用 SciPy 和 PyYAML。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
S=scripts/gensong_unit00_bare_flange
FORCE_CPU=1 python -m pytest -q tests/test_gensong_unit00_bare_flange.py tests/test_asset_zoo.py

# 重建和跨仓核验才需要 WBC。将 WBC 指向对应检出根目录。
WBC=../gui-ee-joint-real-test
python "$S/build_asset.py" --wbc "$WBC" --check
python "$S/build_asset.py" --wbc "$WBC"
python "$S/verify_asset.py" --wbc "$WBC"
```

来源固定为 WBC `beadf6cc204690ed1dac147e0ad414376fef2afc` 的 `gensong_asseets/composed/unit00/bare_flange/scene_friction.xml`。忽略默认 Unit01 双指和 Unit00 默认手型。`source.json` 固定场景、工具惯量、`robots/unit00/{robot.yaml,body.urdf,calibration/calibration_v2_params.yaml}` 及网格的 SHA-256。构建只删除 50 个未使用的 mesh 声明，把 27 个实际使用的 mesh 指向本仓同内容 STL，保留相对路径。源文件或网格漂移时拒绝构建。`--check` 只读。

## 使用与控制

```python
from mjlab.asset_zoo.robots import gensong_unit00_bare_flange as unit
from mjlab.scene import Scene
from mjlab.sim import Simulation

# 原生 MuJoCo 对照场景。也可以直接加载 unit.SCENE_XML。
model = Scene(unit.get_unit00_scene_cfg(), device="cpu").compile()

# mjlab Simulation 使用 MJWarp。
scene = Scene(unit.get_unit00_scene_cfg(mjwarp=True), device="cpu")
sim = Simulation(num_envs=1, cfg=unit.get_unit00_sim_cfg(),
                 model=scene.compile(), device="cpu")
scene.initialize(sim.mj_model, sim.model, sim.data)
robot = scene["robot"]
ids, _ = robot.find_joints(unit.BODY_JOINTS, preserve_order=True)
# 后续 PD 输出 tau，形状 [N, 19]，单位 N·m
# robot.set_joint_effort_target(tau, joint_ids=ids)
scene.write_data_to_sim()
sim.step()
```

- `qpos/qvel` 前 3 维为平面 x、y、yaw，随后为左右驱动轮、左右随动轮，再接 19 个本体关节。mjlab 自动加无质量 mocap 父级，读取底座用 `robot/base_link`。单独使用 `get_unit00_robot_cfg()` 时需要外部提供地面和场景参数。
- 19 轴零位全零，角度为 rad。依次为 ankle、knee、hip_pitch、hip_roll、waist，然后左臂、右臂各 shoulder_pitch、shoulder_roll、shoulder_yaw、elbow、wrist_roll、wrist_yaw、wrist_pitch，具体名称见 `BODY_JOINTS`。按 URDF/MJCF 原轴和关节坐标直接传值，不再乘操控映射 `action_signs`。右肩 roll 零位在上限，左肩 roll 和膝在下限。
- `ctrl` 前两项为独立驱动轮电机输入，前进时左负右正，gear=5，输入范围 ±169，关节最终限幅 ±10 N·m。两随动轮在标定 URDF 中固定，按场景保留为被动铰链。其余 19 项为 gear=1 的力矩输入。每轴绝对限幅为前五轴 169/260/169/50/50，每臂 84/84/30/50/9.6/9.6/9.6 N·m。采用场景有效限幅，URDF 的统一 effort=169 仅供对照。
- 后续可单独实现 `tau = clip(kp*(q_ref-q) + kd*(v_ref-v) + tau_ff, ±BODY_EFFORT_LIMITS)`。当前未内置 PD、WBC 控制器或重力前馈。原 handv2 是锁踝膝的 17 轴模仿任务，使用位置伺服，肩三轴/肘/腕限幅为 133/133/49、61、13.5 N·m，不能直接复用动作或增益。
- 左右 `{side}_tool_flange` 均为腕 pitch 子刚体，局部 xyz=(0.046, 0, -0.04) m，局部旋转为单位阵，工具质量和 TCP 偏移均为零。世界零位姿态用验证脚本输出的 xyz、wxyz。总质量 150.76152234 kg。只有地面和四轮参与接触，地面摩擦 (2, 0.3, 0.01)，轮摩擦 (1, 0.01, 0.001)，驱动轮 condim=3，随动轮 condim=1。没有上身自碰撞或抓取碰撞。

## 判据和已知偏差

原生场景使用 2 ms、implicitfast、NoSlip 1 次。逐项对照惯量、关节轴、限位、转子惯量、阻尼、摩擦损失、碰撞和执行器。123 组输入含零位、26 个自由度逐一扰动 0.05、种子 13/14/2026 各 32 组限位内随机姿态，含非零速度和力矩。有效性按关节限位定义，不保证实际机器人可达或无干涉。

- WBC 与 mjlab 编译后的原生场景比较法兰位置二范数 (m)、相对旋转角 (rad)、质量矩阵、广义力、加速度和单步状态，最大绝对误差均为 0，阈值 1e-10。独立标定 URDF 法兰最大差 1.70e-7 m 以内和 3.90e-8 rad 以内，阈值均为 1e-6。腕 roll 限位存在约 3.27e-7 rad 的文本舍入差，阈值 5e-7。
- MJWarp 不支持 NoSlip，显式用 `mjwarp=True` 关闭。CPU 实测法兰最大差 4.90e-7 m 以内和 5.97e-7 rad 以内，阈值均为 1e-5。偏置力、驱动力阈值分别为 1e-3、1e-5。
- MJWarp 对原始 WBC 单步 qpos/qvel/qacc 最大分量差约 1.20e-4、0.0602、30.16，含平移与角变量。单独关闭原生 NoSlip 可复现相近差异。与关闭 NoSlip 的原生场景相比，MJWarp 最大差约 2.27e-7、7.64e-5、0.0383，回归阈值分别为 1e-6、2e-4、0.1。该比较只覆盖单步，不能据此推断长期滚动轨迹一致。
