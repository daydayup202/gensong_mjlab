# gsrobot_description

提供 Gensong 机器人模型和 MuJoCo 场景资源，不包含 ROS 节点。

## 资源入口

- `urdf/gensong_wheel_save.urdf`：`robot_state_publisher`、全身 IK 和 MoveIt 使用。
- `mjcf/gensong_wheel_save_scene.xml`：MuJoCo 完整场景，包含机器人、桌子、盒子、房间和传感器。
- `mjcf/gensong_wheel_save.xml`：机器人主体 MJCF。
- `meshes/`：机器人几何资源。

其他 URDF/MJCF 文件用于不同模型试验。修改关节名、工具 frame 或碰撞几何后，应同步检查 `gensong_msgs`、IK、MoveIt 和 MuJoCo 的契约测试。

## 使用

```bash
ros2 pkg prefix gsrobot_description
ros2 launch gensong_mujoco gensong_mujoco.launch.py
```

关键 frame：`base_link`、`left_tool0`、`right_tool0`、`laser_link`、`imu_link`。模型包只安装资源，实际启动由 `gensong_mujoco`、`gensong_navigation` 或 `gensong_moveit_config` 完成。
