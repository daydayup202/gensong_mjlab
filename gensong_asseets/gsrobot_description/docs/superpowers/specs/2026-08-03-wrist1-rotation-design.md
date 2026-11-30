# wrist1 左右手腕姿态调整设计

## 范围

只修改 `urdf/chasudipanjiqiren22.urdf`，不修改另外两个 URDF 或 MJCF 文件。

## 需求

- 右手 `wrist1_right_joint` 的 X 轴逆时针旋转 90°。
- 左手 `wrist1_left_joint` 的 X 轴顺时针旋转 90°。

## 方案

修改两个 `wrist1_*_joint` 的 `<origin>` 姿态，不改变其位置、运动轴、关节范围、网格或惯量：

- `wrist1_right_joint`: `rpy="1.5708 0 0"`
- `wrist1_left_joint`: `rpy="-1.5708 0 0"`

这里使用 URDF 的右手坐标约定，绕 X 轴的正角为 +90°，负角为 -90°。通过关节原点设置姿态，`wrist1` 之后的腕部子链会整体继承新的坐标系方向，运动轴定义仍保持为原来的 `xyz="1 0 -0.00029476"`。

## 验证

1. 解析修改后的 URDF，确认 XML/URDF 结构仍然有效。
2. 精确检查两个目标关节的 `xyz`、`rpy`、父子 link 和 axis。
3. 确认其他 URDF 未被修改，并检查变更差异只包含目标文件与本设计说明。
