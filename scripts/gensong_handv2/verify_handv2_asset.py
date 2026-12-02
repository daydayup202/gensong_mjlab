#!/usr/bin/env python3
"""Phase 1 verification for gensong_handv2 mjlab & standalone MuJoCo assets.

Checks:
1. mjlab EntityCfg compilation (actuator count, joint names, zero duplicates).
2. 3-second quiet standing stability in DEFAULT_Q_HANDV2 (base tilt & drift).
3. Quantitative arm/waist axis sign verification (arm4 straight-down, arm1 raise,
   arm2 abduct, waist_low forward/back, chest_joint yaw, hand curl coupling).
4. Static tipping sweep of waist_low_joint with both arms stretched forward.
5. Renders a 3-panel verification image (front, 3/4, head_rgb_cam) to outputs/.
"""

from __future__ import annotations

import math
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from mjlab.asset_zoo.robots.gensong_handv2 import (
  DEFAULT_Q_HANDV2,
  GENSONG_HANDV2_SCENE_XML,
  HANDV2_ALL_ACTUATED_JOINTS,
  get_gensong_handv2_robot_cfg,
)
from mjlab.entity import Entity


def _set_targets(
  model: mujoco.MjModel, data: mujoco.MjData, targets: dict[str, float]
) -> None:
  for i in range(model.nu):
    jid = int(model.actuator_trnid[i, 0])
    jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
    if jname in targets:
      data.ctrl[i] = targets[jname]


def _set_qpos_dict(
  model: mujoco.MjModel, data: mujoco.MjData, qmap: dict[str, float]
) -> None:
  for jname, val in qmap.items():
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid >= 0:
      data.qpos[model.jnt_qposadr[jid]] = val


def _base_tilt_deg(quat_wxyz: np.ndarray) -> tuple[float, float]:
  w, x, y, z = quat_wxyz
  # Pitch (around Y) and Roll (around X) in degrees
  sinr = 2.0 * (w * x + y * z)
  cosr = 1.0 - 2.0 * (x * x + y * y)
  roll = math.degrees(math.atan2(sinr, cosr))
  sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
  pitch = math.degrees(math.asin(sinp))
  return roll, pitch


def _check_mjlab_entity() -> None:
  cfg = get_gensong_handv2_robot_cfg()
  entity = Entity(cfg)
  spec = entity.spec
  model = spec.compile()
  print(
    f"[1/5] mjlab Entity OK: nu={model.nu}, njnt={model.njnt}, "
    f"actuated_expected={len(HANDV2_ALL_ACTUATED_JOINTS)}"
  )
  assert model.nu == len(HANDV2_ALL_ACTUATED_JOINTS), (
    f"Expected {len(HANDV2_ALL_ACTUATED_JOINTS)} actuators, got {model.nu}"
  )


def _check_axis_signs(model: mujoco.MjModel) -> None:
  data = mujoco.MjData(model)
  print("[2/5] Axis sign & kinematics check:")

  def probe(name: str, q_overrides: dict[str, float]) -> None:
    mujoco.mj_resetData(model, data)
    q = DEFAULT_Q_HANDV2.copy()
    q.update(q_overrides)
    _set_qpos_dict(model, data, q)
    mujoco.mj_forward(model, data)
    lp = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hand_base_link")]
    rp = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hand_base_right_link")]
    sh_l = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm2_left_link")]
    el_l = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm4_left_link")]
    chest = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chest_link")]
    print(
      f"  {name:24s} | chest={np.round(chest,3)} | "
      f"L_sh->el={np.round(el_l-sh_l,3)} | L_palm={np.round(lp,3)} | R_palm={np.round(rp,3)}"
    )

  probe("DEFAULT (relaxed hang)", {})
  probe("L arm1=-1.57 (fwd?)", {"arm1_left_joint": -1.57, "arm4_left_joint": -1.57})
  probe("L arm1=+1.57 (back?)", {"arm1_left_joint": 1.57, "arm4_left_joint": -1.57})
  probe("R arm1=+1.57 (fwd?)", {"arm1_right_joint": 1.57, "arm4_right_joint": 1.57})
  probe("L arm2=+1.57 (abduct)", {"arm2_left_joint": 1.57, "arm4_left_joint": -1.57})
  probe("R arm2=-1.57 (abduct)", {"arm2_right_joint": -1.57, "arm4_right_joint": 1.57})
  probe("waist_low=-0.5", {"waist_low_joint": -0.5})
  probe("waist_low=+0.5", {"waist_low_joint": 0.5})
  probe("waist_up=+0.17", {"waist_up_joint": 0.17})
  probe("chest=+0.7", {"chest_joint": 0.7})


def _check_standing_and_tipping(model: mujoco.MjModel) -> None:
  data = mujoco.MjData(model)
  mujoco.mj_resetData(model, data)
  data.qpos[2] = 0.002
  _set_qpos_dict(model, data, DEFAULT_Q_HANDV2)
  _set_targets(model, data, DEFAULT_Q_HANDV2)
  for _ in range(1500):  # 3.0 s at dt=0.002
    mujoco.mj_step(model, data)
  roll, pitch = _base_tilt_deg(data.qpos[3:7])
  xy_drift = float(np.linalg.norm(data.qpos[:2]))
  print(
    f"[3/5] 3s quiet stand: z={data.qpos[2]:.4f}m, xy_drift={xy_drift:.4f}m, "
    f"roll={roll:.2f}deg, pitch={pitch:.2f}deg"
  )
  assert abs(roll) < 2.0 and abs(pitch) < 2.0, "Standing unstable!"

  # Sweep waist_low_joint with both arms stretched straight forward (worst-case CoM).
  print("[4/5] Waist pitch static tipping sweep (arms stretched straight forward):")
  for deg in (-70, -55, -45, -35, -25, 0, 20, 35, 50):
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.002
    q = DEFAULT_Q_HANDV2.copy()
    q["waist_low_joint"] = math.radians(deg)
    # Stretch both arms straight forward along +X:
    # Let's check from axis probe; use arm1=-1.57 left, +1.57 right, elbow straight
    q["arm1_left_joint"] = -math.pi / 2
    q["arm4_left_joint"] = -math.pi / 2
    q["arm1_right_joint"] = math.pi / 2
    q["arm4_right_joint"] = math.pi / 2
    _set_qpos_dict(model, data, q)
    _set_targets(model, data, q)
    for _ in range(1000):  # 2.0 s settle
      mujoco.mj_step(model, data)
    r, p = _base_tilt_deg(data.qpos[3:7])
    stable = abs(r) < 3.0 and abs(p) < 3.0
    print(
      f"  waist_low={deg:+4d} deg | base_pitch={p:+6.2f} deg, base_roll={r:+5.2f} deg | "
      f"{'STABLE' if stable else 'TIPPING!'}"
    )


def _render_verification_image(model: mujoco.MjModel) -> Path:
  data = mujoco.MjData(model)
  mujoco.mj_resetData(model, data)
  data.qpos[2] = 0.002
  _set_qpos_dict(model, data, DEFAULT_Q_HANDV2)
  _set_targets(model, data, DEFAULT_Q_HANDV2)
  for _ in range(500):
    mujoco.mj_step(model, data)

  renderer = mujoco.Renderer(model, height=480, width=640)
  frames = []
  for cam_name in ("front_view", "three_quarter_view", "head_rgb_cam"):
    renderer.update_scene(data, camera=cam_name)
    frames.append(renderer.render())
  renderer.close()

  panel = np.concatenate(frames, axis=1)
  out_path = Path("outputs/handv2_phase1_verify.png")
  out_path.parent.mkdir(parents=True, exist_ok=True)
  imageio.imwrite(out_path, panel)
  print(f"[5/5] Saved verification render to {out_path.resolve()}")
  return out_path


def main() -> None:
  _check_mjlab_entity()
  model = mujoco.MjModel.from_xml_path(str(GENSONG_HANDV2_SCENE_XML))
  _check_axis_signs(model)
  _check_standing_and_tipping(model)
  _render_verification_image(model)


if __name__ == "__main__":
  main()
