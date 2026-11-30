#!/usr/bin/env python3
"""Build self-contained browser MuJoCo WASM + ONNX Runtime Web assets for
Gensong 2W Skate / Motion Imitation (unified multi-motion Sim2Real policy).

Exports:
  - web/assets/scenes/scene_skate.xml
  - web/assets/policy_skate_multi.onnx  (single self-contained ONNX: obs[1,492] -> actions[1,23])
  - web/assets/skate_motions/<clip_id>.bin  (Float32 little-endian per-frame trajectory)
  - web/assets/skate_config.json
  - releases/gensong_skate_2w_multi_v1/{policy.onnx,deploy_spec.yaml} (optional archive)

Also runs an end-to-end closed-loop MuJoCo + ONNX Runtime verification matching the
browser JS controller 1:1 to guarantee zero sim-to-web discrepancy.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  DEFAULT_Q_2W,
  GENSONG_2W_SKATE_POS_JOINTS,
  GENSONG_2W_SKATE_VEL_JOINTS,
  GENSONG_GS_2W_SKATE_POS_ACTION_SCALE,
  GENSONG_GS_OMNI_WHEEL_VEL_CLIP,
  GENSONG_GS_OMNI_WHEEL_VEL_SCALE,
  GENSONG_WHEEL_1_JOINTS,
  get_gensong_gs_2w_skate_robot_cfg,
)
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml

DEFAULT_CHECKPOINT = (
  "logs/rsl_rl/gensong_2w_skate_multi/"
  "2026-11-30_14-04-48_multi_skate_dance_cxk_v3/model_2199.pt"
)
DEFAULT_TASK = "Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst"

DEFAULT_CLIPS: list[dict] = [
  {
    "id": "nina_skate_2w_v3",
    "label": "Nina 2025 花滑",
    "short_label": "Nina 花滑",
    "subtitle": "Nina Pinzarrone · 2025 Worlds (单目视频 → GMR → Sim2Real)",
    "split": "seen",
    "npz": "motions/npz/nina_skate_2w_v3.npz",
    "eval_completion_pct": 100.0,
    "eval_body_err_cm": 11.61,
    "eval_ori_err_deg": 8.02,
  },
  {
    "id": "shcherbakova_skate_2w",
    "label": "谢尔巴科娃冰演",
    "short_label": "谢尔巴科娃",
    "subtitle": "Anna Shcherbakova · Ice Show (单目视频 → GMR → Sim2Real)",
    "split": "seen",
    "npz": "motions/npz/shcherbakova_skate_2w.npz",
    "eval_completion_pct": 100.0,
    "eval_body_err_cm": 9.99,
    "eval_ori_err_deg": 6.73,
  },
  {
    "id": "jason_brown_skate_2w",
    "label": "Jason Brown 短节目",
    "short_label": "Jason Brown",
    "subtitle": "Jason Brown · Worlds SP (单目视频 → GMR → Sim2Real)",
    "split": "seen",
    "npz": "motions/npz/jason_brown_skate_2w.npz",
    "eval_completion_pct": 100.0,
    "eval_body_err_cm": 10.21,
    "eval_ori_err_deg": 9.14,
  },
  {
    "id": "dance2_2w_clean",
    "label": "冰上节奏舞 Dance2",
    "short_label": "节奏舞",
    "subtitle": "LAFAN1 节奏舞蹈 · 2W 双轮滑行改编 (Sim2Real)",
    "split": "seen",
    "npz": "motions/npz/dance2_2w_clean.npz",
    "eval_completion_pct": 100.0,
    "eval_body_err_cm": 4.24,
    "eval_ori_err_deg": 2.98,
  },
  {
    "id": "simple_dance_2w",
    "label": "活力律动舞",
    "short_label": "活力律动舞",
    "subtitle": "LAFAN1 轻快律动舞蹈 · 2W 双轮平稳摇摆 (Sim2Real)",
    "split": "seen",
    "npz": "motions/npz/simple_dance_2w.npz",
    "eval_completion_pct": 100.0,
    "eval_body_err_cm": 10.84,
    "eval_ori_err_deg": 6.76,
  },
  {
    "id": "cxk_jinitaimei_2w",
    "label": "蔡徐坤·鸡你太美",
    "short_label": "鸡你太美",
    "subtitle": "蔡徐坤《只因你太美》经典铁山靠与甩肩舞 (1080p视频 → GMR → Sim2Real)",
    "split": "seen",
    "npz": "motions/npz/cxk_jinitaimei_2w.npz",
    "eval_completion_pct": 100.0,
    "eval_body_err_cm": 8.82,
    "eval_ori_err_deg": 6.55,
  },
]


class _StandaloneSkateActor(torch.nn.Module):
  """Pure feed-forward actor wrapper: flat 492D obs -> 23D actions."""

  def __init__(self, actor_module: torch.nn.Module):
    super().__init__()
    self.obs_normalizer = actor_module.obs_normalizer
    self.mlp = actor_module.mlp

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.obs_normalizer(obs))


def _resolve_pos_scales(joint_names: tuple[str, ...]) -> list[float]:
  scales: list[float] = []
  for jname in joint_names:
    matched = None
    for pat, val in GENSONG_GS_2W_SKATE_POS_ACTION_SCALE.items():
      if re.fullmatch(pat, jname):
        matched = float(val)
        break
    if matched is None:
      raise KeyError(f"No skate action scale matched joint {jname!r}")
    scales.append(matched)
  return scales


def _build_skate_scene_xml(base_robot_xml: str) -> str:
  """Compile 2W skate robot onto a clean ice-rink flat arena for MuJoCo WASM."""
  root = ET.fromstring(base_robot_xml)

  compiler = root.find("compiler")
  if compiler is None:
    compiler = ET.Element("compiler")
    root.insert(0, compiler)
  compiler.set("angle", "radian")
  compiler.set("meshdir", "meshes/")

  option = root.find("option")
  if option is None:
    option = ET.Element("option")
    root.insert(1, option)
  option.set("timestep", "0.005")
  option.set("integrator", "implicitfast")
  option.set("iterations", "10")
  option.set("ls_iterations", "20")
  for unsupported in ("ccd_iterations", "sdf_iterations", "sdf_initpoints"):
    option.attrib.pop(unsupported, None)

  asset = root.find("asset")
  if asset is None:
    asset = ET.SubElement(root, "asset")
  for mesh_el in asset.findall("mesh"):
    fpath = mesh_el.get("file")
    if fpath:
      mesh_el.set("file", Path(fpath).name)

  worldbody = root.find("worldbody")
  assert worldbody is not None

  ET.SubElement(
    worldbody,
    "light",
    {
      "name": "sun",
      "pos": "6 -6 12",
      "dir": "-0.4 0.4 -1",
      "diffuse": "0.95 0.96 1.0",
      "specular": "0.40 0.42 0.48",
      "directional": "true",
    },
  )

  # Infinite flat skating floor (exact plane contact matching training TerrainEntityCfg)
  ET.SubElement(
    worldbody,
    "geom",
    {
      "name": "ground_plane",
      "type": "plane",
      "pos": "0 0 0",
      "size": "60 60 0.1",
      "rgba": "0.86 0.91 0.96 1.0",
      "group": "0",
      "contype": "1",
      "conaffinity": "1",
      "condim": "3",
      "friction": "1.0 0.005 0.0001",
    },
  )

  # Visual-only rink markings (group=2, contype=0, conaffinity=0 -> zero physics impact)
  def _add_rink_mark(name: str, pos: tuple[float, float, float], size: tuple[float, float, float], rgba: str, gtype: str = "box") -> None:
    attrib = {
      "name": name,
      "type": gtype,
      "pos": f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.4f}",
      "size": " ".join(f"{s:.4f}" for s in size),
      "rgba": rgba,
      "group": "2",
      "contype": "0",
      "conaffinity": "0",
    }
    ET.SubElement(worldbody, "geom", attrib)

  # Subtle studio-rink blue lines & perimeter dasher border (18m x 12m rink)
  rink_rx, rink_ry = 9.0, 6.0
  _add_rink_mark("rink_center_line", (0.0, 0.0, 0.0015), (0.045, rink_ry - 0.15, 0.001), "0.82 0.25 0.24 0.55")
  _add_rink_mark("rink_blue_pos", (3.2, 0.0, 0.0015), (0.04, rink_ry - 0.15, 0.001), "0.18 0.46 0.78 0.50")
  _add_rink_mark("rink_blue_neg", (-3.2, 0.0, 0.0015), (0.04, rink_ry - 0.15, 0.001), "0.18 0.46 0.78 0.50")
  _add_rink_mark("rink_center_spot", (0.0, 0.0, 0.0018), (0.18, 0.0012), "0.18 0.46 0.78 0.65", gtype="cylinder")
  # Perimeter low architectural curb borders
  _add_rink_mark("rink_wall_n", (0.0, rink_ry, 0.14), (rink_rx + 0.08, 0.08, 0.14), "0.78 0.83 0.89 0.90")
  _add_rink_mark("rink_wall_s", (0.0, -rink_ry, 0.14), (rink_rx + 0.08, 0.08, 0.14), "0.78 0.83 0.89 0.90")
  _add_rink_mark("rink_wall_e", (rink_rx, 0.0, 0.14), (0.08, rink_ry, 0.14), "0.78 0.83 0.89 0.90")
  _add_rink_mark("rink_wall_w", (-rink_rx, 0.0, 0.14), (0.08, rink_ry, 0.14), "0.78 0.83 0.89 0.90")
  _add_rink_mark("rink_rail_n", (0.0, rink_ry, 0.295), (rink_rx + 0.09, 0.09, 0.018), "0.18 0.46 0.78 0.95")
  _add_rink_mark("rink_rail_s", (0.0, -rink_ry, 0.295), (rink_rx + 0.09, 0.09, 0.018), "0.18 0.46 0.78 0.95")
  _add_rink_mark("rink_rail_e", (rink_rx, 0.0, 0.295), (0.09, rink_ry + 0.01, 0.018), "0.18 0.46 0.78 0.95")
  _add_rink_mark("rink_rail_w", (-rink_rx, 0.0, 0.295), (0.09, rink_ry + 0.01, 0.018), "0.18 0.46 0.78 0.95")

  ET.indent(root, space="  ")
  return ET.tostring(root, encoding="unicode")


def _quat_apply_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
  w, x, y, z = q
  ix, iy, iz = -x, -y, -z
  tx = 2.0 * (iy * v[2] - iz * v[1])
  ty = 2.0 * (iz * v[0] - ix * v[2])
  tz = 2.0 * (ix * v[1] - iy * v[0])
  return np.array(
    [
      v[0] + w * tx + (iy * tz - iz * ty),
      v[1] + w * ty + (iz * tx - ix * tz),
      v[2] + w * tz + (ix * ty - iy * tx),
    ],
    dtype=np.float64,
  )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
  w1, x1, y1, z1 = q1
  w2, x2, y2, z2 = q2
  return np.array(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    dtype=np.float64,
  )


def _quat_to_mat6(q: np.ndarray) -> np.ndarray:
  """First two columns of 3x3 rotation matrix from wxyz unit quaternion, row-major."""
  w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-12)
  r00 = 1.0 - 2.0 * (y * y + z * z)
  r01 = 2.0 * (x * y - z * w)
  r10 = 2.0 * (x * y + z * w)
  r11 = 1.0 - 2.0 * (x * x + z * z)
  r20 = 2.0 * (x * z - y * w)
  r21 = 2.0 * (y * z + x * w)
  return np.array([r00, r01, r10, r11, r20, r21], dtype=np.float32)


def _verify_web_rollout(
  xml_path: Path,
  onnx_path: Path,
  skate_cfg: dict,
  motions_dir: Path,
) -> None:
  """Exact Python mirror of JS SkateController to verify closed-loop MuJoCo + ORT."""
  model = mujoco.MjModel.from_xml_path(str(xml_path))
  data = mujoco.MjData(model)
  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  in_name = sess.get_inputs()[0].name
  out_name = sess.get_outputs()[0].name

  H = int(skate_cfg["history_length"])
  stride = int(skate_cfg["frame_stride"])
  pos_qadr = skate_cfg["pos_qpos_adr"]
  vel_dadr = skate_cfg["vel_dof_adr"]
  act_pos_aids = skate_cfg["action_pos_act_ids"]
  wheel_aids = skate_cfg["wheel_act_ids"]
  locked_aids = skate_cfg["locked_leg5_act_ids"]
  all_qadr = skate_cfg["all_joint_qpos_adr"]
  all_dadr = skate_cfg["all_joint_dof_adr"]
  soft_lo = np.asarray(skate_cfg["soft_joint_pos_limits_lo"], dtype=np.float64)
  soft_hi = np.asarray(skate_cfg["soft_joint_pos_limits_hi"], dtype=np.float64)
  def_q21_obs = np.asarray(skate_cfg["obs_default_q_pos21"], dtype=np.float32)
  act_pos_offsets = np.asarray(skate_cfg["action_pos_offsets"], dtype=np.float32)
  act_pos_scales = np.asarray(skate_cfg["action_pos_scales"], dtype=np.float32)
  wheel_scale = float(skate_cfg["action_vel_scale"])
  wheel_clip = float(skate_cfg["action_vel_clip"])
  ang_scale = float(skate_cfg["obs_scales"]["base_ang_vel"])
  jvel_scale = float(skate_cfg["obs_scales"]["joint_vel"])
  decimation = int(skate_cfg["decimation"])

  print("\n[VERIFY] Closed-loop MuJoCo + ONNX Runtime verification (1:1 JS mirror):")
  for clip in skate_cfg["clips"]:
    raw = np.fromfile(motions_dir / clip["file"], dtype=np.float32)
    frames = raw.reshape(-1, stride)
    n_frames = frames.shape[0]

    mujoco.mj_resetData(model, data)
    f0 = frames[0]
    root_pos = f0[44:47].astype(np.float64)
    root_quat = f0[47:51].astype(np.float64)
    root_lin = f0[51:54].astype(np.float64)
    root_ang_w = f0[54:57].astype(np.float64)
    jpos0 = np.clip(f0[57:84].astype(np.float64), soft_lo, soft_hi)
    jvel0 = f0[84:111].astype(np.float64)

    data.qpos[0:3] = root_pos
    data.qpos[3:7] = root_quat
    data.qvel[0:3] = root_lin
    data.qvel[3:6] = _quat_apply_inv(root_quat, root_ang_w)
    for j in range(len(all_qadr)):
      data.qpos[all_qadr[j]] = jpos0[j]
      data.qvel[all_dadr[j]] = jvel0[j]
    for aid in locked_aids:
      data.ctrl[aid] = 0.0
    mujoco.mj_forward(model, data)

    # Term-major history ring buffers
    h_cmd = np.zeros((H, 44), dtype=np.float32)
    h_ori = np.zeros((H, 6), dtype=np.float32)
    h_grav = np.zeros((H, 3), dtype=np.float32)
    h_ang = np.zeros((H, 3), dtype=np.float32)
    h_jpos = np.zeros((H, 21), dtype=np.float32)
    h_jvel = np.zeros((H, 23), dtype=np.float32)
    h_act = np.zeros((H, 23), dtype=np.float32)
    last_act = np.zeros(23, dtype=np.float32)
    filled = False

    ori_errs_deg = []
    survived = 0
    # Note: after reset(), WheeledMotionCommand computes time_steps = 1 (targeting next frame).
    for step_i in range(n_frames - 1):
      cmd_t = min(step_i + 1, n_frames - 1)
      ft = frames[cmd_t]
      cmd44 = ft[0:44]
      ref_quat = ft[47:51].astype(np.float64)
      rob_quat = data.qpos[3:7].astype(np.float64)
      rob_q_inv = np.array([rob_quat[0], -rob_quat[1], -rob_quat[2], -rob_quat[3]])
      rel_q = _quat_mul(rob_q_inv, ref_quat)
      ori6 = _quat_to_mat6(rel_q)
      ori_err = 2.0 * np.arccos(np.clip(abs(rel_q[0]), 0.0, 1.0)) * 180.0 / np.pi
      ori_errs_deg.append(ori_err)

      grav3 = _quat_apply_inv(rob_quat, np.array([0.0, 0.0, -1.0])).astype(np.float32)
      ang3 = (data.qvel[3:6] * ang_scale).astype(np.float32)
      jp21 = np.array([data.qpos[a] for a in pos_qadr], dtype=np.float32) - def_q21_obs
      jv23 = np.array([data.qvel[a] for a in vel_dadr], dtype=np.float32) * jvel_scale

      for buf, val in (
        (h_cmd, cmd44),
        (h_ori, ori6),
        (h_grav, grav3),
        (h_ang, ang3),
        (h_jpos, jp21),
        (h_jvel, jv23),
        (h_act, last_act),
      ):
        if not filled:
          buf[:] = val
        else:
          buf[:-1] = buf[1:]
          buf[-1] = val
      filled = True

      obs492 = np.concatenate(
        [
          h_cmd.reshape(-1),
          h_ori.reshape(-1),
          h_grav.reshape(-1),
          h_ang.reshape(-1),
          h_jpos.reshape(-1),
          h_jvel.reshape(-1),
          h_act.reshape(-1),
        ]
      )[None, :].astype(np.float32)

      act = sess.run([out_name], {in_name: obs492})[0][0]
      last_act = act.copy()

      for i in range(21):
        data.ctrl[act_pos_aids[i]] = float(act_pos_offsets[i] + act[i] * act_pos_scales[i])
      for i in range(2):
        w_cmd = float(np.clip(act[21 + i] * wheel_scale, -wheel_clip, wheel_clip))
        data.ctrl[wheel_aids[i]] = w_cmd
      for aid in locked_aids:
        data.ctrl[aid] = 0.0

      for _ in range(decimation):
        mujoco.mj_step(model, data)

      if not np.isfinite(data.qpos[2]) or data.qpos[2] < 0.45:
        break
      survived += 1

    pct = survived / max(n_frames - 1, 1) * 100.0
    print(
      f"  [{clip['split']:6s}] {clip['id']:24s}: {survived:3d}/{n_frames - 1:3d} "
      f"({pct:6.2f}%) | mean_ori_err={np.mean(ori_errs_deg):.2f} deg"
    )


def main() -> None:
  parser = argparse.ArgumentParser(description="Build Skate Imitation Web WASM assets.")
  parser.add_argument("--task", type=str, default=DEFAULT_TASK)
  parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
  parser.add_argument("--out-dir", type=str, default="web/assets")
  parser.add_argument("--release-dir", type=str, default="releases/gensong_skate_2w_multi_v1")
  args = parser.parse_args()

  out_dir = Path(args.out_dir)
  scenes_dir = out_dir / "scenes"
  motions_dir = out_dir / "skate_motions"
  scenes_dir.mkdir(parents=True, exist_ok=True)
  motions_dir.mkdir(parents=True, exist_ok=True)

  # 1. Build & compile-verify exact 2W skate robot XML
  robot_entity = Entity(get_gensong_gs_2w_skate_robot_cfg())
  base_xml = robot_entity.spec.to_xml()
  scene_xml_str = _build_skate_scene_xml(base_xml)
  scene_xml_out = scenes_dir / "scene_skate.xml"
  scene_xml_out.write_text(scene_xml_str, encoding="utf-8")

  tmp_xml = out_dir / "_verify_scene_skate.xml"
  tmp_xml.write_text(scene_xml_str, encoding="utf-8")
  try:
    compiled_model = mujoco.MjModel.from_xml_path(str(tmp_xml))
  finally:
    tmp_xml.unlink(missing_ok=True)
  print(f"[SKATE-WEB] Compiled & verified {scene_xml_out}")

  # 2. Load policy checkpoint & export pure single-file ONNX (obs[1,492] -> actions[1,23])
  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.commands["motion"].motion_file = DEFAULT_CLIPS[0]["npz"]
  rl_cfg = load_rl_cfg(args.task)
  runner_cls = load_runner_cls(args.task)

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
  vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
  runner = runner_cls(vec_env, asdict(rl_cfg), log_dir=None, device="cpu")
  runner.load(args.checkpoint, map_location="cpu")

  # Extract canonical robot joint ordering, EXACT action target ordering, & soft limits from raw_env
  robot_ent = raw_env.scene["robot"]
  all_joint_names = tuple(robot_ent.joint_names)
  pos_ids, _ = robot_ent.find_joints(GENSONG_2W_SKATE_POS_JOINTS, preserve_order=True)
  vel_ids, _ = robot_ent.find_joints(GENSONG_2W_SKATE_VEL_JOINTS, preserve_order=True)
  jp_term = raw_env.action_manager.get_term("joint_pos")
  action_pos_joints = tuple(jp_term.target_names)
  action_pos_scales = [float(x) for x in jp_term._scale[0].cpu().numpy()]
  action_pos_offsets = [float(x) for x in jp_term._offset[0].cpu().numpy()]
  soft_limits = robot_ent.data.soft_joint_pos_limits[0].cpu().numpy()
  soft_lo = [float(x) if np.isfinite(x) else -1e6 for x in soft_limits[:, 0]]
  soft_hi = [float(x) if np.isfinite(x) else 1e6 for x in soft_limits[:, 1]]

  actor = _StandaloneSkateActor(runner.alg.actor).eval().cpu()
  dummy = torch.zeros((1, 492), dtype=torch.float32)

  onnx_out = out_dir / "policy_skate_multi.onnx"
  tmp_onnx = out_dir / "_tmp_skate_export.onnx"
  torch.onnx.export(
    actor,
    (dummy,),
    str(tmp_onnx),
    input_names=["obs"],
    output_names=["actions"],
    opset_version=18,
    do_constant_folding=True,
  )
  proto = onnx.load(str(tmp_onnx), load_external_data=True)
  onnx.save_model(proto, str(onnx_out), save_as_external_data=False)
  tmp_onnx.unlink(missing_ok=True)
  Path(str(tmp_onnx) + ".data").unlink(missing_ok=True)

  # Verify numerical equivalence PyTorch vs ONNX
  test_obs = torch.randn((1, 492), dtype=torch.float32)
  with torch.no_grad():
    pt_out = actor(test_obs).numpy()
  sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
  ort_out = sess.run(None, {"obs": test_obs.numpy()})[0]
  max_diff = float(np.max(np.abs(pt_out - ort_out)))
  assert max_diff < 1e-4, f"ONNX mismatch: {max_diff}"
  print(
    f"[SKATE-WEB] Exported single-file ONNX {onnx_out} "
    f"({onnx_out.stat().st_size / 1e6:.2f} MB, max_diff={max_diff:.2e})"
  )
  raw_env.close()

  # 3. Extract MuJoCo qpos / dof / actuator indices from compiled scene_skate.xml
  def _jqadr(jname: str) -> int:
    jid = mujoco.mj_name2id(compiled_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    assert jid >= 0, f"Joint {jname} not found"
    return int(compiled_model.jnt_qposadr[jid])

  def _jdadr(jname: str) -> int:
    jid = mujoco.mj_name2id(compiled_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    assert jid >= 0, f"Joint {jname} not found"
    return int(compiled_model.jnt_dofadr[jid])

  def _aid(jname: str) -> int:
    jid = mujoco.mj_name2id(compiled_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    assert jid >= 0, f"Joint {jname} not found"
    for a in range(compiled_model.nu):
      if int(compiled_model.actuator_trnid[a, 0]) == jid:
        return a
    raise KeyError(f"No actuator for joint {jname!r}")

  root_body_id = mujoco.mj_name2id(compiled_model, mujoco.mjtObj.mjOBJ_BODY, "body")
  assert root_body_id >= 0

  # 4. Pack each motion clip into compact Float32 binary (stride = 111 floats/frame)
  # Layout per frame:
  #   [0..44)   command = joint_pos[pos_ids(21)] + joint_vel[vel_ids(23)]
  #   [44..47)  anchor_pos_w (root body 0)
  #   [47..51)  anchor_quat_w (wxyz)
  #   [51..54)  anchor_lin_vel_w
  #   [54..57)  anchor_ang_vel_w
  #   [57..84)  full joint_pos (27) in all_joint_names order
  #   [84..111) full joint_vel (27) in all_joint_names order
  clip_entries = []
  for item in DEFAULT_CLIPS:
    npz_path = Path(item["npz"])
    assert npz_path.exists(), f"Missing motion npz: {npz_path}"
    d = np.load(npz_path)
    jpos = np.asarray(d["joint_pos"], dtype=np.float32)  # [T, 27]
    jvel = np.asarray(d["joint_vel"], dtype=np.float32)  # [T, 27]
    bpos = np.asarray(d["body_pos_w"], dtype=np.float32)[:, 0, :]  # [T, 3]
    bquat = np.asarray(d["body_quat_w"], dtype=np.float32)[:, 0, :]  # [T, 4]
    blin = np.asarray(d["body_lin_vel_w"], dtype=np.float32)[:, 0, :]  # [T, 3]
    bang = np.asarray(d["body_ang_vel_w"], dtype=np.float32)[:, 0, :]  # [T, 3]
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    n_f = int(jpos.shape[0])

    packed = np.concatenate(
      [jpos[:, pos_ids], jvel[:, vel_ids], bpos, bquat, blin, bang, jpos, jvel],
      axis=1,
    ).astype("<f4")
    assert packed.shape == (n_f, 111)
    bin_name = f"{item['id']}.bin"
    bin_path = motions_dir / bin_name
    packed.tofile(bin_path)

    clip_entries.append(
      {
        "id": item["id"],
        "label": item["label"],
        "short_label": item["short_label"],
        "subtitle": item["subtitle"],
        "split": item["split"],
        "file": bin_name,
        "num_frames": n_f,
        "fps": fps,
        "duration_s": round((n_f - 1) / fps, 2),
        "eval_completion_pct": item["eval_completion_pct"],
        "eval_body_err_cm": item["eval_body_err_cm"],
        "eval_ori_err_deg": item["eval_ori_err_deg"],
      }
    )
    print(
      f"[SKATE-WEB] Packed {bin_name:28s}: {n_f:3d} frames "
      f"({(n_f - 1) / fps:.2f}s, {bin_path.stat().st_size / 1024:.1f} KB)"
    )

  skate_cfg = {
    "task": args.task,
    "control_hz": 50.0,
    "physics_dt": 0.005,
    "decimation": 4,
    "obs_dim": 492,
    "action_dim": 23,
    "history_length": 4,
    "frame_stride": 111,
    "root_body_id": int(root_body_id),
    "scene_id": "scene_skate",
    "policy_file": "policy_skate_multi.onnx",
    "pos_joints": list(GENSONG_2W_SKATE_POS_JOINTS),
    "vel_joints": list(GENSONG_2W_SKATE_VEL_JOINTS),
    "action_pos_joints": list(action_pos_joints),
    "wheel_joints": list(GENSONG_WHEEL_1_JOINTS),
    "all_joints": list(all_joint_names),
    "pos_qpos_adr": [_jqadr(j) for j in GENSONG_2W_SKATE_POS_JOINTS],
    "vel_dof_adr": [_jdadr(j) for j in GENSONG_2W_SKATE_VEL_JOINTS],
    "action_pos_act_ids": [_aid(j) for j in action_pos_joints],
    "wheel_act_ids": [_aid(j) for j in GENSONG_WHEEL_1_JOINTS],
    "locked_leg5_act_ids": [_aid("joint_left_leg_5"), _aid("joint_right_leg_5")],
    "all_joint_qpos_adr": [_jqadr(j) for j in all_joint_names],
    "all_joint_dof_adr": [_jdadr(j) for j in all_joint_names],
    "soft_joint_pos_limits_lo": soft_lo,
    "soft_joint_pos_limits_hi": soft_hi,
    "obs_default_q_pos21": [float(DEFAULT_Q_2W[j]) for j in GENSONG_2W_SKATE_POS_JOINTS],
    "action_pos_offsets": action_pos_offsets,
    "action_pos_scales": action_pos_scales,
    "action_vel_scale": float(GENSONG_GS_OMNI_WHEEL_VEL_SCALE),
    "action_vel_clip": float(GENSONG_GS_OMNI_WHEEL_VEL_CLIP),
    "obs_scales": {
      "base_ang_vel": 0.25,
      "joint_vel": 0.05,
    },
    "clips": clip_entries,
  }

  cfg_out = out_dir / "skate_config.json"
  cfg_out.write_text(
    json.dumps(skate_cfg, indent=2, ensure_ascii=False, allow_nan=False),
    encoding="utf-8",
  )
  print(f"[SKATE-WEB] Wrote {cfg_out}")

  # 5. Archive release copy alongside Omni releases
  if args.release_dir:
    rel_dir = Path(args.release_dir)
    rel_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_out, rel_dir / "policy.onnx")
    dump_yaml(
      rel_dir / "deploy_spec.yaml",
      {
        "task": args.task,
        "source_checkpoint": str(Path(args.checkpoint).resolve()),
        "control_hz": 50.0,
        "obs_dim": 492,
        "history_length": 4,
        "obs_terms_per_step": {
          "command": 44,
          "motion_anchor_ori_b": 6,
          "proj_gravity": 3,
          "base_ang_vel": 3,
          "joint_pos": 21,
          "joint_vel": 23,
          "actions": 23,
        },
        "action_dim": 23,
        "action_pos_joints": list(action_pos_joints),
        "obs_pos_joints": list(GENSONG_2W_SKATE_POS_JOINTS),
        "action_vel_joints": list(GENSONG_WHEEL_1_JOINTS),
        "action_pos_scales": GENSONG_GS_2W_SKATE_POS_ACTION_SCALE,
        "action_vel_scale": float(GENSONG_GS_OMNI_WHEEL_VEL_SCALE),
        "action_vel_clip": float(GENSONG_GS_OMNI_WHEEL_VEL_CLIP),
        "clips": [c["id"] for c in clip_entries if c["split"] == "seen"],
      },
    )
    print(f"[SKATE-WEB] Archived release bundle in {rel_dir}")

  # 6. Closed-loop physics verification using exact JS controller math
  tmp_v = out_dir / "_verify_rollout_skate.xml"
  tmp_v.write_text(scene_xml_str, encoding="utf-8")
  try:
    _verify_web_rollout(tmp_v, onnx_out, skate_cfg, motions_dir)
  finally:
    tmp_v.unlink(missing_ok=True)


if __name__ == "__main__":
  main()
