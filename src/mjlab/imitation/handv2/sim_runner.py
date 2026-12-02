"""Standalone MuJoCo physics runner for gensong_handv2 upper-body imitation."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  DEFAULT_Q_HANDV2,
  GENSONG_HANDV2_SCENE_XML,
  HANDV2_ALL_ACTUATED_JOINTS,
  HANDV2_HAND_JOINTS,
  HANDV2_HEAD_JOINTS,
  HANDV2_MAPPED_JOINTS,
  HANDV2_SELF_COLLISION_PAIRS,
  HANDV2_UPPER_RL_JOINTS,
)
from mjlab.imitation.handv2.rl_controller import (
  Handv2UpperRLController,
  find_latest_handv2_rl_checkpoint,
)


class Handv2MuJoCoRunner:
  """Steps gensong_handv2 in MuJoCo with locked legs/wheels and mapped 31-DoF targets.

  When an RL checkpoint is loaded (``rl_checkpoint="auto"`` or explicit path) and
  ``use_rl=True``, the 17-DoF waist/chest + dual-arm targets are processed by the
  50 Hz causal residual RL policy while hands (12-DoF) and head (2-DoF) follow
  retargeter PD targets directly.
  """

  def __init__(
    self,
    scene_xml: str | Path = GENSONG_HANDV2_SCENE_XML,
    render_width: int = 640,
    render_height: int = 480,
    enable_renderer: bool = True,
    rl_checkpoint: str | Path | None = None,
    use_rl: bool = True,
  ) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
    self.data = mujoco.MjData(self.model)
    self._guard_data = mujoco.MjData(self.model)
    self._renderer: mujoco.Renderer | None = None
    self._vopt_default = mujoco.MjvOption()
    self._vopt_collision = mujoco.MjvOption()
    self._vopt_collision.geomgroup[5] = 1
    if enable_renderer:
      self._renderer = mujoco.Renderer(
        self.model, height=render_height, width=render_width
      )

    # Pre-lookup all 85 self-collision geom pairs for live contact telemetry
    # and the RL residual safety guard.
    self._self_col_pairs: list[tuple[int, int]] = []
    self._self_col_pair_set: set[tuple[int, int]] = set()
    for ga, gb in HANDV2_SELF_COLLISION_PAIRS:
      ia = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, ga)
      ib = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gb)
      if ia >= 0 and ib >= 0:
        self._self_col_pairs.append((ia, ib))
        self._self_col_pair_set.add((min(ia, ib), max(ia, ib)))

    # Map joint name -> actuator index and qpos address.
    self._jnt_to_act: dict[str, int] = {}
    for i in range(self.model.nu):
      jid = int(self.model.actuator_trnid[i, 0])
      jname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
      if jname:
        self._jnt_to_act[jname] = i

    self._jnt_to_qadr: dict[str, int] = {}
    for jname in HANDV2_ALL_ACTUATED_JOINTS:
      jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
      if jid >= 0:
        self._jnt_to_qadr[jname] = int(self.model.jnt_qposadr[jid])

    self._upper_act_ids = [self._jnt_to_act[j] for j in HANDV2_UPPER_RL_JOINTS]
    self._upper_qadrs = np.array(
      [self._jnt_to_qadr[j] for j in HANDV2_UPPER_RL_JOINTS], dtype=np.int32
    )
    self._palm_l_sid = mujoco.mj_name2id(
      self.model, mujoco.mjtObj.mjOBJ_SITE, "hand_base_link"
    )
    self._palm_r_sid = mujoco.mj_name2id(
      self.model, mujoco.mjtObj.mjOBJ_SITE, "hand_base_right_link"
    )

    # Optional 50 Hz causal residual RL controller
    self._rl: Handv2UpperRLController | None = None
    self.use_rl: bool = False
    ckpt_path: Path | None = None
    if rl_checkpoint == "auto":
      ckpt_path = find_latest_handv2_rl_checkpoint()
    elif rl_checkpoint is not None:
      ckpt_path = Path(rl_checkpoint)
    if ckpt_path is not None and ckpt_path.is_file():
      self._rl = Handv2UpperRLController(ckpt_path, self.model)
      self.use_rl = bool(use_rl)

    self._ctrl_accum_s = 0.0
    self.reset()

  @property
  def has_rl_policy(self) -> bool:
    return self._rl is not None

  @property
  def rl_checkpoint_path(self) -> Path | None:
    return None if self._rl is None else self._rl.checkpoint_path

  def reset(self) -> None:
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[2] = 0.002
    for jname, val in DEFAULT_Q_HANDV2.items():
      if jname in self._jnt_to_qadr:
        self.data.qpos[self._jnt_to_qadr[jname]] = val
      if jname in self._jnt_to_act:
        self.data.ctrl[self._jnt_to_act[jname]] = val
    mujoco.mj_forward(self.model, self.data)
    # Settle wheels cleanly onto floor (0.2s)
    for _ in range(100):
      mujoco.mj_step(self.model, self.data)
    if self._rl is not None:
      self._rl.reset()
    self._ctrl_accum_s = 0.0

  def get_live_joint_positions(self) -> dict[str, float]:
    return {
      jname: float(self.data.qpos[qadr])
      for jname, qadr in self._jnt_to_qadr.items()
    }

  def get_mapped_qpos(self) -> np.ndarray:
    return np.array(
      [self.data.qpos[self._jnt_to_qadr[j]] for j in HANDV2_MAPPED_JOINTS],
      dtype=np.float32,
    )

  def get_upper_qpos(self) -> np.ndarray:
    return self.data.qpos[self._upper_qadrs].astype(np.float32).copy()

  def get_upper_tracking_err_rad(self, joint_targets: dict[str, float]) -> float:
    q_ref = np.array(
      [joint_targets.get(j, DEFAULT_Q_HANDV2[j]) for j in HANDV2_UPPER_RL_JOINTS],
      dtype=np.float32,
    )
    q_cur = self.data.qpos[self._upper_qadrs].astype(np.float32)
    return float(np.mean(np.abs(q_ref - q_cur)))

  def get_palm_positions(self) -> tuple[np.ndarray, np.ndarray]:
    return (
      self.data.site_xpos[self._palm_l_sid].copy().astype(np.float32),
      self.data.site_xpos[self._palm_r_sid].copy().astype(np.float32),
    )

  def _compute_min_clearance(self, data: mujoco.MjData) -> float:
    min_d = 1.0
    fromto = np.zeros(6, dtype=np.float64)
    for ia, ib in self._self_col_pairs:
      d = mujoco.mj_geomDistance(self.model, data, ia, ib, 0.5, fromto)
      if d < min_d:
        min_d = float(d)
    return min_d

  def get_self_collision_stats(self) -> tuple[int, float]:
    """Return ``(active_self_contact_count, min_live_clearance_m)`` from MuJoCo."""
    n_sc = 0
    for i in range(int(self.data.ncon)):
      c = self.data.contact[i]
      g1, g2 = int(c.geom1), int(c.geom2)
      if (min(g1, g2), max(g1, g2)) in self._self_col_pair_set:
        n_sc += 1
    return n_sc, self._compute_min_clearance(self.data)

  def _guard_rl_cmd(self, q_ref_upper: np.ndarray, q_cmd: np.ndarray) -> np.ndarray:
    """Smoothly attenuate RL residual near self-collision without discrete jumps."""
    live_clr = self._compute_min_clearance(self.data)
    if live_clr >= 0.08:
      return q_cmd
    residual = q_cmd - q_ref_upper
    # Smoothly ramp down RL residual as live clearance approaches the safety margin.
    alpha_max = float(np.clip((live_clr - 0.010) / 0.035, 0.0, 1.0))
    cand = q_ref_upper + alpha_max * residual
    self._guard_data.qpos[:] = self.data.qpos
    self._guard_data.qpos[self._upper_qadrs] = cand
    mujoco.mj_kinematics(self.model, self._guard_data)
    if self._compute_min_clearance(self._guard_data) >= 0.008:
      return cand
    if alpha_max <= 1e-4:
      return q_ref_upper
    # Continuous binary search on [0, alpha_max] for the largest safe residual scale.
    lo_a, hi_a = 0.0, alpha_max
    best_a = 0.0
    for _ in range(5):
      mid_a = 0.5 * (lo_a + hi_a)
      c_try = q_ref_upper + mid_a * residual
      self._guard_data.qpos[:] = self.data.qpos
      self._guard_data.qpos[self._upper_qadrs] = c_try
      mujoco.mj_kinematics(self.model, self._guard_data)
      if self._compute_min_clearance(self._guard_data) >= 0.008:
        best_a = mid_a
        lo_a = mid_a
      else:
        hi_a = mid_a
    return q_ref_upper + best_a * residual

  def step(self, joint_targets: dict[str, float], duration_s: float) -> None:
    """Apply joint targets (via 50 Hz RL policy or direct PD) and step physics."""
    # Enforce hard lock on wheels & leg_low / leg_up.
    self.data.ctrl[self._jnt_to_act["wheel_drive_left_joint"]] = 0.0
    self.data.ctrl[self._jnt_to_act["wheel_drive_right_joint"]] = 0.0
    self.data.ctrl[self._jnt_to_act["leg_low_joint"]] = 0.0
    self.data.ctrl[self._jnt_to_act["leg_up_joint"]] = 0.0

    # Hands (12-DoF) and Head (2-DoF) always follow retargeter targets directly.
    for jname in HANDV2_HAND_JOINTS + HANDV2_HEAD_JOINTS:
      if jname in joint_targets and jname in self._jnt_to_act:
        self.data.ctrl[self._jnt_to_act[jname]] = joint_targets[jname]

    q_ref_upper = np.array(
      [joint_targets.get(j, DEFAULT_Q_HANDV2[j]) for j in HANDV2_UPPER_RL_JOINTS],
      dtype=np.float32,
    )
    dt_sim = float(self.model.opt.timestep)
    n_steps = max(1, int(round(duration_s / dt_sim)))

    if self.use_rl and self._rl is not None:
      ctrl_steps = max(1, int(round(self._rl.CONTROL_DT / dt_sim)))
      remaining = n_steps
      while remaining > 0:
        q_cmd = self._rl.step(self.data, q_ref_upper, dt_ctrl=self._rl.CONTROL_DT)
        q_cmd = self._guard_rl_cmd(q_ref_upper, q_cmd)
        for aid, val in zip(self._upper_act_ids, q_cmd, strict=True):
          self.data.ctrl[aid] = float(val)
        chunk = min(ctrl_steps, remaining)
        for _ in range(chunk):
          mujoco.mj_step(self.model, self.data)
        remaining -= chunk
    else:
      for aid, val in zip(self._upper_act_ids, q_ref_upper, strict=True):
        self.data.ctrl[aid] = float(val)
      for _ in range(n_steps):
        mujoco.mj_step(self.model, self.data)

  def render(
    self, camera: str = "front_view", show_collision_geoms: bool = False
  ) -> np.ndarray:
    assert self._renderer is not None, "Renderer not enabled"
    vopt = self._vopt_collision if show_collision_geoms else self._vopt_default
    self._renderer.update_scene(self.data, camera=camera, scene_option=vopt)
    return self._renderer.render()

  def close(self) -> None:
    if self._renderer is not None:
      self._renderer.close()
      self._renderer = None
