"""GMR-style constrained QP-IK dual-arm solver using ``mink`` + ``daqp``.

Solves all 14 dual-arm joints (``arm1..4``, ``wrist1..3`` left & right)
simultaneously in a single quadratic program while enforcing:
- Exact joint configuration limits (including physiological wrist soft bounds)
- Velocity limits for smooth differential IK steps
- Explicit self-collision avoidance (left arm vs right arm, forearms/palms vs
  chest/waist/legs) via ``mink.CollisionAvoidanceLimit``
- Hard equality constraints (``mink.DofFreezingTask``) locking the floating
  base, wheels, legs, waist/chest, head, and dexterous fingers during arm solve
"""

from __future__ import annotations

from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from mjlab.asset_zoo.robots.gensong_handv2.handv2_constants import (
  DEFAULT_Q_HANDV2,
  GENSONG_HANDV2_XML,
  HANDV2_ARM_JOINTS,
  HANDV2_LEFT_ARM_JOINTS,
  HANDV2_RIGHT_ARM_JOINTS,
  HANDV2_SELF_COLLISION_GROUPS,
  HANDV2_UPPER_SAFE_LIMITS,
)


@dataclass
class MinkArmIKConfig:
  """Tuned weights and safety margins for dual-arm mink QP-IK."""

  solver: str = "daqp"
  max_iters: int = 8
  dt: float = 0.05
  damping: float = 4e-3
  # Wrist position task body prefix ("wrist1" is invariant to wrist1/2/3 rotations,
  # eliminating the 8 cm eccentricity coupling of wrist3_link against palm orientation).
  wrist_frame_prefix: str = "wrist1"
  # Task weights
  wrist_pos_cost: float = 12.0
  elbow_pos_cost: float = 5.0
  palm_ori_cost: float = 2.0
  posture_arm_cost: float = 0.14
  posture_arm3_cost: float = 0.35
  posture_wrist1_cost: float = 0.10
  posture_wrist23_cost: float = 0.18
  # Early-exit tolerances
  pos_tol_m: float = 0.004
  ori_tol_rad: float = 0.03
  # Self-collision avoidance (outside accurate full-size STL-fitted hulls)
  enable_collision_avoidance: bool = True
  min_collision_dist_m: float = 0.018
  collision_detect_dist_m: float = 0.14
  collision_gain: float = 0.85
  # Internal QP step velocity limit (rad/s) to prevent sudden branch flips
  qp_vel_limit_rad_s: float = 5.0


class _StrictCollisionAvoidanceLimit(mink.CollisionAvoidanceLimit):
  """Zero-creep collision avoidance limit that actively restores clearance.

  Stock ``mink.CollisionAvoidanceLimit`` sets ``h = +bound_relaxation`` whenever
  ``dist <= min_dist``, allowing the arm to creep inward by ``bound_relaxation``
  on every QP iteration (e.g. 8 iters * 30 Hz = several cm/s straight into the
  chest!). Setting ``h = -push_gain * (min_dist - dist)`` when inside the margin
  both eliminates inward drift and actively pushes limbs back out to ``min_dist``.
  """

  def __init__(self, *args, push_out_gain: float = 0.5, max_push_m: float = 0.012, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self._push_out_gain = float(push_out_gain)
    self._max_push_m = float(max_push_m)

  def compute_qp_inequalities(
    self,
    configuration: mink.Configuration,
    dt: float,
  ) -> mink.Constraint:
    del dt
    model = self.model
    data = configuration.data
    upper_bound = np.full((self.max_num_contacts,), np.inf)
    coefficient_matrix = np.zeros((self.max_num_contacts, model.nv))
    fromto = self._fromto
    normal = self._normal
    jac1 = self._jac1
    jac2 = self._jac2
    distmax = self.collision_detection_distance
    min_dist = self.minimum_distance_from_collisions
    gain = self.gain
    relaxation = self.bound_relaxation

    from mink.limits.collision_avoidance_limit import compute_contact_normal_jacobian

    if self.broadphase and self.max_num_contacts >= self.broadphase_min_pairs:
      indices = self._broadphase_survivors(data)
    else:
      indices = range(self.max_num_contacts)

    for idx in indices:
      geom1_id, geom2_id = self.geom_id_pairs[idx]
      dist = mujoco.mj_geomDistance(model, data, geom1_id, geom2_id, distmax, fromto)
      if abs(dist - distmax) < 1e-12:
        continue
      row = compute_contact_normal_jacobian(
        model, data, geom1_id, geom2_id, fromto, normal, jac1, jac2
      )
      if dist > min_dist:
        upper_bound[idx] = gain * (dist - min_dist) + relaxation
      else:
        # Negative upper bound forces delta_d >= +push > 0 (pushes outward).
        push = min(self._max_push_m, self._push_out_gain * (min_dist - dist))
        upper_bound[idx] = -push + relaxation
      sign = -1.0 if dist >= 0 else 1.0
      coefficient_matrix[idx] = sign * row
    return mink.Constraint(G=coefficient_matrix, h=upper_bound)


class MinkDualArmIK:
  """Constrained 14-DoF dual-arm QP-IK solver powered by ``mink``."""

  def __init__(self, cfg: MinkArmIKConfig | None = None) -> None:
    self.cfg = cfg or MinkArmIKConfig()
    self._model = mujoco.MjModel.from_xml_path(str(GENSONG_HANDV2_XML))

    # Enforce canonical physiological limits on ALL 14 dual-arm joints inside the
    # internal IK model so mink.ConfigurationLimit eliminates 180/360 shoulder spin.
    self._jnt_qadr: dict[str, int] = {}
    self._jnt_dadr: dict[str, int] = {}
    for jid in range(self._model.njnt):
      jname = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, jid)
      if not jname:
        continue
      self._jnt_qadr[jname] = int(self._model.jnt_qposadr[jid])
      self._jnt_dadr[jname] = int(self._model.jnt_dofadr[jid])
      if jname in HANDV2_ARM_JOINTS and jname in HANDV2_UPPER_SAFE_LIMITS:
        hw_lo, hw_hi = self._model.jnt_range[jid]
        sf_lo, sf_hi = HANDV2_UPPER_SAFE_LIMITS[jname]
        self._model.jnt_range[jid] = [
          max(float(hw_lo) + 0.005, float(sf_lo)),
          min(float(hw_hi) - 0.005, float(sf_hi)),
        ]
      elif jname in HANDV2_ARM_JOINTS and self._model.jnt_limited[jid]:
        lo, hi = self._model.jnt_range[jid]
        self._model.jnt_range[jid] = [float(lo) + 0.005, float(hi) - 0.005]

    self._config = mink.Configuration(self._model)
    self._arm_dofs = [self._jnt_dadr[j] for j in HANDV2_ARM_JOINTS]
    arm_dof_set = set(self._arm_dofs)
    self._frozen_dofs = [d for d in range(self._model.nv) if d not in arm_dof_set]

    # Build nominal q0 vector aligned with DEFAULT_Q_HANDV2.
    q0 = self._config.q.copy()
    q0[2] = 0.002
    for jname, val in DEFAULT_Q_HANDV2.items():
      if jname in self._jnt_qadr:
        q0[self._jnt_qadr[jname]] = val
    self._q_nominal = q0
    self._config.update(q0)

    # Frame tasks (left & right elbow, wrist1 pivot, palm site).
    wr_l_name = f"{self.cfg.wrist_frame_prefix}_left_link"
    wr_r_name = f"{self.cfg.wrist_frame_prefix}_right_link"
    self._tasks_by_side = {
      "left": {
        "elbow": mink.FrameTask(
          frame_name="arm4_left_link",
          frame_type="body",
          position_cost=self.cfg.elbow_pos_cost,
          orientation_cost=0.0,
          gain=1.0,
          lm_damping=1e-2,
        ),
        "wrist": mink.FrameTask(
          frame_name=wr_l_name,
          frame_type="body",
          position_cost=self.cfg.wrist_pos_cost,
          orientation_cost=0.0,
          gain=1.0,
          lm_damping=1e-2,
        ),
        "palm": mink.FrameTask(
          frame_name="hand_base_link",
          frame_type="site",
          position_cost=0.0,
          orientation_cost=self.cfg.palm_ori_cost,
          gain=1.0,
          lm_damping=2e-2,
        ),
      },
      "right": {
        "elbow": mink.FrameTask(
          frame_name="arm4_right_link",
          frame_type="body",
          position_cost=self.cfg.elbow_pos_cost,
          orientation_cost=0.0,
          gain=1.0,
          lm_damping=1e-2,
        ),
        "wrist": mink.FrameTask(
          frame_name=wr_r_name,
          frame_type="body",
          position_cost=self.cfg.wrist_pos_cost,
          orientation_cost=0.0,
          gain=1.0,
          lm_damping=1e-2,
        ),
        "palm": mink.FrameTask(
          frame_name="hand_base_right_link",
          frame_type="site",
          position_cost=0.0,
          orientation_cost=self.cfg.palm_ori_cost,
          gain=1.0,
          lm_damping=2e-2,
        ),
      },
    }

    # Per-DoF posture regularization weights (stronger on arm3 roll & wrist2/3 to prevent spin).
    posture_cost = np.zeros(self._model.nv, dtype=np.float64)
    for j in HANDV2_ARM_JOINTS:
      d = self._jnt_dadr[j]
      if j.startswith("arm3_"):
        posture_cost[d] = self.cfg.posture_arm3_cost
      elif j.startswith("wrist1_"):
        posture_cost[d] = self.cfg.posture_wrist1_cost
      elif j.startswith("wrist2_") or j.startswith("wrist3_"):
        posture_cost[d] = self.cfg.posture_wrist23_cost
      else:
        posture_cost[d] = self.cfg.posture_arm_cost
    self._posture_task = mink.PostureTask(
      model=self._model,
      cost=posture_cost,
      gain=0.5,
      lm_damping=1e-3,
    )
    self._posture_task.set_target(self._q_nominal)

    self._all_tasks: list[mink.Task] = [
      self._tasks_by_side["left"]["wrist"],
      self._tasks_by_side["left"]["elbow"],
      self._tasks_by_side["left"]["palm"],
      self._tasks_by_side["right"]["wrist"],
      self._tasks_by_side["right"]["elbow"],
      self._tasks_by_side["right"]["palm"],
      self._posture_task,
    ]

    # Equality constraint: strictly freeze everything except the 14 dual-arm DoFs.
    self._constraints: list[mink.Task] = [
      mink.DofFreezingTask(self._model, dof_indices=self._frozen_dofs, gain=1.0)
    ]

    # Inequality limits: joint limits, velocity limits, self-collision avoidance.
    # min_distance_from_limits=0.0 avoids infeasibility on frozen joints resting at 0.0.
    self._limits_no_col: list[mink.Limit] = [
      mink.ConfigurationLimit(self._model, gain=0.95, min_distance_from_limits=0.0),
      mink.VelocityLimit(
        self._model,
        velocities={j: self.cfg.qp_vel_limit_rad_s for j in HANDV2_ARM_JOINTS},
      ),
    ]
    self._limits: list[mink.Limit] = list(self._limits_no_col)
    self._limits_soft_col: list[mink.Limit] = list(self._limits_no_col)
    self._collision_pairs = [
      (list(grp_a), list(grp_b)) for grp_a, grp_b in HANDV2_SELF_COLLISION_GROUPS
    ]
    if self.cfg.enable_collision_avoidance:
      # Enable bit 2 affinity on the internal IK model so mink.CollisionAvoidanceLimit
      # monitors all 85 arm-arm, arm-torso, arm-head, arm-leg, and palm-shoulder pairs.
      for grp_a, grp_b in self._collision_pairs:
        for gname in (*grp_a, *grp_b):
          gid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gname)
          if gid >= 0:
            self._model.geom_contype[gid] |= 2
            self._model.geom_conaffinity[gid] |= 2
      self._limits.append(
        _StrictCollisionAvoidanceLimit(
          model=self._model,
          geom_pairs=self._collision_pairs,
          gain=self.cfg.collision_gain,
          minimum_distance_from_collisions=self.cfg.min_collision_dist_m,
          collision_detection_distance=self.cfg.collision_detect_dist_m,
          bound_relaxation=0.0,
          push_out_gain=0.55,
          max_push_m=0.012,
        )
      )
      self._limits_soft_col.append(
        _StrictCollisionAvoidanceLimit(
          model=self._model,
          geom_pairs=self._collision_pairs,
          gain=0.75,
          minimum_distance_from_collisions=0.008,
          collision_detection_distance=self.cfg.collision_detect_dist_m,
          bound_relaxation=0.0,
          push_out_gain=0.35,
          max_push_m=0.008,
        )
      )

    # Pre-lookup body/site/geom IDs for fast metrics & clearance diagnostics.
    self._wr_bids = {
      "left": mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, wr_l_name),
      "right": mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, wr_r_name),
    }
    self._pa_sids = {
      "left": mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "hand_base_link"),
      "right": mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "hand_base_right_link"),
    }
    self._geom_id_pairs: list[tuple[int, int]] = []
    for grp_a, grp_b in self._collision_pairs:
      for ga in grp_a:
        ia = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, ga)
        for gb in grp_b:
          ib = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_GEOM, gb)
          if ia >= 0 and ib >= 0:
            self._geom_id_pairs.append((ia, ib))

    # Dedicated posture task for fast collision-escape projection on post-filter poses.
    proj_cost = np.zeros(self._model.nv, dtype=np.float64)
    for j in HANDV2_ARM_JOINTS:
      proj_cost[self._jnt_dadr[j]] = 1.0
    self._proj_posture_task = mink.PostureTask(
      model=self._model, cost=proj_cost, gain=1.0, lm_damping=1e-2
    )

  def compute_min_clearance(self) -> float:
    """Return minimum signed distance (m) across all monitored self-collision pairs."""
    min_d = 1.0
    fromto = np.zeros(6, dtype=np.float64)
    for ia, ib in self._geom_id_pairs:
      d = mujoco.mj_geomDistance(self._model, self._config.data, ia, ib, 0.5, fromto)
      if d < min_d:
        min_d = float(d)
    return min_d

  def compute_min_clearance_for_q(self, q_dict: dict[str, float]) -> float:
    """Evaluate exact minimum self-collision clearance (m) for an arbitrary joint dict."""
    q = self._q_nominal.copy()
    for jname, val in q_dict.items():
      if jname in self._jnt_qadr:
        q[self._jnt_qadr[jname]] = val
    self._config.update(q)
    return self.compute_min_clearance()

  def project_collision_free(
    self,
    q_dict: dict[str, float],
    min_dist_m: float = 0.008,
    max_iters: int = 6,
  ) -> tuple[dict[str, float], float]:
    """Project arm joints to the nearest self-collision-free configuration if needed."""
    q = self._q_nominal.copy()
    for jname, val in q_dict.items():
      if jname in self._jnt_qadr:
        q[self._jnt_qadr[jname]] = val
    for j in HANDV2_ARM_JOINTS:
      jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, j)
      lo, hi = self._model.jnt_range[jid]
      adr = self._jnt_qadr[j]
      q[adr] = float(np.clip(q[adr], lo + 1e-4, hi - 1e-4))
    self._config.update(q)
    clr = self.compute_min_clearance()
    if clr >= min_dist_m or not self.cfg.enable_collision_avoidance:
      return {j: float(q[self._jnt_qadr[j]]) for j in HANDV2_ARM_JOINTS}, clr

    self._proj_posture_task.set_target(q)
    for _ in range(max_iters):
      try:
        vel = mink.solve_ik(
          configuration=self._config,
          tasks=[self._proj_posture_task],
          dt=0.05,
          solver=self.cfg.solver,
          damping=1e-2,
          limits=self._limits,
          constraints=self._constraints,
        )
      except mink.NoSolutionFound:
        try:
          vel = mink.solve_ik(
            configuration=self._config,
            tasks=[self._proj_posture_task],
            dt=0.05,
            solver=self.cfg.solver,
            damping=3e-2,
            limits=self._limits_soft_col,
            constraints=self._constraints,
          )
        except mink.NoSolutionFound:
          break
      self._config.integrate_inplace(vel, 0.05)
      clr = self.compute_min_clearance()
      if clr >= min_dist_m:
        break
    return {j: float(self._config.q[self._jnt_qadr[j]]) for j in HANDV2_ARM_JOINTS}, clr

  def solve(
    self,
    q_init: dict[str, float],
    arm_targets_w: dict[str, dict[str, np.ndarray | None] | None],
  ) -> tuple[dict[str, float], dict[str, float], float]:
    """Solve coupled dual-arm QP-IK from warm-started ``q_init``.

    Args:
      q_init: Full joint dictionary including current waist/chest & warm-start arms.
      arm_targets_w: Mapping ``{"left": {...}, "right": {...}}`` where each entry is
        either ``None`` (occluded/hold) or a dict with:
        - ``"p_elbow"``: (3,) desired world position of ``arm4_*_link``
        - ``"p_wrist"``: (3,) desired world position of ``wrist3_*_link``
        - ``"r_palm"``: optional (3, 3) desired world orientation of palm site

    Returns:
      ``(arm_q_dict, wrist_err_by_side_m, min_self_clearance_m)``
    """
    q = self._q_nominal.copy()
    for jname, val in q_init.items():
      if jname in self._jnt_qadr:
        q[self._jnt_qadr[jname]] = val
    # Clip warm-start inside internal physiological bounds to satisfy ConfigurationLimit.
    for j in HANDV2_ARM_JOINTS:
      jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, j)
      lo, hi = self._model.jnt_range[jid]
      adr = self._jnt_qadr[j]
      q[adr] = float(np.clip(q[adr], lo + 1e-4, hi - 1e-4))
    self._config.update(q)

    # Update posture reference with current waist/chest/head/hands so only arms pull toward neutral.
    q_posture = q.copy()
    for j in HANDV2_ARM_JOINTS:
      q_posture[self._jnt_qadr[j]] = DEFAULT_Q_HANDV2[j]
    self._posture_task.set_target(q_posture)

    active_sides: list[str] = []
    for side in ("left", "right"):
      spec = arm_targets_w.get(side)
      t_el = self._tasks_by_side[side]["elbow"]
      t_wr = self._tasks_by_side[side]["wrist"]
      t_pa = self._tasks_by_side[side]["palm"]
      if spec is None:
        t_el.set_position_cost(0.0)
        t_wr.set_position_cost(0.0)
        t_pa.set_orientation_cost(0.0)
        t_el.set_target_from_configuration(self._config)
        t_wr.set_target_from_configuration(self._config)
        t_pa.set_target_from_configuration(self._config)
        continue

      active_sides.append(side)
      p_el = np.asarray(spec["p_elbow"], dtype=np.float64)
      p_wr = np.asarray(spec["p_wrist"], dtype=np.float64)
      r_pa = spec.get("r_palm")

      t_el.set_position_cost(self.cfg.elbow_pos_cost)
      t_wr.set_position_cost(self.cfg.wrist_pos_cost)
      t_el.set_target(mink.SE3.from_translation(p_el))
      t_wr.set_target(mink.SE3.from_translation(p_wr))

      if r_pa is not None:
        t_pa.set_orientation_cost(self.cfg.palm_ori_cost)
        rot = mink.SO3.from_matrix(np.asarray(r_pa, dtype=np.float64))
        t_pa.set_target(mink.SE3.from_rotation(rot))
      else:
        t_pa.set_orientation_cost(0.0)
        t_pa.set_target_from_configuration(self._config)

    if active_sides:
      for _ in range(self.cfg.max_iters):
        try:
          vel = mink.solve_ik(
            configuration=self._config,
            tasks=self._all_tasks,
            dt=self.cfg.dt,
            solver=self.cfg.solver,
            damping=self.cfg.damping,
            limits=self._limits,
            constraints=self._constraints,
          )
        except mink.NoSolutionFound:
          # Never drop self-collision avoidance on QP infeasibility; relax to
          # tighter clearance margin first, then fall back to pure posture escape.
          try:
            vel = mink.solve_ik(
              configuration=self._config,
              tasks=self._all_tasks,
              dt=self.cfg.dt,
              solver=self.cfg.solver,
              damping=max(self.cfg.damping * 5.0, 2e-2),
              limits=self._limits_soft_col,
              constraints=self._constraints,
            )
          except mink.NoSolutionFound:
            try:
              vel = mink.solve_ik(
                configuration=self._config,
                tasks=[self._posture_task],
                dt=self.cfg.dt,
                solver=self.cfg.solver,
                damping=5e-2,
                limits=self._limits_soft_col,
                constraints=self._constraints,
              )
            except mink.NoSolutionFound:
              break
        self._config.integrate_inplace(vel, self.cfg.dt)

        # Check convergence across active wrists (and palms when active).
        max_pos_err = 0.0
        max_ori_err = 0.0
        for side in active_sides:
          spec = arm_targets_w[side]
          assert spec is not None
          p_cur = self._config.data.xpos[self._wr_bids[side]]
          max_pos_err = max(max_pos_err, float(np.linalg.norm(spec["p_wrist"] - p_cur)))
          if spec.get("r_palm") is not None:
            e_pa = self._tasks_by_side[side]["palm"].compute_error(self._config)
            max_ori_err = max(max_ori_err, float(np.linalg.norm(e_pa[3:])))
        if max_pos_err < self.cfg.pos_tol_m and max_ori_err < self.cfg.ori_tol_rad:
          break

    # Extract solved arm joint angles & wrist tracking errors.
    arm_out: dict[str, float] = {}
    for j in HANDV2_LEFT_ARM_JOINTS + HANDV2_RIGHT_ARM_JOINTS:
      arm_out[j] = float(self._config.q[self._jnt_qadr[j]])

    errs = {"left": 0.0, "right": 0.0}
    for side in active_sides:
      spec = arm_targets_w[side]
      assert spec is not None
      p_cur = self._config.data.xpos[self._wr_bids[side]]
      errs[side] = float(np.linalg.norm(spec["p_wrist"] - p_cur))

    clearance = self.compute_min_clearance()
    return arm_out, errs, clearance
