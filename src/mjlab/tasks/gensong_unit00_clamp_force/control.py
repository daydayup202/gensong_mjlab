"""100 Hz force command and residual, with a 500 Hz guarded torque loop."""

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import BODY_JOINTS, FLANGES
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.tasks.gensong_unit00_tracking.mdp.actions import UNIT00_PD_KD, UNIT00_PD_KP
from mjlab.tasks.gensong_unit00_tracking.mdp.sim2real import (
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  UNIT00_JOINT_Q_MAX,
  UNIT00_JOINT_Q_MIN,
  UNIT00_REAL_SYSID_DAMPING,
  UNIT00_REAL_SYSID_FRICTION_NM,
)
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from .physics import CAP, CENTER, TCP, solve

GRID = np.arange(235, 566, 5) * 0.001
LIFT = 0.04
FT_NOISE = (0.75,) * 3 + (0.05,) * 3
FT_SCALE = (30.0,) * 3 + (3.0,) * 3
BIAS_RATE = 2.5
BIAS_MIN = -35.0
BIAS_MAX = 45.0
SLEW = 4.0
OPEN = -25.0
SOFTEN = 0.90
APPROACH_DAMPING = 1500.0
APPROACH_THRESH = 0.03
SAG_GAIN = 0.06
SAG_CLIP = 0.12
BASE_DIM = 62
ALPHA = 1.15


@dataclass(kw_only=True)
class ClampCfg(ActionTermCfg):
  entity_name: str = "robot"
  tcp: TCP = TCP()
  use_wrist_ft_obs: bool = False

  def build(self, env: ManagerBasedRlEnv):
    return Clamp(self, env)


class Clamp(ActionTerm):
  @property
  def action_dim(self):
    return 1

  def __init__(self, cfg: ClampCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.ft = cfg.use_wrist_ft_obs

    def tensor(v):
      return torch.as_tensor(np.asarray(v), device=self.device, dtype=torch.float32)

    def zeros(k=1):
      return torch.zeros((self.num_envs, k), device=self.device)

    self.ids = torch.tensor(
      self._entity.find_joints(BODY_JOINTS, preserve_order=True)[0], device=self.device
    )
    self.flange = self._entity.find_bodies(FLANGES, preserve_order=True)[0]
    self.offset = tensor([cfg.tcp.frame(i)[0] for i in range(2)])
    self.kp, self.kd, self.cap = map(tensor, (UNIT00_PD_KP, UNIT00_PD_KD, CAP))
    self.lo, self.hi, self.slew = map(
      tensor, (UNIT00_JOINT_Q_MIN, UNIT00_JOINT_Q_MAX, DEFAULT_RESIDUAL_SLEW_RATE_RAD_S)
    )
    self.real = tuple(
      tensor(v) for v in (UNIT00_REAL_SYSID_FRICTION_NM, UNIT00_REAL_SYSID_DAMPING)
    )
    self.noise, self.scale = tensor(FT_NOISE), tensor(FT_SCALE)
    self.center = tensor(CENTER)
    self.rng = torch.Generator(device=self.device).manual_seed(
      int(env.cfg.seed or 0) + 75
    )
    low = [solve(float(w), cfg.tcp) for w in GRID]
    high = [solve(float(w), cfg.tcp, LIFT) for w in GRID]
    self.initial = tensor([solve(float(w + 0.024), cfg.tcp).q for w in GRID])
    # Linear load dependence makes the two mass endpoints sufficient for
    # bounding every mass at each reference pose. Supported grasps need only m=0.
    self.limit = min(60.0, *(p.interval(0.0)[1] for p in low))
    self.lift_limit = min(
      self.limit, *(p.interval(m)[1] for p in low + high for m in (0.0, 6.0))
    )
    if self.limit <= 0 or any(p.interval(0.0)[0] > 0 for p in low):
      raise ValueError("No safe supported command interval")
    if any(p.interval(6.0)[0] > 0 for p in low + high):
      self.lift_limit = 0.0

    def bank(poses):
      return tensor([[p.q, p.gravity, p.inward.sum(0)] for p in poses])

    self.low, self.high = bank(low), bank(high)
    self.jac = zeros(38).view(-1, 2, 19)
    self.j0 = torch.zeros_like(self.jac)
    self.j1 = torch.zeros_like(self.jac)
    self.axes = tensor([p.inward for p in low + high])
    self.axes[:, :, :5] = 0
    self.start = zeros(57).view(-1, 3, 19)
    self.finish = torch.zeros_like(self.start)
    self.ref = torch.zeros_like(self.start)
    (
      self.mass,
      self.mu,
      self.tc,
      self.width,
      self.crush,
      self.goal,
      self.cmd,
      self.bias,
      self.effort,
      self.lift,
      self.clock,
      self._raw,
    ) = [zeros() for _ in range(12)]
    self.previous = zeros(19)
    self.delta = zeros(19)
    self.q_int = zeros(19)
    self.drift = zeros(12).view(-1, 2, 6)
    self.manual = torch.full_like(self.cmd, float("nan"))
    self.plan = zeros(5)
    self.ramp = zeros()
    self.transport = zeros()

  @property
  def raw_action(self):
    return self._raw

  def command(self, force_n: torch.Tensor):
    """Override the schedule with a per-environment continuously updated setpoint."""
    self.manual.copy_(force_n.reshape(-1, 1).clamp(min=0).minimum(self.crush))
    self.transport.zero_()
    self.update_reference()

  def update_reference(self):
    phase = (self.clock / 65).clamp(0, 3.999)
    k = phase.long()
    a = self.plan.gather(1, k)
    b = self.plan.gather(1, k + 1)
    auto = a + (b - a) * ((phase - k) * 2).clamp(max=1) * self.ramp
    auto = torch.where(self.clock >= 260, self.plan[:, 4:], auto)
    self.goal.copy_(torch.where(self.manual.isnan(), auto, self.manual))
    self.lift.copy_(self.transport * ((self.clock - 80) / 90).clamp(0, 1))
    self.jac.copy_(torch.lerp(self.j0, self.j1, self.lift.unsqueeze(2)))
    self.ref.copy_(torch.lerp(self.start, self.finish, self.lift.unsqueeze(2)))

  def process_actions(self, actions):
    self._raw.copy_(actions.clamp(-1.0, 1.0))
    self.cmd.copy_(self.goal)
    q = self._entity.data.joint_pos[:, self.ids]
    self.previous.copy_(q - self.ref[:, 0])
    self.bias.copy_(
      torch.where(
        self.cmd > 0,
        (self.bias + BIAS_RATE * self._raw).clamp(BIAS_MIN, BIAS_MAX),
        0.0,
      )
    )
    target = torch.where(self.cmd > 0, self.cmd + self.bias, OPEN)
    self.effort.add_((target - self.effort).clamp(-SLEW, SLEW))
    # Equivalent PD offset for the inward virtual wrench. Limit slew before PT spill.
    desired = self.effort * self.ref[:, 2] / self.kp
    self.delta.add_((desired - self.delta).clamp(-self.slew * 0.01, self.slew * 0.01))
    # Orthogonal-to-normal proprioceptive sag integral on arm joints during lift.
    e_q = self.ref[:, 0] - q
    j = self.jac
    j_norm2 = j.square().sum(2).clamp(min=1e-8)
    e_perp = e_q - (((j * e_q[:, None]).sum(2) / j_norm2)[:, :, None] * j).sum(1)
    e_perp[:, :5] = 0.0
    self.q_int.copy_(
      torch.where(
        self.lift > 0,
        (self.q_int + SAG_GAIN * e_perp).clamp(-SAG_CLIP, SAG_CLIP),
        self.q_int * 0.9,
      )
    )
    self.clock.add_(1)
    self.drift.add_(
      torch.randn(self.drift.shape, device=self.device, generator=self.rng)
      * self.noise
      * 0.015
    )

  def apply_actions(self):
    q = self._entity.data.joint_pos[:, self.ids]
    v = self._entity.data.joint_vel[:, self.ids]
    raw = self.ref[:, 0] + self.delta + self.q_int
    guarded = raw.clamp(self.lo, self.hi)
    ff = self.ref[:, 1] + self.kp * (raw - guarded)
    # Reduce only normal stiffness, preserving tangential support. Dissipate
    # excess approach speed even when the outer policy is saturated.
    j = self.jac
    dx = (j * (q - self.ref[:, 0])[:, None]).sum(2)
    speed = (j * v[:, None]).sum(2)
    compliance = (j.square() / self.kp).sum(2).clamp(min=1e-6)
    correction = (
      SOFTEN * dx / compliance - APPROACH_DAMPING * (speed - APPROACH_THRESH).relu()
    )
    ff = ff + (j * correction[:, :, None]).sum(1)
    tau = (self.kp * (guarded - q) - self.kd * v + ff).clamp(-self.cap, self.cap)
    self._entity.set_joint_effort_target(tau, joint_ids=self.ids)


def state(env: ManagerBasedRlEnv):
  return cast(Clamp, env.action_manager.get_term("clamp"))


@requires_model_fields(
  "body_mass",
  "body_inertia",
  "geom_size",
  "geom_aabb",
  "geom_rbound",
  "geom_solref",
  "geom_friction",
  "dof_damping",
  "dof_frictionloss",
  recompute=RecomputeLevel.set_const,
)
def randomize(env: ManagerBasedRlEnv, env_ids: torch.Tensor):
  c = state(env)
  n = len(env_ids)

  def rand(k=1):
    return torch.rand(n, k, device=c.device, generator=c.rng)

  width = 0.25 + 0.30 * rand()
  mass = 0.2 + 5.8 * rand()
  mu = 0.35 + 0.65 * rand()
  tc = 0.005 + 0.025 * rand()
  # Width measurement quantized to 5 mm IK grid within the calibration bounds.
  idx = (
    (((width - 0.235) / 0.005).ceil() + torch.floor(rand() * 6) - 3)
    .long()
    .squeeze(1)
    .clamp(0, len(GRID) - 1)
  )
  c.width[env_ids] = 0.235 + 0.005 * idx[:, None]
  c.j0[env_ids] = c.axes[idx]
  c.j1[env_ids] = c.axes[idx + len(GRID)]
  c.start[env_ids] = c.low[idx]
  c.finish[env_ids] = c.high[idx]
  c.mass[env_ids], c.mu[env_ids], c.tc[env_ids] = mass, mu, tc
  c.clock[env_ids] = 0
  c.previous[env_ids] = 0
  c.delta[env_ids] = 0
  c.q_int[env_ids] = 0
  c.bias[env_ids] = 0
  c.effort[env_ids] = 0
  c._raw[env_ids] = 0
  c.manual[env_ids] = float("nan")
  c.drift[env_ids] = (rand(12).view(-1, 2, 6) - 0.5) * c.noise
  kind = rand()
  limit = torch.where(kind < 0.2, 15.0, torch.where(kind < 0.45, 20.0, 60.0)).clamp(
    max=c.limit
  )
  c.crush[env_ids] = limit
  profile = rand(5) * limit
  profile[rand(5) < 0.15] = 0
  steps = torch.tensor([0.0, 15.0, 40.0, 10.0, 0.0], device=c.device)
  profile = torch.where(rand() < 0.2, steps.minimum(limit), profile)
  c.ramp[env_ids] = (rand() < 0.5).float()
  minimum = ALPHA * mass * 4.905 / mu
  maximum = limit.clamp(max=c.lift_limit)
  lift = (rand() < 0.4) & (minimum <= maximum)
  c.transport[env_ids] = lift.float()
  c.plan[env_ids] = torch.where(lift, minimum + rand() * (maximum - minimum), profile)
  c.update_reference()
  q = c.initial[idx]
  env.scene["robot"].write_joint_state_to_sim(q, torch.zeros_like(q), c.ids, env_ids)
  pose = torch.zeros(n, 13, device=c.device)
  pose[:, :3] = c.center
  pose[:, :2] += (rand(2) - 0.5) * 0.004
  pose[:, 3] = 1.0
  env.scene["payload"].write_root_state_to_sim(pose, env_ids=env_ids)
  m: Any = env.sim.model
  model = env.sim.mj_model
  g = model.geom("payload/surface").id
  b = model.body("payload/box").id
  m.geom_size[env_ids, g, 1] = width[:, 0] / 2
  size = m.geom_size[env_ids, g]
  m.geom_aabb[env_ids, g, 1] = size
  m.geom_rbound[env_ids, g] = size.norm(dim=1)
  m.geom_friction[env_ids, g, 0] = mu[:, 0]
  m.geom_solref[env_ids, g, 0] = tc[:, 0]
  m.body_mass[env_ids, b] = mass[:, 0]
  m.body_inertia[env_ids, b] = (
    mass * (size.square().sum(1, keepdim=True) - size.square()) / 3
  )
  dofs = env.scene["robot"].indexing.joint_v_adr[c.ids]
  blend = rand()
  for name, real in zip(("dof_frictionloss", "dof_damping"), c.real, strict=True):
    base = env.sim.get_default_field(name)[dofs]
    getattr(m, name)[env_ids[:, None], dofs] = torch.lerp(base, real, blend) * (
      0.9 + 0.2 * rand(19)
    )


def actor(env: ManagerBasedRlEnv):
  c = state(env)
  c.update_reference()
  robot = env.scene["robot"].data
  obs = torch.cat(
    (
      (robot.joint_pos[:, c.ids] - c.ref[:, 0]) * 20,
      robot.joint_vel[:, c.ids],
      c.previous * 20,
      c.goal / 60,
      c.width,
      c.lift,
      c.effort / 60,
      c.raw_action,
    ),
    1,
  )
  if c.ft:
    f = quat_apply_inverse(
      robot.body_link_quat_w[:, c.flange], env.scene["pads"].data.force
    )
    wrench = torch.cat((f, torch.linalg.cross(c.offset.expand_as(f), f)), 2)
    noisy = wrench + c.drift + torch.randn_like(wrench) * c.noise
    obs = torch.cat((obs, (noisy / c.scale).flatten(1)), 1)
  return obs


def privileged(env: ManagerBasedRlEnv):
  c = state(env)
  return torch.cat(
    (
      env.scene["pads"].data.force.flatten(1) / 60,
      c.mass / 6,
      c.mu,
      c.tc * 50,
      c.crush / 60,
    ),
    1,
  )


def score(env: ManagerBasedRlEnv):
  c = state(env)
  contact = env.scene["pads"].data
  box = env.scene["payload"].data
  orientation = box.root_link_quat_w[:, None].expand(-1, 2, -1)
  f = quat_apply_inverse(orientation, contact.force)
  fn = f[:, :, 1].abs()
  ft = f[:, :, (0, 2)].norm(dim=-1)
  r = env.scene["robot"].data
  offset = quat_apply(r.body_link_quat_w[:, c.flange], c.offset.expand_as(f))
  lever = r.body_link_pos_w[:, c.flange] + offset - box.root_link_pos_w[:, None]
  relative = (
    r.body_link_lin_vel_w[:, c.flange]
    + torch.linalg.cross(r.body_link_ang_vel_w[:, c.flange], offset)
    - box.root_link_lin_vel_w[:, None]
    - torch.linalg.cross(box.root_link_ang_vel_w[:, None].expand_as(lever), lever)
  )
  relative = quat_apply_inverse(orientation, relative)
  slip = relative[:, :, (0, 2)].norm(dim=-1) * (contact.found > 0)
  approach = (relative[:, :, 1].abs() - 0.08).relu()
  err = (fn - c.cmd).abs()
  track = (
    2.0 * torch.exp(-err / 4.0)
    + 1.0 * torch.exp(-err / 15.0)
    - err.clamp(max=100) / 25.0
  )
  margin = (ALPHA * ft / c.mu.clamp(min=0.35) - fn).relu()
  loss = (fn - c.crush).relu() / 4.0 + margin / 40.0 + slip * 4.0 + approach * 8.0
  height = box.root_link_pos_w[:, 2:3] - CENTER[2]
  return (
    track - loss.clamp(max=10) - c.transport * (height - c.lift * LIFT).abs() * 15
  ).mean(1)


def dropped(env: ManagerBasedRlEnv):
  return env.scene["payload"].data.root_link_pos_w[:, 2] < CENTER[2] - 0.06
