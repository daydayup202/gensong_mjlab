"""NumPy reference for the native, guarded Unit-01 clamp policy loop."""

from typing import Callable

import numpy as np

from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (
  DEFAULT_RESIDUAL_SLEW_RATE_RAD_S,
  UNIT01_JOINT_Q_MAX,
  UNIT01_JOINT_Q_MIN,
  UNIT01_PD_KD,
  UNIT01_PD_KP,
)

from .control import (
  APPROACH_DAMPING,
  APPROACH_THRESH,
  BIAS_MAX,
  BIAS_MIN,
  BIAS_RATE,
  FT_SCALE,
  GRID,
  LIFT,
  OPEN,
  SAG_CLIP,
  SAG_GAIN,
  SLEW,
  SOFTEN,
)
from .physics import CAP, CENTER, DEFAULT_LEGS, TCP, Pose, solve

KP = np.array(UNIT01_PD_KP)
KD = np.array(UNIT01_PD_KD)
RATE = np.array(DEFAULT_RESIDUAL_SLEW_RATE_RAD_S) * 0.01
LOWER = np.array(UNIT01_JOINT_Q_MIN)
UPPER = np.array(UNIT01_JOINT_Q_MAX)


def reference(p: Pose):
  j = p.inward.copy()
  j[:, :5] = 0
  return np.stack((p.q, p.gravity, p.inward.sum(0), *j))


class GuardedClamp:
  """100 Hz residual inference, 500 Hz body torque and 78% operating cap."""

  def __init__(
    self,
    width: float,
    tcp: TCP,
    predict: Callable[[np.ndarray], float],
    force_limit: float,
    *,
    q_legs: tuple[float, ...] = DEFAULT_LEGS,
    center: tuple[float, float, float] = CENTER,
  ):
    if not GRID[0] - 1e-8 <= width <= GRID[-1] + 1e-8:
      raise ValueError("Width outside calibrated workspace")
    self.width = float(GRID[np.argmin(np.abs(GRID - width))])
    self.tcp = tcp
    low = solve(self.width, tcp, 0.0, q_legs, center)
    high = solve(self.width, tcp, LIFT, q_legs, center)
    self.start = reference(low)
    self.end = reference(high)
    self.initial_q = solve(self.width + 0.024, tcp, 0.0, q_legs, center).q
    self.predict = predict
    self.limit = min(60.0, force_limit, low.interval(0.0)[1], high.interval(0.0)[1])
    if self.limit < 0:
      raise ValueError("Infeasible static torque envelope")
    self.bias = 0.0
    self.effort = 0.0
    self.last = 0.0
    self.previous = np.zeros(19)
    self.delta = np.zeros(19)
    self.q_int = np.zeros(19)
    self.update_reference(0.0)

  def update_reference(self, lift: float):
    self.ref = self.start + lift * (self.end - self.start)
    self.j = self.ref[3:]
    self.compliance = np.maximum((self.j**2 / KP).sum(axis=1), 1e-6)

  def tick(
    self,
    q: np.ndarray,
    v: np.ndarray,
    cmd: float,
    lift: float,
    wrist: np.ndarray | None,
  ):
    if not (0 <= cmd <= self.limit and 0 <= lift <= 1):
      raise ValueError("Command outside the configured envelope")
    self.update_reference(lift)
    err = q - self.ref[0]
    obs = np.concatenate(
      (
        err * 20,
        v,
        self.previous * 20,
        [cmd / 60, self.width, lift, self.effort / 60, self.last],
      )
    )
    self.previous = err
    if wrist is not None:
      tcp_w = np.stack([self.tcp.tcp_wrench(i, wrist[i]) for i in range(2)])
      obs = np.concatenate((obs, (tcp_w / FT_SCALE).reshape(12)))
    if not np.isfinite(obs).all():
      raise ValueError("Non-finite observation")
    action = self.predict(obs.astype(np.float32))
    if not np.isfinite(action):
      raise ValueError("Non-finite residual")
    self.last = min(max(action, -1.0), 1.0)
    if cmd > 0:
      self.bias = min(max(self.bias + BIAS_RATE * self.last, BIAS_MIN), BIAS_MAX)
      target = cmd + self.bias
    else:
      self.bias = 0.0
      target = OPEN
    self.effort += min(max(target - self.effort, -SLEW), SLEW)
    self.delta += np.clip(self.effort * self.ref[2] / KP - self.delta, -RATE, RATE)
    e_q = self.ref[0] - q
    j_norm2 = np.maximum((self.j**2).sum(axis=1), 1e-8)
    e_perp = e_q - ((self.j @ e_q) / j_norm2) @ self.j
    e_perp[:5] = 0.0
    if lift > 0:
      self.q_int = np.clip(self.q_int + SAG_GAIN * e_perp, -SAG_CLIP, SAG_CLIP)
    else:
      self.q_int *= 0.9

  def torque(self, q: np.ndarray, v: np.ndarray):
    raw = self.ref[0] + self.delta + self.q_int
    guarded = np.clip(raw, LOWER, UPPER)
    spill = KP * (raw - guarded)
    dx = self.j @ (q - self.ref[0])
    speed = self.j @ v
    correction = SOFTEN * dx / self.compliance - APPROACH_DAMPING * np.maximum(
      speed - APPROACH_THRESH, 0.0
    )
    tau = KP * (guarded - q) - KD * v + self.ref[1] + spill + correction @ self.j
    return np.clip(tau, -CAP, CAP)
