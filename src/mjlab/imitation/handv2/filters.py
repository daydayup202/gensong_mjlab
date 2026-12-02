"""Temporal smoothing filters (One-Euro filter) for real-time visual retargeting."""

from __future__ import annotations

import math
import numpy as np


def _alpha(cutoff_hz: float | np.ndarray, dt: float) -> float | np.ndarray:
  tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff_hz, 1e-6))
  return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroFilter:
  """Vectorized One-Euro low-pass filter (Casiez et al., CHI 2012).

  Supports scalar or per-channel ``min_cutoff`` and ``beta`` arrays so torso,
  arms, wrists, and hands can each use tuned smoothing profiles.
  """

  def __init__(
    self,
    min_cutoff: float | np.ndarray = 1.6,
    beta: float | np.ndarray = 0.6,
    d_cutoff: float = 1.0,
  ) -> None:
    self.min_cutoff = (
      np.asarray(min_cutoff, dtype=np.float64)
      if isinstance(min_cutoff, (list, tuple, np.ndarray))
      else float(min_cutoff)
    )
    self.beta = (
      np.asarray(beta, dtype=np.float64)
      if isinstance(beta, (list, tuple, np.ndarray))
      else float(beta)
    )
    self.d_cutoff = float(d_cutoff)
    self._x_prev: np.ndarray | None = None
    self._dx_prev: np.ndarray | None = None
    self._t_prev: float | None = None

  def reset(self) -> None:
    self._x_prev = None
    self._dx_prev = None
    self._t_prev = None

  def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    if self._x_prev is None or self._t_prev is None:
      self._x_prev = x_arr.copy()
      self._dx_prev = np.zeros_like(x_arr)
      self._t_prev = float(t)
      return x_arr.copy()

    dt = max(float(t) - self._t_prev, 1e-3)
    if dt > 0.5:
      # Long gap / dropped frames: re-anchor cleanly without huge derivative spike.
      self._x_prev = x_arr.copy()
      self._dx_prev = np.zeros_like(x_arr)
      self._t_prev = float(t)
      return x_arr.copy()

    dx = (x_arr - self._x_prev) / dt
    a_d = _alpha(self.d_cutoff, dt)
    dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

    cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
    tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-6))
    a = 1.0 / (1.0 + tau / dt)
    x_hat = a * x_arr + (1.0 - a) * self._x_prev

    self._x_prev = x_hat
    self._dx_prev = dx_hat
    self._t_prev = float(t)
    return x_hat.copy()
