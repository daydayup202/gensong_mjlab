"""Software + Closed-Loop PRBS/Chirp Cross-Correlation Latency Identification.

Designed for labs WITHOUT an oscilloscope or logic analyzer:
  - Track 1 (optional): Parse host `CLOCK_MONOTONIC` software loop timing CSV.
  - Track 2: Compute normalized cross-correlation R_uy(tau) between commanded
    PRBS/Chirp excitation u(t) and measured joint acceleration/velocity response y(t)
    across trials to extract [L_min, L_median, L_p99] effective pure dead-time.
  - Applies the over-margin delay randomization rule:
        L_train_max = max(50 ms, 2 * L_p99)
    and converts directly into 500 Hz physics steps (dt = 2 ms) for `sysid_params.yaml`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from scipy.signal import butter, filtfilt


def _preprocess_pair(
  u: np.ndarray,
  y: np.ndarray,
  sample_hz: float,
  signal_mode: str = "direct",
  smooth_cutoff_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Preprocess (u, y) with zero relative phase shift to isolate pure bus dead-time.

  Modes:
    - 'direct': raw u vs y (e.g., torque PRBS -> ddq or already pre-whitened pairs).
    - 'edge_diff': first-difference du vs dy (eliminates 1st/2nd-order mechanical
      phase lag for PT position/velocity servos when y is torque or acceleration).
    - 'vel_to_accel': differentiate y once (y=dq -> ddq via symmetric central diff)
      and correlate against u (direct torque PRBS) or du (velocity step PRBS).
    - 'edge_vel_to_accel': first-difference du vs central-diff of y (y=dq -> ddq),
      then diff ddq, isolating instantaneous acceleration jumps on command edges.
  """
  u_p = np.asarray(u, dtype=np.float64).ravel()
  y_p = np.asarray(y, dtype=np.float64).ravel()

  if smooth_cutoff_hz is not None and smooth_cutoff_hz > 0.0:
    nyq = 0.5 * sample_hz
    wn = min(0.95, smooth_cutoff_hz / nyq)
    if wn > 0.01 and len(u_p) > 30:
      ba = butter(3, wn, btype="low", output="ba")
      assert ba is not None
      b, a = ba[0], ba[1]
      # Apply identical zero-phase filter to BOTH channels -> 0.000 ms relative shift!
      u_p = filtfilt(b, a, u_p)
      y_p = filtfilt(b, a, y_p)

  if signal_mode == "direct":
    return u_p, y_p
  if signal_mode == "edge_diff":
    return np.diff(u_p), np.diff(y_p)
  if signal_mode == "vel_to_accel":
    # Backward finite difference: dq[k] - dq[k-1] aligns causally with u[k] applied during (k-1 -> k)
    ddq = np.diff(y_p) * sample_hz
    return u_p[1:], ddq
  if signal_mode == "edge_vel_to_accel":
    # Exact zero-offset causal alignment (both length N-2):
    # u step at k0 -> du[1:] impulse at k0-2;
    # dq responds at k0+L -> ddq step at k0+L-1 -> d_ddq impulse at k0+L-2.
    # Impulse-to-impulse matching stays unbiased even under zero-phase smoothing!
    du = np.diff(u_p)[1:]
    d_ddq = np.diff(np.diff(y_p)) * sample_hz
    return du, d_ddq
  raise ValueError(f"Unknown signal_mode={signal_mode!r}")


def estimate_lag_xcorr_ms(
  u: np.ndarray,
  y: np.ndarray,
  sample_hz: float,
  max_lag_ms: float = 100.0,
  signal_mode: str = "direct",
  smooth_cutoff_hz: float | None = None,
  sub_sample: bool = False,
) -> tuple[float, float]:
  """Estimate pure dead-time lag [ms] maximizing normalized cross-correlation R_uy(tau)."""
  u_p, y_p = _preprocess_pair(
    u,
    y,
    sample_hz=sample_hz,
    signal_mode=signal_mode,
    smooth_cutoff_hz=smooth_cutoff_hz,
  )
  if len(u_p) != len(y_p) or len(u_p) < 20:
    raise ValueError(f"Invalid signal lengths: len(u)={len(u_p)}, len(y)={len(y_p)}")

  u0 = u_p - np.mean(u_p)
  y0 = y_p - np.mean(y_p)
  denom = float(np.linalg.norm(u0) * np.linalg.norm(y0))
  if denom < 1e-12:
    raise ValueError("Input or output signal has near-zero variance.")

  max_steps = min(int(math.ceil(max_lag_ms * 1e-3 * sample_hz)), len(u0) // 3)
  corrs = np.empty(max_steps + 1, dtype=np.float64)
  for lag in range(0, max_steps + 1):
    if lag == 0:
      corrs[lag] = float(np.dot(u0, y0)) / denom
    else:
      corrs[lag] = float(np.dot(u0[:-lag], y0[lag:])) / denom

  best_lag = int(np.argmax(corrs))
  best_corr = float(corrs[best_lag])
  lag_steps = float(best_lag)
  if sub_sample and 0 < best_lag < max_steps:
    c_m, c_0, c_p = corrs[best_lag - 1], corrs[best_lag], corrs[best_lag + 1]
    parab_den = c_m - 2.0 * c_0 + c_p
    if abs(parab_den) > 1e-12:
      delta = 0.5 * (c_m - c_p) / parab_den
      lag_steps += float(np.clip(delta, -0.5, 0.5))

  lag_ms = 1000.0 * lag_steps / sample_hz
  return lag_ms, best_corr


def fit_bus_latency(
  u_trials: np.ndarray | Sequence[np.ndarray],
  y_trials: np.ndarray | Sequence[np.ndarray],
  sample_hz: float,
  physics_dt_s: float = 0.002,
  policy_dt_s: float = 0.02,
  signal_mode: str = "direct",
  smooth_cutoff_hz: float | None = None,
  sub_sample: bool = False,
) -> dict[str, Any]:
  """Aggregate latency distribution across one or more PRBS/Chirp trials."""
  u_arr = np.atleast_2d(np.asarray(u_trials, dtype=np.float64))
  y_arr = np.atleast_2d(np.asarray(y_trials, dtype=np.float64))
  if u_arr.shape != y_arr.shape:
    raise ValueError(f"u_trials {u_arr.shape} != y_trials {y_arr.shape}")

  lags_ms: list[float] = []
  corrs: list[float] = []
  for k in range(u_arr.shape[0]):
    lag_ms, corr = estimate_lag_xcorr_ms(
      u_arr[k],
      y_arr[k],
      sample_hz=sample_hz,
      signal_mode=signal_mode,
      smooth_cutoff_hz=smooth_cutoff_hz,
      sub_sample=sub_sample,
    )
    lags_ms.append(lag_ms)
    corrs.append(corr)

  l_min = float(np.min(lags_ms))
  l_med = float(np.median(lags_ms))
  l_p99 = float(np.percentile(lags_ms, 99))
  # Include ZOH half-step (0.5 * policy_dt) if excitation ran at 500 Hz rather than 50 Hz
  zoh_ms = 0.5 * policy_dt_s * 1000.0 if sample_hz > (1.5 / policy_dt_s) else 0.0
  total_p99_ms = l_p99 + zoh_ms

  # Over-margin rule: L_train_max = max(50 ms, 2 * L_p99)
  train_max_ms = max(50.0, 2.0 * total_p99_ms)
  step_ms = physics_dt_s * 1000.0
  min_lag_steps = max(2, int(math.floor(l_min / step_ms)))
  max_lag_steps = int(math.ceil(train_max_ms / step_ms))

  return {
    "num_trials": int(u_arr.shape[0]),
    "sample_hz": float(sample_hz),
    "measured_lags_ms": [round(x, 3) for x in lags_ms],
    "peak_correlations": [round(x, 4) for x in corrs],
    "l_min_ms": round(l_min, 3),
    "l_median_ms": round(l_med, 3),
    "l_p99_ms": round(l_p99, 3),
    "zoh_added_ms": round(zoh_ms, 3),
    "effective_total_p99_ms": round(total_p99_ms, 3),
    "recommended_delay_min_lag": min_lag_steps,
    "recommended_delay_max_lag": max_lag_steps,
    "recommended_train_max_ms": round(max_lag_steps * step_ms, 2),
  }


def main() -> None:
  parser = argparse.ArgumentParser(
    description="PRBS/Chirp cross-correlation latency SysID."
  )
  parser.add_argument("--prbs-npz", type=Path, required=True)
  parser.add_argument("--bus", choices=("ethercat", "can_wheel"), required=True)
  parser.add_argument("--sample-hz", type=float, default=500.0)
  parser.add_argument(
    "--signal-mode",
    choices=("direct", "edge_diff", "vel_to_accel", "edge_vel_to_accel"),
    default="edge_diff",
  )
  parser.add_argument("--smooth-cutoff-hz", type=float, default=None)
  parser.add_argument("--write-yaml", type=Path, default=None)
  args = parser.parse_args()

  d = np.load(args.prbs_npz)
  hz = float(d["sample_hz"]) if "sample_hz" in d else args.sample_hz
  res = fit_bus_latency(
    u_trials=d["u"],
    y_trials=d["y"],
    sample_hz=hz,
    signal_mode=args.signal_mode,
    smooth_cutoff_hz=args.smooth_cutoff_hz,
  )
  res["bus"] = args.bus

  if args.write_yaml is not None:
    data = yaml.safe_load(args.write_yaml.read_text(encoding="utf-8"))
    slot = data["latency_steps_500hz"][args.bus]
    slot["measured_p99_ms"] = res["effective_total_p99_ms"]
    slot["delay_min_lag"] = res["recommended_delay_min_lag"]
    slot["delay_max_lag"] = res["recommended_delay_max_lag"]
    data["source"] = "sysid"
    data["calibrated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    args.write_yaml.write_text(
      yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    res["updated_yaml"] = str(args.write_yaml)

  print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
  main()
