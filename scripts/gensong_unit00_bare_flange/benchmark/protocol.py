"""Unit00 P2 command contract, shared by the host and the Humble container."""

import hashlib

import mujoco as mj
import numpy as np

DT = 0.002
PREFIX = 0.25  # clamped at zero until MPC has published the epoch
WINDOWS = {"static": (0, 2), "single": (2, 5), "multi": (5, 10), "heldout": (10, 16)}
KP = np.array([2200, 2000, 1600, 1200, 900] + [750, 650, 500, 360, 150, 120, 120] * 2)
KD = np.array([120, 110, 90, 70, 50] + [25, 20, 15, 10, 8, 6, 6] * 2)
WHEEL_COLLISION_GEOMS = (
  "left_wheel_drive_link_collision_0",
  "right_wheel_drive_link_collision_0",
  "left_wheel_driven_link_collision_0",
  "right_wheel_driven_link_collision_0",
)


def plant(path, fixed=True, noslip=1, wheel_contacts=None):
  spec = mj.MjSpec.from_file(str(path))
  if wheel_contacts is None:
    wheel_contacts = not fixed
  if fixed:
    for name in ("base_x", "base_y", "base_yaw"):
      spec.delete(spec.joint(name))
    if not wheel_contacts:
      for name in WHEEL_COLLISION_GEOMS:
        geom = spec.geom(name)
        geom.contype = 0
        geom.conaffinity = 0
  spec.option.noslip_iterations = noslip
  model = spec.compile()
  assert model.opt.timestep == DT and model.nu == 21
  return model


def knots():
  # Exactly the wire representation of TimedPoint.desire_time.
  times = (np.arange(4063) * 0.004).astype("f4").astype("f8")
  times = np.append(times, 16.25)
  t = times[:, None] - PREFIX
  q = np.zeros((len(t), 19))

  def ramp(x):
    z = np.clip(x, 0, 1)
    return z**3 * (10 + z * (-15 + 6 * z))

  q[:, 8:9] = -0.32 * (ramp((t - 2) / 0.95) - ramp((t - 3.8) / 0.95))
  scale = np.array(
    [
      0.070,
      0.135,
      -0.075,
      0.047,
      0.13,
      0.22,
      0.16,
      -0.14,
      -0.25,
      0.19,
      0.16,
      -0.18,
      -0.19,
      -0.15,
      0.15,
      0.22,
      -0.21,
      -0.17,
      0.15,
    ]
  )
  for start, end, cycles in [(5, 10, 1), (10, 16, 2)]:
    u = np.clip((t - start) / (end - start), 0, 1)
    envelope = ramp(u * 5) * ramp((1 - u) * 5)
    phase = np.arange(19) * 0.63 * cycles
    q += (
      scale
      * envelope
      * (0.62 + 0.38 * np.cos(2 * np.pi * (cycles * u + 0.5 * u * u) + phase))
    )
  return times, q


def reference():
  times, pos = knots()
  t = np.arange(8001) * DT
  x = t + PREFIX
  i = np.searchsorted(times, x, side="right").clip(1, len(times) - 1) - 1
  dq = (pos[i + 1] - pos[i]) / (times[i + 1] - times[i])[:, None]
  q = pos[i] + (x - times[i])[:, None] * dq
  # upper_bound at the final knot returns end, so the MPC input is zero.
  q[-1], dq[-1] = pos[-1], 0.0
  ids = np.array(list(WINDOWS))[np.searchsorted([2, 5, 10], t, side="right")]
  return dict(t=t, q=q, dq=dq, trajectory=ids)


def command_id(times, pos):
  return hashlib.sha256(
    np.column_stack([times, pos]).astype("<f8").tobytes()
  ).hexdigest()


def preview(ref, step):
  """Current sample plus 300 ms on the simulation grid with terminal hold."""
  if not 0 <= step < len(ref["t"]):
    raise IndexError(step)
  idx = np.minimum(step + np.arange(151), len(ref["t"]) - 1)
  return ref["q"][idx], ref["dq"][idx]
