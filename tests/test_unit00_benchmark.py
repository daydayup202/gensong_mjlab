"""Regression tests for P2. No ROS, GPU, Docker or second checkout required."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from scripts.gensong_unit00_bare_flange.benchmark.evaluate import (
  angle,
  compare,
  errors,
  pose,
  read_trace,
  replay,
  stats,
  validate,
  verify_wbc,
)
from scripts.gensong_unit00_bare_flange.benchmark.protocol import (
  DT,
  PREFIX,
  WINDOWS,
  command_id,
  knots,
  plant,
  preview,
  reference,
)
from scripts.gensong_unit00_bare_flange.benchmark.simulate import pd, rollout

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (
  BODY_EFFORT_LIMITS,
  BODY_JOINTS,
  SCENE_XML,
)

OUT = Path(__file__).resolve().parents[1] / "docs/benchmarks/unit00_p2"


def test_command():
  times, pos = knots()
  assert times[0] == 0 and times[-1] == 16 + PREFIX and len(times) <= 5000
  assert (np.diff(times) > 0).all()
  np.testing.assert_array_equal(times, times.astype("f4"))
  assert command_id(times, pos) == command_id(*knots())
  m = plant(SCENE_XML)
  assert m.nq == 23 and m.opt.noslip_iterations == 1
  assert tuple(m.joint(i).name for i in range(4, 23)) == BODY_JOINTS
  assert (pos >= m.jnt_range[-19:, 0]).all() and (pos <= m.jnt_range[-19:, 1]).all()
  r = reference()
  assert set(r["trajectory"]) == set(WINDOWS)
  np.testing.assert_array_equal(preview(r, 1)[0], r["q"][1:152])
  np.testing.assert_array_equal(preview(r, 8000)[1], np.zeros((151, 19)))
  for window, axes in zip(WINDOWS, [0, 1, 19, 19], strict=True):
    mask = r["trajectory"] == window
    assert np.count_nonzero(np.ptp(r["q"][mask], axis=0) > 1e-9) == axes
  for i in (0, 1190, 2600, 6111, 7999):
    t = r["t"][i] + PREFIX
    j = min(np.searchsorted(times, t, "right") - 1, len(times) - 2)
    v = (pos[j + 1] - pos[j]) / (times[j + 1] - times[j])
    np.testing.assert_allclose(r["dq"][i], v)
    np.testing.assert_allclose(r["q"][i], pos[j] + (t - times[j]) * v)
  assert abs(r["dq"]).max() < 1.0


def test_pd_and_clock():
  zero = np.zeros(19)
  np.testing.assert_array_equal(pd(zero, zero, zero, zero), zero)
  for sign in [1, -1]:
    np.testing.assert_array_equal(
      pd(zero, zero, zero + 100 * sign, zero), np.array(BODY_EFFORT_LIMITS) * sign
    )
  r = {k: v[:30] for k, v in reference().items()}
  m = plant(SCENE_XML)
  d = rollout(r, m)
  validate(d, r)
  assert replay(d, m) == 0
  for key, value in (
    ("names", BODY_JOINTS[::-1]),
    ("t", d["t"] + DT),
    ("command", "bad"),
    ("vel", d["vel"][:-1]),
    ("tau", d["tau"] + 1000),
    ("state", d["state"] + 0.01),
    ("state", d["state"] * np.nan),
  ):
    with pytest.raises(ValueError):
      validate(dict(d, **{key: value}), r)
  d["tau"][0, 0] += 10
  with pytest.raises(ValueError, match="replay"):
    replay(d, m)


def test_raw_metrics_and_fk():
  e = np.array([[-3.0], [4.0]])
  np.testing.assert_allclose(stats(e), [[np.sqrt(12.5), 3.95, 4.0]])
  m = plant(SCENE_XML)
  q = np.zeros((2, m.nq))
  p = pose(m, q)
  np.testing.assert_allclose(
    p[0][0, 0], [0.466628497, 0.215615028, 1.043521989], atol=1e-8
  )
  q[:, 4 + 8] = 0.3
  b = pose(m, q)
  np.testing.assert_allclose(angle(p[1], b[1]), [[0.3, 0]] * 2, atol=1e-10)
  x = dict(state=q, vel=q * 0)
  np.testing.assert_allclose(errors(x, x, b, b), 0, atol=1e-10)
  r = reference()
  base = np.zeros((len(r["t"]), 42))
  trial = base.copy()
  trial[1200, 0] = 1
  rows = compare(r, trial, base, "candidate")
  assert len(rows) == 630
  assert [row["metric"] for row in rows if not row["passed"]] == [
    "rmse",
    "peak_abs",
  ] * 2


def test_archived_controller_evidence():
  r = reference()
  # Archived P2 traces were recorded before P2.5 disabled over-constrained
  # fixed-base wheel-floor contacts. Keep exact full-DOF replay verification.
  m = plant(SCENE_XML, wheel_contacts=True)
  d = read_trace(OUT / "wbc.npz")
  validate(d, r)
  assert replay(d, m) <= 1e-8
  mrt = np.loadtxt(OUT / "mrt.csv", delimiter=",")
  assert verify_wbc(d, mrt)["updates"] > 500
  for column, value in [(1, 2), (2, 1), (3, 1), (4, 0), (5, 0), (25, 0), (26, 0.002)]:
    bad = mrt.copy()
    bad[-1, column] = value
    with pytest.raises(ValueError):
      verify_wbc(d, bad)
  with pytest.raises(ValueError):
    verify_wbc(dict(d, origin=int(d["origin"]) + 1), mrt)
  pd_data = read_trace(OUT / "pd.npz")
  validate(pd_data, r)
  np.testing.assert_allclose(
    pd_data["tau"], pd(pd_data["state"][:, 4:], pd_data["vel"][:, 4:], r["q"], r["dq"])
  )
  assert replay(pd_data, m) <= 1e-8
  assert mj.__version__ == "3.7.0"
