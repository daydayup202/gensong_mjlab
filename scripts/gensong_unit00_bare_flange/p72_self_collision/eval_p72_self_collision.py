"""Native MuJoCo (NoSlip=1) P7.1 vs P7.2 self-collision model comparison.

Reuses the exact P7.1 Real2Sim evaluation protocol (official 181.5 s fixed-base
4-stage + 20 s mobile 11A), and adds an offline shadow self-collision monitor
over the 10 upper-body hull geoms enabled for P7.2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco as mj
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
_P71_DIR = Path(__file__).resolve().parents[1] / "p71_real2sim"
for _d in (str(_REPO_ROOT), str(_P71_DIR)):
  if _d not in sys.path:
    sys.path.insert(0, _d)

from scripts.gensong_unit00_bare_flange.p71_real2sim.eval_p71_comparison import (  # noqa: E402
  SCENARIOS,
  PolicyRunner,
  run_mobile_20s_eval,
  run_official_181s_eval,
)
from scripts.gensong_unit00_bare_flange.p7_sim2real.eval_stress_matrix import (  # noqa: E402
  solve_or_load_locked_leg_official_ref,
)
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import plant  # noqa: E402
from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import (  # noqa: E402
  SCENE_XML,
  SELF_COLLISION_LINK_GEOMS,
)

_SELF_SET = set(SELF_COLLISION_LINK_GEOMS)


def build_collision_monitor(fixed: bool) -> tuple[mj.MjModel, set[int]]:
  spec = mj.MjSpec.from_file(str(SCENE_XML))
  if fixed:
    for name in ("base_x", "base_y", "base_yaw"):
      spec.delete(spec.joint(name))
  spec.option.noslip_iterations = 0
  wanted = _SELF_SET
  for g in spec.geoms:
    if g.name in wanted:
      g.contype = 1
      g.conaffinity = 1
      g.margin = 0.001
  m = spec.compile()
  ids = {
    gid
    for gid in range(m.ngeom)
    if m.geom(gid).name.replace("robot/", "") in wanted
  }
  return m, ids


def monitor_rollout(fn, fixed: bool, decimation: int = 5):
  orig_step = mj.mj_step
  q_records: list[np.ndarray] = []

  def wrapped_step(m, d, *args, **kwargs):
    q_records.append(d.qpos[-19:].copy())
    return orig_step(m, d, *args, **kwargs)

  mj.mj_step = wrapped_step
  t_roll = time.perf_counter()
  try:
    res = fn()
  finally:
    mj.mj_step = orig_step
  rollout_s = time.perf_counter() - t_roll

  t_mon = time.perf_counter()
  mon_m, self_ids = build_collision_monitor(fixed)
  md = mj.MjData(mon_m)
  n_frames = 0
  hit_frames = 0
  max_pen = 0.0
  pair_hits: dict[str, int] = {}
  for q in q_records[::decimation]:
    md.qpos[-19:] = q
    mj.mj_kinematics(mon_m, md)
    mj.mj_comPos(mon_m, md)
    mj.mj_collision(mon_m, md)
    n_frames += 1
    frame_hit = False
    for i in range(md.ncon):
      c = md.contact[i]
      g1, g2 = int(c.geom1), int(c.geom2)
      if g1 in self_ids and g2 in self_ids:
        frame_hit = True
        pen_mm = max(0.0, -float(c.dist)) * 1000.0
        if pen_mm > max_pen:
          max_pen = pen_mm
        names = tuple(
          sorted(
            (
              mon_m.geom(g1).name.replace("robot/", ""),
              mon_m.geom(g2).name.replace("robot/", ""),
            )
          )
        )
        pair_hits[names] = pair_hits.get(names, 0) + 1
    if frame_hit:
      hit_frames += 1
  monitor_s = time.perf_counter() - t_mon
  res.update(
    {
      "self_collision_frame_frac": (hit_frames / n_frames) if n_frames else 0.0,
      "self_collision_frame_count": hit_frames,
      "frames_checked": n_frames,
      "self_collision_max_penetration_mm": max_pen,
      "self_collision_pair_hits": {
        f"{a} <-> {b}": v
        for (a, b), v in sorted(pair_hits.items(), key=lambda kv: -kv[1])
      },
      "rollout_seconds": round(rollout_s, 2),
      "monitor_seconds": round(monitor_s, 2),
    }
  )
  return res


def _run_job(job: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
  import torch

  torch.set_num_threads(1)
  bench = job["benchmark"]
  sc_key = job["scenario"]
  name = job["model"]
  path = Path(job["path"])
  sc = {s.key: s for s in SCENARIOS}[sc_key]
  pol = PolicyRunner(path)
  if bench == "official":
    stream, off_ref = solve_or_load_locked_leg_official_ref(
      Path("docs/benchmarks/unit00_p7/ik_official_locked_leg_ref.npz")
    )
    ik_ref = dict(np.load("docs/benchmarks/unit00_p6/ik_reference.npz"))
    res = monitor_rollout(
      lambda: run_official_181s_eval(
        sc, stream, off_ref, pol, strict_lock_legs=False
      ),
      fixed=True,
    )
  else:
    ref = dict(np.load("docs/benchmarks/unit00_p6/reference.npz"))
    ik_ref = dict(np.load("docs/benchmarks/unit00_p6/ik_reference.npz"))
    res = monitor_rollout(
      lambda: run_mobile_20s_eval(sc, ref, ik_ref, pol), fixed=False
    )
  return bench, sc_key, name, res


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "--p71-checkpoint",
    type=Path,
    default=Path(
      "logs/rsl_rl/gensong_unit00_sim2real_p71_100hz/"
      "2026-12-21_10-35-51_p71_real2sim_100hz/model_800.pt"
    ),
  )
  ap.add_argument(
    "--p72-run-dir",
    type=Path,
    default=Path(
      "logs/rsl_rl/gensong_unit00_sim2real_p72_100hz/"
      "2026-12-23_14-57-07_p72_self_collision_100hz"
    ),
  )
  ap.add_argument(
    "--p72-iters", type=int, nargs="+", default=[400, 600, 800, 1000, 1199]
  )
  ap.add_argument("--scenarios", nargs="+", default=["S1_nominal", "S_REAL_SYSID"])
  ap.add_argument("--benchmarks", nargs="+", default=["official", "mobile"])
  ap.add_argument("--workers", type=int, default=10)
  ap.add_argument("--out-dir", type=Path, default=Path("docs/benchmarks/unit00_p72"))
  args = ap.parse_args()
  args.out_dir.mkdir(parents=True, exist_ok=True)

  models: dict[str, Path] = {"p71_800": args.p71_checkpoint}
  for it in args.p72_iters:
    path = args.p72_run_dir / f"model_{it}.pt"
    if not path.is_file():
      raise FileNotFoundError(path)
    models[f"p72_{it}"] = path

  sc_map = {s.key: s for s in SCENARIOS}
  summary: dict[str, Any] = {
    "models": {k: str(v) for k, v in models.items()},
    "scenarios": [asdict(sc_map[k]) for k in args.scenarios],
    "official_181s_fixed": {},
    "mobile_20s": {},
  }
  t0 = time.perf_counter()
  jobs = []
  for sc_key in args.scenarios:
    for bench in args.benchmarks:
      for name, path in models.items():
        jobs.append(
          {
            "benchmark": bench,
            "scenario": sc_key,
            "model": name,
            "path": str(path),
          }
        )
  print(f"Running {len(jobs)} rollouts with {args.workers} workers...", flush=True)
  results: dict[tuple[str, str, str], dict[str, Any]] = {}
  with ProcessPoolExecutor(max_workers=args.workers) as ex:
    futs = {ex.submit(_run_job, j): j for j in jobs}
    for fut in as_completed(futs):
      bench, sc_key, name, res = fut.result()
      results[(bench, sc_key, name)] = res
      if bench == "official":
        print(
          f"[official {sc_key:13s} {name:8s}] COMBO={res['combo_mean_3d_rmse_mm']:.2f} "
          f"(raw={res['combo_raw_mean_3d_rmse_mm']:.2f}) HOLD={res['hold_mean_rmse_mm']:.2f} "
          f"P2P={res['p2p_end_mean_mm']:.2f} lag={res['sine_mean_lag_ms']:+.1f}ms "
          f"q={res['q19_rmse_deg']:.3f}deg tau={res['peak_tau_pct']:.1f}% "
          f"sat={res['sat_frames']} div={res['diverged']} "
          f"self={100*res['self_collision_frame_frac']:.2f}% "
          f"maxpen={res['self_collision_max_penetration_mm']:.1f}mm "
          f"(roll={res['rollout_seconds']:.1f}s mon={res['monitor_seconds']:.1f}s)",
          flush=True,
        )
      else:
        print(
          f"[mobile   {sc_key:13s} {name:8s}] flange={res['flange_mean_rmse_mm']:.2f}mm "
          f"rot={0.5*(res['rot_l_rmse_deg']+res['rot_r_rmse_deg']):.3f}deg "
          f"q={res['q19_rmse_deg']:.3f}deg tau={res['peak_tau_pct']:.1f}% "
          f"sat={res['sat_frames']} zmp={res['zmp_min_margin_m']*1000:.1f}mm "
          f"div={res['diverged']} self={100*res['self_collision_frame_frac']:.2f}% "
          f"maxpen={res['self_collision_max_penetration_mm']:.1f}mm "
          f"(roll={res['rollout_seconds']:.1f}s mon={res['monitor_seconds']:.1f}s)",
          flush=True,
        )

  for (bench, sc_key, name), res in results.items():
    key = "official_181s_fixed" if bench == "official" else "mobile_20s"
    summary[key].setdefault(sc_key, {})[name] = res

  summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
  out_json = args.out_dir / "p72_sim_eval_summary.json"
  out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  print(f"\n[Done] Wrote {out_json} in {summary['elapsed_s']} s", flush=True)


if __name__ == "__main__":
  main()
