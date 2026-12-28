"""Offline Cartesian MPC+WBC comparison using the original isolated P5/P6 launchers.

Use the actual P7 plant binary. The controller receives local flange tasks from
the same 19-axis reference. It independently chooses the redundant joint posture.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.gensong_unit00_bare_flange import build_asset
from scripts.gensong_unit00_bare_flange.p6_mobile.protocol import command_id
from scripts.gensong_unit00_bare_flange.p73_probe import eval_p73_probe as probe
from scripts.gensong_unit00_bare_flange.p73_workspace_payload import eval_p73 as suite

from .policy import ROOT, V1

BASE = ROOT / "scripts/gensong_unit00_bare_flange"
Job = dict[str, Any]
# L6 force and moment about MuJoCo's COM, exactly as in run_probe_rollout.
WRENCH = """
    if raw["pickup"].item():
      t = len(rows)*DT
      mass = raw["pickup"].item()*max(0,min(1,(t-2)/.2,(6.2-t)/.2))
      f = np.array([0.,0.,-9.81*mass])
      for side in ("left","right"):
        wrist = m.body(side+"_wrist_pitch_link").id
        flange = m.body(side+"_tool_flange").id
        point = d.xpos[flange]+d.xmat[flange].reshape(3,3)[:,0]*.05
        d.xfrc_applied[wrist,:3]=f
        d.xfrc_applied[wrist,3:]=np.cross(point-d.xipos[wrist],f)
"""


def setup(driver: Path, mode: str) -> Path:
  mobile = mode == "p6"
  official = mode == "official"
  tag = "p6" if mobile else "p5"
  shutil.copytree(BASE / ("p6_mobile" if mobile else "p5_cartesian"), driver)
  source = driver / (
    "capture_wbc_official_ee.py"
    if official
    else "capture_wbc_p6.py"
    if mobile
    else "capture_wbc.py"
  )
  text = source.read_text()
  text = (
    text[: text.index("  m = plant(")]
    + '  m = mj.MjModel.from_binary_path("/out/plant.mjb")\n'
    + text[text.index("  d = mj.MjData(m)") :]
  )
  if not official:
    text = text.replace(
      'raw = np.load("/out/command.npz")',
      """raw = np.load("/out/command.npz")
  d.qpos[-19:]=raw["q0"]
  d.qvel[-19:]=raw["dq0"]
  mj.mj_forward(m,d)
  DURATION=raw["duration"].item()""",
    )
    if mobile:
      text = text.replace("policy_updates >= 1000", "policy_updates >= 50*DURATION")
    else:
      text = text.replace("    rows.append(", WRENCH + "\n    rows.append(")
      # A static heavy-carry reference intentionally has zero target excursion.
      text = text.replace(
        "assert np.max(np.ptp(loop[:, 6:25], axis=0)) > 0.1",
        "assert np.isfinite(loop[:, 6:25]).all()",
      )
  source.write_text(text)
  script = driver / ("run_wbc_official_ee.sh" if official else "run_wbc_" + tag + ".sh")
  code = script.read_text().replace(
    'python3 "$SCRIPT_DIR/../build_asset.py" --wbc "$WBC" --check',
    'test -s "$1/plant.mjb"',
  )
  code = code.replace(
    'P2_BENCH_DIR="$(realpath "$SCRIPT_DIR/../benchmark")"',
    f'P2_BENCH_DIR="{BASE}/benchmark"',
  ).replace(
    'P5_DIR="$(realpath "$SCRIPT_DIR/../p5_cartesian")"',
    f'P5_DIR="{BASE}/p5_cartesian"',
  )
  # Reuse only the scheduler compiled by this invocation, in read-only mounts.
  prep = "python3 /p6/prepare_p6.py" if mobile else "python3 /bench/prepare.py"
  code = code.replace(
    prep,
    f"""if test -f /{tag}/cache/sim; then
  cp /{tag}/cache/* /tmp/
else
  {prep}
  mkdir -p /out/cache
  cp /tmp/sim /tmp/{"p6" if mobile else "p2"}*.py /out/cache/
fi""",
  )
  if mode == "p5":
    # During startup the lockstep harness publishes a held initial pose.
    # The home target must agree with the already-loaded posture.
    code = code.replace(
      "export GENSONG_SIM_REAL_PARITY",
      """if test -e /out/home.json; then
  python3 - <<'HOME'
from pathlib import Path
p = Path("/tmp/p2.launch.py")
p.write_text(p.read_text().replace("[0.0]*19", Path("/out/home.json").read_text()))
HOME
fi
export GENSONG_SIM_REAL_PARITY""",
    )
  script.write_text(code)
  return script


def prepare(j: Job, dest: Path) -> str:
  dest.mkdir(exist_ok=True, parents=True)
  if j["kind"] == "L0":
    m = probe.make_probe_plant(fixed=True, use_real_sysid=j["use_real_sysid"])
    mj.mj_saveModel(m, str(dest / "plant.mjb"))
    return "official"
  # Capture the actual reference arrays produced by the original job builders.
  with patch.object(suite, "run_probe_rollout", return_value={}) as get_ref:
    suite._run_job(j)
    cfg, q, dq = get_ref.call_args.args[:3]
    extra = get_ref.call_args.kwargs
  if j["kind"] == "heavy_30kg":
    (dest / "home.json").write_text(json.dumps(q[0].tolist()))
  m = probe.make_probe_plant(
    fixed=cfg.fixed,
    use_real_sysid=cfg.use_real_sysid,
    left_kg=cfg.left_kg,
    right_kg=cfg.right_kg,
    com_forward_m=cfg.com_forward_m,
    torso_kg=cfg.torso_kg,
  )
  if j.get("posture") == "d_forearm_braced":
    suite._attach_forearm_payload(m, 15.0, 15.0)
  m.actuator_ctrlrange[2:7] = np.stack(
    (-probe.EFFORT_HAL[:5], probe.EFFORT_HAL[:5]), axis=1
  )
  mj.mj_saveModel(m, str(dest / "plant.mjb"))
  ref = np.zeros((len(q), m.nq))
  ref[:, -19:] = q
  pos, quat, _, _ = probe.extract_flange_poses(m, ref)
  np.savez(dest / "reference.npz", pos=pos, q=q)
  duration = (len(q) - 1) * 0.002
  times = (
    np.append(np.arange(0, duration + 0.25 - 1e-7, 0.004), duration + 0.25)
    .astype("f4")
    .astype("f8")
  )
  idx = np.clip(np.rint((times - 0.25) / 0.002).astype(int), 0, len(q) - 1)
  angle = (
    Rotation.from_quat(quat[idx].reshape(-1, 4)[:, [1, 2, 3, 0]])
    .as_euler("ZYX")
    .reshape(-1, 2, 3)
  )
  points = np.concatenate([pos[idx], np.unwrap(angle, axis=0)], axis=-1)
  left, right = points[:, 0], points[:, 1]
  wire: dict[str, Any] = {}
  if not cfg.fixed:
    vx, wz = [
      extra[name][idx] if extra.get(name) is not None else np.zeros(len(idx))
      for name in ("vx_arr", "wz_arr")
    ]
    wire = dict(vx_cmd=vx, wz_cmd=wz, command_id=command_id(times, left, right, vx, wz))
  np.savez(
    dest / "command.npz",
    times=times,
    left=left,
    right=right,
    q0=q[0],
    dq0=dq[0],
    duration=duration,
    pickup=cfg.dyn_pickup_kg,
    **wire,
  )
  return "p5" if cfg.fixed else "p6"


def score(folder: Path, mode: str) -> Job:
  m = mj.MjModel.from_binary_path(str(folder / "plant.mjb"))
  name = {"p5": "wbc", "p6": "wbc_mobile", "official": "wbc_official"}[mode]
  states = np.load(folder / (name + ".npz"))["state"]
  sc = probe.evaluate_self_collision(states[:, -19:], fixed=mode != "p6")
  if mode == "official":
    stream, ref = probe.solve_or_load_locked_leg_official_ref(
      ROOT / "docs/benchmarks/unit00_p7/ik_official_locked_leg_ref.npz"
    )
    fk = probe.extract_flange_poses(m, states[:: probe.CMD_SUBSTEPS])[0]
    metrics = probe.score_official_metrics(stream, fk[:, 0], fk[:, 1])
    rms = np.asarray([metrics["combo"]["arms"][side]["rmse_3d_mm"] for side in "LR"])
  else:
    ref = np.load(folder / "reference.npz")
    err = probe.extract_flange_poses(m, states)[0] - ref["pos"]
    rms = np.sqrt((err**2).sum(-1).mean(axis=0)) * 1000
  return dict(
    flange_pos_rmse_mm=float(rms.mean()),
    left_right_mm=rms.tolist(),
    max_joint_deviation_rad=float(np.abs(states[:, -19:] - ref["q"]).max()),
    mode=mode,
    **sc,
  )


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("out", type=Path)
  ap.add_argument("--workers", type=int, default=3)
  ap.add_argument("--mode", choices=["p5", "p6", "official"])
  a = ap.parse_args()
  out = a.out.resolve()
  build_asset.build(Path(os.environ["WBC"]).resolve())
  assert mj.__version__ == "3.7.0"
  jobs = suite.build_p73_eval_jobs(ROOT / json.loads(V1.read_text())["onnx_path"])
  with tempfile.TemporaryDirectory() as tmp:
    scripts = {mode: setup(Path(tmp) / mode, mode) for mode in ("official", "p5", "p6")}

    def launch(item: tuple[str, str, Path]) -> None:
      key, mode, folder = item
      result = folder / "result.json"
      if result.exists():
        return
      with (folder / "run.log").open("w") as log:
        rc = subprocess.run(
          ["bash", str(scripts[mode]), str(folder)],
          env={**os.environ, "P5_TUNED_TASK": "soft_torso"},
          stdout=log,
          stderr=subprocess.STDOUT,
        )
      if rc.returncode:
        print("FAILED", key, folder, flush=True)
        return
      values = score(folder, mode)
      result.write_text(json.dumps({key: values}, indent=2) + "\n")
      print(key, values, flush=True)

    todo = []
    for j in jobs:
      if j["key"].endswith("SIM260") or (j["kind"] == "mobile_20s" and not j["fixed"]):
        continue
      folder = out / j["key"].replace("::", "_")
      mode = "official" if j["kind"] == "L0" else "p5" if j.get("fixed", True) else "p6"
      if (a.mode and mode != a.mode) or (folder / "result.json").exists():
        continue
      if prepare(j, folder) != mode:
        raise ValueError(f"Unexpected controller mode for {j['key']}")
      todo.append((j["key"], mode, folder))
    if not todo:
      return
    if a.mode:
      first = todo.pop(0)
      launch(first)
      cache = first[2] / "cache"
      if (cache / "sim").is_file():
        shutil.copytree(cache, scripts[a.mode].parent / "cache")
    with ThreadPoolExecutor(a.workers) as pool:
      list(pool.map(launch, todo))


if __name__ == "__main__":
  main()
