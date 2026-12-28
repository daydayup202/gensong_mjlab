"""Supplement the historical MPC references with matched P6 mobile ROS lockstep runs.

Only the P6-wire cases have a matching BaseArm interface. Keep all ROS topics
in the upstream networkless private-IPC container and use read-only overlays.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np
from scripts.gensong_unit00_bare_flange import build_asset
from scripts.gensong_unit00_bare_flange.p73_probe import eval_p73_probe as probe
from scripts.gensong_unit00_bare_flange.p73_workspace_payload import eval_p73 as suite

from .policy import ROOT


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("out", type=Path)
  out = ap.parse_args().out.resolve()
  out.mkdir(parents=True, exist_ok=True)
  base = ROOT / "scripts/gensong_unit00_bare_flange"
  p6 = ROOT / "docs/benchmarks/unit00_p6"
  q = np.load(p6 / "ik_reference.npz")["q_ref"]
  results = {}
  with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    driver = root / "p6_mobile"
    shutil.copytree(base / "p6_mobile", driver)
    # Verify the original ROS stack and mesh hashes. P7 has a newer
    # local scene, so send its actual NoSlip=1 compiled model into Docker.
    build_asset.build(Path(os.environ["WBC"]).resolve())
    assert mj.__version__ == "3.7.0"
    capture = driver / "capture_wbc_p6.py"
    code = capture.read_text()
    code = (
      code[: code.index("  m = plant(")]
      + '  m = mj.MjModel.from_binary_path("/out/plant.mjb")'
      + "\n"
      + code[code.index("  d = mj.MjData(m)") :]
    )
    capture.write_text(code)
    runner = driver / "run_wbc_p6.sh"
    runner.write_text(
      runner.read_text()
      .replace(
        'python3 "$SCRIPT_DIR/../build_asset.py" --wbc "$WBC" --check',
        'test -s "$1/plant.mjb"',
      )
      .replace(
        'P5_DIR="$(realpath "$SCRIPT_DIR/../p5_cartesian")"',
        f'P5_DIR="{base}/p5_cartesian"',
      )
    )
    for j in suite.build_p73_eval_jobs(Path("unused")):
      if j["kind"] != "mobile_20s" or j["fixed"]:
        continue
      job = out / j["key"].replace("::", "_")
      job.mkdir(exist_ok=True)
      plant = probe.make_probe_plant(
        fixed=False,
        use_real_sysid=j["use_real_sysid"],
        left_kg=j.get("left_kg", 0),
        right_kg=j.get("right_kg", 0),
        torso_kg=j.get("torso_kg", 0),
        com_forward_m=j.get("com_forward_m", 0),
      )
      plant.actuator_ctrlrange[2:7] = np.stack(
        (-probe.EFFORT_HAL[:5], probe.EFFORT_HAL[:5]), axis=1
      )
      mj.mj_saveModel(plant, str(job / "plant.mjb"))
      shutil.copyfile(p6 / "command.npz", job / "command.npz")
      path = job / "wbc_mobile.npz"
      if not path.exists():
        subprocess.run(["bash", str(runner), str(job)], check=True)
      with np.load(path) as data:
        states = data["state"]
        assert len(states) == len(q)
        reference = np.zeros_like(states)
        reference[:, -19:] = q
        err = (
          probe.extract_flange_poses(plant, states)[0]
          - probe.extract_flange_poses(plant, reference)[0]
        )
        rms = np.sqrt((err**2).sum(-1).mean(axis=0)) * 1000
        results[j["key"]] = dict(
          flange_pos_rmse_mm=float(rms.mean()),
          left_right_mm=rms.tolist(),
          policy_updates=int(data["policy_updates"]),
          replay_max=float(data["replay_max"]),
          **probe.evaluate_self_collision(states[:, -19:], fixed=False),
        )
        (out / "wbc.json").write_text(json.dumps(results, indent=2) + "\n")
        print(j["key"], results[j["key"]], flush=True)


if __name__ == "__main__":
  main()
