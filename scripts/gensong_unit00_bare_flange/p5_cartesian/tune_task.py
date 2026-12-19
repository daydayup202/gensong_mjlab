"""Generate the official kuavo-ros2 tuned task.info for Unit00 EE tracking.

Exact Python equivalent of ``synthesize_tuned_task()`` in
``kuavo-ros2/src/humanoid_controllers/scripts/run_ssot_matrix_acceptance.sh``
(lines 60-190). Strictly reads the source task.info read-only and writes a
temporary tuned copy.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _find_named_block(text: str, start_idx: int, name: str) -> tuple[int, int]:
  m = re.search(rf"(?m)^\s*{re.escape(name)}\b\s*\{{", text[start_idx:])
  if not m:
    raise RuntimeError(f"Could not find block '{name}' from offset {start_idx}")
  open_brace = start_idx + m.end() - 1
  depth = 0
  for i in range(open_brace, len(text)):
    if text[i] == "{":
      depth += 1
    elif text[i] == "}":
      depth -= 1
      if depth == 0:
        return start_idx + m.start(), i + 1
  raise RuntimeError(f"Unclosed block '{name}'")


def _patch_path(text: str, path: list[str], updates: dict[str, str]) -> str:
  lo, hi = 0, len(text)
  for name in path:
    sub_lo, sub_hi = _find_named_block(text[lo:hi], 0, name)
    lo, hi = lo + sub_lo, lo + sub_hi
  block = text[lo:hi]
  for key_pat, val_repl in updates.items():
    block_new, n = re.subn(key_pat, val_repl, block, count=1, flags=re.MULTILINE)
    if n == 1:
      block = block_new
  return text[:lo] + block + text[hi:]


def synthesize_tuned_task(
  src_path: Path, dst_path: Path, *, keep_soft_torso: bool = False
) -> None:
  """Patch stock unit00/task.info identically to run_ssot_matrix_acceptance.sh.

  When ``keep_soft_torso=True``, keeps the stock ``baseCost.Q/R.arm[0..4]`` and
  ``torsoTracking.muWeights`` so ``BodyEeOnly`` whole-body trajectories can still
  squat/sway freely while receiving the 18x higher EE weights and stiffer WBC gains.
  """
  txt = src_path.read_text(encoding="utf-8")
  txt = _patch_path(
    txt,
    ["sqp"],
    {
      r"(nThreads\s+)\d+": r"\g<1>3",
      r"(sqpIteration\s+)\d+": r"\g<1>2",
    },
  )
  txt = _patch_path(
    txt,
    ["baseCost", "Q", "base", "wheelBasedMobileManipulator"],
    {
      r"(\(0,0\)\s+)[0-9.eE+-]+": r"\g<1>10000.0",
      r"(\(1,1\)\s+)[0-9.eE+-]+": r"\g<1>10000.0",
      r"(\(2,2\)\s+)[0-9.eE+-]+": r"\g<1>10000.0",
    },
  )
  if not keep_soft_torso:
    txt = _patch_path(
      txt,
      ["baseCost", "Q", "arm"],
      {
        r"(\(0,0\)\s+)[0-9.eE+-]+": r"\g<1>1800.0",
        r"(\(1,1\)\s+)[0-9.eE+-]+": r"\g<1>1800.0",
        r"(\(2,2\)\s+)[0-9.eE+-]+": r"\g<1>1800.0",
        r"(\(3,3\)\s+)[0-9.eE+-]+": r"\g<1>1800.0",
        r"(\(4,4\)\s+)[0-9.eE+-]+": r"\g<1>600.0",
      },
    )
    txt = _patch_path(
      txt,
      ["baseCost", "R", "arm"],
      {
        r"(\(0,0\)\s+)[0-9.eE+-]+": r"\g<1>900.0",
        r"(\(1,1\)\s+)[0-9.eE+-]+": r"\g<1>900.0",
        r"(\(2,2\)\s+)[0-9.eE+-]+": r"\g<1>900.0",
        r"(\(3,3\)\s+)[0-9.eE+-]+": r"\g<1>900.0",
        r"(\(4,4\)\s+)[0-9.eE+-]+": r"\g<1>450.0",
      },
    )
    txt = _patch_path(
      txt,
      ["torsoTracking", "muWeights"],
      {
        r"(\(0,0\)\s+)[0-9.eE+-]+": r"\g<1>120.0",
        r"(\(1,0\)\s+)[0-9.eE+-]+": r"\g<1>120.0",
        r"(\(2,0\)\s+)[0-9.eE+-]+": r"\g<1>120.0",
        r"(\(3,0\)\s+)[0-9.eE+-]+": r"\g<1>240.0",
        r"(\(4,0\)\s+)[0-9.eE+-]+": r"\g<1>360.0",
        r"(\(5,0\)\s+)[0-9.eE+-]+": r"\g<1>120.0",
      },
    )
  txt = _patch_path(
    txt,
    ["endEffector", "muWeights"],
    {
      r"(\(0,0\)\s+)[0-9.eE+-]+": r"\g<1>180.0",
      r"(\(1,0\)\s+)[0-9.eE+-]+": r"\g<1>180.0",
      r"(\(2,0\)\s+)[0-9.eE+-]+": r"\g<1>180.0",
      r"(\(3,0\)\s+)[0-9.eE+-]+": r"\g<1>420.0",
      r"(\(4,0\)\s+)[0-9.eE+-]+": r"\g<1>420.0",
      r"(\(5,0\)\s+)[0-9.eE+-]+": r"\g<1>420.0",
    },
  )
  txt = _patch_path(
    txt,
    ["finalEndEffector", "muWeights"],
    {
      r"(\(0,0\)\s+)[0-9.eE+-]+": r"\g<1>220.0",
      r"(\(1,0\)\s+)[0-9.eE+-]+": r"\g<1>220.0",
      r"(\(2,0\)\s+)[0-9.eE+-]+": r"\g<1>220.0",
      r"(\(3,0\)\s+)[0-9.eE+-]+": r"\g<1>500.0",
      r"(\(4,0\)\s+)[0-9.eE+-]+": r"\g<1>500.0",
      r"(\(5,0\)\s+)[0-9.eE+-]+": r"\g<1>500.0",
    },
  )
  for blk in (
    "eeJointBias",
    "armPostureTracking",
    "selfDistanceConstraint",
    "selfCollision",
  ):
    try:
      txt = _patch_path(txt, [blk], {r"(activate\s+)true\b": r"\g<1>false"})
    except RuntimeError:
      pass
  txt = _patch_path(
    txt,
    ["lowJointAccelTask", "kp"],
    {
      r"(\(0,0\)\s+)[0-9.eE+-]+": r"\g<1>30.00",
      r"(\(1,0\)\s+)[0-9.eE+-]+": r"\g<1>30.00",
      r"(\(2,0\)\s+)[0-9.eE+-]+": r"\g<1>30.00",
      r"(\(3,0\)\s+)[0-9.eE+-]+": r"\g<1>30.00",
      r"(\(4,0\)\s+)[0-9.eE+-]+": r"\g<1>20.00",
    },
  )
  txt = _patch_path(
    txt,
    ["lowJointAccelTask", "kd"],
    {
      r"(\(0,0\)\s+)[0-9.eE+-]+": r"\g<1>6.2",
      r"(\(1,0\)\s+)[0-9.eE+-]+": r"\g<1>6.2",
      r"(\(2,0\)\s+)[0-9.eE+-]+": r"\g<1>6.2",
      r"(\(3,0\)\s+)[0-9.eE+-]+": r"\g<1>6.2",
      r"(\(4,0\)\s+)[0-9.eE+-]+": r"\g<1>5.0",
    },
  )
  txt = _patch_path(
    txt,
    ["armAccelTask", "kp"],
    {
      r"(\(1,0\)\s+)[0-9.eE+-]+": r"\g<1>140.0",
      r"(\(2,0\)\s+)[0-9.eE+-]+": r"\g<1>140.0",
      r"(\(4,0\)\s+)[0-9.eE+-]+": r"\g<1>95.0",
      r"(\(5,0\)\s+)[0-9.eE+-]+": r"\g<1>95.0",
      r"(\(6,0\)\s+)[0-9.eE+-]+": r"\g<1>95.0",
      r"(\(8,0\)\s+)[0-9.eE+-]+": r"\g<1>140.0",
      r"(\(9,0\)\s+)[0-9.eE+-]+": r"\g<1>140.0",
      r"(\(11,0\)\s+)[0-9.eE+-]+": r"\g<1>95.0",
      r"(\(12,0\)\s+)[0-9.eE+-]+": r"\g<1>95.0",
      r"(\(13,0\)\s+)[0-9.eE+-]+": r"\g<1>95.0",
    },
  )
  txt = _patch_path(
    txt,
    ["armAccelTask", "kd"],
    {
      r"(\(1,0\)\s+)[0-9.eE+-]+": r"\g<1>19.0",
      r"(\(2,0\)\s+)[0-9.eE+-]+": r"\g<1>19.0",
      r"(\(4,0\)\s+)[0-9.eE+-]+": r"\g<1>18.0",
      r"(\(5,0\)\s+)[0-9.eE+-]+": r"\g<1>18.0",
      r"(\(6,0\)\s+)[0-9.eE+-]+": r"\g<1>18.0",
      r"(\(8,0\)\s+)[0-9.eE+-]+": r"\g<1>19.0",
      r"(\(9,0\)\s+)[0-9.eE+-]+": r"\g<1>19.0",
      r"(\(11,0\)\s+)[0-9.eE+-]+": r"\g<1>18.0",
      r"(\(12,0\)\s+)[0-9.eE+-]+": r"\g<1>18.0",
      r"(\(13,0\)\s+)[0-9.eE+-]+": r"\g<1>18.0",
    },
  )
  dst_path.write_text(txt, encoding="utf-8")


def main() -> None:
  args = sys.argv[1:]
  keep_soft_torso = False
  if "--keep-soft-torso" in args:
    keep_soft_torso = True
    args = [a for a in args if a != "--keep-soft-torso"]
  if len(args) != 2:
    raise SystemExit("Usage: tune_task.py [--keep-soft-torso] SRC_TASK DST_TASK")
  synthesize_tuned_task(
    Path(args[0]), Path(args[1]), keep_soft_torso=keep_soft_torso
  )


if __name__ == "__main__":
  main()
