#!/usr/bin/env python3
"""Pin the IK replay to the prepared Gensong base pose.

The recorded IK sequence contains setup and reset base motion around the box
operation. The live workflow now starts in the prepared work pose, so those
base transitions are removed while the original arm, lower-body, suction,
timing, and box references are preserved.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


BASE = slice(23, 26)
PREPARED_BASE = np.array([0.20, 0.12, 0.0], dtype=float)


def transform_rows(source: np.ndarray,
                   prepared_base: np.ndarray = PREPARED_BASE) -> tuple[np.ndarray, dict[str, float]]:
    if source.ndim != 2 or source.shape[1] != 33 or len(source) < 3:
        raise ValueError("Expected a 33-column IK replay CSV")
    times = source[:, 0]
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("Source replay timestamps must increase strictly")
    prepared_base = np.asarray(prepared_base, dtype=float)
    if prepared_base.shape != (3,) or not np.all(np.isfinite(prepared_base)):
        raise ValueError("Prepared base pose must contain three finite values")
    result = source.copy()
    result[:, BASE] = prepared_base
    metrics = {
        "source_duration_sec": float(source[-1, 0]),
        "transformed_duration_sec": float(result[-1, 0]),
        "prepared_base_x_m": float(prepared_base[0]),
        "prepared_base_y_m": float(prepared_base[1]),
        "prepared_base_yaw_rad": float(prepared_base[2]),
        "base_motion_removed": True,
    }
    return result, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-x", type=float, default=float(PREPARED_BASE[0]))
    parser.add_argument("--base-y", type=float, default=float(PREPARED_BASE[1]))
    parser.add_argument("--base-yaw", type=float, default=float(PREPARED_BASE[2]))
    args = parser.parse_args()
    with args.source.open(newline="") as source_file:
        reader = csv.reader(source_file)
        header = next(reader)
        source = np.asarray([[float(cell) for cell in row] for row in reader], dtype=float)
    result, metrics = transform_rows(source, np.array([args.base_x, args.base_y, args.base_yaw]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(header)
        writer.writerows(result.tolist())
    summary_path = args.output.with_name("diffdrive_replay_summary.json")
    summary_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"csv": str(args.output), "summary": str(summary_path), **metrics}, indent=2))


if __name__ == "__main__":
    main()
