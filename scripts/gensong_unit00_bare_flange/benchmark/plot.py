"""Plot raw world-frame errors without shifting or smoothing."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scripts.gensong_unit00_bare_flange.benchmark.evaluate import pose, read_trace
from scripts.gensong_unit00_bare_flange.benchmark.protocol import WINDOWS, plant

from mjlab.asset_zoo.robots.gensong_unit00_bare_flange import SCENE_XML


def plot(path):
  model = plant(SCENE_XML)
  ref = read_trace(path / "reference.npz")
  xyz, _ = pose(model, np.pad(ref["q"], ((0, 0), (4, 0))))
  plt.rcParams.update(
    {
      "font.family": "Noto Sans CJK JP",
      "font.size": 11,
      "axes.spines.top": False,
      "axes.spines.right": False,
      "axes.spines.left": False,
      "axes.edgecolor": "#93a2ae",
      "text.color": "#193345",
    }
  )
  fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
  for name, label, color in [
    ("pd", "纯 PD", "#ba4b15"),
    ("wbc", "MPC + WBC", "#006f83"),
  ]:
    data = read_trace(path / f"{name}.npz")
    p, _ = pose(model, data["state"])
    for i, ax in enumerate(axes):
      ax.plot(
        ref["t"],
        1000 * np.linalg.norm(p[:, i] - xyz[:, i], axis=1),
        color=color,
        lw=1.4,
        label=label,
      )
  for i, ax in enumerate(axes):
    ax.set_ylabel(["左法兰  /  mm", "右法兰  /  mm"][i])
    ax.set(xlim=(0, 16), ylim=(0, 46), yticks=[0, 10, 20, 30, 40])
    ax.grid(axis="y", lw=0.6, alpha=0.4)
    for j, ((a, b), title) in enumerate(
      zip(WINDOWS.values(), ["零位", "左肘", "多轴", "留出"], strict=True)
    ):
      if j % 2:
        ax.axvspan(a, b, color="#ebf2f5", zorder=-1)
      if not i:
        ax.text((a + b) / 2, 47, title, ha="center")
  axes[-1].set_xlabel("仿真时间  /  s")
  axes[0].legend(loc="upper right", bbox_to_anchor=(1.01, 1.40), ncol=2, frameon=False)
  fig.suptitle(
    "Unit00   /   双法兰世界系位置误差", x=0.09, y=0.98, ha="left", weight="bold"
  )
  fig.subplots_adjust(top=0.81, left=0.09, right=0.98, bottom=0.13, hspace=0.16)
  fig.savefig(path / "flanges.png", dpi=135)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("out", type=Path)
  plot(parser.parse_args().out)
