"""Convert rendered demo MP4s to smooth GIFs and copy to a local export folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image


def convert_all(media_dir: Path, export_dir: Path | None = None, width: int = 480) -> None:
  if export_dir is not None:
    export_dir.mkdir(parents=True, exist_ok=True)
  for mp4 in sorted(media_dir.glob("*.mp4")):
    gif = mp4.with_suffix(".gif")
    reader = imageio.get_reader(str(mp4))
    frames: list[Image.Image] = []
    for i, frame in enumerate(reader):
      if i % 2 == 0:
        img = Image.fromarray(frame)
        img = img.resize(
          (width, int(width * img.height / img.width)),
          Image.Resampling.LANCZOS,
        )
        frames.append(img)
    reader.close()
    if frames:
      frames[0].save(
        str(gif),
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        optimize=True,
      )
    if export_dir is not None:
      (export_dir / mp4.name).write_bytes(mp4.read_bytes())
      (export_dir / gif.name).write_bytes(gif.read_bytes())
    print(
      f"{mp4.stem}: mp4={mp4.stat().st_size // 1024}KB, "
      f"gif={gif.stat().st_size // 1024}KB, frames={len(frames)}"
    )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--media-dir", type=Path, default=Path("docs/media/gensong_2w_stair"))
  parser.add_argument("--export-dir", type=Path, default=Path("/mnt/d/rl/gensong_2w_stair_demos"))
  parser.add_argument("--width", type=int, default=480)
  args = parser.parse_args()
  convert_all(args.media_dir, args.export_dir, args.width)


if __name__ == "__main__":
  main()
