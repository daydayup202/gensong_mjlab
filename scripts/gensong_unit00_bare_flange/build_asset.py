"""Import the pinned Unit00 V2.2 scene using byte-identical meshes in this repo."""

import argparse
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "src/mjlab/asset_zoo/robots/gensong_unit00_bare_flange"
SCENE = Path("composed/unit00/bare_flange/scene_friction.xml")
SOURCES = (
  SCENE,
  SCENE.with_name("tool_inertial.json"),
  Path("robots/unit00/robot.yaml"),
  Path("robots/unit00/body.urdf"),
  Path("robots/unit00/calibration/calibration_v2_params.yaml"),
)
LOCK = OUTPUT / "source.json"


def digest(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def build(wbc: Path) -> str:
  assets = wbc / "gensong_asseets"
  source = assets / SCENE
  root = ET.parse(source).getroot()
  if root.get("model") != "unit00_bare_flange":
    raise ValueError("Expected calibrated Unit00 with two bare flanges")
  manifest = json.loads(LOCK.read_text())
  hashes = manifest["sha256"]
  for path in SOURCES:
    if digest(assets / path) != hashes[path.as_posix()]:
      raise ValueError(f"{path} differs from WBC {manifest['wbc_commit']}")
  used = {geom.get("mesh") for geom in root.iter("geom")}
  for asset in root.findall("asset"):
    for mesh in asset.findall("mesh"):
      if mesh.get("name") not in used:
        asset.remove(mesh)
        continue
      original = source.parent / mesh.attrib["file"]
      folder = (
        "gensong_wheel_v3"
        if "robot_mesh_" in mesh.attrib["name"]
        else "gsrobot_description"
      )
      local = ROOT / "gensong_asseets" / folder / "meshes" / original.name
      expected = hashes[local.relative_to(ROOT).as_posix()]
      if digest(original) != expected or digest(local) != expected:
        raise ValueError(f"Different mesh content: {local}")
      mesh.set("file", Path(os.path.relpath(local, OUTPUT)).as_posix())
  ET.indent(root)
  return ET.tostring(root, encoding="unicode") + "\n"


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--wbc", type=Path, required=True, help="WBC checkout root")
  parser.add_argument("--check", action="store_true", help="Compare without writing")
  args = parser.parse_args()
  contents = build(args.wbc.resolve()).encode()
  path = OUTPUT / SCENE.name
  if args.check:
    if path.read_bytes() != contents:
      raise SystemExit(f"{path} differs from pinned import")
  else:
    path.write_bytes(contents)
