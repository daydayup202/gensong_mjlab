"""Build mobile-base P6 lockstep simulation scheduler inside isolated container."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

root = Path("/ws/src/humanoid_controllers")
build = Path("/ws/build_humble/humanoid_controllers")
flags = build / "CMakeFiles/humanoid_controllers_lib.dir/flags.make"
args = []
for line in flags.read_text().splitlines():
  if line.startswith("CXX_"):
    args.extend(shlex.split(line.split(" = ", 1)[1]))
source = (root / "src/humanoid_controller_component.cpp").read_text()
a = source.index("  controller_ = std::make_unique")
b = source.index("  if (!controller_->init", a)
c = source.index("  // main control loop", b)
d = source.index('  std::cout << "controlLoop:', c)
scratch = "#include <fstream>\n" + source[:a] + Path("/p6/lockstep_p6.inc").read_text()
scratch += (
  source[b:c]
  + "  controller_->runSteps(is_running_);\n"
  + source[d : source.index("RCLCPP_COMPONENTS_REGISTER_NODE")]
)
Path("/tmp/sim.cpp").write_text(scratch)
link = (build / "CMakeFiles/humanoid_controller_node.dir/link.txt").read_text()
subprocess.run(
  ["c++", *args, "-O0", "-g0", "-c", "/tmp/sim.cpp", "-o", "/tmp/sim.o"],
  cwd=build,
  check=True,
)
subprocess.run(
  shlex.split(link.replace("-o humanoid_controller_node ", "/tmp/sim.o -o /tmp/sim ")),
  cwd=build,
  check=True,
)
launch = (root / "launch/gensong_v3_control.launch.py").read_text()
launch = (
  "import sys\nsys.path.insert(0, '/ws/src/humanoid_controllers/launch')\n" + launch
)
Path("/tmp/p6_profiles.py").write_text(
  (root / "launch/gensong_launch_profiles.py").read_text()
)
launch = launch.replace("from gensong_launch_profiles", "from p6_profiles")
launch = launch.replace(
  'package="humanoid_controllers",\n        executable="humanoid_controller_node",',
  'executable="/tmp/sim",',
)
launch = launch.replace('profile["safe_home_joint_positions"]', "[0.0]*19")
# Mobile P6: explicitly enable wbc_watch_odom=True so WBC tracks /odom and publishes /move_base/base_cmd_vel!
launch = launch.replace('"real": False,', '"real": False, "wbc_watch_odom": True,')
assert 'executable="/tmp/sim"' in launch
Path("/tmp/p6.launch.py").write_text(launch)
