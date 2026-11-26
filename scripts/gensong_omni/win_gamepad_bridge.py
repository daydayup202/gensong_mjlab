r"""Zero-dependency Windows XInput -> WSL2 UDP gamepad bridge for Gensong Omni.

Run this script on Windows PowerShell while play_gamepad.py runs in WSL2:
    python \\wsl.localhost\Ubuntu-24.04\home\lairz\gensong_mjlab\scripts\gensong_omni\win_gamepad_bridge.py

Maps an Xbox / XInput controller into standard Linux axis/button IDs expected by
scripts/gensong_omni/play_gamepad.py over UDP 127.0.0.1:19527.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import socket
import time


class _XInputGamepad(ctypes.Structure):
  _fields_ = [
    ("wButtons", ctypes.c_ushort),
    ("bLeftTrigger", ctypes.c_ubyte),
    ("bRightTrigger", ctypes.c_ubyte),
    ("sThumbLX", ctypes.c_short),
    ("sThumbLY", ctypes.c_short),
    ("sThumbRX", ctypes.c_short),
    ("sThumbRY", ctypes.c_short),
  ]


class _XInputState(ctypes.Structure):
  _fields_ = [
    ("dwPacketNumber", ctypes.c_ulong),
    ("Gamepad", _XInputGamepad),
  ]


def _load_xinput():
  for dll in ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"):
    try:
      return ctypes.windll.LoadLibrary(dll)
    except OSError:
      continue
  raise RuntimeError("Could not load Windows XInput DLL.")


def main() -> None:
  parser = argparse.ArgumentParser(description="Windows XInput -> WSL UDP Gamepad Bridge")
  parser.add_argument("--host", type=str, default="127.0.0.1")
  parser.add_argument("--port", type=int, default=19527)
  parser.add_argument("--index", type=int, default=0, help="XInput controller index (0-3)")
  parser.add_argument("--hz", type=float, default=60.0)
  args = parser.parse_args()

  xinput = _load_xinput()
  sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  state = _XInputState()
  dt = 1.0 / max(args.hz, 10.0)

  print(
    f"[BRIDGE] Forwarding Windows XInput controller #{args.index} -> {args.host}:{args.port} "
    f"at {args.hz:.0f} Hz. Press Ctrl+C to stop.",
    flush=True,
  )

  while True:
    res = xinput.XInputGetState(args.index, ctypes.byref(state))
    if res == 0:
      g = state.Gamepad
      wb = g.wButtons
      # D-pad up (0x0001) -> -1.0, down (0x0002) -> +1.0 (matches Linux axis 7)
      dpad_y = (-1.0 if (wb & 0x0001) else 0.0) + (1.0 if (wb & 0x0002) else 0.0)
      payload = {
        "axes": {
          "0": max(-1.0, min(1.0, g.sThumbLX / 32767.0)),
          "1": max(-1.0, min(1.0, -g.sThumbLY / 32767.0)),  # Up = -1.0 (Linux conv)
          "3": max(-1.0, min(1.0, g.sThumbRX / 32767.0)),
          "4": max(-1.0, min(1.0, -g.sThumbRY / 32767.0)),
          "7": dpad_y,
        },
        "buttons": {
          "0": 1 if (wb & 0x1000) else 0,  # A -> 4W
          "1": 1 if (wb & 0x2000) else 0,  # B -> 2W
          "2": 1 if (wb & 0x4000) else 0,  # X -> 1W-L
          "3": 1 if (wb & 0x8000) else 0,  # Y -> 1W-R
          "4": 1 if (wb & 0x0100) else 0,  # LB -> lower height
          "5": 1 if (wb & 0x0200) else 0,  # RB -> raise height
          "6": 1 if (wb & 0x0020) else 0,  # Back -> stop
          "7": 1 if (wb & 0x0010) else 0,  # Start -> reset
          "9": 1 if (wb & 0x0040) else 0,  # L3 -> stair override
        },
      }
      sock.sendto(json.dumps(payload).encode("utf-8"), (args.host, args.port))
    time.sleep(dt)


if __name__ == "__main__":
  main()
