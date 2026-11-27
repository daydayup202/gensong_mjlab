"""Interactive gamepad + keyboard controller for Gensong Omni unified policy.

Supports three input backends seamlessly (simultaneously):
  1. Native Linux gamepad (/dev/input/js0) via zero-dependency kernel jsdev struct.
  2. UDP JSON packets on 127.0.0.1:19527 from scripts/gensong_omni/win_gamepad_bridge.py
     (lets a Windows Xbox/XInput controller drive WSL2 directly without usbipd!).
  3. MuJoCo viewer keyboard fallback:
       4 / 2 / 1 / 3 : Switch mode to 4W / 2W / 1W-L / 1W-R
       W / S         : Increase / decrease forward velocity vx
       Q / E         : Left / right yaw rate wz
       R / F         : Raise / lower target body height h_cmd
       T             : Toggle manual stair-climbing override (in 2W)
       X             : Zero velocity stop
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_OMNI_1W_HEIGHT_NOMINAL,
  GENSONG_OMNI_2W_HEIGHT_NOMINAL,
  GENSONG_OMNI_2W_HEIGHT_RANGE,
  GENSONG_OMNI_4W_HEIGHT_NOMINAL,
  GENSONG_OMNI_4W_HEIGHT_RANGE,
)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.gensong_omni.config.env_cfgs import (
  gensong_omni_env_cfg,
  gensong_omni_flat_env_cfg,
)
from mjlab.tasks.gensong_omni.config.rl_cfg import gensong_omni_ppo_runner_cfg
from mjlab.tasks.gensong_omni.mdp.commands import (
  MODE_1W_L,
  MODE_1W_R,
  MODE_2W,
  MODE_4W,
  OmniModeCommand,
  OmniVelocityCommand,
)
from mjlab.viewer.native.viewer import NativeMujocoViewer

MODE_NAMES = {
  MODE_4W: "4W (四轮)",
  MODE_2W: "2W (两轮·辅助轮平行)",
  MODE_1W_L: "1W-L (左单轮平衡)",
  MODE_1W_R: "1W-R (右单轮平衡)",
}


def _apply_deadzone(val: float, deadzone: float = 0.10) -> float:
  if abs(val) < deadzone:
    return 0.0
  sign = 1.0 if val > 0.0 else -1.0
  return sign * (abs(val) - deadzone) / (1.0 - deadzone)


class GamepadState:
  """Thread-safe container combining Linux /dev/input/js* and UDP bridge inputs."""

  def __init__(self, js_device: str = "/dev/input/js0", udp_port: int = 19527):
    self.lock = threading.Lock()
    self.axes: dict[int, float] = {}
    self.buttons: dict[int, int] = {}
    self.button_edges: deque[int] = deque()
    self.active = False
    self.source = "keyboard"
    self._stop = False

    self._udp_thread = threading.Thread(
      target=self._udp_loop, args=(udp_port,), daemon=True
    )
    self._udp_thread.start()

    if js_device and os.path.exists(js_device):
      self._js_thread = threading.Thread(
        target=self._js_loop, args=(js_device,), daemon=True
      )
      self._js_thread.start()

  def _js_loop(self, js_device: str) -> None:
    fmt = "IhBB"  # time(u32), value(s16), type(u8), number(u8)
    ev_size = struct.calcsize(fmt)
    try:
      fd = os.open(js_device, os.O_RDONLY | os.O_NONBLOCK)
      fcntl.fcntl(fd, fcntl.F_SETFL, os.O_NONBLOCK)
    except OSError:
      return
    with self.lock:
      self.active = True
      self.source = js_device
    try:
      while not self._stop:
        try:
          data = os.read(fd, ev_size)
        except BlockingIOError:
          time.sleep(0.005)
          continue
        if len(data) < ev_size:
          time.sleep(0.005)
          continue
        _, value, ev_type, number = struct.unpack(fmt, data)
        ev_type &= ~0x80  # Strip JS_EVENT_INIT bit.
        with self.lock:
          if ev_type == 1:  # Button
            prev = self.buttons.get(number, 0)
            self.buttons[number] = int(value)
            if value == 1 and prev == 0:
              self.button_edges.append(number)
          elif ev_type == 2:  # Axis
            self.axes[number] = max(-1.0, min(1.0, value / 32767.0))
    finally:
      os.close(fd)

  def _udp_loop(self, udp_port: int) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
      sock.bind(("0.0.0.0", udp_port))
      sock.settimeout(0.2)
    except OSError:
      sock.close()
      return
    try:
      while not self._stop:
        try:
          payload, _ = sock.recvfrom(4096)
        except TimeoutError:
          continue
        except OSError:
          break
        try:
          msg = json.loads(payload.decode("utf-8"))
        except Exception:
          continue
        with self.lock:
          self.active = True
          self.source = f"udp:{udp_port}"
          for k, v in msg.get("axes", {}).items():
            self.axes[int(k)] = float(v)
          for k, v in msg.get("buttons", {}).items():
            b = int(k)
            val = int(v)
            prev = self.buttons.get(b, 0)
            self.buttons[b] = val
            if val == 1 and prev == 0:
              self.button_edges.append(b)
    finally:
      sock.close()

  def close(self) -> None:
    self._stop = True


class OmniGamepadPolicy:
  """Wraps the single unified policy and routes gamepad/keyboard commands."""

  def __init__(self, env: RslRlVecEnvWrapper, policy, gamepad: GamepadState):
    self.env = env
    self.policy = policy
    self.gamepad = gamepad
    self.keys: deque[int] = deque()
    self.mode = MODE_4W
    self.target_height = GENSONG_OMNI_4W_HEIGHT_NOMINAL
    self.stair_override = 0.0
    self.vx = 0.0
    self.wz = 0.0
    self._last_print = 0.0

  def on_key(self, key: int) -> None:
    self.keys.append(key)

  def _set_mode(self, new_mode: int) -> None:
    if new_mode == self.mode:
      return
    self.mode = new_mode
    if new_mode == MODE_4W:
      self.target_height = max(
        GENSONG_OMNI_4W_HEIGHT_RANGE[0],
        min(GENSONG_OMNI_4W_HEIGHT_RANGE[1], GENSONG_OMNI_4W_HEIGHT_NOMINAL),
      )
      self.stair_override = 0.0
    elif new_mode == MODE_2W:
      self.target_height = max(
        GENSONG_OMNI_2W_HEIGHT_RANGE[0],
        min(GENSONG_OMNI_2W_HEIGHT_RANGE[1], GENSONG_OMNI_2W_HEIGHT_NOMINAL),
      )
    else:
      self.target_height = GENSONG_OMNI_1W_HEIGHT_NOMINAL
      self.stair_override = 0.0
      self.vx = 0.0
      self.wz = 0.0
    self._log_status(force=True)

  def _adjust_height(self, delta: float) -> None:
    if self.mode == MODE_4W:
      lo, hi = GENSONG_OMNI_4W_HEIGHT_RANGE
    elif self.mode == MODE_2W:
      lo, hi = GENSONG_OMNI_2W_HEIGHT_RANGE
    else:
      return
    self.target_height = max(lo, min(hi, self.target_height + delta))

  def _log_status(self, force: bool = False) -> None:
    now = time.monotonic()
    if not force and (now - self._last_print) < 0.5:
      return
    self._last_print = now
    print(
      f"[OMNI] 模式={MODE_NAMES[self.mode]} | 高度={self.target_height:.3f}m | "
      f"vx={self.vx:+.2f} m/s | wz={self.wz:+.2f} rad/s | "
      f"手动爬楼={'ON' if self.stair_override > 0.5 else 'AUTO'} | 输入={self.gamepad.source}",
      flush=True,
    )

  def _poll_inputs(self) -> None:
    # 1. Keyboard events
    while self.keys:
      k = self.keys.popleft()
      if k == ord("4"):
        self._set_mode(MODE_4W)
      elif k == ord("2"):
        self._set_mode(MODE_2W)
      elif k == ord("1"):
        self._set_mode(MODE_1W_L)
      elif k == ord("3"):
        self._set_mode(MODE_1W_R)
      elif k == ord("W"):
        self.vx = min(1.0, self.vx + 0.15)
        self._log_status(force=True)
      elif k == ord("S"):
        self.vx = max(-0.8, self.vx - 0.15)
        self._log_status(force=True)
      elif k == ord("Q"):
        self.wz = min(0.8, self.wz + 0.15)
        self._log_status(force=True)
      elif k == ord("E"):
        self.wz = max(-0.8, self.wz - 0.15)
        self._log_status(force=True)
      elif k == ord("R"):
        self._adjust_height(+0.03)
        self._log_status(force=True)
      elif k == ord("F"):
        self._adjust_height(-0.03)
        self._log_status(force=True)
      elif k == ord("T"):
        if self.mode == MODE_2W:
          self.stair_override = 0.0 if self.stair_override > 0.5 else 1.0
          self._log_status(force=True)
      elif k == ord("X"):
        self.vx = 0.0
        self.wz = 0.0
        self._log_status(force=True)

    # 2. Gamepad events (Xbox / standard Linux mapping)
    with self.gamepad.lock:
      if not self.gamepad.active:
        return
      # Buttons: 0=A(4W), 1=B(2W), 2=X(1W-L), 3=Y(1W-R), 4=LB(lower), 5=RB(raise),
      #          6=Back(stop), 7=Start(reset), 9=L3(stair override)
      while self.gamepad.button_edges:
        b = self.gamepad.button_edges.popleft()
        if b == 0:
          self._set_mode(MODE_4W)
        elif b == 1:
          self._set_mode(MODE_2W)
        elif b == 2:
          self._set_mode(MODE_1W_L)
        elif b == 3:
          self._set_mode(MODE_1W_R)
        elif b == 6:
          self.vx = 0.0
          self.wz = 0.0
          self._log_status(force=True)
        elif b == 9 and self.mode == MODE_2W:
          self.stair_override = 0.0 if self.stair_override > 0.5 else 1.0
          self._log_status(force=True)

      # Continuous sticks: axis 1 = Left Stick Y (up is -1), axis 3 = Right Stick X (right is +1)
      ly = _apply_deadzone(-self.gamepad.axes.get(1, 0.0))
      rx = _apply_deadzone(-self.gamepad.axes.get(3, self.gamepad.axes.get(2, 0.0)))
      dt = 0.02
      if self.mode == MODE_4W:
        tgt_vx = ly * 0.90
        tgt_wz = rx * 0.60
        accel_x = 1.8
      elif self.mode == MODE_2W:
        tgt_vx = ly * 1.00
        tgt_wz = rx * 0.80
        accel_x = 2.2
      else:
        self.vx = 0.0
        self.wz = 0.0
        tgt_vx = 0.0
        tgt_wz = 0.0
        accel_x = 3.0

      if self.mode in (MODE_4W, MODE_2W):
        rate_x = 3.2 if abs(tgt_vx) < abs(self.vx) else accel_x
        dv = max(-rate_x * dt, min(rate_x * dt, tgt_vx - self.vx))
        self.vx += dv
        if abs(tgt_vx) < 1e-3 and abs(self.vx) < 0.015:
          self.vx = 0.0
        rate_w = 4.5 if abs(tgt_wz) < abs(self.wz) else 3.2
        dw = max(-rate_w * dt, min(rate_w * dt, tgt_wz - self.wz))
        self.wz += dw
        if abs(tgt_wz) < 1e-3 and abs(self.wz) < 0.015:
          self.wz = 0.0

      # Height control via D-Pad Y (axis 7: up=-1, down=+1) or LB(4)/RB(5)
      dpad_y = self.gamepad.axes.get(7, 0.0)
      lb = self.gamepad.buttons.get(4, 0)
      rb = self.gamepad.buttons.get(5, 0)
      h_rate = 0.0
      if dpad_y < -0.5 or rb:
        h_rate = +0.004  # ~0.20 m/s at 50 Hz
      elif dpad_y > 0.5 or lb:
        h_rate = -0.004
      if h_rate != 0.0:
        self._adjust_height(h_rate)
        self._log_status(force=False)

  def __call__(self, obs):
    self._poll_inputs()
    unwrapped = self.env.unwrapped
    mode_term = unwrapped.command_manager.get_term("omni_mode")
    vel_term = unwrapped.command_manager.get_term("base_velocity")
    assert isinstance(mode_term, OmniModeCommand)
    assert isinstance(vel_term, OmniVelocityCommand)
    mode_term.set_manual_command(
      mode=self.mode,
      target_height=self.target_height,
      stair_override=self.stair_override,
    )
    vel_term.set_manual_velocity(vx=self.vx, wz=self.wz)
    return self.policy(obs)


def main() -> None:
  parser = argparse.ArgumentParser(description="Play Gensong Omni with Gamepad / Keyboard.")
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--terrain", type=str, default="all", choices=("flat", "all"))
  parser.add_argument("--js-device", type=str, default="/dev/input/js0")
  parser.add_argument("--udp-port", type=int, default=19527)
  parser.add_argument("--device", type=str, default="cuda:0")
  parser.add_argument("--headless-check", action="store_true")
  args = parser.parse_args()

  cfg = (
    gensong_omni_flat_env_cfg(play=True)
    if args.terrain == "flat"
    else gensong_omni_env_cfg(play=True)
  )
  cfg.scene.num_envs = 1
  rl_cfg = gensong_omni_ppo_runner_cfg()

  raw_env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(rl_cfg), device=args.device)
  runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy_fn = runner.get_inference_policy(device=args.device)

  gamepad = GamepadState(js_device=args.js_device, udp_port=args.udp_port)
  controller = OmniGamepadPolicy(env, policy_fn, gamepad)
  obs, _ = env.reset()

  print(
    "=== Gensong Omni 手柄 / 键盘实时控制 ===\n"
    "手柄: A=4W, B=2W(辅助轮平行), X=1W-左单轮, Y=1W-右单轮 | 左摇杆=前后, 右摇杆=转向 | "
    "十字键上下/LB/RB=升降高度 | L3=手动爬楼覆盖 | Back=停\n"
    "键盘: 4=4W, 2=2W, 1=1W-L, 3=1W-R | W/S=前后, Q/E=转向 | R/F=升降高度 | T=爬楼覆盖 | X=停",
    flush=True,
  )

  try:
    if args.headless_check:
      with torch.no_grad():
        for i in range(400):
          if i == 0:
            controller.on_key(ord("4"))
          elif i == 100:
            controller.on_key(ord("2"))
          elif i == 200:
            controller.on_key(ord("F"))
          elif i == 300:
            controller.on_key(ord("1"))
          obs, _, done, _ = env.step(controller(obs))
          if done.any():
            raise RuntimeError(f"Headless gamepad check reset at step {i}")
      print("HEADLESS_GAMEPAD_CHECK_OK", flush=True)
    else:
      NativeMujocoViewer(env, controller, key_callback=controller.on_key).run()
  finally:
    gamepad.close()
    env.close()


if __name__ == "__main__":
  main()
