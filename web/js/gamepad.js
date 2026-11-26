/**
 * Browser-native Web Gamepad API + Keyboard + On-Screen Virtual Controls.
 *
 * Standard Gamepad Mapping (Xbox / PS4 / PS5 / Switch Pro / Generic USB & BT):
 *   A (0)  -> 4W Four-Wheel Mode
 *   B (1)  -> 2W Two-Wheel Parallel Mode
 *   X (2)  -> 1W-L Left Single-Wheel Balance
 *   Y (3)  -> 1W-R Right Single-Wheel Balance
 *   LB (4) / D-Pad Down (13) -> Lower base height
 *   RB (5) / D-Pad Up   (12) -> Raise base height
 *   Back (8)  -> Zero velocity / Emergency stop
 *   Start (9) -> Reset robot
 *   L3 (10)   -> Toggle manual stair-climbing override
 *   Left Stick Y  (axis 1) -> Forward / Backward velocity vx
 *   Right Stick X (axis 2) -> Yaw turning rate wz
 */

import { MODE_1W_L, MODE_1W_R, MODE_2W, MODE_4W } from "./omni_controller.js";

function applyDeadzone(val, dz = 0.14) {
  if (Math.abs(val) < dz) return 0.0;
  return (Math.sign(val) * (Math.abs(val) - dz)) / (1.0 - dz);
}

export class InputManager {
  constructor(cfg, callbacks) {
    this.cfg = cfg;
    this.callbacks = callbacks;

    this.state = {
      mode: MODE_2W,
      targetHeight: cfg.nominal_heights["2w"],
      vx: 0.0,
      wz: 0.0,
      stairOverride: false,
      gamepadConnected: false,
      gamepadName: "",
    };

    this._prevButtons = new Array(20).fill(false);
    this._keys = new Set();
    this._virtualDrive = new Set();

    this._bindKeyboard();
    window.addEventListener("gamepadconnected", (e) => {
      this.state.gamepadConnected = true;
      this.state.gamepadName = e.gamepad.id;
    });
    window.addEventListener("gamepaddisconnected", () => {
      this.state.gamepadConnected = false;
      this.state.gamepadName = "";
    });
  }

  _bindKeyboard() {
    window.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
      const k = e.key.toLowerCase();
      this._keys.add(k);
      if (k === "4") this.setMode(MODE_4W);
      else if (k === "2") this.setMode(MODE_2W);
      else if (k === "1") this.setMode(MODE_1W_L);
      else if (k === "3") this.setMode(MODE_1W_R);
      else if (k === "t") this.toggleStairOverride();
      else if (k === "x") this.zeroVelocity();
      else if (k === " ") {
        e.preventDefault();
        this.callbacks.onReset?.();
      }
    });
    window.addEventListener("keyup", (e) => {
      this._keys.delete(e.key.toLowerCase());
    });
  }

  setVirtualDrive(dir, active) {
    if (active) this._virtualDrive.add(dir);
    else this._virtualDrive.delete(dir);
  }

  setMode(mode) {
    if (this.state.mode === mode) return;
    this.state.mode = mode;
    if (mode === MODE_4W) {
      this.state.targetHeight = Math.min(
        Math.max(this.state.targetHeight, this.cfg.height_ranges["4w"][0]),
        this.cfg.height_ranges["4w"][1]
      );
    } else if (mode === MODE_2W) {
      this.state.targetHeight = Math.min(
        Math.max(this.state.targetHeight, this.cfg.height_ranges["2w"][0]),
        this.cfg.height_ranges["2w"][1]
      );
    } else {
      this.state.targetHeight = this.cfg.nominal_heights["1w"];
      this.state.vx = 0.0;
      this.state.wz = 0.0;
    }
    this.callbacks.onStateChange?.(this.state);
  }

  setHeight(h) {
    const key = this.state.mode === MODE_4W ? "4w" : this.state.mode === MODE_2W ? "2w" : "1w";
    const [lo, hi] = this.cfg.height_ranges[key];
    this.state.targetHeight = Math.min(Math.max(h, lo), hi);
    this.callbacks.onStateChange?.(this.state);
  }

  toggleStairOverride(forceVal = null) {
    this.state.stairOverride = forceVal === null ? !this.state.stairOverride : Boolean(forceVal);
    this.callbacks.onStateChange?.(this.state);
  }

  zeroVelocity() {
    this.state.vx = 0.0;
    this.state.wz = 0.0;
  }

  /** Poll browser Gamepad + Keyboard + Virtual buttons each policy tick (dt = 0.02s). */
  poll(dt) {
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    let gp = null;
    for (let i = 0; i < pads.length; i++) {
      if (pads[i] && pads[i].connected) {
        gp = pads[i];
        break;
      }
    }

    let vx = 0.0;
    let wz = 0.0;
    let hDelta = 0.0;

    if (gp) {
      this.state.gamepadConnected = true;
      this.state.gamepadName = gp.id;

      const pressed = (idx) => Boolean(gp.buttons[idx]?.pressed);
      const rising = (idx) => pressed(idx) && !this._prevButtons[idx];

      if (rising(0)) this.setMode(MODE_4W);
      if (rising(1)) this.setMode(MODE_2W);
      if (rising(2)) this.setMode(MODE_1W_L);
      if (rising(3)) this.setMode(MODE_1W_R);
      if (rising(8)) this.zeroVelocity();
      if (rising(9)) this.callbacks.onReset?.();
      if (rising(10)) this.toggleStairOverride();

      // Continuous height raise / lower (D-Pad Up/Down or RB/LB)
      if (pressed(5) || pressed(12)) hDelta += 0.24 * dt;
      if (pressed(4) || pressed(13)) hDelta -= 0.24 * dt;

      // Left stick Y (axis 1: up is -1 -> forward +vx)
      const ly = applyDeadzone(-(gp.axes[1] ?? 0.0), 0.14);
      // Right stick X (axis 2: right is +1 -> clockwise -wz)
      const rx = applyDeadzone(-(gp.axes[2] ?? 0.0), 0.14);

      const maxVxFwd = this.state.mode === MODE_4W ? 0.90 : 0.95;
      const maxVxRev = 0.65;
      const maxWz = this.state.mode === MODE_4W ? 0.60 : 0.75;
      vx += ly >= 0 ? ly * maxVxFwd : ly * maxVxRev;
      wz += rx * maxWz;

      for (let i = 0; i < Math.min(gp.buttons.length, 20); i++) {
        this._prevButtons[i] = pressed(i);
      }
    } else {
      this.state.gamepadConnected = false;
    }

    // Keyboard & Virtual Drive overlay
    if (this._keys.has("w") || this._keys.has("arrowup") || this._virtualDrive.has("fwd")) vx += 0.60;
    if (this._keys.has("s") || this._keys.has("arrowdown") || this._virtualDrive.has("bwd")) vx -= 0.50;
    if (this._keys.has("q") || this._keys.has("arrowleft") || this._virtualDrive.has("left")) wz += 0.55;
    if (this._keys.has("e") || this._keys.has("arrowright") || this._virtualDrive.has("right")) wz -= 0.55;
    if (this._keys.has("r")) hDelta += 0.24 * dt;
    if (this._keys.has("f")) hDelta -= 0.24 * dt;

    if (hDelta !== 0.0) {
      this.setHeight(this.state.targetHeight + hDelta);
    }

    if (this.state.mode === MODE_1W_L || this.state.mode === MODE_1W_R) {
      this.state.vx = 0.0;
      this.state.wz = 0.0;
    } else {
      this.state.vx = Math.min(Math.max(vx, -0.75), 1.05);
      this.state.wz = Math.min(Math.max(wz, -0.80), 0.80);
    }
    return this.state;
  }
}
