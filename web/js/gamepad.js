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

import { MODE_1W_L, MODE_1W_R, MODE_2W, MODE_4W } from "./omni_controller.js?v=13";

const SPEED_GEARS = [
  { id: 0, label: "常规", fwd4w: 0.70, fwd2w: 0.75, bwd: 0.55, wz: 0.55 },
  { id: 1, label: "高速 1.6", fwd4w: 1.65, fwd2w: 1.75, bwd: 1.05, wz: 0.70 },
  { id: 2, label: "极速 3.0", fwd4w: 3.35, fwd2w: 3.38, bwd: 1.55, wz: 0.80 },
];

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
      speedGear: 0, // 0: 常规 0.7 m/s, 1: 高速 1.6 m/s, 2: 极速 3.0 m/s
      effectiveGear: 0,
      boost: false,
      boostLocked: false,
      gamepadConnected: false,
      gamepadName: "",
    };

    this._prevButtons = new Array(20).fill(false);
    this._keys = new Set();
    this._codes = new Set();
    this._shiftHeld = false;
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
      const c = e.code || "";
      this._keys.add(k);
      if (c) this._codes.add(c);
      this._shiftHeld = Boolean(e.shiftKey || c === "ShiftLeft" || c === "ShiftRight");
      if (k === "4" || c === "Digit4") this.setMode(MODE_4W);
      else if (k === "2" || c === "Digit2") this.setMode(MODE_2W);
      else if (k === "1" || c === "Digit1") this.setMode(MODE_1W_L);
      else if (k === "3" || c === "Digit3") this.setMode(MODE_1W_R);
      else if (k === "t" || c === "KeyT") this.toggleStairOverride();
      else if (k === "b" || c === "KeyB") this.toggleBoost();
      else if (k === "c" || c === "KeyC") this.callbacks.onRecenter?.();
      else if (k === "v" || c === "KeyV") this.callbacks.onCycleCamera?.();
      else if (k === "x" || c === "KeyX") this.zeroVelocity();
      else if (k === " " || c === "Space") {
        e.preventDefault();
        this.callbacks.onReset?.();
      }
    });
    window.addEventListener("keyup", (e) => {
      this._keys.delete(e.key.toLowerCase());
      if (e.code) this._codes.delete(e.code);
      this._shiftHeld = Boolean(e.shiftKey);
    });
    window.addEventListener("blur", () => {
      this._keys.clear();
      this._codes.clear();
      this._shiftHeld = false;
    });
  }

  _hasKey(key, code) {
    return this._keys.has(key) || this._codes.has(code);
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

  toggleBoost(forceVal = null) {
    if (forceVal === null) {
      this.state.speedGear = (this.state.speedGear + 1) % SPEED_GEARS.length;
    } else if (typeof forceVal === "number") {
      this.state.speedGear = ((forceVal % SPEED_GEARS.length) + SPEED_GEARS.length) % SPEED_GEARS.length;
    } else {
      this.state.speedGear = forceVal ? 2 : 0;
    }
    this.state.boostLocked = this.state.speedGear > 0;
    this.state.effectiveGear = this._shiftHeld ? 2 : this.state.speedGear;
    this.state.boost = this.state.effectiveGear > 0;
    this.callbacks.onStateChange?.(this.state);
  }

  zeroVelocity() {
    this.state.vx = 0.0;
    this.state.wz = 0.0;
    this._forceZeroNext = true;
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
    let emergencyZero = Boolean(this._forceZeroNext);
    this._forceZeroNext = false;

    if (gp) {
      this.state.gamepadConnected = true;
      this.state.gamepadName = gp.id;

      const pressed = (idx) => Boolean(gp.buttons[idx]?.pressed);
      const rising = (idx) => pressed(idx) && !this._prevButtons[idx];

      if (rising(0)) this.setMode(MODE_4W);
      if (rising(1)) this.setMode(MODE_2W);
      if (rising(2)) this.setMode(MODE_1W_L);
      if (rising(3)) this.setMode(MODE_1W_R);
      if (rising(8)) {
        this.zeroVelocity();
        emergencyZero = true;
      }
      if (rising(9)) {
        this.zeroVelocity();
        emergencyZero = true;
        this.callbacks.onReset?.();
      }
      if (rising(10)) this.toggleStairOverride();

      // Continuous height raise / lower (D-Pad Up/Down or RB/LB)
      if (pressed(5) || pressed(12)) hDelta += 0.24 * dt;
      if (pressed(4) || pressed(13)) hDelta -= 0.24 * dt;

      // Left stick Y (axis 1: up is -1 -> forward +vx)
      const ly = applyDeadzone(-(gp.axes[1] ?? 0.0), 0.14);
      // Right stick X (axis 2: right is +1 -> clockwise -wz)
      const rx = applyDeadzone(-(gp.axes[2] ?? 0.0), 0.14);
      const gpBoost = Boolean(gp.buttons[7]?.pressed || (gp.buttons[7]?.value ?? 0) > 0.35);

      const gpGear = SPEED_GEARS[gpBoost ? 2 : Math.max(1, this.state.speedGear)];
      const maxVxFwd = this.state.mode === MODE_4W ? gpGear.fwd4w : gpGear.fwd2w;
      const maxVxRev = gpGear.bwd;
      const maxWz = gpGear.wz;
      vx += ly >= 0 ? ly * maxVxFwd : ly * maxVxRev;
      wz += rx * maxWz;

      for (let i = 0; i < Math.min(gp.buttons.length, 20); i++) {
        this._prevButtons[i] = pressed(i);
      }
      this._gpBoost = gpBoost;
    } else {
      this.state.gamepadConnected = false;
      this._gpBoost = false;
    }

    const shiftDown = Boolean(
      this._shiftHeld ||
      this._keys.has("shift") ||
      this._codes.has("ShiftLeft") ||
      this._codes.has("ShiftRight")
    );
    const effGearIdx = shiftDown || this._gpBoost ? 2 : this.state.speedGear;
    const gear = SPEED_GEARS[effGearIdx];
    this.state.effectiveGear = effGearIdx;
    this.state.boost = effGearIdx > 0;

    // Keyboard & Virtual Drive overlay (Shift holds 3.0 m/s sprint; B / chip cycles 0.7 / 1.6 / 3.0 m/s)
    const keyFwd = this.state.mode === MODE_4W ? gear.fwd4w : gear.fwd2w;
    const keyBwd = gear.bwd;
    const keyWz = gear.wz;
    if (this._hasKey("w", "KeyW") || this._hasKey("arrowup", "ArrowUp") || this._virtualDrive.has("fwd")) vx += keyFwd;
    if (this._hasKey("s", "KeyS") || this._hasKey("arrowdown", "ArrowDown") || this._virtualDrive.has("bwd")) vx -= keyBwd;
    if (this._hasKey("q", "KeyQ") || this._hasKey("arrowleft", "ArrowLeft") || this._virtualDrive.has("left")) wz += keyWz;
    if (this._hasKey("e", "KeyE") || this._hasKey("arrowright", "ArrowRight") || this._virtualDrive.has("right")) wz -= keyWz;
    if (this._hasKey("r", "KeyR")) hDelta += 0.24 * dt;
    if (this._hasKey("f", "KeyF")) hDelta -= 0.24 * dt;

    if (hDelta !== 0.0) {
      this.setHeight(this.state.targetHeight + hDelta);
    }

    if (this.state.mode === MODE_1W_L || this.state.mode === MODE_1W_R || emergencyZero) {
      this.state.vx = 0.0;
      this.state.wz = 0.0;
    } else {
      const tgtVx = Math.min(Math.max(vx, -1.65), 3.45);
      // Centripetal rollover guard matching training: |vx * wz| <= 1.35 m/s^2 at high speed
      const speedRef = Math.max(Math.abs(this.state.vx), Math.abs(tgtVx), 0.5);
      const wzCap = Math.min(0.85, Math.max(0.35, 1.35 / speedRef));
      const tgtWz = Math.min(Math.max(wz, -wzCap), wzCap);
      // Smooth physically-bounded acceleration/deceleration slew (matches training 4W 1.45 / 2W 2.1 m/s^2)
      const accelVx = this.state.mode === MODE_4W ? 1.45 : 2.1;
      const decelVx = 3.0;
      const rateVx = Math.abs(tgtVx) < Math.abs(this.state.vx) ? decelVx : accelVx;
      const maxDv = rateVx * dt;
      const dv = tgtVx - this.state.vx;
      this.state.vx += Math.max(-maxDv, Math.min(maxDv, dv));
      if (Math.abs(tgtVx) < 1e-3 && Math.abs(this.state.vx) < 0.015) this.state.vx = 0.0;

      const rateWz = Math.abs(tgtWz) < Math.abs(this.state.wz) ? 4.5 : 3.2;
      const maxDw = rateWz * dt;
      const dw = tgtWz - this.state.wz;
      this.state.wz += Math.max(-maxDw, Math.min(maxDw, dw));
      if (Math.abs(tgtWz) < 1e-3 && Math.abs(this.state.wz) < 0.015) this.state.wz = 0.0;
    }
    return this.state;
  }
}
