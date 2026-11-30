/**
 * Exact 1:1 JS port of Gensong 2W Skate / Motion Imitation (NoStateEst) controller:
 *   - 492D actor observation = term-major 4-frame history of:
 *       command(44) + motion_anchor_ori_b(6) + proj_gravity(3) + base_ang_vel(3)
 *       + joint_pos(21) + joint_vel(23) + actions(23)
 *   - 23D hybrid action = 21D articulated joint position (XML target order) + 2D wheel_1 velocity
 *   - Locked 2W leg_5 actuators held at 0.0 rad
 */

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Rotate vector v by inverse of unit quaternion q = [w, x, y, z]. */
function quatApplyInverse(qw, qx, qy, qz, vx, vy, vz) {
  const ix = -qx, iy = -qy, iz = -qz;
  const tx = 2 * (iy * vz - iz * vy);
  const ty = 2 * (iz * vx - ix * vz);
  const tz = 2 * (ix * vy - iy * vx);
  return [
    vx + qw * tx + (iy * tz - iz * ty),
    vy + qw * ty + (iz * tx - ix * tz),
    vz + qw * tz + (ix * ty - iy * tx),
  ];
}

/** Hamilton quaternion product q1 * q2 (wxyz). */
function quatMul(w1, x1, y1, z1, w2, x2, y2, z2) {
  return [
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ];
}

/** First 2 columns of 3x3 rotation matrix (row-major, 6 floats) from unit wxyz quat. */
function quatToMat6(w, x, y, z, out) {
  const n = Math.hypot(w, x, y, z) || 1.0;
  w /= n; x /= n; y /= n; z /= n;
  out[0] = 1 - 2 * (y * y + z * z);
  out[1] = 2 * (x * y - z * w);
  out[2] = 2 * (x * y + z * w);
  out[3] = 1 - 2 * (x * x + z * z);
  out[4] = 2 * (x * z - y * w);
  out[5] = 2 * (y * z + x * w);
}

export class SkateController {
  constructor(cfg) {
    this.cfg = cfg;
    this.dt = cfg.physics_dt * cfg.decimation; // 0.02 s (50 Hz)
    this.H = cfg.history_length; // 4
    this.stride = cfg.frame_stride; // 111
    this.obs492 = new Float32Array(cfg.obs_dim);
    this.lastAction = new Float32Array(cfg.action_dim);

    // Term-major chronological ring buffers (oldest -> newest)
    this.hCmd = new Float32Array(this.H * 44);
    this.hOri = new Float32Array(this.H * 6);
    this.hGrav = new Float32Array(this.H * 3);
    this.hAng = new Float32Array(this.H * 3);
    this.hJPos = new Float32Array(this.H * 21);
    this.hJVel = new Float32Array(this.H * 23);
    this.hAct = new Float32Array(this.H * 23);
    this.histFilled = false;

    // Reusable per-step scratch buffers
    this._cmd44 = new Float32Array(44);
    this._ori6 = new Float32Array(6);
    this._grav3 = new Float32Array(3);
    this._ang3 = new Float32Array(3);
    this._jp21 = new Float32Array(21);
    this._jv23 = new Float32Array(23);

    // Loaded binary motion clips keyed by clip.id
    this.clipBuffers = new Map();
    this.activeClipIdx = 0;
    this.activeFrames = null;
    this.numFrames = 0;
    this.stepIdx = 0;
    this.stepCount = 0;
    this.loop = true;
    this.paused = false;

    // Telemetry
    this.lastOriErrDeg = 0.0;
    this.lastSpeed = 0.0;
    this.lastHeight = 1.31;
    this.completedCycles = 0;
  }

  get activeClip() {
    return this.cfg.clips[this.activeClipIdx];
  }

  async ensureClipLoaded(clipIdx) {
    const clip = this.cfg.clips[clipIdx];
    if (!clip) throw new Error(`Invalid skate clip index: ${clipIdx}`);
    if (this.clipBuffers.has(clip.id)) {
      return this.clipBuffers.get(clip.id);
    }
    const resp = await fetch(`./assets/skate_motions/${clip.file}`, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading motion ${clip.file}`);
    const ab = await resp.arrayBuffer();
    const f32 = new Float32Array(ab);
    this.clipBuffers.set(clip.id, f32);
    return f32;
  }

  /** Reset MuJoCo robot & history buffers cleanly to frame `startFrame` of `clipIdx`. */
  async resetToClip(mujoco, model, data, clipIdx = this.activeClipIdx, startFrame = 0) {
    const buf = await this.ensureClipLoaded(clipIdx);
    this.activeClipIdx = clipIdx;
    this.activeFrames = buf;
    this.numFrames = Math.floor(buf.length / this.stride);

    const fIdx = clamp(Math.floor(startFrame), 0, Math.max(0, this.numFrames - 2));
    const base = fIdx * this.stride;
    const { cfg } = this;

    mujoco.mj_resetData(model, data);

    const rx = buf[base + 44], ry = buf[base + 45], rz = buf[base + 46];
    const qw = buf[base + 47], qx = buf[base + 48], qy = buf[base + 49], qz = buf[base + 50];
    const vx = buf[base + 51], vy = buf[base + 52], vz = buf[base + 53];
    const wx = buf[base + 54], wy = buf[base + 55], wz = buf[base + 56];

    data.qpos[0] = rx;
    data.qpos[1] = ry;
    data.qpos[2] = rz;
    data.qpos[3] = qw;
    data.qpos[4] = qx;
    data.qpos[5] = qy;
    data.qpos[6] = qz;

    data.qvel[0] = vx;
    data.qvel[1] = vy;
    data.qvel[2] = vz;
    const angB = quatApplyInverse(qw, qx, qy, qz, wx, wy, wz);
    data.qvel[3] = angB[0];
    data.qvel[4] = angB[1];
    data.qvel[5] = angB[2];

    const allQadr = cfg.all_joint_qpos_adr;
    const allDadr = cfg.all_joint_dof_adr;
    const softLo = cfg.soft_joint_pos_limits_lo;
    const softHi = cfg.soft_joint_pos_limits_hi;
    for (let j = 0; j < allQadr.length; j++) {
      data.qpos[allQadr[j]] = clamp(buf[base + 57 + j], softLo[j], softHi[j]);
      data.qvel[allDadr[j]] = buf[base + 84 + j];
    }

    // Initialize position actuators to current pose, wheels & leg_5 to 0
    for (let i = 0; i < cfg.action_pos_act_ids.length; i++) {
      data.ctrl[cfg.action_pos_act_ids[i]] = cfg.action_pos_offsets[i];
    }
    for (let i = 0; i < cfg.wheel_act_ids.length; i++) {
      data.ctrl[cfg.wheel_act_ids[i]] = 0.0;
    }
    for (let i = 0; i < cfg.locked_leg5_act_ids.length; i++) {
      data.ctrl[cfg.locked_leg5_act_ids[i]] = 0.0;
    }
    if (data.xfrc_applied) data.xfrc_applied.fill(0);

    mujoco.mj_forward(model, data);

    this.lastAction.fill(0);
    this.histFilled = false;
    this.stepIdx = fIdx;
    this.lastOriErrDeg = 0.0;
    this.lastSpeed = Math.hypot(vx, vy);
    this.lastHeight = rz;
  }

  _pushHistory(buf, frame, dim) {
    if (!this.histFilled) {
      for (let h = 0; h < this.H; h++) buf.set(frame, h * dim);
    } else {
      buf.copyWithin(0, dim);
      buf.set(frame, (this.H - 1) * dim);
    }
  }

  /** Build exact 492D Float32Array observation matching Mjlab-Tracking-Skate-Gensong-2W-Multi-NoStateEst. */
  buildObservation(data) {
    const { cfg, activeFrames, stride } = this;
    // Matches WheeledMotionCommand: after reset at frame t, command targets t+1.
    const cmdT = Math.min(this.stepIdx + 1, this.numFrames - 1);
    const base = cmdT * stride;

    // 1. command (44D): tracked joint_pos (21) + tracked joint_vel (23)
    for (let i = 0; i < 44; i++) {
      this._cmd44[i] = activeFrames[base + i];
    }

    // 2. motion_anchor_ori_b (6D): first 2 cols of R(q_rob^-1 * q_ref)
    const rw = data.qpos[3], rx = data.qpos[4], ry = data.qpos[5], rz = data.qpos[6];
    const mw = activeFrames[base + 47];
    const mx = activeFrames[base + 48];
    const my = activeFrames[base + 49];
    const mz = activeFrames[base + 50];
    const [dqw, dqx, dqy, dqz] = quatMul(rw, -rx, -ry, -rz, mw, mx, my, mz);
    quatToMat6(dqw, dqx, dqy, dqz, this._ori6);
    this.lastOriErrDeg = (2.0 * Math.acos(clamp(Math.abs(dqw), 0.0, 1.0)) * 180.0) / Math.PI;

    // 3. proj_gravity (3D)
    const gB = quatApplyInverse(rw, rx, ry, rz, 0.0, 0.0, -1.0);
    this._grav3[0] = gB[0];
    this._grav3[1] = gB[1];
    this._grav3[2] = gB[2];

    // 4. base_ang_vel (3D) * 0.25
    const angScale = cfg.obs_scales.base_ang_vel;
    this._ang3[0] = data.qvel[3] * angScale;
    this._ang3[1] = data.qvel[4] * angScale;
    this._ang3[2] = data.qvel[5] * angScale;

    // Telemetry speed & height
    this.lastSpeed = Math.hypot(data.qvel[0], data.qvel[1]);
    this.lastHeight = data.qpos[2];

    // 5. joint_pos_rel (21D)
    const posQadr = cfg.pos_qpos_adr;
    const obsDefQ = cfg.obs_default_q_pos21;
    for (let i = 0; i < 21; i++) {
      this._jp21[i] = data.qpos[posQadr[i]] - obsDefQ[i];
    }

    // 6. joint_vel_rel (23D) * 0.05
    const velDadr = cfg.vel_dof_adr;
    const jvScale = cfg.obs_scales.joint_vel;
    for (let i = 0; i < 23; i++) {
      this._jv23[i] = data.qvel[velDadr[i]] * jvScale;
    }

    // Push into term-major 4-step history buffers
    this._pushHistory(this.hCmd, this._cmd44, 44);
    this._pushHistory(this.hOri, this._ori6, 6);
    this._pushHistory(this.hGrav, this._grav3, 3);
    this._pushHistory(this.hAng, this._ang3, 3);
    this._pushHistory(this.hJPos, this._jp21, 21);
    this._pushHistory(this.hJVel, this._jv23, 23);
    this._pushHistory(this.hAct, this.lastAction, 23);
    this.histFilled = true;

    // Pack flat 492D vector in exact term order
    let off = 0;
    this.obs492.set(this.hCmd, off); off += 176;
    this.obs492.set(this.hOri, off); off += 24;
    this.obs492.set(this.hGrav, off); off += 12;
    this.obs492.set(this.hAng, off); off += 12;
    this.obs492.set(this.hJPos, off); off += 84;
    this.obs492.set(this.hJVel, off); off += 92;
    this.obs492.set(this.hAct, off);
    return this.obs492;
  }

  /** Apply 23D policy output (21D joint_pos in XML actuator order + 2D wheel_1 vel). */
  applyAction(data, rawActions) {
    const { cfg } = this;
    for (let i = 0; i < 23; i++) {
      this.lastAction[i] = rawActions[i];
    }
    const posAids = cfg.action_pos_act_ids;
    const posOffsets = cfg.action_pos_offsets;
    const posScales = cfg.action_pos_scales;
    for (let i = 0; i < 21; i++) {
      data.ctrl[posAids[i]] = posOffsets[i] + rawActions[i] * posScales[i];
    }
    const wScale = cfg.action_vel_scale;
    const wClip = cfg.action_vel_clip;
    for (let i = 0; i < 2; i++) {
      data.ctrl[cfg.wheel_act_ids[i]] = clamp(rawActions[21 + i] * wScale, -wClip, wClip);
    }
    for (let i = 0; i < cfg.locked_leg5_act_ids.length; i++) {
      data.ctrl[cfg.locked_leg5_act_ids[i]] = 0.0;
    }
    this.stepCount++;
  }

  /** Advance motion cursor; returns true if clip looped/restarted. */
  async advanceAfterStep(mujoco, model, data) {
    this.stepIdx++;
    const maxStep = Math.max(1, this.numFrames - 1);
    const fell = !Number.isFinite(data.qpos[2]) || data.qpos[2] < 0.45;
    if (fell || this.stepIdx >= maxStep) {
      if (!fell) this.completedCycles++;
      if (this.loop || fell) {
        await this.resetToClip(mujoco, model, data, this.activeClipIdx, 0);
        return true;
      } else {
        this.paused = true;
        this.stepIdx = maxStep - 1;
        return false;
      }
    }
    return false;
  }
}
