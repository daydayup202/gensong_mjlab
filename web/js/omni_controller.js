/**
 * Exact 1:1 JS port of Gensong Omni mjlab observation pipeline & action manifold:
 *   - 577D actor observation: actor(79) + term-major obsHistory(395) + perception(94) + commands(9)
 *   - 91-ray yaw-aligned elevation scan via MuJoCo mj_ray (geom group 0 terrain only)
 *   - Automatic stair detector + manual override + 0.72s stair CPG phase
 *   - OmniWholeBodyPositionAction: low-pass manifold + stair wide stance + anti-phase arm swing + 25D ctrl
 */

export const MODE_4W = 0;
export const MODE_2W = 1;
export const MODE_1W_L = 2;
export const MODE_1W_R = 3;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function piecewiseLinearInterp(x, anchors, colOffset) {
  const n = anchors.length;
  if (x <= anchors[0][0]) return anchors[0][colOffset];
  if (x >= anchors[n - 1][0]) return anchors[n - 1][colOffset];
  for (let i = 1; i < n; i++) {
    if (x <= anchors[i][0]) {
      const x0 = anchors[i - 1][0];
      const x1 = anchors[i][0];
      const a = (x - x0) / Math.max(x1 - x0, 1e-6);
      return (1 - a) * anchors[i - 1][colOffset] + a * anchors[i][colOffset];
    }
  }
  return anchors[n - 1][colOffset];
}

/** Rotate vector v by inverse of unit quaternion q = [w, x, y, z]. */
function quatApplyInverse(qw, qx, qy, qz, vx, vy, vz) {
  // q^-1 = [w, -x, -y, -z]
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

/** Extract heading yaw around world +Z from unit quaternion [w, x, y, z]. */
function quatToYaw(w, x, y, z) {
  const siny = 2 * (w * z + x * y);
  const cosy = 1 - 2 * (y * y + z * z);
  return Math.atan2(siny, cosy);
}

export class OmniController {
  constructor(cfg) {
    this.cfg = cfg;
    this.dt = cfg.physics_dt * cfg.decimation; // 0.02 s (50 Hz)
    this.H = cfg.history_length; // 5
    this.obs577 = new Float32Array(cfg.obs_dim);
    this.lastAction = new Float32Array(cfg.action_dim);
    this.qRefSmooth = new Float32Array(23);
    this.refInitialized = false;

    // Term-major chronological ring buffers (oldest -> newest)
    this.histAngVel = new Float32Array(this.H * 3);
    this.histGrav = new Float32Array(this.H * 3);
    this.histJPos = new Float32Array(this.H * 23);
    this.histJVel = new Float32Array(this.H * 25);
    this.histLastAct = new Float32Array(this.H * 25);
    this.histFilled = false;

    this.stepCount = 0;
    this.smoothHeight = cfg.nominal_heights["2w"];
    this.lastStairRegime = 0.0;
    this.lastHeightScan = new Float32Array(91);
    this.lastHitWorld = new Float32Array(91 * 3);
    this.lastRelHeight = cfg.nominal_heights["2w"];
    this.lastLeg5Deg = 0.0;
    this.lastVxActual = 0.0;

    // Precompute local 7x13 ray offsets matching mjlab GridPatternCfg (indexing="xy")
    const [sx, sy] = cfg.scan.size;
    const res = cfg.scan.resolution;
    const [ny, nx] = cfg.scan.grid_shape;
    this.rayOffsets = new Float32Array(ny * nx * 2);
    let k = 0;
    for (let iy = 0; iy < ny; iy++) {
      const y = -0.5 * sy + iy * res;
      for (let ix = 0; ix < nx; ix++) {
        const x = -0.5 * sx + ix * res;
        this.rayOffsets[k++] = x;
        this.rayOffsets[k++] = y;
      }
    }

    // Joint index lookups within POS23
    const idxOf = (name) => cfg.pos_joints.indexOf(name);
    this.idx = {
      l1: idxOf("joint_left_leg_1"),
      r1: idxOf("joint_right_leg_1"),
      l3: idxOf("joint_left_leg_3"),
      l4: idxOf("joint_left_leg_4"),
      l5: idxOf("joint_left_leg_5"),
      r3: idxOf("joint_right_leg_3"),
      r4: idxOf("joint_right_leg_4"),
      r5: idxOf("joint_right_leg_5"),
      la1: idxOf("joint_left_arm_1"),
      la2: idxOf("joint_left_arm_2"),
      la4: idxOf("joint_left_arm_4"),
      ra1: idxOf("joint_right_arm_1"),
      ra2: idxOf("joint_right_arm_2"),
      ra4: idxOf("joint_right_arm_4"),
    };

    // Reusable buffers for mj_ray
    this._rayPnt = [0, 0, 0];
    this._rayVec = [0, 0, -1];
    this._geomGroup0 = [1, 0, 0, 0, 0, 0];
    this._geomIdOut = new Int32Array(1);
    this._hitZGrid = new Float32Array(91);
  }

  /** Compute exact 23-DoF reference pose matching actions.py compute_omni_reference_joint_pos. */
  computeReferencePos23(mode, hCmd) {
    const out = new Float32Array(23);
    const { idx, cfg } = this;

    if (mode === MODE_4W) {
      const l3 = piecewiseLinearInterp(hCmd, cfg.anchors_4w, 1);
      const l4 = piecewiseLinearInterp(hCmd, cfg.anchors_4w, 2);
      const l5 = piecewiseLinearInterp(hCmd, cfg.anchors_4w, 3);
      const a1raw = piecewiseLinearInterp(hCmd, cfg.anchors_4w, 4);
      const a1 = Math.min(a1raw * 0.55, 0.50);
      out[idx.l3] = l3;
      out[idx.r3] = -l3;
      out[idx.l4] = l4;
      out[idx.r4] = -l4;
      out[idx.l5] = l5;
      out[idx.r5] = -l5;
      out[idx.la1] = a1;
      out[idx.ra1] = -a1;
      out[idx.la2] = cfg.arm_2_nominal;
      out[idx.ra2] = -cfg.arm_2_nominal;
      out[idx.la4] = cfg.arm_4_nominal;
      out[idx.ra4] = cfg.arm_4_nominal;
    } else if (mode === MODE_2W) {
      const l3 = piecewiseLinearInterp(hCmd, cfg.anchors_2w, 1);
      const l4 = piecewiseLinearInterp(hCmd, cfg.anchors_2w, 2);
      out[idx.l3] = l3;
      out[idx.r3] = -l3;
      out[idx.l4] = l4;
      out[idx.r4] = -l4;
      out[idx.la2] = cfg.arm_2_nominal;
      out[idx.ra2] = -cfg.arm_2_nominal;
      out[idx.la4] = cfg.arm_4_nominal;
      out[idx.ra4] = cfg.arm_4_nominal;
    } else if (mode === MODE_1W_L) {
      out.set(cfg.default_q_1w_l_pos23);
    } else {
      out.set(cfg.default_q_1w_r_pos23);
    }
    return out;
  }

  /** Reset MuJoCo robot state & controller buffers cleanly into target mode. */
  resetRobot(mujoco, model, data, mode = MODE_2W, spawnX = 0.0, spawnY = 0.0) {
    mujoco.mj_resetData(model, data);
    const nomH =
      mode === MODE_4W
        ? this.cfg.nominal_heights["4w"]
        : mode === MODE_2W
        ? this.cfg.nominal_heights["2w"]
        : this.cfg.nominal_heights["1w"];
    this.smoothHeight = nomH;

    // Root freejoint pose [x, y, z, qw, qx, qy, qz]
    data.qpos[0] = spawnX;
    data.qpos[1] = spawnY;
    data.qpos[2] = nomH + 0.008;
    data.qpos[3] = 1.0;
    data.qpos[4] = 0.0;
    data.qpos[5] = 0.0;
    data.qpos[6] = 0.0;

    const qRef = this.computeReferencePos23(mode, nomH);
    for (let i = 0; i < 23; i++) {
      data.qpos[this.cfg.pos_qpos_adr[i]] = qRef[i];
      data.ctrl[this.cfg.pos_act_ids[i]] = qRef[i];
    }
    for (let i = 0; i < 2; i++) {
      data.ctrl[this.cfg.wheel_act_ids[i]] = 0.0;
    }
    data.qvel.fill(0);
    if (data.xfrc_applied) data.xfrc_applied.fill(0);

    mujoco.mj_forward(model, data);

    this.qRefSmooth.set(qRef);
    this.refInitialized = true;
    this.lastAction.fill(0);
    this.histFilled = false;
    this.stepCount = 0;
    this.lastStairRegime = 0.0;
  }

  /** Cast 7x13 yaw-aligned terrain rays via mj_ray (terrain group 0 only). */
  _castTerrainScan(mujoco, model, data) {
    const rx = data.qpos[0];
    const ry = data.qpos[1];
    const rz = data.qpos[2];
    const yaw = quatToYaw(data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]);
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);

    const [ny, nx] = this.cfg.scan.grid_shape;
    const nRays = ny * nx;
    const offset = this.cfg.scan.offset;
    const maxDist = this.cfg.scan.max_distance;
    const scanScale = this.cfg.scan.scale;

    let validSum = 0.0;
    let validCount = 0;

    for (let i = 0; i < nRays; i++) {
      const lx = this.rayOffsets[2 * i];
      const ly = this.rayOffsets[2 * i + 1];
      const wx = rx + cy * lx - sy * ly;
      const wy = ry + sy * lx + cy * ly;

      this._rayPnt[0] = wx;
      this._rayPnt[1] = wy;
      this._rayPnt[2] = rz;

      let dist = -1.0;
      try {
        dist = mujoco.mj_ray(
          model,
          data,
          this._rayPnt,
          this._rayVec,
          this._geomGroup0,
          1,
          this.cfg.root_body_id,
          this._geomIdOut
        );
      } catch {
        // Fallback if WASM binding expects null geomgroup
        dist = mujoco.mj_ray(
          model,
          data,
          this._rayPnt,
          this._rayVec,
          null,
          1,
          this.cfg.root_body_id,
          this._geomIdOut
        );
      }

      if (dist >= 0 && dist <= maxDist) {
        const hitZ = rz - dist;
        this._hitZGrid[i] = hitZ;
        this.lastHeightScan[i] = (rz - hitZ - offset) * scanScale;
        this.lastHitWorld[3 * i] = wx;
        this.lastHitWorld[3 * i + 1] = wy;
        this.lastHitWorld[3 * i + 2] = hitZ;
        validSum += hitZ;
        validCount++;
      } else {
        this._hitZGrid[i] = NaN;
        this.lastHeightScan[i] = maxDist * scanScale;
        this.lastHitWorld[3 * i] = wx;
        this.lastHitWorld[3 * i + 1] = wy;
        this.lastHitWorld[3 * i + 2] = rz - maxDist;
      }
    }

    const fallbackZ = validCount > 0 ? validSum / validCount : 0.0;
    for (let i = 0; i < nRays; i++) {
      if (Number.isNaN(this._hitZGrid[i])) this._hitZGrid[i] = fallbackZ;
    }

    // Local ground elevation under robot center (3x3 center cells)
    let centerZ = 0.0;
    let cCount = 0;
    for (let iy = 2; iy <= 4; iy++) {
      for (let ix = 5; ix <= 7; ix++) {
        centerZ += this._hitZGrid[iy * nx + ix];
        cCount++;
      }
    }
    this.lastRelHeight = rz - centerZ / Math.max(cCount, 1);

    // Exact port of compute_stair_regime (gensong_2w_stair/mdp/observations.py)
    const startCol = Math.max(0, Math.floor(nx / 4) - 1); // 2
    const wCols = nx - startCol; // 11
    const zProfile = new Float32Array(wCols);
    for (let j = 0; j < wCols; j++) {
      let s = 0;
      for (let iy = 1; iy < ny - 1; iy++) {
        s += this._hitZGrid[iy * nx + (startCol + j)];
      }
      zProfile[j] = s / (ny - 2);
    }

    let maxStep = 0.0;
    let maxCurv = 0.0;
    let prevDz = 0.0;
    for (let j = 1; j < wCols; j++) {
      const dz = zProfile[j] - zProfile[j - 1];
      const adz = Math.abs(dz);
      if (adz > maxStep) maxStep = adz;
      if (j >= 2) {
        const d2 = Math.abs(dz - prevDz);
        if (d2 > maxCurv) maxCurv = d2;
      }
      prevDz = dz;
    }

    // Lateral indicator across rows
    const zLat = new Float32Array(ny);
    for (let iy = 0; iy < ny; iy++) {
      let s = 0;
      for (let j = 0; j < wCols; j++) s += this._hitZGrid[iy * nx + (startCol + j)];
      zLat[iy] = s / wCols;
    }
    let maxDy = 0.0;
    let maxD2y = 0.0;
    let prevDy = 0.0;
    for (let iy = 1; iy < ny; iy++) {
      const dy = zLat[iy] - zLat[iy - 1];
      const ady = Math.abs(dy);
      if (ady > maxDy) maxDy = ady;
      if (iy >= 2) {
        const d2 = Math.abs(dy - prevDy);
        if (d2 > maxD2y) maxD2y = d2;
      }
      prevDy = dy;
    }

    // Also check per-row step discontinuity so angled stair approaches (where lateral
    // averaging smears the riser across columns) still trigger cleanly while smooth
    // slopes keep d2z === 0 on every individual row!
    let rowIndMax = 0.0;
    for (let iy = 1; iy < ny - 1; iy++) {
      let rMaxStep = 0.0;
      let rMaxCurv = 0.0;
      let rPrevDz = 0.0;
      for (let j = 1; j < wCols; j++) {
        const dz =
          this._hitZGrid[iy * nx + (startCol + j)] -
          this._hitZGrid[iy * nx + (startCol + j - 1)];
        const adz = Math.abs(dz);
        if (adz > rMaxStep) rMaxStep = adz;
        if (j >= 2) {
          const d2 = Math.abs(dz - rPrevDz);
          if (d2 > rMaxCurv) rMaxCurv = d2;
        }
        rPrevDz = dz;
      }
      const rInd = Math.min(rMaxStep, rMaxCurv);
      if (rInd > rowIndMax) rowIndMax = rInd;
    }

    const longInd = Math.max(Math.min(maxStep, maxCurv), 0.75 * rowIndMax);
    const latInd = Math.min(maxDy, maxD2y);
    const stairInd = Math.max(longInd, 0.85 * latInd);
    const denom = Math.max(this.cfg.scan.step_high - this.cfg.scan.step_low, 1e-5);
    return clamp((stairInd - this.cfg.scan.step_low) / denom, 0.0, 1.0);
  }

  _pushHistory(buf, frame, dim) {
    if (!this.histFilled) {
      for (let h = 0; h < this.H; h++) buf.set(frame, h * dim);
    } else {
      buf.copyWithin(0, dim);
      buf.set(frame, (this.H - 1) * dim);
    }
  }

  /** Build the exact 577D Float32Array observation for ONNX Runtime Web. */
  buildObservation(mujoco, model, data, cmdState) {
    const { cfg } = this;
    const mode = cmdState.mode;

    // Smooth height slew matching OmniModeCommand (height_slew_rate = 0.22 m/s)
    const range =
      mode === MODE_4W
        ? cfg.height_ranges["4w"]
        : mode === MODE_2W
        ? cfg.height_ranges["2w"]
        : cfg.height_ranges["1w"];
    const targetH = clamp(cmdState.targetHeight, range[0], range[1]);
    const maxDelta = cfg.height_slew_rate * this.dt;
    this.smoothHeight += clamp(targetH - this.smoothHeight, -maxDelta, maxDelta);

    // Effective velocity command (strictly zero in 1W mode)
    const is1w = mode === MODE_1W_L || mode === MODE_1W_R;
    const cmdVx = is1w ? 0.0 : cmdState.vx;
    const cmdWz = is1w ? 0.0 : cmdState.wz;

    // 1. Proprioception (79D)
    const qw = data.qpos[3], qx = data.qpos[4], qy = data.qpos[5], qz = data.qpos[6];
    const angScale = cfg.obs_scales.base_ang_vel;
    // MuJoCo freejoint qvel[3..5] is already body-frame angular velocity!
    const angVel = new Float32Array([
      data.qvel[3] * angScale,
      data.qvel[4] * angScale,
      data.qvel[5] * angScale,
    ]);
    // Actual body-frame vx for telemetry
    const linVelB = quatApplyInverse(qw, qx, qy, qz, data.qvel[0], data.qvel[1], data.qvel[2]);
    this.lastVxActual = linVelB[0];

    const gravB = quatApplyInverse(qw, qx, qy, qz, 0.0, 0.0, -1.0);
    const projGrav = new Float32Array(gravB);

    const jPos = new Float32Array(23);
    for (let i = 0; i < 23; i++) {
      jPos[i] = data.qpos[cfg.pos_qpos_adr[i]] - cfg.default_q_2w_pos23[i];
    }
    this.lastLeg5Deg =
      (0.5 *
        (Math.abs(data.qpos[cfg.pos_qpos_adr[this.idx.l5]]) +
          Math.abs(data.qpos[cfg.pos_qpos_adr[this.idx.r5]])) *
        180) /
      Math.PI;

    const velScale = cfg.obs_scales.joint_vel;
    const jVel = new Float32Array(25);
    for (let i = 0; i < 25; i++) {
      jVel[i] = data.qvel[cfg.vel_dof_adr[i]] * velScale;
    }

    // Push into term-major 5-frame history buffers
    this._pushHistory(this.histAngVel, angVel, 3);
    this._pushHistory(this.histGrav, projGrav, 3);
    this._pushHistory(this.histJPos, jPos, 23);
    this._pushHistory(this.histJVel, jVel, 25);
    this._pushHistory(this.histLastAct, this.lastAction, 25);
    this.histFilled = true;

    // 2. Perception (94D): stair_regime(1) + gait_phase(2) + height_scan(91)
    const mAutoStair = this._castTerrainScan(mujoco, model, data);
    const m2w = mode === MODE_2W ? 1.0 : 0.0;
    const override = cmdState.stairOverride ? 1.0 : 0.0;
    const gStair = m2w * clamp(Math.max(mAutoStair, override), 0.0, 1.0);
    this.lastStairRegime = gStair;

    const t = this.stepCount * this.dt;
    const phi = 2.0 * Math.PI * ((t / cfg.period_s) % 1.0);
    const sinPhi = gStair * Math.sin(phi);
    const cosPhi = gStair * Math.cos(phi);

    // 3. Assemble flat 577D vector: actor(79) | obsHistory(395) | perception(94) | commands(9)
    let o = 0;
    this.obs577.set(angVel, o); o += 3;
    this.obs577.set(projGrav, o); o += 3;
    this.obs577.set(jPos, o); o += 23;
    this.obs577.set(jVel, o); o += 25;
    this.obs577.set(this.lastAction, o); o += 25;

    this.obs577.set(this.histAngVel, o); o += 15;
    this.obs577.set(this.histGrav, o); o += 15;
    this.obs577.set(this.histJPos, o); o += 115;
    this.obs577.set(this.histJVel, o); o += 125;
    this.obs577.set(this.histLastAct, o); o += 125;

    this.obs577[o++] = gStair;
    this.obs577[o++] = sinPhi;
    this.obs577[o++] = cosPhi;
    this.obs577.set(this.lastHeightScan, o); o += 91;

    this.obs577[o++] = cmdVx;
    this.obs577[o++] = 0.0;
    this.obs577[o++] = cmdWz;
    this.obs577[o++] = mode === MODE_4W ? 1.0 : 0.0;
    this.obs577[o++] = mode === MODE_2W ? 1.0 : 0.0;
    this.obs577[o++] = mode === MODE_1W_L ? 1.0 : 0.0;
    this.obs577[o++] = mode === MODE_1W_R ? 1.0 : 0.0;
    this.obs577[o++] = this.smoothHeight;
    this.obs577[o++] = override;

    return { obs577: this.obs577, gStair, phi, cmdVx };
  }

  /** Apply 25D raw policy output to MuJoCo data.ctrl matching OmniWholeBodyPositionAction. */
  applyAction(data, rawActions, cmdState, gStair, phi, cmdVx) {
    const { cfg, idx } = this;
    const clipLim = cfg.clip_actions;
    for (let i = 0; i < 25; i++) {
      this.lastAction[i] = clamp(rawActions[i], -clipLim, clipLim);
    }

    // Low-pass filter kinematic reference manifold (tau = 0.35s)
    const qRefTarget = this.computeReferencePos23(cmdState.mode, this.smoothHeight);
    if (!this.refInitialized) {
      this.qRefSmooth.set(qRefTarget);
      this.refInitialized = true;
    } else {
      const alpha = Math.min(1.0, this.dt / Math.max(cfg.ref_filter_tau_s, 1e-3));
      for (let i = 0; i < 23; i++) {
        this.qRefSmooth[i] = (1.0 - alpha) * this.qRefSmooth[i] + alpha * qRefTarget[i];
      }
    }

    const posTargets = new Float32Array(23);
    for (let i = 0; i < 23; i++) {
      posTargets[i] = this.qRefSmooth[i] + this.lastAction[i] * cfg.action_pos_scales[i];
    }

    // Stair wide-stance hip abduction prior
    if (gStair > 1e-4 && cfg.stair_hip_abduction > 0) {
      posTargets[idx.l1] -= gStair * cfg.stair_hip_abduction;
      posTargets[idx.r1] += gStair * cfg.stair_hip_abduction;
    }

    // Stair alternating leg scissor + natural anti-phase human arm swing prior
    const speedMag = Math.abs(cmdVx);
    const cmdGate = clamp(
      (speedMag - cfg.cmd_deadband) / Math.max(cfg.cmd_full - cfg.cmd_deadband, 1e-4),
      0.0,
      1.0
    );
    const gate = gStair * cmdGate;
    if (gate > 1e-4) {
      const s = Math.sin(phi) * (cmdVx >= 0 ? 1.0 : -1.0);
      const sPos = Math.max(s, 0.0);
      const sNeg = Math.max(-s, 0.0);
      posTargets[idx.l3] += gate * cfg.hip_amp * s;
      posTargets[idx.r3] += gate * cfg.hip_amp * s;
      posTargets[idx.l4] += gate * (cfg.knee_lift_amp * sPos - cfg.knee_extend_amp * sNeg);
      posTargets[idx.r4] += gate * (cfg.knee_extend_amp * sPos - cfg.knee_lift_amp * sNeg);
      posTargets[idx.la1] -= gate * cfg.arm_swing_amp * s;
      posTargets[idx.ra1] -= gate * cfg.arm_swing_amp * s;
      posTargets[idx.la4] += gate * cfg.arm_elbow_swing_amp * sNeg;
      posTargets[idx.ra4] += gate * cfg.arm_elbow_swing_amp * sPos;
    }

    // Write 23 position actuators
    for (let i = 0; i < 23; i++) {
      data.ctrl[cfg.pos_act_ids[i]] = posTargets[i];
    }
    // Write 2 primary wheel velocity actuators
    // In statically-stable 4W mode with zero command and low residual speed, engage soft
    // electronic parking brake so the chassis holds rock-still (0.00 m/s) with zero creep.
    const engage4wBrake =
      cmdState.mode === MODE_4W &&
      Math.abs(cmdVx) < 0.01 &&
      Math.abs(cmdState.wz) < 0.01 &&
      Math.abs(this.lastVxActual) < 0.15;
    for (let i = 0; i < 2; i++) {
      const wCmd = engage4wBrake
        ? 0.0
        : clamp(
            this.lastAction[23 + i] * cfg.action_vel_scale,
            -cfg.action_vel_clip,
            cfg.action_vel_clip
          );
      data.ctrl[cfg.wheel_act_ids[i]] = wCmd;
    }

    this.stepCount++;
  }
}
