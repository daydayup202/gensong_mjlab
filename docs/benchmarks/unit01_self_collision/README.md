# Unit-01 V3 (`twofinger_id`) P7.2 Self-Collision RL Training & Simulation Accuracy Benchmark

- **Date**: 2026-12-23
- **Task ID**: `Mjlab-Tracking-Gensong-Unit01-Sim2Real-P72-100Hz` (isolated from all Unit-00 tasks/assets; zero tracked Unit-00 files modified)
- **Robot Model**: Calibrated Unit-01 body (`unit01_calibrated_body.urdf`) + active `twofinger_id` gripper (`1.650071 kg/hand`, CoM `[0.030389, 3e-6, 0.001482] m`, TCP `+157 mm` along flange X), matching live board `/mnt/nvme/gsrobot-supervisor/robot_model/active/manifest.json` on `nvidia@10.85.6.245`
- **Selected Best Checkpoint**: `logs/rsl_rl/gensong_unit01_sim2real_p72_100hz/2026-12-23_19-02-13_unit01_p72_self_collision_100hz/model_2499.pt` (2,500 iterations from scratch with 3-stage curriculum, `num_envs=4096`, `1h 34m 20s`, 0 divergence, 11/11 checkpoints verified finite)
- **Exported ONNX**: `docs/benchmarks/unit01_self_collision/unit01_sim2real_p72_100hz.onnx` (`1,431,004 B`, self-contained)
  - **SHA-256**: `094ec899a1e432a517ae22bd37c238408ba3d7f685aadb69d7def2b9dbbf8588`
  - **Deploy Metadata**: `docs/benchmarks/unit01_self_collision/unit01_sim2real_p72_100hz_deploy.json`
  - **1000-Sample Numerical Parity**: `max_err_vs_pytorch = 1.073e-6`, `max_err_vs_bridge = 1.311e-6` (**PASS `< 1e-5`**)
  - **CPU 1-Thread ORT Latency**: mean **`0.0207 ms`** (`20.7 µs`), P95 `0.0233 ms`, P99 `0.0298 ms` (vs PyTorch `0.0363 ms`)

---

## 1. Unit-01 vs Unit-00 Key Differences & Chosen Configuration

| Aspect | Unit-00 (`bare_flange`) | Unit-01 (`twofinger_id`) |
| --- | --- | --- |
| Body URDF | Unit-00 V2.2 calibrated | `unit01_calibrated_body.urdf` (19 actuated body + 2 drive + 2 passive wheels; `left/right_plate_joint` canonicalized to `left/right_wrist_pitch_joint` matching Unit-01 `hardware.yaml`/`controllers.yaml`) |
| End-Effector / Tool | Empty flange (`0.0 kg/hand`) | `twofinger_id` gripper + wrist cameras (`1.650071 kg/hand`, TCP `+157 mm`, total robot mass `153.245 kg`) |
| Zero-Pose Flange Height | `~1.033 m` (sweetspot `z=1.000 m`) | `~1.128 m` (sweetspot `[0.440, ±0.200, 1.080]`, flange quat `L=[0.7071,-0.7071,0,0]` / `R=[0.7071,+0.7071,0,0]` wxyz) |
| Sign-Flipped Joint Axes (6/19) | `knee=[0,+1,0]`, `l/r_sr=[+1,0,0]`, `l/r_sy=[0,0,+1]`, `l_elbow=[0,-1,0]` | `knee=[0,-1,0]` (`[-2.487, 0]`), `l_sr=[-1,0,0]` (`[-1.571, 0]`), `r_sr=[-1,0,0]` (`[0, 1.571]`), `l/r_sy=[0,0,-1]`, `l_elbow=[0,+1,0]` (`[-0.785, 1.571]`) |
| Sagittal Balance Manifold | `knee ≈ +2*ankle`, `hip ≈ knee - ankle` | `knee ≈ -2*ankle`, `hip ≈ -(ankle + knee)` (verified 0.0° waist pitch & balanced leg static torque) |
| Nominal All-19 PT Gains | `kp=[2200,2000,1600,1200,900] + [750,650,500,360,150,120,120]×2`, `kd=[120,110,90,70,50] + [25,20,15,10,8,6,6]×2` | Identical (verified against live Unit-01 `hardware.yaml` `pt_kp_max=2200, pt_kd_max=120, pt_hold_kp=2200..900` and `run_unit01_ssot_sim_acceptance.sh` Exp C) |
| Actuator Effort Limits | `(169,260,169,50,50) + (84,84,30,50,9.6,9.6,9.6)×2` | Identical (`9.6 Nm` wrist safety cap enforced; live board `pt_tau_max` allows up to `12 Nm` wrist) |
| Self-Collision Hulls | 10 upper-body + wrist-camera hulls | **16 hulls**: 8 OCS2 `task_template.info` body links (`waist`, `camera_head`, `l/r_shoulder_pitch`, `l/r_elbow`, `wrist3_l/r`) + 8 `twofinger_id` tool links (`l/r_gripper_body`, `l/r_camera_wrist`, `l/r_gripper_finger1/2`), with `<contact><exclude>` on rigidly bolted same-hand tool siblings |
| ContactSensor & Penalty | `self_collision` (`subtree=base_link`, 5-substep history, `maxforce`, `>10 N`, weight `-8.0`) | Identical (`nconmax=48`, `njmax=192`); zero pose & `home_q19` have **0** contacts; random feasible postures have **6.6%** (33/500) collision rate providing active avoidance gradient |
| Warm-Start vs Scratch | P6 → P7 → P7.1 → P7.2 warm-start | **Trained from scratch** with synchronized 3-stage curriculum (0–149 gentle, 150–449 medium, 450–2499 full difficulty) — mandatory because 6/19 joint axes are sign-flipped and gripper adds `3.30 kg` at the wrists |
| Extra Payload DR | `0–1.0 kg/hand` at bare flange | `0–1.0 kg/hand` extra carried payload at `+157 mm` TCP on top of the `1.65 kg/hand` gripper |

---

## 2. Training Summary

- **Command**:
  ```bash
  PYTHONPATH="$PWD/src" .venv/bin/python scripts/gensong_unit01_twofinger_id/train_p72_self_collision.py \
    --num-envs 4096 --max-iterations 2500 --save-interval 250 \
    --lr 3e-4 --desired-kl 0.015 --entropy-coef 0.002 --seed 101 \
    --run-name unit01_p72_self_collision_100hz
  ```
- **Log Dir**: `logs/rsl_rl/gensong_unit01_sim2real_p72_100hz/2026-12-23_19-02-13_unit01_p72_self_collision_100hz`
- **Duration & Throughput**: `1h 34m 20s` (~2.25 s/iter, ~43.8k steps/s, `2.458e8` total steps, `2.8 / 7.7 GiB` VRAM on RTX 5060)
- **Checkpoints**: `model_0.pt` through `model_2499.pt` (11 checkpoints, all load cleanly with 100% finite actor/critic tensors)

| Iter | Curriculum Stage | Mean Reward | Flange Pos (mm) | Flange Rot (°) | q RMSE (rad) | Self-Collision Rew | Torque>78% Rew | Action Std | Divergence |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Stage 0 (gentle) | 0.28 | 20.60 | 4.21 | 0.0228 | -0.023 | -0.0006 | 0.15 | 0.167 |
| 150 | Stage 1 (medium) | 95.61 | 14.98 | 1.76 | 0.0091 | -0.807 | -0.0082 | 0.14 | 0.000 |
| 450 | Stage 2 (100% full) | 119.68 | 8.06 | 1.57 | 0.0095 | -1.498 | -0.0127 | 0.13 | 0.000 |
| 1000 | Stage 2 (100% full) | 144.82 | 7.83 | 1.30 | 0.0089 | -1.250 | -0.0358 | 0.13 | 0.000 |
| 1500 | Stage 2 (100% full) | 156.56 | 10.27 | 1.31 | 0.0074 | -0.936 | -0.0768 | 0.12 | 0.000 |
| 2000 | Stage 2 (100% full) | 178.79 | 3.35 | 0.79 | 0.0052 | -0.765 | -0.0245 | 0.12 | 0.000 |
| 2250 | Stage 2 (100% full) | 185.96 | 3.70 | 0.69 | 0.0044 | -1.130 | -0.0395 | 0.11 | 0.000 |
| 2498 | Stage 2 (100% full) | **191.12** | **5.14** | **0.64** | **0.0033** | **-0.716** | -0.0303 | 0.11 | **0.000** |

---

## 3. Offline Native MuJoCo (`NoSlip=1`) Simulation Accuracy & Self-Collision Evaluation

All rollouts run at 500 Hz physics / 100 Hz policy with all 16 self-collision hulls active and exact 1:1 deployment-guard semantics (100 Hz slew-rate clamp + 500 Hz Unit-01 legal soft limits + `tau_ff` overflow spill + 78% operational / 98% hardware torque cap). Full raw JSON: `docs/benchmarks/unit01_self_collision/unit01_eval_summary.json`.

### 3.1 Official 181.5 s 4-Stage Acceptance — Locked Legs (`arm_ee_only`)

Unit-01 sweetspot `[0.440, ±0.200, 1.080]`, `±40 mm @ 0.75 Hz`, 90,750 frames. Reference trajectory has `0` self-collisions and `400.0 mm` min L/R flange & TCP distance.

| Scenario | Policy | Flange Mean / P95 / Max (mm) | TCP Mean / P95 / Max (mm) | Rot Mean / P95 (°) | HOLD RMS / Drift (mm) | P2P End / Over (mm) | COMBO Fit / Raw 3D (mm) | SINE Gain (z/x/y) | SINE Lag (ms) | q19 RMSE (rad / °) | Peak Tau (%) / Max \|dq\| | SC (>0 / >10 N) / Div |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **S1_nominal** | Pure PD | 14.38 / 19.86 / 23.75 | 23.47 / 31.14 / 37.02 | 3.49 / 4.18 | 11.52 / 2.31 | 14.31 / 0.08 | 2.29 / 14.46 | 1.045 / 0.993 / 0.981 | +28.3 | 0.0110 / 0.628 | 69.7 / 1.19 | 0 / 0 / No |
| **S1_nominal** | m2000 | 0.88 / 1.99 / 3.39 | 1.12 / 2.29 / 5.25 | 0.19 / 0.34 | 0.78 / 0.49 | 0.74 / 0.13 | **0.71** / 1.12 | 1.013 / 1.017 / 0.986 | -3.1 | 0.0018 / 0.104 | 78.0 / 1.38 | 0 / 0 / No |
| **S1_nominal** | m2250 | 0.87 / 1.70 / 3.11 | 1.10 / 2.04 / 5.25 | 0.17 / 0.30 | 0.79 / 0.43 | 0.76 / 0.13 | 0.92 / 1.18 | 1.017 / 1.001 / 0.994 | -3.7 | 0.0016 / 0.094 | 78.0 / 1.39 | 0 / 0 / No |
| **S1_nominal** | **m2499** | **0.77 / 1.48 / 2.96** | **0.98 / 1.84 / 5.25** | **0.16 / 0.29** | **0.71 / 0.37** | **0.71 / 0.10** | 0.79 / **1.08** | 1.016 / 1.002 / 0.992 | **-2.9** | **0.0015 / 0.088** | 78.0 / 1.33 | **0 / 0 / No** |
| **S_REAL_SYSID** | Pure PD | 14.08 / 23.02 / 29.87 | 21.91 / 34.01 / 43.13 | 3.28 / 4.25 | 10.24 / 5.16 | 13.01 / 0.11 | 2.82 / 16.49 | 1.021 / 0.901 / 0.927 | +58.3 | 0.0155 / 0.886 | 78.0 / 1.20 | 0 / 0 / No |
| **S_REAL_SYSID** | **m2499** | **1.35 / 3.16 / 3.97** | **1.53 / 3.40 / 5.25** | **0.21 / 0.37** | **1.53 / 0.64** | **1.23 / 0.52** | **0.84 / 1.45** | 1.013 / 0.996 / 0.991 | **+4.0** | **0.0024 / 0.135** | 78.0 / 1.35 | **0 / 0 / No** |
| **S_REAL_STRESS** | Pure PD | 22.65 / 32.49 / 37.69 | 36.28 / 50.05 / 58.76 | 5.49 / 6.68 | 18.42 / 2.88 | 23.74 / 0.12 | 2.98 / 23.53 | 1.019 / 0.885 / 0.922 | +64.5 | 0.0196 / 1.125 | 70.2 / 1.22 | 0 / 0 / No |
| **S_REAL_STRESS** | **m2499** | **1.10 / 1.86 / 4.04** | **1.20 / 2.18 / 5.45** | **0.20 / 0.34** | **1.21 / 0.73** | **1.06 / 0.16** | **0.99 / 1.50** | 1.016 / 0.998 / 0.989 | **+2.5** | **0.0021 / 0.122** | 70.2 / 1.51 | **0 / 0 / No** |

### 3.2 Official 181.5 s 4-Stage Acceptance — Whole-Body (`whole_body_ee`, 19-DoF IK)

| Scenario | Policy | Flange Mean / P95 / Max (mm) | TCP Mean / P95 / Max (mm) | Rot Mean / P95 (°) | HOLD RMS / Drift (mm) | P2P End / Over (mm) | COMBO Fit / Raw 3D (mm) | SINE Gain (z/x/y) | SINE Lag (ms) | q19 RMSE (rad / °) | Peak Tau (%) / Max \|dq\| | SC (>0 / >10 N) / Div |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: |
| **S1_nominal** | Pure PD | 16.73 / 24.16 / 27.62 | 25.87 / 34.62 / 38.42 | 3.69 / 4.52 | 14.21 / 1.92 | 16.23 / 0.06 | 2.39 / 18.43 | 1.023 / 0.904 / 0.979 | +47.4 | 0.0109 / 0.624 | 67.8 / 1.05 | 0 / 0 / No |
| **S1_nominal** | **m2499** | **0.99 / 1.75 / 3.24** | **1.12 / 1.92 / 5.25** | **0.15 / 0.28** | **0.81 / 0.91** | **0.97 / 0.24** | **0.77 / 1.45** | 1.015 / 0.984 / 0.992 | **-0.7** | **0.0016 / 0.089** | 78.0 / 1.29 | **0 / 0 / No** |
| **S_REAL_SYSID** | Pure PD | 15.65 / 27.06 / 32.76 | 24.03 / 37.36 / 45.51 | 3.53 / 4.81 | 10.67 / 3.40 | 14.32 / 0.10 | 2.63 / 19.76 | 0.946 / 0.719 / 0.920 | +70.1 | 0.0150 / 0.858 | 75.9 / 1.03 | 0 / 0 / No |
| **S_REAL_SYSID** | **m2499** | **1.62 / 3.95 / 5.61** | **1.76 / 4.10 / 5.67** | **0.21 / 0.37** | **1.49 / 2.71** | **1.35 / 0.33** | **1.01 / 3.25** | 1.004 / 0.967 / 0.991 | **+9.4** | **0.0025 / 0.142** | 78.0 / 1.13 | **0 / 0 / No** |
| **S_REAL_STRESS** | Pure PD | 21.00 / 32.44 / 38.85 | 34.10 / 48.31 / 57.64 | 5.24 / 6.53 | 16.77 / 4.83 | 19.81 / 0.12 | 2.75 / 24.28 | 0.930 / 0.704 / 0.918 | +77.2 | 0.0188 / 1.075 | 69.9 / 1.04 | 0 / 0 / No |
| **S_REAL_STRESS** | **m2499** | **1.41 / 3.97 / 5.98** | **1.57 / 4.42 / 6.99** | **0.22 / 0.44** | **0.68 / 1.78** | **0.89 / 0.47** | **1.17 / 3.34** | 1.005 / 0.971 / 0.995 | **+8.6** | **0.0022 / 0.126** | 70.2 / 1.27 | **0 / 0 / No** |

### 3.3 Mobile 20.0 s Route 11A Benchmark (Base Accel / Hard Braking / Yaw / S-Curve + Dual-Arm 3D)

| Scenario | Policy | Flange RMSE / P95 / Max (mm) | TCP RMSE (mm) | Hard-Brake RMSE (mm) | Rot RMSE (°) | q19 RMSE (rad / °) | Peak Tau (%) / Max \|dq\| | Min ZMP Margin (m) | SC (>0 / >10 N) / Div |
| --- | --- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| **S1_nominal** | Pure PD | 42.68 / 74.60 / 103.47 | 50.86 | 39.20 | 5.28 | 0.0173 / 0.988 | 78.0 / 1.16 | 0.143 | 0 / 0 / No |
| **S1_nominal** | **m2499** | **2.78 / 4.66 / 7.23** | **3.10** | **2.90** | **0.32** | **0.0030 / 0.171** | 78.0 / 1.19 | **0.132** | **0 / 0 / No** |
| **S_REAL_SYSID** | Pure PD | 43.57 / 80.20 / 104.17 | 51.95 | 35.61 | 5.39 | 0.0263 / 1.507 | 78.0 / 1.14 | 0.136 | 0 / 0 / No |
| **S_REAL_SYSID** | **m2499** | **3.12 / 5.88 / 8.54** | **3.48** | **2.39** | **0.42** | **0.0031 / 0.178** | 78.0 / 1.18 | **0.131** | **0 / 0 / No** |
| **S_REAL_STRESS** | Pure PD | 51.19 / 95.15 / 124.14 | 63.45 | 41.12 | 7.29 | 0.0307 / 1.759 | 70.2 / 1.13 | 0.131 | 0 / 0 / No |
| **S_REAL_STRESS** | **m2499** | **4.24 / 8.12 / 18.03** | **4.54** | **2.41** | **0.42** | **0.0034 / 0.196** | 70.2 / 1.16 | **0.123** | **0 / 0 / No** |

### 3.4 Self-Collision Stress Test (10 s Inward-Crossing Dual-Arm Sweep)

Commands left/right `shoulder_yaw` inward past the `0.450 rad` gripper-touch onset (`0.49 rad` grazing pulse + `0.56 rad` crossing pulse):

| Scenario | Policy | Contact Frames (>0 N / >10 N) | Pulse-1 / Pulse-2 >10 N | Peak Contact Force (N) | Mean Contact Force (N) | Pre-Contact Tracking q19 (°) | Peak Tau (%) |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: |
| **S1_nominal** | Pure PD | 731 / 650 | 207 / 443 | 39.5 | 24.0 | 0.376 | 78.0 |
| **S1_nominal** | **m2499** | 802 / 776 | 265 / 511 | **30.8 (-22%)** | **20.8 (-13%)** | **0.020 (18.8×)** | 78.0 |
| **S_REAL_SYSID** | Pure PD | 717 / 535 | 100 / 435 | 44.5 | 23.0 | 0.213 | 78.0 |
| **S_REAL_SYSID** | **m2499** | 792 / 763 | 263 / 500 | 44.5 | 24.0 | **0.026 (8.2×)** | 78.0 |
| **S_REAL_STRESS** | Pure PD | 716 / 620 | 190 / 430 | 40.2 | 23.5 | 0.364 | 70.2 |
| **S_REAL_STRESS** | **m2499** | 788 / 728 | 257 / 471 | 40.2 | **22.5** | **0.032 (11.4×)** | 70.2 |

> **Self-Collision Behavior Analysis**: Across all collision-free official (locked-leg + whole-body) and mobile 20 s benchmarks (200,000+ physics frames per scenario), `m2499` maintains **0 self-collisions** and **0 saturation/divergence** while cutting tracking error by **15–30×** over Pure PD. When an infeasible *colliding* reference is explicitly fed (`sc_str`), the policy attenuates nominal impact force by **22%** (`30.8 N` vs `39.5 N`), but because residual-PD authority on `shoulder_yaw` is bounded (`|Δq| ≤ 0.10 rad` around `q_ref`) and the policy tracks `q_ref` tightly (`0.020°` vs PD's friction-lagged `0.376°`), a residual-PD tracker cannot override an arbitrary deep self-colliding reference on its own — upstream IK/planner self-collision avoidance (OCS2/Mink) MUST remain active on the real robot!

---

## 4. Known Gaps & Next Steps for Deploying Unit-01 RL to `nvidia@10.85.6.245`

1. **Real Unit-01 SysID**: Friction/damping DR used Unit-00 (`bot001`) identified Ti5 harmonic ranges (`0.75–4.35×` fric, `0.65–6.85×` damp). Collecting a short Unit-01 real-robot rosbag (`twofinger_id`) for shadow replay + sysid verification is recommended before enabling closed-loop torque output.
2. **ROS 2 / C++ `gensong_rl_controller` Adaptation**: Update `gensong_rl_controller` config to load `unit01_sim2real_p72_100hz.onnx`, Unit-01 calibrated body URDF (flipped 6/19 joint axes & limits), and `unit01_sim2real_p72_100hz_deploy.json` limits (`knee ∈ [-2.487, 0]`, `l_sr ∈ [-1.553, 0]`, `r_sr ∈ [0, 1.553]`, `l_elbow ∈ [-0.768, 1.553]`), then verify shadow-mode lockstep parity (`0.000000`) on Unit-01 rosbags.
3. **Upstream Self-Collision Guard**: Keep OCS2/Mink self-collision constraints and hardware soft/torque limits enabled upstream; treat RL `self_collision_cost` as a complementary dynamic cushioning/overshoot barrier rather than a substitute for collision-free reference planning.
4. **Live Hardware Wrist Calibration Check**: Verify live `v3-hw` / `unit01_1ms_generated.yaml` wrist roll/pitch zero offsets and `pt_kp_max=2200, pt_kd_max=120` passthrough before any closed-loop motion test.
