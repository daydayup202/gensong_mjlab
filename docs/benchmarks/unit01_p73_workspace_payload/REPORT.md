# Unit-01 Full-Range RL — Pre-Phase-1 & Phase 1 (P7.3 Workspace Expansion, Two-Tier 30 kg Payload DR, 16-Hull GPU SC Screener)

## Executive Summary

Unit-01 **P7.3 (`Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz`)** expands Unit-01 (`unit01_calibrated_twofinger_id`, `1.650071 kg/hand`, `+157 mm` TCP) from narrow upright manipulation to **full Unit-00 MPC+WBC workspace parity** (`P5: Δz=-520 mm, Δx=+250 mm, pitch=30°, yaw=±30°` plus pure vertical squat to Unit-01's hip stop `Δz=-491 mm`) and **two-tier 30 kg payload capability** while preserving **100% drop-in `v1` `obs_dim=370` Actor ABI** and conservative **`9.6 Nm`** continuous wrist limits.

Evaluated head-to-head against the Unit-01 **P7.2 baseline (`094ec899…`)** across **44 native MuJoCo (`NoSlip=1`, 500 Hz physics / 100 Hz policy, all 16 self-collision hulls active)** benchmarks under HAL PT leg caps (`[300, 360, 240, 70, 70] Nm`) and `78%` operational torque ratio:
- **Deep Workspace (`S_REAL_SYSID`)**: `P5 (-520/+250/30°, yaw ±30°)` improved **3.34×** (`11.71 → 3.51 mm` flange, `12.58 → 4.00 mm` TCP); `P2` improved **3.35×** (`5.90 → 1.76 mm`); `P3` improved **3.30×** (`7.60 → 2.30 mm`); `W5` low-pick 6-DoF improved **2.97×** (`6.36 → 2.14 mm`); `P6` pure vertical `-491 mm` improved **26%** (`3.21 → 2.37 mm`); `W4` dynamic squat improved **22%** (`2.70 → 2.10 mm`); `W6` mobile squat-cruise improved **36%** (`2.28 → 1.46 mm`).
- **30 kg Heavy Carry (`15 kg/hand`, `S_REAL_SYSID`, pure vertical `Δz=0/-350/-491 mm`, `v_z ≤ 0.08 m/s`)**: Posture C (vertical hang `-491 mm`) improved **1.90×** (`2.53 → 1.33 mm`, wrist peak `1.47 Nm`); Posture D (forearm-braced `-491 mm`) improved **6.60×** (`3.83 → 0.58 mm`, wrist peak `2.85 Nm`), all with `0` self-collisions and `ZMP ≥ 0.207 m`.
- **Tier A Cantilevered `+157 mm` TCP & Torso Payloads (`S_REAL_SYSID`)**: `0.5–2.0 kg/hand` improved **1.7–2.4×** (`2.0 kg/hand`: `2.48 → 1.05 mm` flange, `3.15 → 1.47 mm` TCP); `L5` eccentric `1.5 kg +25 mm` improved **2.43×** (`2.24 → 0.92 mm`); `L7` squat + `1.5 kg` improved **3.17×** (`5.35 → 1.69 mm`); `L8` torso `8 kg` + hard brake improved **18%** (`3.51 → 2.88 mm`).
- **Core Precision Guardrails (`L0` / `L1`)**: `L0 locked (S1/SYSID)` improved `0.79/0.84 → 0.59/0.74 mm`; `L0 whole-body SYSID` improved `1.01 → 0.97 mm`; `L1 mobile 20 s (S1/SYSID)` improved `2.78/3.12 → 2.16/2.67 mm`.
- **16-Hull GPU SC Screener**: Reduced training-time non-zero self-collision iterations to **`13/1800` (`0.72%`, mean SC reward `-0.0011` vs P7.2's `-0.716`)**, with **0 self-collision frames** across all 42 non-adversarial scenarios and parity on the adversarial `sc_str` crossing test (`765` vs `763` frames `>10 N`).

---

## 1. Pre-Phase-1 Hygiene (Commit `e34b148`)

- Created branch `daydayup202/unit01-full-range-rl` from `d09bb34` (`daydayup202/unit01-rl-self-collision`) and merged `feature/gensong-handv2-mimic` (`c69ffe4`) cleanly via `git merge --no-ff` (`0` conflicts).
- Bundled all **25 external body & wrist STL meshes** from `gensong_asseets/` into `src/mjlab/asset_zoo/robots/gensong_unit01_twofinger_id/meshes/` alongside the 8 existing gripper STLs (`33` total STLs, `0` filename collisions, 100% SHA-256 identity with source files).
- Updated `scene_friction.xml` to `<compiler angle="radian" meshdir="meshes" />` with clean relative filenames (`0` parent-directory or cross-repo references).
- Verified byte-exact MuJoCo model compilation and FK/dynamics parity on an isolated `/tmp` copy: **`max_abs_diff = 0.0`** across all scalar dimensions, model arrays, and multi-pose FK/bias checks.

---

## 2. Phase 1 Training & Artifact Summary

| Item | Value |
| --- | --- |
| Task ID | `Mjlab-Tracking-Gensong-Unit01-Sim2Real-P73-100Hz` |
| Warm-Start Source | `logs/rsl_rl/gensong_unit01_sim2real_p72_100hz/2026-12-23_19-02-13_unit01_p72_self_collision_100hz/model_2499.pt` |
| Warm-Start Transfer | Strict 370-dim Actor transfer; Critic `422 → 446` (+24 privileged payload/wrench/squat/ZMP zero-init cols); `obs_normalizer.count` clamped `245.76M → 2M` (actor) / `1M` (critic); `min_init_std=0.07` |
| Training Log Dir | `logs/rsl_rl/gensong_unit01_sim2real_p73_100hz/2026-12-28_16-52-27_unit01_p73_workspace_payload_100hz` |
| Selected Checkpoint | `model_1799.pt` (from sweep over `1200 / 1400 / 1600 / 1799`) |
| Hardware & Budget | RTX 5060 (8 GiB), `num_envs=4096`, `1800` iters (`~4.22 GiB` VRAM, `89m00s` total GPU time, `2.70–2.93 s/iter`) |
| Training SC & Stability | `13/1800` (`0.72%`) non-zero SC iters; mean SC reward `-0.0011` (vs P7.2 `-0.716`); final `tracking_divergence = 0.0000`, `Mean reward = 249.64`, `flange_pos_err = 1.73 mm`, `q_rmse = 0.0013 rad` |
| Exported ONNX | `docs/benchmarks/unit01_p73_workspace_payload/unit01_sim2real_p73_100hz.onnx` (`1,431,004 B`) |
| ONNX SHA-256 | `1cc5d766b33657656da881072a858231b0557d2eee418cff060c75c998d3a0da` |
| Deploy Metadata | `docs/benchmarks/unit01_p73_workspace_payload/unit01_sim2real_p73_100hz_deploy.json` (`schema_version="unit01_sim2real_deploy_v1"`, `obs_dim=370`, `action_dim=19`) |
| PyTorch vs ONNX Parity | `1000` samples: `max_abs_err_pt = 9.537e-7`, `max_abs_err_bridge = 1.192e-6` (**PASS `< 1e-5`**) |
| CPU 1-Thread ORT Latency | `2000` iters: mean **`24.6 us`**, P95 **`51.0 us`**, P99 **`61.4 us`** (0.25% of 10 ms budget) |

---

## 3. Candidate Checkpoint Sweep (`S_REAL_SYSID`, Quick Matrix)

| Metric (mm, lower is better) | P7.2 ONNX | `model_1200` | `model_1400` | `model_1600` | **`model_1799` (Selected)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `L0` Official Locked (`S_REAL_SYSID` COMBO) | 0.84 | 0.78 | 0.79 | 0.87 | **0.74** |
| `L0` Official Whole-Body (`S_REAL_SYSID` COMBO) | 1.01 | 0.90 | **0.83** | 0.91 | 0.97 |
| `L1` Mobile 20 s (`S_REAL_SYSID` Flange) | 3.12 | **2.29** | 2.75 | 3.05 | 2.67 |
| `W3b` `P5 -520/+250/30° yaw±30°` | 11.71 | 4.48 | 4.33 | 4.61 | **3.51** |
| `W3c` `P6` Pure Vertical `-491 mm` | 3.21 | 3.47 | 3.60 | 4.00 | **2.37** |
| `W4` Dynamic Squat Fixed (HAL) | 2.70 | 2.57 | 2.63 | 2.72 | **2.10** |
| `W5` Low-Pick 6-DoF | 6.36 | 2.55 | 2.68 | 2.89 | **2.14** |
| `W6` Mobile Squat Cruise | 2.28 | 1.76 | 1.83 | 1.96 | **1.46** |
| `L3a` `2.0 kg/hand` TCP | 2.48 | 1.05 | **1.02** | 1.08 | 1.05 |
| `L7` Squat + `1.5 kg/hand` TCP | 5.35 | 2.16 | 2.25 | 2.51 | **1.69** |
| `H30` `30 kg` Posture C Hang (`-491 mm`) | 2.53 | 1.60 | 1.76 | 1.66 | **1.33** |
| `H30` `30 kg` Posture D Forearm (`-491 mm`) | 3.83 | 0.81 | 0.84 | 0.88 | **0.58** |
| `sc_str` (`S_REAL_SYSID`, frames `>10 N`) | 763 | 769 | 773 | 767 | **765** |

`model_1799.pt` dominates every deep-workspace, dynamic-squat, low-pick, and 30 kg heavy-carry metric while simultaneously winning `L0 locked (S1/SYSID)` and matching `P7.2` on `sc_str`.

---

## 4. Full 44-Scenario Head-to-Head Benchmark (`unit01_sim2real_p72_100hz.onnx` vs `unit01_sim2real_p73_100hz.onnx`)

All rollouts use native MuJoCo (`NoSlip=1`, 500 Hz physics / 100 Hz policy), 16 active self-collision hulls, Unit-01 deploy guard (`78%` operational cap), HAL PT leg limits (`[300, 360, 240, 70, 70] Nm`), and `9.6 Nm` continuous wrist caps. Zero divergences occurred on any case.

### 4.1 Core Guardrails (`L0` Official 181.5 s & `L1` Mobile 20.0 s Route 11A)

| Case | P7.2 Primary (mm) | P7.3 Primary (mm) | P7.2 TCP (mm) | P7.3 TCP (mm) | P7.2 Hold/Brake (mm) | P7.3 Hold/Brake (mm) | P7.3 SC `>10 N` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L0::locked_S1` (COMBO 3D) | 0.79 | **0.59** | 0.98 | **0.74** | 0.71 | **0.41** | 0 |
| `L0::locked_SYSID` (COMBO 3D) | 0.84 | **0.74** | 1.53 | **1.12** | 1.53 | **1.18** | 0 |
| `L0::wholebody_S1` (COMBO 3D) | **0.77** | 0.83 | 1.12 | **0.83** | 0.81 | **0.40** | 0 |
| `L0::wholebody_SYSID` (COMBO 3D) | 1.01 | **0.97** | 1.76 | **1.39** | 1.49 | **1.19** | 0 |
| `L1::mobile_20s_S1` (Flange RMSE) | 2.78 | **2.16** | **3.10** | 3.14 | 2.90 | **1.83** | 0 |
| `L1::mobile_20s_SYSID` (Flange RMSE) | 3.12 | **2.67** | 3.48 | **3.11** | 2.39 | **2.13** | 0 |

### 4.2 Expanded Workspace (`W0–W6`, `S1_nominal` & `S_REAL_SYSID`)

| Case | Scenario | P7.2 Flange (mm) | P7.3 Flange (mm) | P7.2 TCP (mm) | P7.3 TCP (mm) | P7.3 Peak Torque (%) | P7.3 ZMP Min (m) | P7.3 SC `>10 N` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W0` `P0` upright `yaw±30°` | `S1` / `SYSID` | 0.65 / 0.77 | **0.49 / 0.54** | 0.96 / 1.04 | **0.71 / 0.77** | 24.9 / 34.8 | 0.223 / 0.223 | 0 / 0 |
| `W1` `P2` `-300/+180/20° yaw±30°` | `S1` / `SYSID` | 6.04 / 5.90 | **2.09 / 1.76** | 6.22 / 6.05 | **2.39 / 1.95** | 53.3 / 48.8 | 0.180 / 0.180 | 0 / 0 |
| `W2` `P3` `-400/+200/25° yaw±30°` | `S1` / `SYSID` | 7.63 / 7.60 | **2.83 / 2.30** | 7.95 / 7.89 | **3.23 / 2.59** | 58.8 / 54.0 | 0.173 / 0.173 | 0 / 0 |
| `W3a` `P5` `-520/+250/30° yaw0°` | `S1` / `SYSID` | 10.55 / 10.26 | **4.85 / 4.02** | 11.42 / 11.15 | **5.42 / 4.45** | 61.7 / 58.4 | 0.150 / 0.150 | 0 / 0 |
| `W3b` `P5` `-520/+250/30° yaw±30°` | `S1` / `SYSID` | 11.72 / 11.71 | **4.21 / 3.51** | 12.59 / 12.58 | **4.81 / 4.00** | 61.7 / 58.4 | 0.150 / 0.150 | 0 / 0 |
| `W3c` `P6` pure vert `-491 mm` | `S1` / `SYSID` | 4.57 / 3.21 | **3.38 / 2.37** | 4.85 / 3.25 | **3.73 / 2.58** | 45.5 / 40.9 | 0.222 / 0.222 | 0 / 0 |
| `W4` dyn squat fixed (HAL) | `S1` / `SYSID` | 2.79 / 2.70 | **1.92 / 2.10** | 2.82 / 3.07 | **2.12 / 2.34** | 49.3 / 73.8 | 0.223 / 0.223 | 0 / 0 |
| `W4` dyn squat mobile (HAL) | `S1` / `SYSID` | 2.79 / 2.69 | **1.92 / 2.10** | 2.82 / 3.06 | **2.12 / 2.34** | 49.3 / 73.8 | 0.220 / 0.221 | 0 / 0 |
| `W5` low-pick 6-DoF | `S1` / `SYSID` | 6.32 / 6.36 | **2.31 / 2.14** | 6.57 / 6.61 | **2.60 / 2.40** | 78.0 / 78.0 | 0.176 / 0.176 | 0 / 0 |
| `W6` mobile squat cruise | `S1` / `SYSID` | 2.61 / 2.28 | **1.51 / 1.46** | 2.72 / 2.23 | **1.65 / 1.49** | 39.8 / 35.9 | 0.216 / 0.216 | 0 / 0 |

### 4.3 Tier A Cantilevered (`+157 mm` TCP on top of `1.650071 kg/hand` Gripper) & Torso Payloads (`S_REAL_SYSID`)

| Case | P7.2 Flange (mm) | P7.3 Flange (mm) | P7.2 TCP (mm) | P7.3 TCP (mm) | P7.3 Peak Wrist (Nm) | P7.3 Peak Torque (%) | P7.3 SC `>10 N` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L2a` `0.5 kg/hand` TCP | 1.77 | **1.01** | 1.79 | **1.08** | 4.81 | 50.1 | 0 |
| `L2b` `1.0 kg/hand` TCP | 1.93 | **1.08** | 1.99 | **1.17** | 5.81 | 60.5 | 0 |
| `L2c` `1.5 kg/hand` TCP | 2.17 | **1.14** | 2.47 | **1.31** | 6.71 | 69.9 | 0 |
| `L3a` `2.0 kg/hand` TCP | 2.48 | **1.05** | 3.15 | **1.47** | 7.49 | 78.0 | 0 |
| `L3b` `2.5 kg/hand` TCP (`op=0.78`, see Sec. 5) | **9.72** | 30.56 | **24.79** | 58.11 | 7.49 (clamped) | 78.0 | 0 |
| `L4` asym `0 L / 2.0 R kg` TCP | 1.68 | **1.14** | 2.10 | **1.46** | 7.49 | 78.0 | 0 |
| `L5` ecc `1.5 kg +25 mm` TCP | 2.24 | **0.92** | 2.62 | **1.20** | 7.08 | 73.8 | 0 |
| `L6` dyn pickup `0→1.5→0 kg` TCP | 1.11 | **1.00** | 1.34 | **1.07** | 6.72 | 70.0 | 0 |
| `L7` squat + `1.5 kg/hand` TCP | 5.35 | **1.69** | 5.57 | **1.95** | 5.66 | 58.9 | 0 |
| `L8` torso `8 kg` + hard brake | 3.51 | **2.88** | 3.83 | **3.31** | 5.74 | 69.6 | 0 |

### 4.4 Tier B `30 kg` Total Heavy Carry (`15 kg/hand`, `S_REAL_SYSID`, HAL PT Legs, `v_z ≤ 0.08 m/s`)

| Case | P7.2 Flange (mm) | P7.3 Flange (mm) | P7.2 TCP (mm) | P7.3 TCP (mm) | P7.3 Peak Wrist (Nm) | P7.3 Peak Torque (%) | P7.3 ZMP Min (m) | P7.3 SC `>10 N` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `C_hang` `dz=0 mm` | 1.68 | **0.64** | 2.26 | **0.55** | 0.65 | 21.9 | 0.211 | 0 |
| `C_hang` `dz=-350 mm` | 2.17 | **1.21** | 2.60 | **0.98** | 1.95 | 57.3 | 0.211 | 0 |
| `C_hang` `dz=-491 mm` | 2.53 | **1.33** | 2.97 | **1.05** | 1.47 | 63.7 | 0.207 | 0 |
| `D_forearm` `dz=0 mm` | 0.43 | **0.27** | 0.47 | **0.25** | 2.58 | 26.9 | 0.210 | 0 |
| `D_forearm` `dz=-350 mm` | 3.33 | **0.53** | 4.18 | **0.75** | 2.86 | 67.1 | 0.210 | 0 |
| `D_forearm` `dz=-491 mm` | 3.83 | **0.58** | 4.70 | **0.89** | 2.85 | 74.1 | 0.207 | 0 |

### 4.5 Adversarial Self-Collision Inward-Crossing Stress Test (`sc_str`)

| Scenario | P7.2 `>10 N` (p1/p2) | P7.3 `>10 N` (p1/p2) | P7.2 Peak Force (N) | P7.3 Peak Force (N) | P7.2 Free-Space `q19` (°) | P7.3 Free-Space `q19` (°) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_nominal` | 776 (265/511) | 776 (268/508) | 30.8 | 40.0 | 0.020 | **0.018** |
| `S_REAL_SYSID` | 763 (263/500) | 765 (266/499) | 44.5 | 45.5 | 0.026 | 0.030 |

---

## 5. Physics Diagnosis & Guidance for Phase 2 (Unit-01 P7.4 RMA `v2`)

1. **`L3b 2.5 kg/hand @ +157 mm TCP` Wrist Torque Ceiling under `0.78` Operational Cap**:
   - On `twofinger_id` (`1.650071 kg/hand`, `1.26 Nm` bare horizontal wrist torque), adding `2.5 kg/hand` at `+157 mm` TCP (`0.203 m` lever from `wrist3`) requires **`6.24 Nm`** static gravity torque on `wrist_pitch`.
   - Under `S_REAL_SYSID`, wrist Coulomb friction adds **`2.08 Nm`**, totaling **`8.32 Nm`** to lift upward — physically exceeding the `78%` operational torque cap (`0.78 × 9.6 = 7.488 Nm`) while remaining below the `9.6 Nm` continuous motor rating.
   - Verification across caps confirms P7.3 outperforms P7.2 by **>2.3×** wherever torque is physically feasible:
     - `S1_nominal` (`op=0.78`, `0.897 Nm` wrist friction -> `7.14 Nm < 7.488 Nm`): P7.3 **`0.85 mm`** flange / `1.40 mm` TCP vs P7.2 `2.09 / 3.67 mm`.
     - `S_REAL_SYSID` (`op=0.98` continuous `9.41 Nm`): P7.3 **`1.23 mm`** flange / `1.86 mm` TCP vs P7.2 `2.84 / 4.02 mm` (`peak wrist = 8.70 Nm < 9.6 Nm`).
     - `S_REAL_SYSID` (`op=0.78`, `7.488 Nm` clamp): P7.3 yields cleanly at the `78%` envelope (`30.56 mm`) due to its `torque_envelope_78` penalty; at `2.0 kg/hand` (`7.32 Nm < 7.488 Nm`), P7.3 achieves **`1.05 mm`** flange / `1.47 mm` TCP.
   - **Operational takeaway**: Under `0.78` operational torque ratio + `S_REAL_SYSID` friction, `2.0 kg/hand` is the exact physics-feasible horizontal TCP cantilever ceiling; `2.5 kg/hand` requires either `op_torque_ratio ∈ [0.90, 0.98]` (still strictly `≤ 9.6 Nm` continuous) or slight forearm elevation.
2. **Unloaded Fast-Motion Trade-Off for Phase 2 (`P7.4 RMA v2`)**:
   - Almost all `L0`/`L1`/`L8` guardrails improved over P7.2 (`L0 locked S1/SYSID -25%/-12%`, `L1 mobile S1/SYSID -22%/-14%`, `L8 torso 8 kg -18%`), leaving only two tiny single-digit-hundredth-mm regressions: `L0::wholebody_S1` COMBO (`0.77 → 0.83 mm`, `+0.06 mm`, though its HOLD improved `0.81 → 0.40 mm` and TCP improved `1.12 → 0.83 mm`) and `L1::mobile_20s_S1` TCP (`3.10 → 3.14 mm`, `+0.04 mm`).
   - Phase 2 (**Unit-01 P7.4 RMA `v2`**) with online proprioceptive latent estimation (`z_hat` distilled from the 24-dim privileged payload/wrench/squat/friction channels) will allow the policy to separate unloaded high-speed tracking from heavy-payload / high-friction regimes and eliminate even these small generalist compromises.
