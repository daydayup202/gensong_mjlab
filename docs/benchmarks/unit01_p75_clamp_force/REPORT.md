# Unit-01 Full-Range RL — Phase 3b (`P7.5` Bare-Flange Variable Clamping-Force RL, `0–60 N/side`)

Independent bimanual variable clamping-force benchmark on a **self-contained bare-flange Unit-01 V3 model** (`0 kg` attached tool mass at `left_tool_flange` / `right_tool_flange`, stripping the `1.650071 kg/hand` `twofinger_id` gripper), with explicit configurable 6-DoF TCP offset transforms (`p_tcp_in_flange_L/R`, `R_tcp_in_flange_L/R`), 1:1 C++ `ClampForceController` ABI parity, and a three-way paired native MuJoCo (`NoSlip=1`) evaluation comparing:

- **Option A (`proprio_only`)**: zero new hardware — joint encoders (`q`, `dq`, previous `q_err`), variable `F_cmd`, estimated width, lift fraction, previous slewed virtual force, and previous clipped action (`62`-dim Actor).
- **Option B (`with_wrist_ft`)**: identical task, reward, seed, and budget, adding noisy 6-axis flange wrench observations (`0.75 N` / `0.05 Nm` Gaussian noise + `±0.5σ` initial bias + `0.015σ/tick` random-walk drift, transformed to the canonical TCP frame via `TCP.tcp_wrench`, `74`-dim Actor).
- **Open-Loop Jacobian Feedforward (`open_loop`)**: identical `GuardedClamp` IK reference, gravity feedforward, Jacobian inward virtual force, normal softening (`0.90`), approach damping (`1,500 Ns/m`), sag integral, and `78%` operating torque cap, with the RL residual policy disabled (`action = 0.0`, `bias = 0.0`) — providing the exact open-loop `20 N` (and full `0–60 N`) Jacobian feedforward baseline.

**Simulation candidate only.** Zero hardware/SSH contact, zero edits to `gsrobot_cerebellum`, and zero modifications to existing Unit-00 (`76cb6c79…`, Unit-00 P7.5) or Unit-01 (`P7.2 094ec899…`, `P7.3 1cc5d766…`, `P7.4 9bce79f0…`) assets or ONNX artifacts.

- Task ID: `Mjlab-ClampForce-Gensong-Unit01-100Hz` (`experiment_name="gensong_unit01_clamp_force_100hz"`)
- Self-Contained Bare-Flange Asset: `src/mjlab/asset_zoo/robots/gensong_unit01_twofinger_id/scene_bare_flange.xml` (reuses the 25 local body/wrist STLs in `meshes/`, zero `../` or `gensong_asseets/` references, verified byte-exact FK parity in isolated `/tmp`)
- Exported Artifacts (`docs/benchmarks/unit01_p75_clamp_force/`):
  - Option A: [unit01_clamp_force_proprio_only_100hz.onnx](unit01_clamp_force_proprio_only_100hz.onnx) · [unit01_clamp_force_proprio_only_100hz_deploy.json](unit01_clamp_force_proprio_only_100hz_deploy.json)
  - Option B: [unit01_clamp_force_with_wrist_ft_100hz.onnx](unit01_clamp_force_with_wrist_ft_100hz.onnx) · [unit01_clamp_force_with_wrist_ft_100hz_deploy.json](unit01_clamp_force_with_wrist_ft_100hz_deploy.json)
  - C++ Reference Bank: [unit01_clamp_force_reference.json](unit01_clamp_force_reference.json) (67 width rows, `0.235–0.565 m` at `5 mm` spacing)
  - Analysis Data: [envelope.json](envelope.json) · [summary.json](summary.json) · [summary.csv](summary.csv)

---

## 1. Unit-01 Kinematics, Static Torque Envelope & Ti5 Friction Deadband

Unit-01 differs from Unit-00 in 6/19 flipped joint axes (`knee ∈ [-2.4871, 0]`, `l/r_sr`, `l/r_sy`, `l_elbow`), zero-pose flange height (`1.128 m` vs `1.043 m`), and tool-flange roll mounting (`L = Rx(-90°)` `quat=[0.7071,-0.7071,0,0]`, `R = Rx(+90°)` `quat=[0.7071,+0.7071,0,0]` wxyz). Consequently, Unit-01's horizontal clamping axis is governed by `wrist_yaw_joint` (`0.109 m` behind the flange) rather than `wrist_pitch_joint` (`0.046 m`), while vertical payload torque acts through the shorter `0.046 m` `wrist_pitch_joint` lever arm:

| TCP Extension | Supported (0 kg) | 0.5 kg | 2.0 kg | 4.0 kg | 6.0 kg | Command Ceiling | Governing Joint (`78% × 9.6 = 7.488 Nm`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `0 cm` (bare flange) | **68.46 N** | 68.46 N | 68.47 N | 68.48 N | 68.50 N | **60.00 N** | `right_wrist_yaw_joint` |
| `+5 cm` (paddle) | 47.01 N | 47.01 N | 47.02 N | 47.03 N | 47.05 N | **47.01 N** | `right_wrist_yaw_joint` |
| `+10 cm` (fixture) | 35.76 N | 35.76 N | 35.77 N | 35.78 N | 35.80 N | **35.76 N** | `right_wrist_yaw_joint` |
| `+15 cm` | 28.86 N | 28.87 N | 28.88 N | 28.89 N | 28.90 N | **28.86 N** | `right_wrist_yaw_joint` |

- **Bare-Flange `60 N/side` Feasibility**: Stripping the `1.650071 kg/hand` `twofinger_id` gripper raises Unit-01's static side-clamp ceiling to **`68.46 N/side`** across the entire 67-width (`0.235–0.565 m`) × `{0, 40} mm` lift workspace, leaving `+8.46 N/side` static margin above `60 N/side` under conservative `9.6 Nm` continuous (`7.488 Nm` operational) wrist caps.
- **Ti5 Harmonic-Drive Breakaway Friction Deadband (`min_i friction_i / |J_in,i|`)**: **`6.05–6.67 N`** (`S1_nominal`, mean `6.18 N`) vs **`13.62–13.63 N`** (`S_REAL_SYSID`), explaining why open-loop Jacobian feedforward and proprioception-only control exhibit strong negative bias in the `10–20 N` band under `S_REAL_SYSID`.
- **Multi-Posture Squat Static Envelope (`0 cm` bare flange, `w = 0.40 m`, HAL PT legs `[300, 360, 240, 70, 70] Nm`)**:

| Posture | Target `(Δz, Δx, pitch)` | Flange Center `(x, z)` (m) | Max Static Clamp (N/side) | Static Leg Peak (% HAL) | CoM `x` (m) | ZMP Margin (m) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `P0_upright` | `(0 mm, 0 mm, 0°)` | `(0.480, 1.128)` | **68.46** | 5.2% | 0.031 | 0.235 |
| `P2_300_180_20` | `(-300 mm, +180 mm, 20°)` | `(0.640, 0.735)` | **71.48** | 47.8% | 0.073 | 0.193 |
| `P3_400_200_25` | `(-400 mm, +200 mm, 25°)` | `(0.650, 0.613)` | **73.07** | 52.7% | 0.079 | 0.187 |
| `P5_520_250_30` | `(-520 mm, +250 mm, 30°)` | `(0.687, 0.472)` | **75.03** | 55.0% | 0.095 | 0.171 |
| `P6_vert_491` | `(-491 mm, 0 mm, 0°)` | `(0.481, 0.640)` | **68.45** | 40.0% | 0.011 | 0.236 |

---

## 2. GPU Training & ONNX Export Verification

Both policies were trained on the local **NVIDIA GeForce RTX 5060 (8 GiB)** with identical seed (`75`), `num_envs=2048`, `400` PPO iterations (`26.21M` steps), `(128, 64)` ELU Actor (unnormalized obs matching C++ `ClampForceController`), `(128, 64)` privileged Critic, `entropy_coef=0.001`, and endpoint-enriched `S1_nominal ↔ S_REAL_SYSID` friction/damping DR:

| Variant | Log Dir (`logs/rsl_rl/gensong_unit01_clamp_force_100hz/`) | Wall-Clock | Peak VRAM (Alloc / Resv) | Final Reward (iter 399) | Ep Len / SC |
| --- | --- | ---: | ---: | ---: | ---: |
| **Option A (`proprio_only`, 62-dim)** | `proprio_only/` | `512.5 s` (`8.5 min`) | `0.132 / 0.186 GiB` | `5.55` (`force=1.691`) | `325.0 / 0.000` |
| **Option B (`with_wrist_ft`, 74-dim)** | `with_wrist_ft/` | `522.5 s` (`8.7 min`) | `0.148 / 0.215 GiB` | `5.74` (`force=1.765`) | `325.0 / 0.000` |

### ONNX Parity & 1-Thread CPU ORT Latency (`1,000` Random + Swept Samples)

| Variant | Input / Output | Size | Max `\|PyTorch − ORT\|` | 1T CPU ORT Mean / P50 / P95 / P99 | SHA-256 (prefix) |
| --- | --- | ---: | ---: | --- | --- |
| `proprio_only` (A) | `[1, 62]` → `[1, 1]` fp32 | `66,218 B` | **`4.77e-7`** (`< 1e-5`) | `3.99 / 3.90 / 4.22 / 6.37 µs` | `511957be3e6ffd61` |
| `with_wrist_ft` (B) | `[1, 74]` → `[1, 1]` fp32 | `72,362 B` | **`1.43e-6`** (`< 1e-5`) | `4.03 / 3.90 / 4.80 / 6.52 µs` | `5825f9225a4d2bed` |

- Full SHA-256 (`proprio_only`): `511957be3e6ffd61ead19bec17726dd749df7d742eda2ed8e0aad15b49cad17b`
- Full SHA-256 (`with_wrist_ft`): `5825f9225a4d2bedc645597fc0da5e7f5e75aaf759eea0c201e897609e2f5860`
- Both deploy JSONs and `unit01_clamp_force_reference.json` match the exact schema, field labels, scaling (`obs[57] = F_cmd / 60`, wrist divide-by `[30,30,30,3,3,3]`), and guard constants verified by C++ `ClampForceController::validateContract()` (`ad3a696`).

---

## 3. Paired Native MuJoCo (`NoSlip=1`) Evaluation (`1,866 × 3 = 5,598` Episodes)

All rollouts use native CPU MuJoCo (`dt = 0.002 s`, `NoSlip=1`, 8 active bare-flange self-collision hulls, mobile wheel dynamics, HAL PT leg caps, and `78%` hard torque cap). Full-episode `RMSE` includes the mandatory `24 mm` pre-grasp approach transit (`~0.25 s` at `F = 0 N`); `Steady RMSE` measures settled tracking accuracy after contact.

### 3.1 Headline 3-Way Comparison (Option A vs Option B vs Open-Loop Jacobian FF)

| Slice | Episodes | OL RMSE (N) | A RMSE (N) | B RMSE (N) | OL Steady RMSE (N) | A Steady RMSE (N) | B Steady RMSE (N) | OL / A / B Bias (N) | OL / A / B Drop (%) | OL / A / B SC (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| **All paired** | 1,866 | 13.84 | 13.36 | **12.30** | 10.13 | 9.76 | **7.65** | −4.61 / −4.49 / **−1.30** | 4.8 / 6.3 / 5.3 | 0.0 / 0.1 / 0.2 |
| **All Holds** | 1,056 | 12.67 | 11.91 | **11.21** | 6.43 | 4.80 | **1.79 (−72%)** | −3.18 / −2.58 / **+0.69** | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| `S1_nominal` Hold | 528 | 11.80 | 11.18 | **10.94** | 4.47 | 2.49 | **1.32 (−70%)** | −2.09 / −0.93 / **+0.53** | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| `S_REAL_SYSID` Hold | 528 | 13.48 | 12.60 | **11.47** | 7.92 | 6.31 | **2.17 (−73%)** | −4.27 / −4.23 / **+0.85** | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| Common Sweep (`0..35 N`) | 864 | 9.83 | 9.11 | **8.25** | 6.37 | 4.97 | **1.88 (−70%)** | −3.09 / −2.57 / **+1.00** | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| Dynamic Step (`0→15→40→10→0`) | 144 | 16.97 | 15.90 | **15.49** | 14.61 | 13.02 | **12.16** | −8.55 / −6.58 / **−5.25** | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| Dynamic Ramp (`0→15→40→10→0`) | 144 | 15.64 | 14.48 | **13.75** | 15.75 | 13.71 | **12.98** | −9.35 / −6.82 / **−5.69** | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| Rotated `+5 cm` TCP (`±0.1 rad`) | 72 | 10.36 | 9.86 | **9.43** | 5.04 | 3.69 | **1.72 (−66%)** | −2.56 / −1.37 / **+0.96** | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| Multi-Posture Squat (`P0–P6`) | 150 | 14.79 | 14.01 | **13.45** | 7.02 | 5.26 | **1.70 (−76%)** | −3.56 / −2.94 / **−0.84** | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| **Mobile Carry (`0.35 m/s`)** | 300 | 13.31 | 13.77 | **11.69** | 15.52 | 17.95 | **14.09** | −6.49 / −10.60 / **−5.06** | 29.7 / 39.0 / 33.0 | 0.0 / 0.7 / 1.0 |

### 3.2 Bare-Flange (`0 cm`) Variable Force Sweep & Ti5 Friction Deadband (`n = 24` objects/level)

| `F_cmd` | `S1_nominal` OL / A / B Steady RMSE (N) | `S_REAL_SYSID` OL / A / B Steady RMSE (N) | `S_REAL_SYSID` OL / A / B Bias (N) | Physical Regime / Takeaway |
| ---: | ---: | ---: | ---: | --- |
| `0 N` | **0.00 / 0.00 / 0.00** | **0.00 / 0.00 / 0.00** | +0.00 / +0.00 / +0.00 | Clean release (`0.00 N` residual in every episode) |
| `5 N` | 4.76 / 4.07 / **1.70** | 5.76 / 4.28 / **3.68** | −1.65 / −3.22 / **−1.28** | Sub-deadband fragile touch |
| `10 N` | 7.58 / 5.65 / **1.11** | 9.28 / 8.36 / **2.26** | −5.12 / −6.73 / **+0.64** | Inside `13.6 N` Ti5 deadband; B cuts error **−76% vs OL / −73% vs A** |
| `15 N` | 7.04 / 2.74 / **0.94** | 13.05 / 10.84 / **1.32** | −8.51 / −8.20 / **+0.61** | Deadband edge; B cuts error **−90% vs OL / −88% vs A** |
| **`20 N`** | 5.12 / 2.59 / **0.86** | **15.11** / 12.90 / **1.21** | −9.69 / −9.21 / **+0.38** | **Open-Loop 20 N baseline collapses (`15.11 N`); B hits `1.21 N` (−92%)** |
| `35 N` | 5.15 / 2.49 / **0.77** | 8.59 / 5.21 / **1.24** | −4.50 / −3.85 / **−0.38** | Above deadband; A cuts OL −39%, B cuts OL −86% |
| `40 N` | 5.19 / 2.47 / **0.91** | 8.59 / 5.19 / **1.42** | −4.53 / −3.82 / **−0.58** | Firm clamp |
| `50 N` | 5.20 / 2.38 / **1.25** | 8.64 / 5.24 / **1.32** | −4.65 / −3.87 / **−1.10** | Heavy rigid clamp |
| `60 N` | 5.24 / 2.33 / **1.57** | 8.69 / 5.30 / **1.77** | −4.96 / −3.96 / **−1.60** | Upper bare-flange cap (`78%` wrist cap respected) |

### 3.3 Zero-Shot Configurable TCP Offset Generalization (`0 / +5 / +10 cm` & Rotated `+5 cm`)

Both RL policies are trained **exclusively** on bare flange (`0 cm`, identity TCP). At evaluation/deploy, `GuardedClamp` recomputes IK/Jacobians for the configured `TCP` and maps flange F/T readings into the TCP frame via `TCP.tcp_wrench`:

| TCP Configuration | Max Cmd Tested | `S1_nominal` OL / A / B Steady RMSE (N) | `S_REAL_SYSID` OL / A / B Steady RMSE (N) | Peak Wrist `τ%` (B) | Self-Collision |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0 cm` (bare flange, `n=432`) | `60 N` | 5.41 / 3.09 / **1.11** | 9.52 / 7.32 / **1.83** | 78.0% | **0.0%** |
| `+5 cm` (paddle, `n=336`) | `40 N` | 4.39 / 2.09 / **1.28** | 7.58 / 5.97 / **2.02** | 78.0% | **0.0%** |
| `+10 cm` (fixture, `n=288`) | `35 N` | 2.61 / 1.83 / **1.63** | 5.20 / 4.93 / **2.72** | 78.0% | **0.0%** |
| Rotated `+5 cm ±0.1 rad` (`n=72`) | `40 N` | 3.44 / 1.90 / **1.15** | 6.24 / 4.87 / **2.14** | 78.0% | **0.0%** |

### 3.4 Multi-Posture Torso Squat Grid (`P0` Upright through `P5` `-520/+250/30°` & `P6` `-491 mm`, `n = 150`)

Tested zero-shot (trained only at upright `P0`) across `F_cmd ∈ {0, 15, 20, 40, 60} N/side`, `w ∈ {0.30, 0.40, 0.50} m`, `S1_nominal` & `S_REAL_SYSID`:

| Posture | `S1` OL / A / B Steady RMSE (N) | `SYSID` OL / A / B Steady RMSE (N) | Leg RMSE Mean / Max (mrad, B) | Peak Leg `τ%` HAL (B) | Min ZMP Margin (m) | Self-Collision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `P0_upright` | 3.30 / 1.73 / **1.25** | 9.17 / 7.46 / **1.70** | `0.18 / 0.31` | 5.5% | `0.234` | **0.0%** |
| `P2_300_180_20` | 3.40 / 1.50 / **1.39** | 9.35 / 7.15 / **2.16** | `0.18 / 0.31` | 48.2% | `0.192` | **0.0%** |
| `P3_400_200_25` | 3.48 / 1.52 / **1.35** | 9.42 / 7.16 / **2.27** | `0.18 / 0.34` | 53.0% | `0.187` | **0.0%** |
| `P5_520_250_30` | 3.53 / 1.52 / **1.32** | 9.51 / 7.17 / **2.28** | `0.18 / 0.38` | 55.3% | `0.171` | **0.0%** |
| `P6_vert_491` | 3.27 / 1.68 / **1.20** | 9.16 / 7.42 / **1.63** | `0.17 / 0.30` | 40.3% | `0.236` | **0.0%** |

### 3.5 Mobile `0.35 m/s` Carry Breakdown (`n = 300`)

| Slice | Episodes | OL Success | A Success | B Success | OL / A / B Drop (%) | OL / A / B Steady RMSE (N) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **All Carry** | 300 | 56.7% | 54.7% | **63.3%** | 29.7 / 39.0 / 33.0 | 15.52 / 17.95 / **14.09** |
| `S1_nominal` Carry | 150 | 60.0% | 54.0% | **63.3%** | 32.7 / 44.0 / 36.0 | 14.74 / 18.17 / **14.84** |
| `S_REAL_SYSID` Carry | 150 | 53.3% | 55.3% | **63.3%** | 26.7 / 34.0 / 30.0 | 16.26 / 17.72 / **13.30** |
| `0.5 kg` | 144 | 86.8% | 84.7% | **95.1%** | 4.9 / 11.1 / **2.1** | 7.57 / 7.48 / **2.99** |
| `2.0 kg` | 108 | 40.7% | 37.0% | **47.2%** | 40.7 / 54.6 / 48.1 | 17.24 / 19.38 / **12.71** |
| `4.0 kg` | 36 | 2.8% | 5.6% | 5.6% | 72.2 / 83.3 / 88.9 | 16.54 / 26.47 / 22.37 |
| `6.0 kg` | 12 | 0.0% | 0.0% | 0.0% | 100.0 / 100.0 / 100.0 | 42.88 / 43.59 / 43.59 |
| Low friction `μ = 0.35` | 72 | 51.4% | 48.6% | **62.5%** | 36.1 / 45.8 / **30.6** | 15.16 / 16.51 / **11.21** |

---

## 4. Honest Limitations & Pre-Hardware Requirements

1. **Contact Overshoot & Zero-Margin Crush Exceedance**: Under the strict zero-margin crush indicator (`forces.max() > cap_N` when `F_cmd == cap_N`), episode-level crush exceedance on holds is `44.6%` (OL) / `62.0%` (A) / `80.2%` (B) (`16.5% / 17.7% / 33.6%` sample-level), and approach speed exceeds `0.08 m/s` on `14.9% / 19.9% / 27.0%` of hold episodes (`6.4% / 9.7% / 16.0%` on the `0..35 N` common sweep). Option B's aggressive integral compensation closes the Ti5 deadband dramatically (`1.83 N` vs `9.52 N` OL) at the cost of a small positive bias (`+0.5 to +1.2 N`) and transient impact spikes. Real hardware deployment MUST enforce (a) an external contact-detection pre-touch slowdown phase, (b) compliant elastomer/foam paddle pads to absorb impact impulses, and (c) an explicit command margin below fragile workpiece crush limits.
2. **Ti5 Harmonic-Drive Deadband Without Wrist F/T (`10–20 N`)**: Without 6-axis flange wrench sensors, Option A (`proprio_only`) cannot distinguish stiction-stalled joints from light contact inside Unit-01's `13.62 N` `S_REAL_SYSID` breakaway band (`8.36–12.90 N` steady RMSE at `10–20 N`, vs `1.21–2.26 N` for Option B). Above `35 N`, Option A reliably beats Open-Loop (`5.19–5.30 N` vs `8.59–8.69 N`). If accurate `< 25 N` force regulation is required on hardware, dual flange F/T sensors (Option B) are strongly recommended.
3. **Unit-01 Paddle Extension Ceiling vs Unit-00**: Because Unit-01's `±90°` rolled wrist places `wrist_yaw_joint` `109 mm` behind the flange (vs `46 mm` on Unit-00), static clamping capacity scales down faster with forward paddle extension (`68.5 N` at `0 cm`, `47.0 N` at `+5 cm`, `35.8 N` at `+10 cm`). Keep paddle standoff as compact as mechanically possible (`≤ 2–3 cm` pad stack) to retain the full `60 N/side` envelope.
4. **Heavy Mobile Carry (`2–6 kg`) & Post-Drop Self-Collision Interlock**: Spherical `24 mm` contact patches lack torsional friction and area support, causing pitching and tangential creep on `2–6 kg` mobile carry (`95.1%` success at `0.5 kg`, dropping to `47.2%` at `2.0 kg`, `5.6%` at `4.0 kg`, `0.0%` at `6.0 kg`). Moreover, the only non-zero self-collision events across all `5,598` episodes (`2/1,866` on A, `3/1,866` on B — all during narrow `0.25–0.265 m` mobile carry **after** `drop=1`) occurred when the empty hands continued closing inward after losing the box (`0.0%` SC across all `1,566` non-carry episodes and all non-dropped carries). Hardware deployment requires flat distributed-area high-friction paddles plus an independent drop/width-collapse release interlock.
5. **Hard Torque Guard**: Peak arm and wrist actuator torques never exceeded the `78.0%` operating cap across all `5,598` episodes (`peak_leg ≤ 55.3%` HAL at deep `P5` squat, `0.00 N` release residual across all `0 N` commands).

---

## 5. Reproduction

```bash
# 1. Static feasibility, Ti5 deadband & squat envelope
PYTHONPATH=. uv run python scripts/gensong_unit01_twofinger_id/p75_clamp_force/envelope.py

# 2. Paired GPU training (Option A + Option B, seed 75, 2048 envs, 400 iters)
PYTHONPATH=. uv run python scripts/gensong_unit01_twofinger_id/p75_clamp_force/train.py --variant both --envs 2048 --iterations 400 --seed 75

# 3. Export ONNX + C++ deploy JSONs + 67-row reference JSON (1,000-sample parity + 1T CPU latency)
PYTHONPATH=. uv run python scripts/gensong_unit01_twofinger_id/p75_clamp_force/export.py --variant both

# 4. Paired native MuJoCo NoSlip=1 evaluation (1,866 x 3 = 5,598 episodes) & aggregation
PYTHONPATH=. uv run python scripts/gensong_unit01_twofinger_id/p75_clamp_force/evaluate.py --variant all --workers 16
PYTHONPATH=. uv run python scripts/gensong_unit01_twofinger_id/p75_clamp_force/summarize.py

# 5. Unit tests & static checks
PYTHONPATH=. uv run pytest -q tests/test_unit01*.py
uv run ruff format --check src/mjlab/tasks/gensong_unit01_clamp_force scripts/gensong_unit01_twofinger_id/p75_clamp_force tests/test_unit01_clamp_force.py
uv run ruff check src/mjlab/tasks/gensong_unit01_clamp_force scripts/gensong_unit01_twofinger_id/p75_clamp_force tests/test_unit01_clamp_force.py
uv run ty check src/mjlab/tasks/gensong_unit01_clamp_force scripts/gensong_unit01_twofinger_id/p75_clamp_force tests/test_unit01_clamp_force.py
uv run pyright src/mjlab/tasks/gensong_unit01_clamp_force scripts/gensong_unit01_twofinger_id/p75_clamp_force tests/test_unit01_clamp_force.py
```
