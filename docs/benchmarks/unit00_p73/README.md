# Unit-00 P7.3 Benchmark Summary (Full-Workspace Parity + Two-Tier Carrying Payload DR)

- **Task ID:** `Mjlab-Tracking-Gensong-Unit00-Sim2Real-P73-100Hz` (`gensong_unit00_sim2real_p73_100hz`)
- **Warm-Start Source:** `logs/rsl_rl/gensong_unit00_sim2real_p72_100hz/2026-12-23_14-57-07_p72_self_collision_100hz/model_1000.pt`
- **Selected Pareto-Best Checkpoint:** `logs/rsl_rl/gensong_unit00_sim2real_p73_100hz/2026-12-24_21-29-55_p73_workspace_payload_100hz/model_1200.pt`
- **Exported ONNX:** `unit00_sim2real_p73_100hz.onnx` (`1,431,004 B`)
- **ONNX SHA-256:** `93fb7a24a7c8968199f9ea3bcd9a9898f794d3ec24645ac180fc01847cac2109`
- **Deploy Contract:** `unit00_sim2real_p73_100hz_deploy.json` (`unit00_sim2real_deploy_v1`, 100% drop-in `obs_dim=370` / `action_dim=19` ABI, zero C++ edits; leg `effort_limit_nm[:5]` aligned to real HAL PT `[300, 360, 240, 70, 70] Nm`, arms kept at rated continuous `[84, 84, 30, 50, 9.6, 9.6, 9.6] Nm`)
- **ONNX Verification:** 1,000-sample parity `max_abs_err_vs_pytorch = 1.013e-6`, `max_abs_err_vs_bridge = 1.431e-6` (`< 1e-5` PASS); ORT CPU 1-thread latency mean **`26.3 µs`**, P99 **`61.8 µs`**.

## Key Before/After Results (Native MuJoCo `NoSlip=1`, Deploy Guard ON, `op78`)

| Benchmark | P7.2-1000 (mm) | **P7.3-1200 (mm)** | Improvement / Gate Note |
|---|---:|---:|---|
| **W1** Tier 1 (`-250/+150/15°`, yaw±30°, SYSID) | 1.82 | **0.87** | **2.09× better** |
| **W2** Tier 2 (`-400/+200/25°`, yaw±30°, SYSID) | 2.95 | **1.25** | **2.36× better** |
| **W3a** Tier 3 Full (`-520/+250/30°`, yaw±30°, SYSID) | 4.70 | **1.83** | **2.57× better** (`W3a` leg z-score `9.4σ → 2.0σ`) |
| **W3b** Tier 3 Pure Squat (`-520/0/0°`, hip stop, SYSID) | 2.19 | **1.40** | **1.56× better** |
| **W4** Dynamic Squat (`0→-400→0`, fixed/mobile, HAL PT, SYSID) | 1.96 *(73.98 sim)* | **1.31** | **1.50× better** (`0` sat under HAL PT) |
| **W5** Low-Pick 6-DoF (`-380/+180/22°`, SYSID) | 2.28 | **1.59** | **1.43× better** |
| **W6** Mobile Squat-Cruise (`±0.35 m/s @ -250`, SYSID) | 1.47 | **0.93** | **1.58× better** |
| **L0** Official 181.5s `±40 mm` (`S1` / `SYSID`) | 0.53 / 0.77 | **0.76 / 0.81** | `SYSID` PASS (`≤0.90`, HOLD `0.66`); `S1` +0.11 over `0.65` gate |
| **L1** Mobile 20s 0 kg (`S1` / `SYSID`) | 1.28 / 2.45 | **2.09 / 3.55** | 2.3–3.8× vs WBC (`8.01`), misses tight `1.45/2.65` gate → Phase 3A trigger |
| **L2** `1.5 kg/side` (+5 cm, SYSID carry `≤0.7 rad/s`) | 2.06 | **1.09** | **1.89× better** (PASS) |
| **L3** `3.0 kg/side` (+5 cm, SYSID carry `≤0.7 rad/s`) | 3.29 *(MISS)* | **1.30** | **2.53× better** (PASS `≤3.0`) |
| **L4** Asymmetric `0 L / 2.5 R` (+5 cm, SYSID carry) | 1.90 | **1.15** | **1.65× better** (PASS `≤2.5`) |
| **L5** Eccentric `1.5 kg @ +12 cm` (SYSID carry) | 2.35 | **1.21** | **1.94× better** (PASS `≤3.0`) |
| **L6** Dynamic Pickup/Release `0→2→0 kg` in 0.2s (SYSID) | 1.77 (pk 3.4) | **1.02 (pk 1.6)** | **1.74× better** (PASS, up `1.34` / rel `1.40 mm`) |
| **L7** Deep Squat `-350/+150/20°` + `2.0 kg/side` (SYSID) | 1.44 | **0.93** | **1.55× better** (PASS `≤3.0`) |
| **L8** Torso `8.0 kg` + Mobile 20s Braking (SYSID) | 2.50 | **3.67** | Only `+0.12 mm` over `L1_SYSID`; misses `≤3.0` due to fast `mobile_20s` |
| **30 kg Heavy-Carry Posture (c)** Vertical-Hang (`Δz=0 / -350 / -520`, SYSID) | 0.46 / 1.58 / 1.95 | **0.33 / 0.32 / 0.44** | **4.43× better @ `-520 mm`**, `60.3%` HAL knee, ZMP `+214 mm` |
| **30 kg Heavy-Carry Posture (d)** Forearm-Braced (`Δz=0 / -350 / -520`, SYSID) | 1.25 / 2.79 / 3.01 | **0.48 / 0.70 / 0.98** | **3.07× better @ `-520 mm`**, `60.4%` HAL knee, ZMP `+214 mm` |
| **Training Spurious Self-Collision Rate** | 93.9% (`-0.658`) | **0.44% (`-0.00004`)** | **>16,000× reduction**; **`0.00%`** SC across all 37 eval runs |

## Phase 3 / Phase 4 Notes
- **Phase 3A:** Upgrade to `v2` ABI with a 16–32 step history / RMA latent adapter if simultaneous zero-load fast `mobile_20s` (`≤1.45/2.65 mm`) and `0–30 kg` carrying are needed in one policy.
- **Phase 4 (Clamping Force — Not Trained Yet):** Support a **variable, continuously commandable target clamping wrench/force range** (not hardcoded to `10 N/Nm`) expressed in the **bare-flange zero-offset base frame** with a **configurable TCP offset**.
