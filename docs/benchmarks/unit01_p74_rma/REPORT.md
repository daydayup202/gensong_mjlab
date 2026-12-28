# Unit-01 P7.4 RMA at 100 Hz

**Offline simulation candidate for Phase 3a.** The Student improved the primary tracking metric over P7.3 in all 42 non-adversarial runs and over P7.2 in 41. All four models had zero self-contact frames and zero divergences in those runs. The two deliberate crossings still produced contact. The current C++ loader rejects Unit-01 identifiers. No hardware, SSH or live controller was involved.

| Acceptance measure (mm) | P7.2 | P7.3 | Student | Result |
|---|---:|---:|---:|---|
| L0 whole-body S1 COMBO | 0.773 | 0.827 | **0.609** | ≤ 0.77 |
| L1 S1 TCP | 3.096 | 3.142 | **1.620** | ≤ 3.10 |
| L1 S1 flange | 2.776 | 2.157 | **1.186** | Improved |
| L8 SYSID 8 kg torso flange | 3.514 | 2.877 | **1.695** | Improved |
| P5 SYSID −520/+250 mm, pitch 30°, yaw ±30° flange | 11.713 | 3.515 | **2.229** | Improved |
| P6 SYSID −491 mm vertical flange | 3.215 | 2.372 | **1.391** | Improved |
| 30 kg hang / brace at −491 mm flange | 2.529 / 3.833 | 1.328 / 0.584 | **0.866 / 0.437** | Improved |

**Limits.** At 2.5 kg per hand with SYSID and the 78% guard, flange error remains 10.659 mm and TCP error 27.973 mm, both worse than P7.2. This is the sole primary-metric loss against P7.2. Upright 30 kg hang TCP also rose slightly against P7.3, from 0.552 to 0.559 mm. These measurements do not qualify a real load or establish hardware safety.

## Training and evaluation

The experiment ran offline on a local RTX 5060 with PyTorch 2.9.0+cu128. The starting tree was `26601860e48418b4ac03be7a5707a67badc73132`. Both stages used seed 74 and 2,048 MJWarp environments with one vector transition per update. Checkpoints and training logs are local under `logs/rsl_rl/gensong_unit01_sim2real_p74_rma_100hz/phase2/`. The frozen trunk came from `logs/rsl_rl/gensong_unit01_sim2real_p73_100hz/2026-12-28_16-52-27_unit01_p73_workspace_payload_100hz/model_1799.pt`. All trunk and normalizer tensors match the archived P7.3 ONNX exactly.

| Stage | Updates | Vector samples | Loop seconds | Final 50-update mean loss |
|---|---:|---:|---:|---:|
| Teacher | 1,200 | 2,457,600 | 62.2 | 0.31172 |
| Student | 1,600 | 3,276,800 | 156.1 | 0.20511 |

* The Unit-01 P7.3 plant retains the 1.650071 kg twofinger_id tool on each side, 157 mm TCP, flipped knee, full P5 box, vertical squats and GPU 16-hull reference screening. The leg caps are 300, 360, 240, 70 and 70 Nm. Each arm uses 84, 84, 30, 50, 9.6, 9.6 and 9.6 Nm. The reset mixture is 40% unloaded, 32% Tier A up to 2.5 kg per hand, 10% forearm, 10% vertical hang up to 15 kg per side and 8% torso-only. The inherited randomization includes pickup, release, slosh and torso load. Additional screened wrist sinusoids on unloaded neutral starts reached 2.999 rad/s. Motion-stage weights are 12/13/75% and mobile profile weights are 20/40/12/28%.
* The Teacher fits the shared Unit-00 P7.4 local servo surrogate with a zero-initialized 64→48→19 gain head. Its last 64 of 486 critic channels encode payload and wrench (18), squat and ZMP (6), friction and damping ratios (38), and sensor and action delays (2). The prior gain of 4.25 decreases with load and delay. Half the environments use clean synchronous inputs and half use sensor and transport randomization. No further PPO updates were performed.
* The Student uses the shared 145→96→48→19 history encoder. Online DAgger fits the frozen Teacher's gains with error-weighted squared loss. Teacher rollout probability falls to zero at update 800. All 800 remaining updates use Student actions. The clipped base action receives a correction of `clip(gain × (q_ref − q) / residual_scale, ±0.7)`, then a final clip at ±2. The history gain is bounded by five and fades in with ring coverage.
* Deployment applies the shared broadband jitter taper and two additional confidence factors to Student gains. Bilateral inward reference yaw `min(q_ref[7], −q_ref[14])` fades the correction between 0.20 and 0.35 rad. The mean absolute second difference of the 19 position errors over 14 differences fades it between 0.04 and 0.12 mrad. Both factors are linear, clipped to [0, 1] and embedded in the graph. Neither needs a scenario label or a delay signal. The yaw heuristic is specific to Unit-01 shoulder signs and cannot guarantee collision avoidance.
* Native MuJoCo 3.7.0 used the unmodified Phase 1 job factory, 2 ms implicit-fast physics, NoSlip=1, 16 collision hulls, 100 Hz inference, residual slew and guarded PD. Fresh P7.2 and P7.3 results matched the archived Phase 1 dictionaries exactly for all 44 rows each. For comparability L0, L1 and sc_str retain the Phase 1 evaluator's legacy simulation leg limits of 169/260/169/50/50 Nm. Workspace, payload and heavy carry use the HAL leg limits. The ratio is 0.78 except for the separate 0.98 diagnostic. The inherited heavy-carry ramp uses `max(2.5, abs(dz)/0.065)` seconds for nonzero depths. A quintic ramp can exceed 0.08 m/s peak. The Teacher used a temporary local ONNX with the actual job masses, wrench ramp, sagittal FK, SYSID ratios and zero delay. Only the Student is packaged.

## How to read the matrix

Entries are **primary tracking error / TCP error in mm**, lower is better. L0 uses the official 181.5 s COMBO fit and overall mean TCP distance. Other rows use flange and TCP position RMSE. The 42 standard runs below and the two adversarial runs form the 44-row matrix. Full precision, torque peaks, clearance, ZMP and contact counters where available are in [summary.json](summary.json).

| Scenario | P7.2 | P7.3 | Teacher | Student |
|---|---:|---:|---:|---:|
| `L0::locked_S1` | 0.794 / 0.981 | 0.588 / 0.740 | 0.407 / 0.494 | 0.403 / 0.521 |
| `L0::locked_SYSID` | 0.836 / 1.526 | 0.743 / 1.116 | 0.640 / 0.753 | 0.637 / 0.812 |
| `L0::wholebody_S1` | 0.773 / 1.121 | 0.827 / 0.830 | 0.617 / 0.572 | 0.609 / 0.597 |
| `L0::wholebody_SYSID` | 1.007 / 1.758 | 0.974 / 1.393 | 0.736 / 0.968 | 0.752 / 1.024 |
| `L1::mobile_20s_S1` | 2.776 / 3.096 | 2.157 / 3.142 | 1.209 / 1.650 | 1.186 / 1.620 |
| `L1::mobile_20s_SYSID` | 3.122 / 3.476 | 2.674 / 3.107 | 1.629 / 1.865 | 1.656 / 1.900 |
| `heavy30::C_hang_dz0` | 1.677 / 2.260 | 0.641 / 0.552 | 0.645 / 0.559 | 0.622 / 0.559 |
| `heavy30::C_hang_dz350` | 2.172 / 2.601 | 1.212 / 0.984 | 1.064 / 0.883 | 0.769 / 0.668 |
| `heavy30::C_hang_dz491` | 2.529 / 2.972 | 1.328 / 1.049 | 1.177 / 0.950 | 0.866 / 0.731 |
| `heavy30::D_forearm_dz0` | 0.432 / 0.475 | 0.266 / 0.251 | 0.209 / 0.203 | 0.208 / 0.203 |
| `heavy30::D_forearm_dz350` | 3.329 / 4.176 | 0.531 / 0.748 | 0.437 / 0.636 | 0.396 / 0.583 |
| `heavy30::D_forearm_dz491` | 3.833 / 4.702 | 0.584 / 0.886 | 0.485 / 0.742 | 0.437 / 0.672 |
| `pay::L2a_0p5kg_tcp` | 1.770 / 1.790 | 1.008 / 1.083 | 0.759 / 0.840 | 0.762 / 0.840 |
| `pay::L2b_1p0kg_tcp` | 1.926 / 1.993 | 1.083 / 1.171 | 0.796 / 0.875 | 0.796 / 0.874 |
| `pay::L2c_1p5kg_tcp` | 2.171 / 2.468 | 1.135 / 1.307 | 0.671 / 0.870 | 0.661 / 0.857 |
| `pay::L3a_2p0kg_tcp` | 2.477 / 3.151 | 1.047 / 1.475 | 0.753 / 1.043 | 0.736 / 1.017 |
| `pay::L3b_2p5kg_tcp` | 9.715 / 24.787 | 30.560 / 58.113 | 10.860 / 28.269 | 10.659 / 27.973 |
| `pay::L4_asym_0L_2p0R_tcp` | 1.675 / 2.097 | 1.138 / 1.463 | 0.803 / 1.076 | 0.706 / 1.016 |
| `pay::L5_ecc_1p5kg_25mm_tcp` | 2.241 / 2.624 | 0.923 / 1.202 | 0.667 / 0.877 | 0.660 / 0.867 |
| `pay::L6_dyn_pickup_1p5kg_tcp` | 1.106 / 1.338 | 0.998 / 1.074 | 0.721 / 0.790 | 0.755 / 0.822 |
| `pay::L7_squat_1p5kg_tcp` | 5.349 / 5.568 | 1.695 / 1.952 | 1.192 / 1.313 | 1.184 / 1.301 |
| `pay::L8_torso_8kg_braking` | 3.514 / 3.831 | 2.877 / 3.314 | 1.666 / 1.898 | 1.695 / 1.930 |
| `ws::S1_nominal::W0_P0_upright_yaw30` | 0.647 / 0.963 | 0.493 / 0.711 | 0.317 / 0.487 | 0.348 / 0.529 |
| `ws::S1_nominal::W1_P2_300_180_20_yaw30` | 6.038 / 6.223 | 2.091 / 2.394 | 1.386 / 1.611 | 1.399 / 1.624 |
| `ws::S1_nominal::W2_P3_400_200_25_yaw30` | 7.626 / 7.955 | 2.829 / 3.234 | 1.852 / 2.154 | 1.866 / 2.168 |
| `ws::S1_nominal::W3a_P5_520_250_30_yaw0` | 10.550 / 11.419 | 4.853 / 5.420 | 3.008 / 3.392 | 3.030 / 3.413 |
| `ws::S1_nominal::W3b_P5_520_250_30_yaw30` | 11.720 / 12.592 | 4.213 / 4.813 | 2.667 / 3.099 | 2.678 / 3.107 |
| `ws::S1_nominal::W3c_P6_pure_vert_491` | 4.572 / 4.849 | 3.381 / 3.733 | 2.127 / 2.356 | 2.150 / 2.381 |
| `ws::S1_nominal::W4_dyn_squat_fixed_HAL` | 2.790 / 2.823 | 1.920 / 2.121 | 1.250 / 1.383 | 1.262 / 1.397 |
| `ws::S1_nominal::W4_dyn_squat_mobile_HAL` | 2.788 / 2.820 | 1.922 / 2.123 | 1.251 / 1.384 | 1.263 / 1.398 |
| `ws::S1_nominal::W5_low_pick_6dof` | 6.321 / 6.571 | 2.309 / 2.601 | 1.523 / 1.716 | 1.586 / 1.790 |
| `ws::S1_nominal::W6_mobile_squat_cruise` | 2.613 / 2.718 | 1.510 / 1.654 | 1.021 / 1.137 | 1.031 / 1.148 |
| `ws::S_REAL_SYSID::W0_P0_upright_yaw30` | 0.775 / 1.038 | 0.541 / 0.770 | 0.479 / 0.654 | 0.481 / 0.660 |
| `ws::S_REAL_SYSID::W1_P2_300_180_20_yaw30` | 5.899 / 6.048 | 1.765 / 1.948 | 1.098 / 1.230 | 1.135 / 1.271 |
| `ws::S_REAL_SYSID::W2_P3_400_200_25_yaw30` | 7.597 / 7.895 | 2.304 / 2.594 | 1.454 / 1.655 | 1.499 / 1.705 |
| `ws::S_REAL_SYSID::W3a_P5_520_250_30_yaw0` | 10.259 / 11.153 | 4.020 / 4.453 | 2.338 / 2.598 | 2.400 / 2.664 |
| `ws::S_REAL_SYSID::W3b_P5_520_250_30_yaw30` | 11.713 / 12.580 | 3.515 / 4.000 | 2.176 / 2.495 | 2.229 / 2.555 |
| `ws::S_REAL_SYSID::W3c_P6_pure_vert_491` | 3.215 / 3.253 | 2.372 / 2.577 | 1.340 / 1.439 | 1.391 / 1.496 |
| `ws::S_REAL_SYSID::W4_dyn_squat_fixed_HAL` | 2.697 / 3.071 | 2.102 / 2.345 | 1.255 / 1.428 | 1.304 / 1.487 |
| `ws::S_REAL_SYSID::W4_dyn_squat_mobile_HAL` | 2.687 / 3.058 | 2.101 / 2.342 | 1.254 / 1.427 | 1.303 / 1.485 |
| `ws::S_REAL_SYSID::W5_low_pick_6dof` | 6.361 / 6.614 | 2.136 / 2.396 | 1.328 / 1.480 | 1.404 / 1.556 |
| `ws::S_REAL_SYSID::W6_mobile_squat_cruise` | 2.282 / 2.233 | 1.456 / 1.493 | 0.845 / 0.867 | 0.880 / 0.904 |

### Deliberate inward crossings

Each cell gives any-contact frames / frames above 10 N / peak force in N over 5,000 physics frames. Before adding the inward taper the Student had 801 / 792 frames above 10 N (S1 / SYSID). After tapering it matches P7.3 on S1 and has one fewer such frame on SYSID, with two more any-contact frames on SYSID. A separate collision guard remains necessary.

| Scenario | P7.2 | P7.3 | Teacher | Student |
|---|---:|---:|---:|---:|
| `sc_str::S1` | 802 / 776 / 30.78 | 806 / 776 / 40.00 | 818 / 801 / 41.58 | 806 / 776 / 39.99 |
| `sc_str::SYSID` | 792 / 763 / 44.46 | 794 / 765 / 45.46 | 813 / 790 / 46.27 | 796 / 764 / 45.46 |

### Additional 2.5 kg per hand diagnostics

The only changes from L3b are the dynamics or operational ratio shown. At 0.78 the effective wrist ceiling is 7.488 Nm. With SYSID at 0.98 the Student peaks at 8.64 Nm and tracks closely again. This experiment leaves the default guard unchanged.

| Scenario | P7.2 | P7.3 | Teacher | Student |
|---|---:|---:|---:|---:|
| `extra::L3b_S1_op078` | 2.085 / 3.672 | 0.848 / 1.395 | 0.588 / 0.930 | 0.597 / 0.955 |
| `extra::L3b_SYSID_op098` | 2.840 / 4.023 | 1.230 / 1.855 | 0.875 / 1.288 | 0.843 / 1.238 |

## Sensor noise and transport delay

Matched 20 s mobile SYSID rollouts used the native evaluator's measurement and residual buffers. One policy tick is 10 ms, or five physics steps. Gaussian noise standard deviations were 0.0008 rad, 0.015 rad/s, [0.012, 0.012, 0.015] for planar velocity and [0.20, 0.10, 0.10] for planar acceleration before observation scaling. Delays apply to measured state and the slew-limited residual, with the local PD loop still synchronous. Values below are flange RMSE (mm). Seed 8374 informed the final ripple taper. The earlier candidate already included the yaw and broadband noise tapers.

| Noise | Sensor / residual delay (ms) | P7.3 | Before taper | Student | Student peak speed (rad/s) | Min ZMP margin (m) |
|---|---:|---:|---:|---:|---:|---:|
| off | 0 / 0 | 2.674 | 1.628 | 1.656 | 1.186 | 0.131 |
| off | 10 / 0 | 2.444 | 1.833 | 1.900 | 1.258 | 0.130 |
| off | 20 / 0 | 3.285 | 6.933 | 3.248 | 1.450 | 0.125 |
| off | 0 / 10 | 2.678 | 1.728 | 2.015 | 1.199 | 0.133 |
| off | 0 / 20 | 2.757 | 6.614 | 2.628 | 1.376 | 0.129 |
| off | 4 / 6 | 2.458 | 1.548 | 1.794 | 1.210 | 0.132 |
| off | 10 / 10 | 2.571 | 6.521 | 2.466 | 1.396 | 0.125 |
| on | 0 / 0 | 2.688 | 2.688 | 2.688 | 1.211 | 0.131 |
| on | 10 / 0 | 2.489 | 2.488 | 2.489 | 1.286 | 0.130 |
| on | 20 / 0 | 3.349 | 3.351 | 3.349 | 1.335 | 0.129 |
| on | 0 / 10 | 2.707 | 2.706 | 2.707 | 1.232 | 0.134 |
| on | 0 / 20 | 2.817 | 2.818 | 2.817 | 1.276 | 0.133 |
| on | 4 / 6 | 2.496 | 2.494 | 2.496 | 1.241 | 0.133 |
| on | 10 / 10 | 2.631 | 2.632 | 2.631 | 1.306 | 0.131 |

The final Student matched the P7.3 tracking results under full noise as the confidence factors suppressed adaptation. For clean 20 ms sensor delay it reduced the earlier candidate's peak joint speed from 2.31 to 1.45 rad/s. A separate holdout with seed 9374 and 5% of the noise amplitudes tested partial attenuation. All seven low-noise delay cases improved over P7.3, including 20 ms sensor lag (3.287 → 3.257 mm) and 20 ms residual lag (2.757 → 2.648 mm). Across both 14-case sweeps the Student had zero divergence, contact or saturation frames, speed ≤1.451 rad/s and minimum ZMP margin ≥0.124 m. This evidence covers this trajectory and delay model only. The raw holdout includes the seven repeated clean controls.

## Export and Phase 3a C++ checklist

[Single-file ONNX](unit01_sim2real_p74_rma_100hz.onnx) · [Deployment JSON](unit01_sim2real_p74_rma_100hz_deploy.json) · [Raw results](summary.json)

The 1,524,560-byte opset 17 graph has SHA-256 `9bce79f0cb6c0173f319a46900880b5aadbe0fb87a08b1e8c743637af9b56b36`. Verification used 500 sequential P7.3 SYSID mobile observations and 500 synthetic samples, resetting every 100 frames. Of these, 420 changed by more than 1e−5 from the frozen actor. Maximum absolute PyTorch vs ORT error was **7.153e−7**, mean 9.157e−8 and maximum cold-start error 4.768e−7. After 100 warmups, 3,000 calls on ONNX Runtime 1.24.3 CPU, one thread, took **48.06 / 71.63 / 82.87 µs** mean / P95 / P99. Maximum was 122.24 µs. The 100 µs target holds through P99, with no worst-case guarantee. This measures inference alone.

- [ ] Extend the schema and robot checks in `core/deploy_config.hpp` and `src/core/deploy_config.cpp` as a matched pair for `unit01_sim2real_deploy_v2` and `unit01_calibrated_twofinger_id`. The current `usesProprioHistory()` and robot checks are Unit-00-only, hence `cpp_abi_compatible=false`. Retain strict validation of model hash, 19 ordered joints, effort arrays, 15 observation blocks, history channels and control mode.
- [ ] Select the Unit-01 calibrated model and tool, joint signs, limits, home pose, hold gains, wheel geometry and HAL topology. Use Unit-01 FK for the flange errors. Keep the 157 mm TCP separate. Verify the 100 Hz policy, five 2 ms simulation substeps, action clip ±2, slew limits and operational guard.
- [ ] Bind float32 `obs_370 [1,370]` and `proprio_history [1,1008]` to float32 `action [1,19]`. Preserve the 370-wide Unit-01 v1 input byte layout. The v2 history matches Unit-00 metadata and the read-only `src/core/observation_builder.cpp` ring. Read 16 preceding frames, oldest first, contiguous row-major. Reset the ring, cursor, previous action and v1 state together.
- [ ] Append once after valid inference, before replacing the previous clipped action. Skip invalid ticks. Each 63-wide row is `obs[0:19] − obs[38:57]`, `obs[19:38]`, `obs[335:354]`, `obs[354:357]`, `obs[357:360]`. Keep the existing ×0.2 joint velocity and ×0.25 planar acceleration scales. The first sign is opposite to v1's four-frame error history. The last six values are planar body velocity and acceleration.
- [ ] Replay reset, partial fill, wrap, invalid samples, inward motion and delayed observations offline against Python. Verify full controller timing, fallback and collision supervision independently before any deployment decision.

## Verification and reproduction

All 17 Unit-01 P7.2, P7.3 and P7.4 tests passed. Combined with Unit-00 regressions, 83 passed and three failed. The identical three failures reproduced on an independent archive of `2660186`. Unit-00 P2 archived replay differs by 0.00428766 and the legacy fixed-wheel and planar-wheel tests see four contacts instead of six. The regression run used temporary local links to the existing Unit-00 training checkpoints, removed after testing. The new tests load ONNX initializers directly and need no checkpoints.

All eight changed Python files passed Ruff format/check, ty and Pyright. Repository-wide checks remain red on the baseline. Ruff reports 148 errors, ty 120 diagnostics and Pyright 657 errors with the original environment. To preserve existing files, `make check` ran in a disposable copy with the changed sources. The formatter would rewrite 102 existing files and linting still failed after auto-fixes. No changes to those files were retained.

Original ONNX hashes verified after the run

| Model | SHA-256 |
|---|---|
| Unit-00 P7.2 | `76cb6c79c3cfe38d1a8ccc3919042a28ec8f6914e22403ed6e720067d83e6830` |
| Unit-01 P7.2 | `094ec899a1e432a517ae22bd37c238408ba3d7f685aadb69d7def2b9dbbf8588` |
| Unit-01 P7.3 | `1cc5d766b33657656da881072a858231b0557d2eee418cff060c75c998d3a0da` |

Run from the repository root with the local P7.3 checkpoint and installed environment. The following commands keep the outputs in a separate log directory. Each evaluation emits 44 standard rows plus two keys prefixed by `extra::`. The teacher graph stays in the log directory.

```bash
export UV_OFFLINE=1 UV_NO_SYNC=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
M=scripts.gensong_unit01_twofinger_id.p74_rma
R=logs/rsl_rl/gensong_unit01_sim2real_p74_rma_100hz/reproduction
uv run python -m "$M.train" teacher --out "$R"
uv run python -m "$M.train" student --teacher "$R/teacher_1200.pt" --out "$R"
uv run python -m "$M.export" "$R/student_1600.pt" --out "$R"
S="$R/unit01_sim2real_p74_rma_100hz.onnx"
uv run python -m "$M.evaluate" docs/benchmarks/unit01_self_collision/*.onnx --out "$R/p72.json"
uv run python -m "$M.evaluate" docs/benchmarks/unit01_p73_workspace_payload/*.onnx --out "$R/p73.json"
uv run python -m "$M.evaluate" "$R/teacher_1200.pt" --out "$R/teacher.json"
uv run python -m "$M.evaluate" "$S" --out "$R/student.json"
uv run python -m "$M.ablate" --student "$S" --out "$R/ablation.json"
uv run python -m "$M.ablate" --student "$S" --seed 9374 --noise-scale 0.05 --out "$R/holdout.json"
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q tests/test_unit01*.py
```
