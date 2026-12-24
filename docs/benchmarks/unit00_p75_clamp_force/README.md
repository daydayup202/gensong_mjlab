# Unit-00 P7.5 • Variable Commandable Clamping-Force RL (Phase 4)

Independent bimanual variable clamping-force benchmark on the canonical **bare-flange** Unit-00 robot (`0 kg` added EE mass, zero offset at `left_tool_flange` / `right_tool_flange`), with explicit configurable 6-DoF TCP offset transforms (`p_tcp_in_flange_L/R`, `R_tcp_in_flange_L/R`) and a paired ablation between:

- **Option A (`proprio_only`)**: zero new hardware — joint encoders (`q`, `dq`, previous `q_err`), variable `F_cmd`, estimated width, lift fraction, previous slewed virtual force, and previous action (`62`-dim Actor).
- **Option B (`with_wrist_ft`)**: identical task, reward, seed, and budget, adding noisy 6-axis flange wrench observations (`0.75 N` / `0.05 Nm` Gaussian noise + `±0.5σ` initial bias + `0.015σ/tick` random-walk drift, transformed to the canonical TCP frame via `TCP.tcp_wrench`, `74`-dim Actor).

**Simulation candidate only.** No hardware, Jetson, or C++ (`gsrobot_cerebellum`) changes were made. P7.1–P7.4 tasks, checkpoints, and benchmarks are untouched.

- Task: `Mjlab-ClampForce-Gensong-Unit00-100Hz` (`experiment_name="gensong_unit00_clamp_force_100hz"`)
- Artifacts: [envelope.json](envelope.json) · [bare_reference.json](bare_reference.json) · [summary.csv](summary.csv)
- Option A: [proprio_only/policy.onnx](proprio_only/policy.onnx) · [proprio_only/deploy.json](proprio_only/deploy.json) · [proprio_only/episodes.csv](proprio_only/episodes.csv)
- Option B: [with_wrist_ft/policy.onnx](with_wrist_ft/policy.onnx) · [with_wrist_ft/deploy.json](with_wrist_ft/deploy.json) · [with_wrist_ft/episodes.csv](with_wrist_ft/episodes.csv)

## 1. Static Torque & TCP Offset Feasibility Envelope

Computed across the full `235–565 mm` (`5 mm` grid) × `{0, 40} mm` lift IK poses against Unit-00 operating torque caps (`78%` of HAL leg limits `[300, 360, 240, 70, 70]` Nm and rated arm limits `[84, 84, 30, 50, 9.6, 9.6, 9.6]` Nm):

| TCP Extension | Supported (0 kg) | 0.5 kg | 2.0 kg | 4.0 kg | 6.0 kg | Command Ceiling | Governing Joint |
|---|---:|---:|---:|---:|---:|---:|---|
| `0 cm` (bare) | 82.29 N | 82.30 N | 82.34 N | 82.38 N | 82.43 N | **60.00 N** | `right_shoulder_yaw_joint` |
| `+5 cm` (paddle) | 70.94 N | 70.95 N | 70.98 N | 71.03 N | 71.06 N | **60.00 N** | `left_shoulder_yaw_joint` |
| `+10 cm` (fixture) | 51.28 N | 51.28 N | 51.28 N | 51.28 N | 51.28 N | **51.28 N** | `left_wrist_pitch_joint` |
| `+15 cm` | 38.20 N | 38.20 N | 38.20 N | 38.20 N | **Infeasible** | **38.20 N** (≤4 kg) | `left_wrist_pitch_joint` / wrist yaw |

- At `400 mm` width, `4 kg`, `50 N`: peak static wrist torque grows `2.64 → 4.80 → 7.30 Nm` across `0 / +5 / +10 cm` (leaving `4.85 / 2.69 / 0.19 Nm` margin below the `7.488 Nm` 78% wrist cap); `+15 cm` demands `9.80 Nm` (exceeding cap), and `6 kg` at `+15 cm` requires `8.09 Nm` even at `0 N` squeeze.
- Dry-friction lift floor (`1.15 · m g / (2 μ)`): at `6 kg, μ = 0.35`, the floor is `96.70 N/side` (> `60 N` cap), so infeasible lift combinations are excluded from carry trials while remaining valid supported force tests.
- First-axis static breakaway friction estimate (`min_i frictionloss_i / |J_in,i|`) at bare flange: `6.05–6.62 N` (`S1_nominal`) vs **`15.24–18.74 N`** (`S_REAL_SYSID`), exposing the Ti5 harmonic-drive friction deadband honestly to Option A.

## 2. Native MuJoCo Paired Benchmark (`NoSlip=1`, 1,860 Episodes × 2 = 3,720 Runs)

Both variants use seed 75, 2,048 MJWarp envs, 400 PPO iterations (26.2M steps, ~8.5 min/run on RTX 5060), `(128, 64)` ELU Actor, `(128, 64)` privileged Critic, Type-1 integral residual bias (`±2.5 N/tick` in `[-35, +45] N`), normal stiffness softening (`0.90`), approach damping (`1,500 Ns/m` above `0.03 m/s`), clean release (`-25 N`), and arm-only orthogonal-to-normal sag integral during lift. Evaluation restores mobile wheel dynamics (`0.35 m/s` + braking) with `NoSlip=1` and deploy guard ON.

> Note: Full-episode `RMSE` includes the mandatory 24 mm pre-grasp free-space transit at damped approach speed (`~0.25 s` at `F = 0 N` before contact). `Steady RMSE` measures settled tracking accuracy after contact.

### Headline Option A vs Option B Comparison

| Slice | Episodes | A RMSE (N) | B RMSE (N) | Δ (A−B) | A Steady RMSE (N) | B Steady RMSE (N) | Δ Steady | A Bias (N) | B Bias (N) | A/B Drop (%) | A/B SC (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All paired** | 1,860 | 14.02 | **12.98** | **+1.04** | 9.35 | **7.68** | **+1.67** | −0.74 | −1.76 | 5.8 / 5.6 | 0.0 / 0.0 |
| **All Holds** | 1,248 | 13.68 | **13.36** | **+0.32** | 4.19 | **2.25** | **+1.94 (−46%)** | +0.84 | **−0.08** | 0.0 / 0.0 | 0.0 / 0.0 |
| `S1_nominal` Hold | 624 | 13.21 | **12.95** | +0.26 | 3.34 | **1.15** | **+2.19 (−66%)** | +1.44 | **+0.13** | 0.0 / 0.0 | 0.0 / 0.0 |
| `S_REAL_SYSID` Hold | 624 | 14.13 | **13.75** | +0.38 | 4.89 | **2.97** | **+1.92 (−39%)** | +0.24 | **−0.29** | 0.0 / 0.0 | 0.0 / 0.0 |
| Common Sweep (`0..50 N`) | 864 | 11.94 | **11.53** | +0.41 | 4.17 | **2.23** | **+1.95 (−47%)** | +1.02 | **+0.02** | 0.0 / 0.0 | 0.0 / 0.0 |
| Dynamic Step (`0→15→40→10→0`) | 144 | 13.08 | 13.31 | −0.23 | 8.73 | **8.56** | +0.17 | −2.82 | −2.93 | 0.0 / 0.0 | 0.0 / 0.0 |
| Dynamic Ramp (`0→15→40→10→0`) | 144 | 10.94 | 11.17 | −0.23 | 9.43 | 9.64 | −0.21 | −2.74 | −3.49 | 0.0 / 0.0 | 0.0 / 0.0 |
| **Mobile Carry (`0.35 m/s`)** | 324 | 15.64 | **12.91** | **+2.73** | 18.99 | **15.66** | **+3.33** | −5.01 | −6.99 | 33.0 / 32.4 | 0.0 / 0.0 |

### Variable Force Sweep at Bare Flange (`0 cm` TCP, `n=24` objects/level)

| `F_cmd` | `S1_nominal` A/B Steady RMSE (N) | `S_REAL_SYSID` A/B Steady RMSE (N) | `S_REAL_SYSID` A/B Bias (N) | Release / Notes |
|---:|---:|---:|---:|---|
| `0 N` | **0.00 / 0.00** | **0.00 / 0.00** | +0.00 / +0.00 | Clean release (`0.00 N` residual in all profiles) |
| `5 N` | 4.14 / **2.29** | 5.69 / **4.66** | −0.20 / −3.17 | Fragile lower band |
| `10 N` | 3.51 / **1.11** | 8.25 / **4.86** | −2.49 / −1.92 | Ti5 friction deadband clearly exposed on A |
| `15 N` | 2.99 / **1.13** | 8.90 / **4.81** | −2.83 / −1.87 | Fragile cap; B cuts SYSID steady error −46% |
| `20 N` | 2.70 / **1.04** | 5.78 / **4.84** | −0.68 / −1.90 | Standard tote clamp |
| `35 N` | 2.13 / **1.11** | 4.14 / 4.58 | −1.26 / −2.14 | Firm clamp |
| `50 N` | 2.14 / **1.25** | 4.34 / 4.39 | −2.26 / −2.41 | Heavy rigid clamp |
| `60 N` | 2.32 / **1.45** | 4.68 / **4.21** | −2.98 / −2.58 | Upper bare-flange command cap |

### Zero-Shot Configurable TCP Offset Transfer (`0 / +5 / +10 cm` + Rotated `+5 cm`)

Both policies are trained **only** on bare flange (`0 cm`). At deployment/eval, `GuardedClamp` rebuilds IK/Jacobians for the configured `TCP` and transforms measured flange wrenches to the TCP frame via `TCP.tcp_wrench`:

| TCP Offset | `S1_nominal` Hold A/B Steady RMSE (N) | `S_REAL_SYSID` Hold A/B Steady RMSE (N) | Hold Mean/P95/Max Wrist τ% (B) | Self-Collision |
|---|---:|---:|---:|---:|
| `0 cm` (bare) | 2.68 / **1.29** (−52%) | 5.66 / **4.36** (−23%) | 61.4 / 78.0 / 78.0% | 0.0% |
| `+5 cm` | 2.60 / **0.83** (−68%) | 3.99 / **1.75** (−56%) | 66.3 / 78.0 / 78.0% | 0.0% |
| `+10 cm` | 4.53 / **1.29** (−72%) | 4.88 / **1.96** (−60%) | 70.4 / 78.0 / 78.0% | 0.0% |
| Rotated `+5 cm` (±0.1 rad, n=36) | 5.98 / **1.69** (−72%) | — | ≤78.0% | 0.0% |

### Honest Limitations & Remaining Failure Modes

1. **Strict crush exceedance & contact impact spikes**: Under the zero-margin crush indicator (`forces.max() > cap_N` when `F_cmd == cap_N`), episode-level crush exceedance is `82.3% / 79.0%` (sample-level `33.5% / 22.2%`, hold median overshoot `14.8 / 11.2 N`). Approach speed exceeds `0.08 m/s` on `41.2% / 37.7%` of episodes (`24.8% / 22.0%` on common sweep), concentrated at `35–60 N` holds where slew ramps virtual force during the 24 mm approach. Real deployment requires an external contact-detection pre-touch slowdown and an explicit command safety margin below fragile object limits.
2. **Heavy mobile carry (`4–6 kg`) with bare spherical contact patches**: Overall carry success is `59.0%` (A) vs **`63.6%`** (B), strong on `0.5 kg` (`91.0% / 93.8%`, steady RMSE `10.03 → 3.49 N`) and low-friction `μ = 0.35` (`62.5% → 72.2%`), degrading at `2.0 kg` (`47.2% → 55.6%`), `4.0 kg` (`18.8% → 22.9%`), and `6.0 kg` (`0.0%`). Point-like `24 mm` spherical patches on soft MuJoCo `solref` (`5–30 ms`) boxes experience tangential creep and pitching during `0.35 m/s` chassis acceleration/braking — confirming that flat distributed-area paddle faces (with torsional friction) are physically needed for `4–6 kg` mobile transport.
3. **Hard torque guard**: Peak arm/wrist torque never exceeded the `78.0%` operating cap across all 3,720 episodes (leg peak `≤ 35.9%` HAL; self-collision `0.0%`).

## 3. ONNX Export & Verification

| Variant | Input Shape | Output Shape | ONNX Size | Max \|PyTorch − ORT\| (1,000 samples) | 1T CPU ORT p50 / p95 / p99 | SHA-256 (prefix) |
|---|---|---|---|---:|---:|---|
| `proprio_only` (A) | `[1, 62]` fp32 | `[1, 1]` fp32 | 66,218 B | `7.15e-7` (< 1e-5) | `3.89 / 5.68 / 6.63 µs` | `9541a317afea8e1b` |
| `with_wrist_ft` (B) | `[1, 74]` fp32 | `[1, 1]` fp32 | 72,362 B | `9.54e-7` (< 1e-5) | `3.98 / 12.21 / 12.41 µs` | `781454be8bb4966c` |

Full `F_cmd` channel (`obs[57] = F_cmd / 60`), 6-DoF TCP wrench transforms, guard constants, and sensor/hardware prerequisites are encoded in `proprio_only/deploy.json` and `with_wrist_ft/deploy.json`.

## 4. Reproduction

```bash
# 1. Static feasibility envelope
uv run python scripts/gensong_unit00_bare_flange/p75_clamp_force/envelope.py

# 2. Paired training (Option A + Option B, seed 75, 2048 envs, 400 iters)
uv run python scripts/gensong_unit00_bare_flange/p75_clamp_force/train.py --variant both --envs 2048 --iterations 400 --seed 75

# 3. Export ONNX + deploy.json + 1,000-sample parity & 1T CPU latency check
uv run python scripts/gensong_unit00_bare_flange/p75_clamp_force/export.py --variant both

# 4. Paired native MuJoCo NoSlip=1 evaluation (3,720 episodes) & summary
uv run python scripts/gensong_unit00_bare_flange/p75_clamp_force/evaluate.py --variant both --workers 8
uv run python scripts/gensong_unit00_bare_flange/p75_clamp_force/summarize.py

# 5. Unit tests & static checks
PYTHONPATH=. uv run pytest tests/test_unit00_clamp_force.py tests/test_unit00_self_collision.py tests/test_unit00_p73_workspace_payload.py tests/test_unit00_p74_rma.py
uv run ruff format --check src/mjlab/tasks/gensong_unit00_clamp_force scripts/gensong_unit00_bare_flange/p75_clamp_force tests/test_unit00_clamp_force.py
uv run ruff check src/mjlab/tasks/gensong_unit00_clamp_force scripts/gensong_unit00_bare_flange/p75_clamp_force tests/test_unit00_clamp_force.py
uv run ty check src/mjlab/tasks/gensong_unit00_clamp_force scripts/gensong_unit00_bare_flange/p75_clamp_force tests/test_unit00_clamp_force.py
uv run pyright src/mjlab/tasks/gensong_unit00_clamp_force scripts/gensong_unit00_bare_flange/p75_clamp_force tests/test_unit00_clamp_force.py
```
