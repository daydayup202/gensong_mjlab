# Unit-00 P7.4 • offline Phase 3A

The **single sensor-only student** passes all 17 flange accuracy gates, with 0.00% self-collision, zero divergence and zero guard trips across 37 native MuJoCo scenarios. The privileged teacher passed before distillation. **Offline candidate only.** There is no hardware or Jetson validation. The v2 inputs require a future C++ change. No clamping-force command is trained here.

[Student ONNX](unit00_sim2real_p74_rma_100hz.onnx) · [Deployment contract](unit00_sim2real_p74_rma_100hz_deploy.json) · [37-case comparison](comparison.md) · [Raw metrics and gates](p74_sim_eval_summary.json)

## Acceptance

Dual bare-flange position RMSE in mm. L0 uses the official 181.5 s COMBO mean 3D metric. Other cases use mean left/right RMSE in the local base frame against the exact reference FK. W gates below take the worst of both nominal and SYSID, including both W3a yaw sweeps and both W4 HAL variants. The comparison file separates the variants.

| Gate | Limit | Teacher | Student | Both |
|---|---:|---:|---:|---|
| L0 S1 | 0.65 | 0.612 | 0.610 | PASS |
| L0 SYSID | 0.90 | 0.624 | 0.618 | PASS |
| L1 S1 | 1.45 | 1.290 | 1.238 | PASS |
| L1 SYSID | 2.65 | 2.217 | 2.175 | PASS |
| L8 torso 8 kg | 3.00 | 2.252 | 2.207 | PASS |
| W3a | 2.00 | 1.621 | 1.743 | PASS |
| W4 HAL | 1.50 | 0.984 | 1.110 | PASS |
| W5 | 2.00 | 1.085 | 1.124 | PASS |
| W6 | 1.20 | 0.738 | 0.811 | PASS |
| L2 carry | 2.00 | 0.746 | 0.773 | PASS |
| L3 | 2.00 | 0.971 | 1.000 | PASS |
| L4 | 2.50 | 0.798 | 0.815 | PASS |
| L5 | 3.00 | 0.803 | 0.846 | PASS |
| L6 | 1.50 | 0.708 | 0.742 | PASS |
| L7 | 3.00 | 0.745 | 0.747 | PASS |
| C vertical hang, 30 kg, −520 mm | 1.00 | 0.418 | 0.422 | PASS |
| D forearm brace, 30 kg, −520 mm | 1.00 | 0.828 | 0.898 | PASS |

Under SYSID, W1/W2/W3a yaw ±30°/W3b/W4 fixed HAL/W5/W6 measure 0.699 / 1.082 / 1.547 / 1.147 / 1.013 / 1.124 / 0.643 mm. W3a retains the −520 mm depth, +250 mm reach and 30° pitch target. W1, W2 and W3b have no separate numerical limits in this phase.

The P7.3 harness builds **38** jobs. All four learned policies ran all 38, including the legacy W4 SIM260 negative control. That control is outside the 37 acceptance runs and reached 276.378 mm with the student. NoSlip is 1, physics 500 Hz, policy 100 Hz, deploy guard enabled and operational cap 78%. W4 and carrying use HAL leg limits. L0 retains the original locked-leg test. The inherited collision monitor samples every fifth physics frame, so these are sampled collision rates.

**Torque limits remain material.** The two ungated L2 fast 20 s tests at 1.5 kg per side measured 30.648 / 31.940 mm fixed/mobile with 5,315 / 5,325 operational-cap frames. The 0.773 mm carry result uses the ≤0.7 rad/s profile. L0 S1/SYSID and L1 S1/SYSID had 65 / 2,079 and 1 / 1,409 operational-cap frames respectively. Zero guard trips does not imply zero saturation.

## How the adaptation works

Task `Mjlab-Tracking-Gensong-Unit00-Sim2Real-P74-RMA-100Hz` uses experiment `gensong_unit00_sim2real_p74_rma_100hz`. It derives a fresh configuration from P7.3 with the full workspace active from reset. Static regime probabilities are 40% unloaded, 32% Tier A, 10% forearm, 10% hang and 8% torso-only. Independent torso and dynamic wrench randomization remain enabled. Straight braking has 40% probability. Selected screened upright, unloaded multi-joint episodes add wrist yaw or pitch waves from 2.4 to 3.0 rad/s. Peak training arm reference reached 3.000 rad/s.

P7.3 already supplies 3 rad/s *limits* when the flange is unloaded. Its conservative wave/ramp acceleration bound and its 25% unloaded share reduce exposure. A native gain sweep on P7.3 also closed L1 with simple extra feedback. These experiments support inadequate feedback and excitation as contributors. They do not prove a 40 ms state is fundamentally insufficient.

* **Teacher 1200.** Freeze the P7.3-1200 370→512→256→128→19 ELU actor and its RSL-RL EmpiricalNormalization, using exactly (obs − mean)/(std + 0.01). P7.3 retained the deep workspace and 30 kg behavior, while P7.2 missed those baseline gates. There was no second PPO convergence study. A zero-initialized output projection gives exact P7.3 actions at step zero. The 64→48→19 privileged encoder uses the last 64 of 486 critic channels, ordered as 18 payload/wrench, six squat/ZMP, 19 friction ratios, 19 damping ratios and two transport delays. A bounded 19-gain latent modulates joint error directly. The action adds clip(z × (q_ref − q) / residual_scale, ±0.7) to the clipped base output, then clips again at ±2. The teacher uses online supervised fitting to a regularized local tracking surrogate in `train.py`, with a 4.25 gain prior reduced by load and delay. This is a structured feedback adapter trained with RslRlVecEnvWrapper, without further PPO updates.
* **Student 1600.** Freeze the teacher and base actor. Train a 145→96→48→19 MLP by online, error-weighted latent MSE. The teacher action probability decreases linearly to zero by update 800. The final 800 updates use student actions. Both stages use 2,048 MJWarp environments, one vector transition per optimizer update, half synchronous sensor snapshots and half with P7.3 observation and actuator delay randomization. The synchronous cohort uses the critic's clean first 370 sensor channels only. Checkpoints are saved every 200 updates. The teacher ran 50.0 s and the selected student ran 79.2 s on the RTX 5060, excluding startup.
* **History.** The network pools signed and absolute means of clipped frames plus mean capped second differences of joint errors over 160 ms. Positive gains use 5 × sigmoid, scaled by the fraction of nonzero frames. A post-fit confidence factor suppresses correction during broad high-frequency error. It is clip((0.915 − J)/0.24, 0, 1), with J = 15 × mean(min(120 × |second difference of q − q_ref|, 0.08)) across joints and time. All scaling, pooling, normalization and clipping are embedded in ONNX. The history MLP sees no teacher inputs, force sensor, task ID, payload label or controller switch.

A first student using unclipped history features missed L1 at 1.734 / 4.584 mm and L8 at 4.613 mm. Clipping temporal features, using sigmoid gains and matching the teacher target to history coverage avoided the reset saturation seen with a hard-clipped head. The final confidence factor left all 38 reported native rows unchanged.

### Randomized delay and noise diagnostic

Seed 8374, 512 simulated environments, 300 policy ticks, first 50 excluded. Scores average per-environment dual-flange RMSE. This additional diagnostic informed the confidence factor, so it is a development set. It is separate from the native acceptance suite.

| Variant | Mean mm | P95 mm |
|---|---:|---:|
| Frozen P7.3 | 2.934 | 7.224 |
| Constant gain 4.25 | 13.168 | 35.706 |
| Privileged teacher | 5.176 | 18.628 |
| Student before confidence factor | 4.542 | 17.190 |
| Final student | 3.046 | 7.626 |

The final mean adaptation gain in the noisy scoring window was **zero**. The confidence factor removed the sustained correction, with some transient cost relative to P7.3. There is no demonstrated advantage under this noise distribution. Revalidate with independent delay/noise draws and real sensor logs before considering deployment. The 37-case simulation gates alone cannot establish real-system stability.

## Deployment v2 and Phase 3B checklist

The ONNX is a single 1,519,624-byte FP32 graph, opset 17. SHA-256 is `eb258b8ff7292912d13f7399737baabe51582366f3c37249828c8c5a5c2c91f6`. Maximum absolute ORT vs PyTorch error was 3.070e−6 over 500 perturbed P6 samples and 500 random samples. Ten zero-ring comparisons against the base actor had maximum error 2.981e−7. On this host with one CPU thread pinned to logical CPU 8 and 3,000 warmed ORT calls, mean / P95 / P99 / max were **38.71 / 46.39 / 57.12 / 71.30 µs**. This excludes observation building, safety and actuator I/O.

| Tensor | FP32 shape | Meaning |
|---|---|---|
| `obs_370` | [1, 370] | Unchanged 15-block v1 observation and scaling |
| `proprio_history` | [1, 1008] | 16 previous rows × 63, row-major, oldest first |
| `action` | [1, 19] | Clipped residual actions in v1 joint order |

**ObservationBuilder**

1. Keep v1 FK, reference preview, scaling and the four-row q_ref − q history unchanged. Allocate a separate per-controller 16×63 FP32 ring and cursor. Zero-fill on startup, episode reset and explicit re-arm. Clear previous action, v1 error history, prior base-velocity sample and timestamp state together.
2. On each valid 100 Hz tick t, freeze the current observation. Supply rows t−16 through t−1, left padded by zeros. The current observation is excluded from this input.
3. After successful inference, append exactly one row from that frozen observation before changing last_action. Use half-open slices in the table. Advance cursor modulo 16. Never push on the five 500 Hz substeps, duplicate timestamps or rejected samples. Discard stale state on re-arm.

| Row slice | Value |
|---|---|
| 0–18 | obs[0:19] − obs[38:57], measured minus reference, radians |
| 19–37 | obs[19:38], dq × 0.2 |
| 38–56 | obs[335:354], previous clipped action |
| 57–59 | obs[354:357], body vx, vy, yaw rate |
| 60–62 | obs[357:360], body ax, ay, yaw acceleration × 0.25 |

**OnnxPolicyRunner**

1. Recognize `unit00_sim2real_deploy_v2`, check the artifact hash, names, dtypes, shapes and joint ordering, and keep a distinct v1 loader. Allocate two contiguous input buffers and one output. Run the CPU provider sequentially with one intra-op and one inter-op thread.
2. Bind both input names, consume `action` once, reject nonfinite values and keep all existing reference, slew, torque, watchdog, fallback and re-arm guards. Do not apply any additional normalization. Resetting the ring restores the base output for the same observation. The actuator slew guard still governs physical continuity.
3. Replay cold start, wraparound, mid-episode reset, missing frame and saturation traces against the Python runner before any system integration. No C++ changes were made here.

## Controller comparison and reproduction

The P7.2-1000 and P7.3-1200 ONNX files were rerun unchanged. The teacher used a temporary two-input ONNX with native ground-truth masses, wrench timing, sagittal FK, SYSID ratios and zero transport delay. Only the student's two sensor inputs are exported here.

The **MPC+WBC** column comes from new isolated, networkless ROS 2 Humble lockstep runs against MuJoCo 3.7.0 and the pinned kuavo-ros2 overlay at beadf6cc204690ed1dac147e0ad414376fef2afc. The old asset check reported a different local XML. The wrapper verifies the pinned source and mesh hashes, then loads the actual compiled P7 plant in the container. It uses the P5 ArmOnly protocol for L0, P5 BodyEeOnly for fixed Cartesian commands, and P6 BaseArm for mobile commands. Four P6-wire trials reused the original command file. All others outside L0 used the same target FK resampled onto the 4 ms Cartesian wire. The 30 kg runs set the simulated launch home to the already-loaded initial pose, since requesting a zero-pose startup against stationary nonzero feedback aborted homing. The controller's settling check remained active.

The student achieved lower flange RMSE than this MPC+WBC run in 35 of 37 scenarios. The exceptions were both fast L2 stress cases. WBC measured 17.183 / 15.633 mm fixed/mobile. The P7.3 report used historical L0 and L1 references. The new nominal WBC results are 1.525 mm on L0 and 7.990 mm on L1. SYSID L0 and L1 were 2.857 and 11.843 mm, and L8 was 14.783 mm.

Compare **flange tracking** only. MPC+WBC chooses the redundant joints and can leave the target torso posture or carry geometry. The RL controller follows the joint reference, uses its own 78% cap and drives wheels directly. WBC uses its own torque limits, mode constraints and chassis command loop. The two controllers share the plant and target metric, with different control interfaces. WBC joint deviations above 1.2 rad are possible and recorded separately. No claim of identical internal posture or of a certified safe load follows from these results.

From the repository root, use a fresh output directory for a rerun. The original raw runs are in /tmp/unit00-item69-phase3a and checkpoints in logs/rsl_rl/gensong_unit00_sim2real_p74_rma_100hz/phase3a.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
M=scripts.gensong_unit00_bare_flange.p74_rma
R=$(mktemp -d)
L="$R/models"
uv run python scripts/gensong_unit00_bare_flange/p73_workspace_payload/eval_p73.py docs/benchmarks/unit00_p7{2,3}/*.onnx --out "$R/baselines.json"
uv run python -m "$M.train" teacher --iterations 1200 --num-envs 2048 --seed 74 --out "$L"
uv run python -m "$M.evaluate" "$L/teacher_1200.pt" --out "$R/teacher.json"
# Review teacher gates before beginning distillation.
uv run python -m "$M.train" student --teacher "$L/teacher_1200.pt" --iterations 1600 --seed 77 --num-envs 2048 --out "$L/bounded"
taskset -c 8 uv run python -m "$M.export" "$L/bounded/student_1600.pt" --out "$R/export"
uv run python -m "$M.evaluate" "$R"/export/*.onnx --out "$R/taper.json"
uv run python -m "$M.ablate" "$L/teacher_1200.pt" "$L/bounded/student_1600.pt" --out "$R/ablation.json"
# Requires local kuavo_ros2_humble_dev_env:local and built read-only overlay.
export WBC=/home/robot-zhao/orca/workspaces/kuavo-ros2/gui-ee-joint-real-test
export WHEEL_DIR=/tmp/unit-p2
uv run python -m "$M.mobile_wbc" "$R/mobile"
uv run python -m "$M.workspace_wbc" "$R/l0" --mode official
uv run python -m "$M.workspace_wbc" "$R/p5" --mode p5
uv run python -m "$M.workspace_wbc" "$R/p6" --mode p6
uv run python -m "$M.compare" "$R" --out "$R/export"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. uv run pytest tests/test_unit00_p74_rma.py tests/test_unit00_p73_workspace_payload.py tests/test_unit00_self_collision.py tests/test_unit00_sim2real.py
```

All 21 targeted tests passed with two ONNX exporter deprecation warnings. The host ROS pytest plugin required an unavailable lark module, so plugin autoload was disabled. Ruff format, Ruff lint, ty and Pyright passed on all 11 P7.4 source/test files including the registration module. The repository-wide `make check` ran in an isolated source copy because it formats and auto-fixes the tree. It stopped on 25 remaining Ruff issues outside this change. Separate repository-wide runs reported 116 ty diagnostics and 581 Pyright errors in that copy. No unrelated fixes were applied to the worktree.
