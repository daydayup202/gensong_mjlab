# Gensong EasyWheel ModeSwitch Release — `v23_model2000`

Self-contained deployment archive for the converged ±1.0 m/s symmetric 4W/2W wheel-legged mode-switching controller.

## Files

| File | Purpose |
| :--- | :--- |
| `policy.onnx` | Standalone ONNX policy (opset 18, built-in `obs_normalizer`, embedded metadata; verified max abs error `3.58e-07`) |
| `policy_jit.pt` | Standalone TorchScript CPU policy (verified max abs error `2.38e-07`) |
| `model_2000.pt` | Full RSL-RL training checkpoint (actor + critic + normalizers) for future fine-tuning |
| `deploy_spec.json` / `deploy_spec.yaml` | Control frequency (`50 Hz`), exact `444`-dim observation layout, `12`-dim action layout, PD gains, force limits, and command limits |
| `train_unified_robust_v23.py` | Exact training configuration that produced this checkpoint |
| `validation/` | Double-seed validation JSONs, 0-fall audited MP4 showcase videos, contact sheets, and comparison chart |

## Verified Performance (Double-Seed, Heavy DR + Delay + Noise)

- **4W ↔ 2W Mode Switching (6 suites, dv=0/0.15/0.25)**: `192/192 (100.0%)`
- **0.4 m/s Symmetric 4W+2W Drive**: `573/576 (99.5%)`
- **0.8 m/s Symmetric 4W+2W Drive**: `542/576 (94.1%)`, `0` falls (`576/576` alive)
- **1.0 m/s Heavy-DR High-Speed Drive (4W & 2W)**: `128/128 (100.0%)`
- **16-Case Heavy-DR Robustness Total**: `861/1024 (84.1%)` (`v16-12` subset `679/768 = 88.4%`)
- **4W 220N × 0.40s Pure Lateral Double-Push (Heavy DR)**: `54/64 (84.4%)`
- **4W Turn 200N Push / Switch 4W→2W 150N Push (Heavy DR)**: `60/64 (93.8%)` / `60/64 (93.8%)`
- **2W 300N Peak Push**: `27/64 (42.2%)`
- **Audited Showcase Video**: `total_resets = 0` across all 8 segments

## Real-Robot Deployment Notes

- Control rate: **50 Hz** (`dt = 0.02 s`, sim `0.005 s`, decimation `4`)
- Observation vector: `444` floats = `actor (40)` + `obsHistory (400 = 10 × 40)` + `commands (4: vx, vy, wz, wheel_mode)`
- Action vector: `12` floats clipped to `[-15.0, 15.0]` = `10` leg `joint_pos` targets + `2` rear wheel `joint_vel` targets
- Recommended command limits for hardware bring-up: `vx ∈ [-1.0, 1.0] m/s`, `wz_4w ∈ [-0.6, 0.6] rad/s`, `wz_2w ∈ [-0.8, 0.8] rad/s`
