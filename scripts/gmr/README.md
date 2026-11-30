# Gensong GS (2W) GMR Retargeting Pipeline

This directory contains the cleaned-up, mathematically verified **General Motion Retargeting (GMR)** configuration and tooling for the **Gensong GS (2W balance/skating mode)** robot (`gs.xml`).

## Key Fixes over `daydayup202/gensong_gmr` (`bvh_lafan1_to_gensong.json`)

1. **Fixed inverted torso/pelvis mapping**: In `gs.xml`, `body` is the upper torso/chest (`z = 1.396 m`) and `waist2` is the pelvis (`z = 1.014 m`). The legacy config mapped `body -> Hips` and `waist2 -> Spine2` upside down. Fixed to `body -> Spine2 (+6 cm Z offset)` and `waist2 -> Hips`.
2. **Fixed left/right foot asymmetry**: The legacy config mapped `LeftFootMod -> left_wheel_1` but `RightFootMod -> right_wheel_2` (passive caster). Fixed both sides symmetrically to `left_wheel_1` / `right_wheel_1`.
3. **2W-locked IK XML (`gs_2w_ik.xml`)**: Freezes `leg_5`, `wheel_1`, and `wheel_2` at `0.0 rad` during IK so wheels do not spin spuriously to fake orientation and `wheel_2` stays tucked in 2W mode.
4. **Virtual hand IK links (`left_hand_ik`, `right_hand_ik`)**: Added at `pos="0 0 -0.125"` under `arm_5` so forearm length matches the actual STL hand tip (`~0.247 m` from elbow `arm_4`).
5. **Exact 2-stage orientation + position IK**: Numerically verified LAFAN1 & SMPL-X quaternion offsets accounting for `gs.xml`'s `±30°` A-pose arm roll offset (`left_arm_3/4/5` and `right_arm_3/4/5`), eliminating limb twist and elbow flips.
6. **Wheel rolling & ground post-processing**: Maps the 21 solved articulated DoFs back onto full 27-DoF `gs.xml`, shifts wheel bottoms cleanly onto `z = 0`, and computes kinematically consistent `wheel_1` rolling velocities (`v_fwd / 0.107`).

## Usage (WSL2)

```bash
PY=~/motion_pipeline/gmr_venv/bin/python

# 1. Build 2W IK XML from canonical gs.xml
$PY scripts/gmr/build_gs_2w_ik_xml.py

# 2. Retarget a LAFAN1 BVH clip
$PY scripts/gmr/retarget_bvh_to_gensong_2w.py \
  --bvh motions/lafan1/dance1_subject1.bvh \
  --out motions/retargeted/dance1_new_2w.pkl \
  --start-frame 240 --num-frames 240

# 3. Render synchronized side-by-side comparison video & contact sheet
$PY scripts/gmr/render_comparison.py \
  --new-pkl motions/retargeted/dance1_new_2w.pkl \
  --out-mp4 videos/gmr_compare_dance1.mp4 \
  --out-sheet videos/gmr_compare_dance1.png
```

## Configs
- `configs/bvh_lafan1_to_gensong_2w.json`: LAFAN1 BVH → `gensong_gs` (2W)
- `configs/smplx_to_gensong_2w.json`: SMPL-X (AMASS / GVHMR monocular video) → `gensong_gs` (2W)
