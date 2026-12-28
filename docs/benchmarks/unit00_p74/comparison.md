# Native MuJoCo comparison

Dual bare-flange RMSE in mm. The two L0 rows use the official COMBO metric. The other rows average left and right RMSE in the base frame. MPC+WBC chooses its joint posture independently. See the README for controller modes, saturation and timing caveats.

| Scenario | P7.2 | P7.3 | Teacher | Student | MPC+WBC | Student gate |
|---|---:|---:|---:|---:|---:|---|
| heavy30::C_hang_dz0 | 0.459 | 0.327 | 0.308 | 0.289 | 4.852 | — |
| heavy30::C_hang_dz350 | 1.582 | 0.323 | 0.300 | 0.295 | 81.719 | — |
| heavy30::C_hang_dz520 | 1.949 | 0.441 | 0.418 | 0.422 | 18.195 | PASS ≤ 1.00 |
| heavy30::D_forearm_dz0 | 1.246 | 0.485 | 0.443 | 0.430 | 6.459 | — |
| heavy30::D_forearm_dz350 | 2.785 | 0.697 | 0.627 | 0.647 | 18.941 | — |
| heavy30::D_forearm_dz520 | 3.012 | 0.985 | 0.828 | 0.898 | 110.720 | PASS ≤ 1.00 |
| pay::L0_official_181s_S1 | 0.530 | 0.756 | 0.612 | 0.610 | 1.525 | PASS ≤ 0.65 |
| pay::L0_official_181s_SYSID | 0.770 | 0.815 | 0.624 | 0.618 | 2.857 | PASS ≤ 0.90 |
| pay::L1_mobile_20s_S1 | 1.282 | 2.089 | 1.290 | 1.238 | 7.990 | PASS ≤ 1.45 |
| pay::L1_mobile_20s_SYSID | 2.448 | 3.549 | 2.217 | 2.175 | 11.843 | PASS ≤ 2.65 |
| pay::L2_1p5kg_carry | 2.063 | 1.090 | 0.746 | 0.773 | 7.425 | PASS ≤ 2.00 |
| pay::L2_1p5kg_fixed_20s | 34.519 | 38.974 | 30.779 | 30.648 | 17.183 | — |
| pay::L2_1p5kg_mobile_20s | 35.082 | 39.382 | 32.106 | 31.940 | 15.633 | — |
| pay::L3_3p0kg_carry | 3.286 | 1.297 | 0.971 | 1.000 | 8.946 | PASS ≤ 2.00 |
| pay::L4_asym_0L_2p5R_carry | 1.902 | 1.154 | 0.798 | 0.815 | 7.496 | PASS ≤ 2.50 |
| pay::L5_ecc_1p5kg_12cm_carry | 2.355 | 1.205 | 0.803 | 0.846 | 7.666 | PASS ≤ 3.00 |
| pay::L6_dyn_pickup_2p0kg | 1.769 | 1.017 | 0.708 | 0.742 | 9.283 | PASS ≤ 1.50 |
| pay::L7_deep_squat_2p0kg | 1.439 | 0.930 | 0.745 | 0.747 | 12.820 | PASS ≤ 3.00 |
| pay::L8_torso_8kg_braking | 2.498 | 3.666 | 2.252 | 2.207 | 14.783 | PASS ≤ 3.00 |
| ws::S1_nominal::W1_tier1_yaw30 | 1.654 | 0.889 | 0.743 | 0.802 | 4.197 | — |
| ws::S1_nominal::W2_tier2_yaw30 | 2.604 | 1.394 | 1.137 | 1.218 | 5.347 | — |
| ws::S1_nominal::W3a_tier3_full_yaw0 | 3.638 | 1.946 | 1.457 | 1.687 | 5.508 | PASS ≤ 2.00 |
| ws::S1_nominal::W3a_tier3_full_yaw30 | 4.274 | 2.068 | 1.621 | 1.743 | 5.946 | PASS ≤ 2.00 |
| ws::S1_nominal::W3b_tier3_pure_squat | 2.142 | 1.606 | 1.166 | 1.469 | 3.774 | — |
| ws::S1_nominal::W4_dyn_squat_fixed_HAL | 1.660 | 1.540 | 0.983 | 1.110 | 4.108 | PASS ≤ 1.50 |
| ws::S1_nominal::W4_dyn_squat_mobile_HAL | 1.660 | 1.540 | 0.984 | 1.108 | 4.613 | PASS ≤ 1.50 |
| ws::S1_nominal::W5_low_pick_6dof | 2.051 | 1.285 | 0.950 | 1.021 | 6.169 | PASS ≤ 2.00 |
| ws::S1_nominal::W6_mobile_squat_cruise | 1.158 | 0.924 | 0.738 | 0.811 | 3.693 | PASS ≤ 1.20 |
| ws::S_REAL_SYSID::W1_tier1_yaw30 | 1.822 | 0.867 | 0.674 | 0.699 | 7.941 | — |
| ws::S_REAL_SYSID::W2_tier2_yaw30 | 2.952 | 1.254 | 1.027 | 1.082 | 9.789 | — |
| ws::S_REAL_SYSID::W3a_tier3_full_yaw0 | 3.951 | 1.823 | 1.409 | 1.571 | 14.145 | PASS ≤ 2.00 |
| ws::S_REAL_SYSID::W3a_tier3_full_yaw30 | 4.702 | 1.832 | 1.459 | 1.547 | 11.636 | PASS ≤ 2.00 |
| ws::S_REAL_SYSID::W3b_tier3_pure_squat | 2.190 | 1.403 | 1.047 | 1.147 | 13.423 | — |
| ws::S_REAL_SYSID::W4_dyn_squat_fixed_HAL | 1.962 | 1.308 | 0.936 | 1.013 | 11.863 | PASS ≤ 1.50 |
| ws::S_REAL_SYSID::W4_dyn_squat_mobile_HAL | 1.944 | 1.307 | 0.941 | 1.019 | 8.188 | PASS ≤ 1.50 |
| ws::S_REAL_SYSID::W5_low_pick_6dof | 2.281 | 1.594 | 1.085 | 1.124 | 10.695 | PASS ≤ 2.00 |
| ws::S_REAL_SYSID::W6_mobile_squat_cruise | 1.469 | 0.934 | 0.616 | 0.643 | 5.511 | PASS ≤ 1.20 |
