# Gensong v3 pallet box transport

Start the v3 scene and live MPC/WBC box planner with:

```bash
roslaunch humanoid_controllers gensong_v3_box_transport.launch
```

The v3 scene exposes all 12 source and destination boxes as individually movable objects. The planner resolves a requested box against the scene by its center pose and publishes its selected MuJoCo body on `/transport_box/selected_body`. It chooses the outside pallet edge for the insertion plate from the selected box's actual pallet position and reports the chosen arm on `/transport_box/suction_arm_side`.

The source pallet has two layers. Move its four upper boxes first; then the four lower boxes are exposed and can be selected. Destination boxes are selectable too, so choose the intended target center explicitly with `/place_box_pose`.

## Pose contract

- Publish `/box_pose` as `geometry_msgs/PoseStamped` in `base_link`. Its pose is the selected box body's center and orientation; selection is matched against every free-jointed box in the scene. In v3, box bodies are aligned with the robot frame; the model rotates the box mesh and collision shape so the 554 mm edge runs along the pallet row.
- The planner transforms the requested pose to world coordinates, selects the closest movable box, then approaches from its outer Y edge. For upper-layer boxes, the 12 mm plate enters the 20 mm interlayer gap from that edge while the opposite plate clamps the box exterior. For lower-layer boxes, both plates clamp opposite side faces. The planner then lifts and carries the measured box pose.
- After the planner reports `HOLDING_OBJECT` on `/gensong_box_transport/status`, publish `/place_box_pose`, also as a `base_link` `PoseStamped`, for the desired box-center pose on the destination pallet.
- The planner drives the differential base to the placement station, locks it, lowers/releases the box, and returns the base and robot to their cached initial pose.

Use `/gensong_box_transport_status` to read planner state and `/reset_box_transport` to clear a fault before another request. Contact and pose feedback are available on `/transport_box/left_flat_pad_contact`, `/transport_box/right_flat_pad_contact`, `/transport_box/left_tray_support_contact`, `/transport_box/right_tray_support_contact`, `/transport_box/table_contact`, `/transport_box/neighbor_contact`, `/transport_box/neighbor_gap_y`, and `/transport_box/ground_truth_pose`.

The upper source layer has 20 mm between the lower boxes and their undersides, leaving 8 mm nominal clearance below the 12 mm insertion plate. The planner uses the selected box's measured height to choose the gap insertion or lower-layer two-sided clamp sequence.
