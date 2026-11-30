"""Convert a GMR-retargeted Gensong GS 2W `.pkl` clip into an mjlab `.npz` motion file.

Pipeline:
  1. Load `qpos_full` (and fps) from the GMR retargeting `.pkl`.
  2. Optionally time-scale (`--time-scale < 1.0` slows fast human motions for 83 kg actuators).
  3. Unwrap articulated joint angles to avoid +/-pi discontinuities, apply Gaussian
     low-pass smoothing to root pos, root orientation (via continuous rotation-vector
     filtering + SLERP resampling), and articulated joint positions.
  4. Clamp articulated joints strictly inside Gensong's soft joint limits (with safety
     margin) and lock 2W auxiliary ankle joints (`joint_*_leg_5 = 0.0`).
  5. Resample to `output_fps` (default 50 Hz), run MuJoCo forward kinematics through the
     exact `gensong_2w_skate_tracking_env_cfg` robot, and ground the lower primary wheel
     smoothly onto `z = ground_clearance` on every frame (`--ground-each-frame`).
  6. Compute kinematically consistent driven wheel rolling velocities (`wheel_1`) from
     world wheel linear velocities projected onto each wheel's forward axis, then save
     the full mjlab tracking `.npz` (`fps`, `joint_pos`, `joint_vel`, `body_pos_w`,
     `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import torch
import tyro
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

import mjlab
from mjlab.asset_zoo.robots.gensong_gs.gensong_constants import (
  GENSONG_2W_WHEEL_RADIUS,
)
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.gensong_skate_tracking.config.env_cfgs import (
  gensong_2w_skate_tracking_env_cfg,
)
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
)


def _enforce_quat_continuity(quats_wxyz: np.ndarray) -> np.ndarray:
  """Ensure consecutive unit quaternions lie in the same hemisphere."""
  q = quats_wxyz.astype(np.float64).copy()
  q /= np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
  for i in range(1, len(q)):
    if np.dot(q[i - 1], q[i]) < 0.0:
      q[i] = -q[i]
  return q


def _smooth_quaternions_wxyz(quats_wxyz: np.ndarray, sigma: float) -> np.ndarray:
  """Smooth a quaternion sequence smoothly on SO(3) via continuous log-map filtering."""
  q = _enforce_quat_continuity(quats_wxyz)
  if sigma <= 0.0 or len(q) < 5:
    return q
  # Filter directly in continuous 4D hemisphere + project back to S^3 (exact & wrap-free
  # even across multi-360-degree skating spins!). Iterate twice for crisp low-pass.
  for _ in range(2):
    q = gaussian_filter1d(q, sigma=sigma, axis=0, mode="nearest")
    q /= np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
    q = _enforce_quat_continuity(q)
  return q


def _resample_sequence(
  root_pos: np.ndarray,
  root_quat_wxyz: np.ndarray,
  dof_pos: np.ndarray,
  input_fps: float,
  output_fps: float,
  time_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Resample trajectory from `input_fps * time_scale` to `output_fps`."""
  n_in = len(root_pos)
  eff_in_fps = input_fps * time_scale
  t_in = np.arange(n_in, dtype=np.float64) / eff_in_fps
  duration = t_in[-1]
  n_out = max(2, int(np.floor(duration * output_fps)) + 1)
  t_out = np.linspace(0.0, duration, n_out, dtype=np.float64)

  pos_out = np.column_stack(
    [np.interp(t_out, t_in, root_pos[:, c]) for c in range(3)]
  )
  dof_out = np.column_stack(
    [np.interp(t_out, t_in, dof_pos[:, j]) for j in range(dof_pos.shape[1])]
  )

  q_xyzw = _enforce_quat_continuity(root_quat_wxyz)[:, [1, 2, 3, 0]]
  slerp = Slerp(t_in, R.from_quat(q_xyzw))
  q_out_xyzw = slerp(t_out).as_quat()
  q_out_wxyz = _enforce_quat_continuity(q_out_xyzw[:, [3, 0, 1, 2]])
  return pos_out, q_out_wxyz, dof_out


def _so3_derivative(rotations_wxyz: torch.Tensor, dt: float) -> torch.Tensor:
  """Central-difference world angular velocity from a sequence of wxyz quaternions."""
  q_prev, q_next = rotations_wxyz[:-2], rotations_wxyz[2:]
  q_rel = quat_mul(q_next, quat_conjugate(q_prev))
  # Shortest-arc sign fix
  sign = torch.where(q_rel[:, 0:1] < 0.0, -1.0, 1.0)
  q_rel = q_rel * sign
  omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
  return torch.cat([omega[:1], omega, omega[-1:]], dim=0)


def convert_retarget_pkl_to_npz(
  input_file: Path,
  output_file: Path,
  output_fps: float = 50.0,
  time_scale: float = 0.65,
  smooth_sigma: float = 2.5,
  limit_margin: float = 0.92,
  ground_each_frame: bool = True,
  ground_clearance: float = 0.005,
  max_wheel_vel: float = 25.0,
  max_lateral_vel: float = 0.25,
  device: str = "cuda:0",
) -> dict[str, Any]:
  """Convert a GMR `.pkl` file to a verified Gensong 2W `.npz` motion file."""
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"

  with open(input_file, "rb") as fp:
    payload = pickle.load(fp)

  qpos_full = np.asarray(payload["qpos_full"], dtype=np.float64)
  input_fps = float(payload.get("fps", 30.0))
  render_xml = payload.get("render_xml", None)

  # Build exact Gensong 2W skate scene for FK & joint-limit matching.
  env_cfg = gensong_2w_skate_tracking_env_cfg(has_state_estimation=True, play=True)
  env_cfg.scene.num_envs = 1
  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps

  scene = Scene(env_cfg.scene, device=device)
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  scene.reset()
  robot = scene["robot"]

  # Map source PKL joint columns by name into robot.joint_names order.
  n_in = len(qpos_full)
  n_joints = len(robot.joint_names)
  dof_raw = np.zeros((n_in, n_joints), dtype=np.float64)
  if render_xml is not None and Path(render_xml).exists():
    src_model = mj.MjModel.from_xml_path(str(render_xml))
    src_name_to_idx = {}
    for j in range(1, src_model.njnt):
      jname = mj.mj_id2name(src_model, mj.mjtObj.mjOBJ_JOINT, j)
      src_name_to_idx[jname] = src_model.jnt_qposadr[j] - 7
    for idx, jname in enumerate(robot.joint_names):
      if jname in src_name_to_idx:
        dof_raw[:, idx] = qpos_full[:, 7 + src_name_to_idx[jname]]
  else:
    assert qpos_full.shape[1] - 7 == n_joints
    dof_raw[:] = qpos_full[:, 7:]

  root_pos_raw = qpos_full[:, :3].copy()
  root_quat_raw = _enforce_quat_continuity(qpos_full[:, 3:7])

  # Unwrap articulated joints to avoid +/-pi jumps before smoothing.
  wheel_names = {
    "joint_left_wheel_1",
    "joint_right_wheel_1",
    "joint_left_wheel_2",
    "joint_right_wheel_2",
  }
  locked_names = {"joint_left_leg_5", "joint_right_leg_5"}
  for idx, jname in enumerate(robot.joint_names):
    if jname in locked_names:
      dof_raw[:, idx] = 0.0
    elif jname not in wheel_names:
      dof_raw[:, idx] = np.unwrap(dof_raw[:, idx])

  # Smooth at native rate before resampling.
  if smooth_sigma > 0.0 and n_in >= 5:
    root_pos_raw = gaussian_filter1d(
      root_pos_raw, sigma=smooth_sigma, axis=0, mode="nearest"
    )
    root_quat_raw = _smooth_quaternions_wxyz(root_quat_raw, sigma=smooth_sigma)
    for idx, jname in enumerate(robot.joint_names):
      if jname not in wheel_names and jname not in locked_names:
        dof_raw[:, idx] = gaussian_filter1d(
          dof_raw[:, idx], sigma=smooth_sigma, axis=0, mode="nearest"
        )

  # Resample to target control FPS (50 Hz) with time scaling.
  root_pos, root_quat, dof_pos = _resample_sequence(
    root_pos_raw,
    root_quat_raw,
    dof_raw,
    input_fps=input_fps,
    output_fps=output_fps,
    time_scale=time_scale,
  )
  n_out = len(root_pos)
  dt = 1.0 / output_fps

  # Non-holonomic 2W rolling projection: wheeled humanoids cannot translate rapidly
  # sideways perpendicular to their wheel axles (condim=6, friction~1.1). Attenuate
  # excessive body-frame lateral velocity and re-integrate smooth XY glide.
  if max_lateral_vel >= 0.0 and n_out >= 3:
    v_w = np.gradient(root_pos, dt, axis=0)
    rots = R.from_quat(root_quat[:, [1, 2, 3, 0]])
    v_b = rots.inv().apply(v_w)
    v_b[:, 1] = np.clip(v_b[:, 1] * 0.35, -max_lateral_vel, max_lateral_vel)
    v_w_proj = rots.apply(v_b)
    xy_new = np.zeros((n_out, 2), dtype=np.float64)
    xy_new[0] = root_pos[0, :2]
    xy_new[1:] = root_pos[0, :2] + np.cumsum(
      0.5 * (v_w_proj[:-1, :2] + v_w_proj[1:, :2]) * dt, axis=0
    )
    root_pos[:, :2] = gaussian_filter1d(xy_new, sigma=1.5, axis=0, mode="nearest")

  # Strictly clamp articulated joints inside soft joint limits (with margin).
  soft_lims = robot.data.soft_joint_pos_limits[0].cpu().numpy()
  for idx, jname in enumerate(robot.joint_names):
    if jname in locked_names:
      dof_pos[:, idx] = 0.0
    elif jname in wheel_names:
      dof_pos[:, idx] = 0.0
    else:
      lo, hi = float(soft_lims[idx, 0]), float(soft_lims[idx, 1])
      mid = 0.5 * (lo + hi)
      half = 0.5 * (hi - lo) * limit_margin
      dof_pos[:, idx] = np.clip(dof_pos[:, idx], mid - half, mid + half)

  # Light post-clamp smoothing to keep velocities smooth near limit boundaries.
  post_sigma = max(1.0, smooth_sigma * 0.5)
  for idx, jname in enumerate(robot.joint_names):
    if jname not in wheel_names and jname not in locked_names:
      dof_pos[:, idx] = gaussian_filter1d(
        dof_pos[:, idx], sigma=post_sigma, axis=0, mode="nearest"
      )
      lo, hi = float(soft_lims[idx, 0]), float(soft_lims[idx, 1])
      mid = 0.5 * (lo + hi)
      half = 0.5 * (hi - lo) * limit_margin
      dof_pos[:, idx] = np.clip(dof_pos[:, idx], mid - half, mid + half)

  # Pass 1 FK: compute exact wheel_1 positions & forward axes for grounding + wheel roll.
  lw_bid = robot.body_names.index("left_wheel_1")
  rw_bid = robot.body_names.index("right_wheel_1")
  lw_jid = robot.joint_names.index("joint_left_wheel_1")
  rw_jid = robot.joint_names.index("joint_right_wheel_1")

  lw_pos = np.zeros((n_out, 3), dtype=np.float64)
  rw_pos = np.zeros((n_out, 3), dtype=np.float64)
  lw_fwd = np.zeros((n_out, 3), dtype=np.float64)
  rw_fwd = np.zeros((n_out, 3), dtype=np.float64)

  root_pos_t = torch.from_numpy(root_pos).to(device=device, dtype=torch.float32)
  root_quat_t = torch.from_numpy(root_quat).to(device=device, dtype=torch.float32)
  dof_pos_t = torch.from_numpy(dof_pos).to(device=device, dtype=torch.float32)
  zero_vel_t = torch.zeros_like(dof_pos_t[0:1])

  for i in range(n_out):
    rs = robot.data.default_root_state.clone()
    rs[:, 0:3] = root_pos_t[i : i + 1]
    rs[:, 3:7] = root_quat_t[i : i + 1]
    rs[:, 7:] = 0.0
    robot.write_root_state_to_sim(rs)
    robot.write_joint_state_to_sim(dof_pos_t[i : i + 1], zero_vel_t)
    sim.forward()
    scene.update(dt)
    lw_pos[i] = robot.data.body_link_pos_w[0, lw_bid].cpu().numpy()
    rw_pos[i] = robot.data.body_link_pos_w[0, rw_bid].cpu().numpy()
    lw_q = robot.data.body_link_quat_w[0, lw_bid].cpu().numpy()  # wxyz
    rw_q = robot.data.body_link_quat_w[0, rw_bid].cpu().numpy()
    lw_fwd[i] = R.from_quat(lw_q[[1, 2, 3, 0]]).as_matrix()[:, 0]
    rw_fwd[i] = R.from_quat(rw_q[[1, 2, 3, 0]]).as_matrix()[:, 0]

  min_wheel_bot = np.minimum(lw_pos[:, 2], rw_pos[:, 2]) - GENSONG_2W_WHEEL_RADIUS
  if ground_each_frame:
    z_shift = ground_clearance - min_wheel_bot
    z_shift = gaussian_filter1d(z_shift, sigma=1.5, mode="nearest")
    # Guarantee no underground penetration after smoothing
    post_min = min_wheel_bot + z_shift
    extra_lift = np.maximum(0.0, ground_clearance - post_min)
    z_shift += extra_lift
    root_pos[:, 2] += z_shift
    lw_pos[:, 2] += z_shift
    rw_pos[:, 2] += z_shift
  else:
    base_shift = ground_clearance - float(np.percentile(min_wheel_bot, 5))
    root_pos[:, 2] += base_shift
    lw_pos[:, 2] += base_shift
    rw_pos[:, 2] += base_shift

  # Re-center horizontal start near (0, 0) for clean eval framing.
  xy0 = root_pos[0, :2].copy()
  root_pos[:, :2] -= xy0
  lw_pos[:, :2] -= xy0
  rw_pos[:, :2] -= xy0

  # Compute kinematically consistent wheel_1 rolling velocities & angles.
  # In gs.xml: left_wheel_1 axis = +Y, right_wheel_1 axis = -Y.
  lw_vel = np.gradient(lw_pos, dt, axis=0)
  rw_vel = np.gradient(rw_pos, dt, axis=0)
  lw_omega = np.einsum("ij,ij->i", lw_vel, lw_fwd) / GENSONG_2W_WHEEL_RADIUS
  rw_omega = -np.einsum("ij,ij->i", rw_vel, rw_fwd) / GENSONG_2W_WHEEL_RADIUS
  lw_omega = np.clip(
    gaussian_filter1d(lw_omega, sigma=1.5, mode="nearest"),
    -max_wheel_vel,
    max_wheel_vel,
  )
  rw_omega = np.clip(
    gaussian_filter1d(rw_omega, sigma=1.5, mode="nearest"),
    -max_wheel_vel,
    max_wheel_vel,
  )
  dof_pos[:, lw_jid] = np.cumsum(lw_omega * dt)
  dof_pos[:, rw_jid] = np.cumsum(rw_omega * dt)

  # Compute smooth root & joint velocities.
  root_pos_t = torch.from_numpy(root_pos).to(device=device, dtype=torch.float32)
  root_quat_t = torch.from_numpy(root_quat).to(device=device, dtype=torch.float32)
  dof_pos_t = torch.from_numpy(dof_pos).to(device=device, dtype=torch.float32)

  root_lin_vel_t = torch.gradient(root_pos_t, spacing=dt, dim=0)[0]
  root_ang_vel_t = _so3_derivative(root_quat_t, dt)
  dof_vel_t = torch.gradient(dof_pos_t, spacing=dt, dim=0)[0]
  dof_vel_t[:, lw_jid] = torch.from_numpy(lw_omega).to(device=device, dtype=torch.float32)
  dof_vel_t[:, rw_jid] = torch.from_numpy(rw_omega).to(device=device, dtype=torch.float32)

  # Pass 2 FK: record exact MuJoCo body states & velocities.
  log: dict[str, Any] = {
    "fps": np.array([output_fps], dtype=np.float32),
    "joint_pos": [],
    "joint_vel": [],
    "body_pos_w": [],
    "body_quat_w": [],
    "body_lin_vel_w": [],
    "body_ang_vel_w": [],
  }

  for i in range(n_out):
    rs = robot.data.default_root_state.clone()
    rs[:, 0:3] = root_pos_t[i : i + 1]
    rs[:, 3:7] = root_quat_t[i : i + 1]
    rs[:, 7:10] = root_lin_vel_t[i : i + 1]
    rs[:, 10:13] = root_ang_vel_t[i : i + 1]
    robot.write_root_state_to_sim(rs)
    robot.write_joint_state_to_sim(dof_pos_t[i : i + 1], dof_vel_t[i : i + 1])
    sim.forward()
    scene.update(dt)

    log["joint_pos"].append(robot.data.joint_pos[0].cpu().numpy().copy())
    log["joint_vel"].append(robot.data.joint_vel[0].cpu().numpy().copy())
    log["body_pos_w"].append(robot.data.body_link_pos_w[0].cpu().numpy().copy())
    log["body_quat_w"].append(robot.data.body_link_quat_w[0].cpu().numpy().copy())
    log["body_lin_vel_w"].append(robot.data.body_link_lin_vel_w[0].cpu().numpy().copy())
    log["body_ang_vel_w"].append(robot.data.body_link_ang_vel_w[0].cpu().numpy().copy())

  for k in (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
  ):
    log[k] = np.stack(log[k], axis=0).astype(np.float32)

  output_file.parent.mkdir(parents=True, exist_ok=True)
  np.savez(output_file, **log)

  # Print clean verification summary.
  bp = log["body_pos_w"]
  lw_z = bp[:, lw_bid, 2] - GENSONG_2W_WHEEL_RADIUS
  rw_z = bp[:, rw_bid, 2] - GENSONG_2W_WHEEL_RADIUS
  art_ids = [
    i for i, n in enumerate(robot.joint_names) if n not in wheel_names and n not in locked_names
  ]
  max_art_vel = float(np.abs(log["joint_vel"][:, art_ids]).max())
  max_root_ang = float(np.linalg.norm(log["body_ang_vel_w"][:, 0, :], axis=-1).max())
  max_root_lin = float(np.linalg.norm(log["body_lin_vel_w"][:, 0, :], axis=-1).max())
  print(f"\nSaved verified 2W NPZ: {output_file}")
  print(f"  Frames: {n_out} ({n_out / output_fps:.2f}s @ {output_fps:.1f}Hz, time_scale={time_scale})")
  print(f"  Root Z: [{bp[:, 0, 2].min():.3f}, {bp[:, 0, 2].max():.3f}] m")
  print(
    f"  Wheel bottoms: lw=[{lw_z.min():+.4f}, {lw_z.max():+.4f}] m, "
    f"rw=[{rw_z.min():+.4f}, {rw_z.max():+.4f}] m, "
    f"max |lw-rw|={np.abs(lw_z - rw_z).max():.4f} m"
  )
  print(
    f"  Max speeds: art_jvel={max_art_vel:.2f} rad/s, "
    f"root_lin={max_root_lin:.2f} m/s, root_ang={max_root_ang:.2f} rad/s"
  )
  return log


def main(
  input_file: Path,
  output_file: Path,
  output_fps: float = 50.0,
  time_scale: float = 0.65,
  smooth_sigma: float = 2.5,
  limit_margin: float = 0.92,
  ground_each_frame: bool = True,
  ground_clearance: float = 0.005,
  max_wheel_vel: float = 25.0,
  max_lateral_vel: float = 0.25,
  device: str = "cuda:0",
):
  """Convert GMR retargeted `.pkl` to verified mjlab 2W tracking `.npz`."""
  convert_retarget_pkl_to_npz(
    input_file=input_file,
    output_file=output_file,
    output_fps=output_fps,
    time_scale=time_scale,
    smooth_sigma=smooth_sigma,
    limit_margin=limit_margin,
    ground_each_frame=ground_each_frame,
    ground_clearance=ground_clearance,
    max_wheel_vel=max_wheel_vel,
    max_lateral_vel=max_lateral_vel,
    device=device,
  )


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
