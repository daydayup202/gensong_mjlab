"""Interactive MuJoCo preview for the current two-policy switch prototype."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.viewer.native.viewer import NativeMujocoViewer

LIFT = 'logs/rsl_rl/gensong_two_wheel_v1/2026-11-13_13-27-21_curriculum_stage3/model_9996.pt'
RETURN = 'logs/rsl_rl/gensong_two_wheel_v1/2026-11-16_10-19-52_return_mild_disturbance_v1/model_17992.pt'
FOUR_JOINTS = {'joint_left_leg_3': 0., 'joint_left_leg_4': .6544984695, 'joint_left_leg_5': -1.308996939,
               'joint_right_leg_3': 0., 'joint_right_leg_4': -.6544984695, 'joint_right_leg_5': 1.308996939}


def reset_four_pose(env, env_ids):
  robot = env.scene['robot']
  root = robot.data.default_root_state[env_ids].clone()
  root[:, :3] += env.scene.env_origins[env_ids]
  root[:, 2] += 1.4 - 1.3243434
  root[:, 3:7] = torch.tensor([1., 0., 0., 0.], device=env.device)
  root[:, 7:] = 0.
  positions = robot.data.default_joint_pos[env_ids].clone()
  for name, value in FOUR_JOINTS.items():
    ids, _ = robot.find_joints((name,))
    positions[:, ids[0]] = value
  robot.write_root_state_to_sim(root, env_ids=env_ids)
  robot.write_joint_state_to_sim(positions, torch.zeros_like(positions), env_ids=env_ids)


class KeyboardSwitchPolicy:
  """Queue key presses in the viewer thread and apply them in the sim thread."""
  def __init__(self, env, lift, lower, blend_steps=25):
    self.env, self.lift, self.lower = env, lift, lower
    self.blend_steps = max(1, blend_steps)
    self.keys = deque()
    term = env.unwrapped.action_manager.get_term('joint_pos')
    targets = env.unwrapped.scene['robot'].data.default_joint_pos[:, term.target_ids].clone()
    for i, name in enumerate(term.target_names):
      if name in FOUR_JOINTS: targets[:, i] = FOUR_JOINTS[name]
    self.four_manual = (targets - term.offset) / term.scale
    self.reset()

  def reset(self):
    self.keys.clear()
    self.target = 0.
    self.blend = 0.
    self.vx = 0.
    self.wz = 0.
    self.ever_lifted = False

  def on_key(self, key):
    self.keys.append(key)

  def __call__(self, obs):
    while self.keys:
      key = self.keys.popleft()
      if key == ord('2'): self.target = self.blend = 1.; self.ever_lifted = True
      elif key == ord('4'): self.target = 0.
      elif key == ord('M'):
        self.target = 1. - self.target
        if self.target == 1.: self.blend = 1.; self.ever_lifted = True
      elif key == ord('W'): self.vx = min(.5, self.vx + .1)
      elif key == ord('S'): self.vx = max(-.5, self.vx - .1)
      elif key == ord('Q'): self.wz = min(.5, self.wz + .1)
      elif key == ord('E'): self.wz = max(-.5, self.wz - .1)
      elif key == ord('X'): self.vx = self.wz = 0.
      else: continue
      print(f'目标模式={"两轮" if self.target else "四轮"}  前进速度={self.vx:.2f} m/s  转向={self.wz:.2f} rad/s', flush=True)
    command = self.env.unwrapped.command_manager.get_term('base_velocity')
    command.vel_command_b[:, 0] = self.vx
    command.vel_command_b[:, 1] = 0.
    command.vel_command_b[:, 2] = self.wz
    command.is_standing_env[:] = False
    command.time_left[:] = 1.e8
    if not self.ever_lifted and self.target == 0. and self.vx == 0. and self.wz == 0.:
      action = torch.zeros((self.env.num_envs, self.env.unwrapped.action_manager.total_action_dim), device=self.env.unwrapped.device)
      action[:, :self.four_manual.shape[1]] = self.four_manual
      return action
    step = 1. / self.blend_steps
    self.blend += max(-step, min(step, self.target - self.blend))
    if self.blend <= 0.: return self.lower(obs)
    if self.blend >= 1.: return self.lift(obs)
    return self.blend * self.lift(obs) + (1. - self.blend) * self.lower(obs)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--headless-check', action='store_true')
  parser.add_argument('--return-checkpoint', default=RETURN)
  args = parser.parse_args()
  task = 'Mjlab-Gensong-EasyWheel-TwoWheel'
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 1
  cfg.seed = 1234
  cfg.commands['base_velocity'].resampling_time_range = (1.e8, 1.e8)
  cfg.commands['base_velocity'].rel_standing_envs = 0.
  cfg.events['reset_robot_base'].params['velocity_range']['pitch'] = (0., 0.)
  cfg.events['reset_keyboard_four_pose'] = EventTermCfg(func=reset_four_pose, mode='reset')
  agent = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  lift_runner = MjlabOnPolicyRunner(env, asdict(agent), device='cuda:0')
  lift_runner.load(LIFT, load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  return_runner = MjlabOnPolicyRunner(env, asdict(agent), device='cuda:0')
  return_runner.load(args.return_checkpoint, load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  policy = KeyboardSwitchPolicy(env, lift_runner.get_inference_policy(device='cuda:0'), return_runner.get_inference_policy(device='cuda:0'))
  obs, _ = env.reset()
  print('控制键: M 切换四轮/两轮，2 两轮，4 四轮；W/S 调整前后速度，Q/E 调整转向，X 停止；Enter 重置。', flush=True)
  if args.headless_check:
    with torch.inference_mode():
      for i in range(750):
        if i in (150, 450): policy.on_key(ord('M'))
        if i == 550: policy.on_key(ord('W'))
        if i == 575: policy.on_key(ord('S'))
        if i == 600: policy.on_key(ord('Q'))
        if i == 625: policy.on_key(ord('E'))
        if i == 650: policy.on_key(ord('X'))
        obs, _, done, _ = env.step(policy(obs))
        if done.any(): raise RuntimeError(f'环境在第 {i} 步重置')
      assert policy.target == 0. and policy.blend == 0. and policy.vx == 0. and policy.wz == 0.
      print('HEADLESS_KEYBOARD_CHECK_OK', flush=True)
    env.close()
    return
  try:
    NativeMujocoViewer(env, policy, key_callback=policy.on_key).run()
  finally:
    env.close()


if __name__ == '__main__':
  main()
