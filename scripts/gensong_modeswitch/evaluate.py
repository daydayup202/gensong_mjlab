"""Evaluate mode transitions and velocity tracking independently of rewards."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Mjlab-Gensong-EasyWheel-ModeSwitch"


def evaluate(checkpoint: str, device: str = "cuda:0", num_envs: int = 32, steps_per_phase: int = 200) -> dict:
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = num_envs
  cfg.seed = 1234
  cfg.commands["wheel_mode"].resampling_time_range = (1e8, 1e8)
  cfg.commands["base_velocity"].resampling_time_range = (1e8, 1e8)
  cfg.commands["base_velocity"].rel_standing_envs = 0.0
  agent = load_rl_cfg(TASK)
  raw = ManagerBasedRlEnv(cfg=cfg, device=device)
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent), device=device)
  runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)
  mode = raw.command_manager.get_term("wheel_mode")
  velocity = raw.command_manager.get_term("base_velocity")
  ids = torch.arange(num_envs, device=device)
  body_ids, _ = raw.scene["robot"].find_bodies(("left_wheel_2", "right_wheel_2"))
  scenarios = [("stationary", 0., 0.), ("forward", .3, 0.), ("backward", -.3, 0.), ("turn", 0., .3)]
  results = {}
  with torch.inference_mode():
    for name, vx, wz in scenarios:
      obs, _ = env.reset()
      failed = torch.zeros(num_envs, dtype=torch.bool, device=device)
      phase_results = []
      for target in (0., 1., 0.):
        mode.set_mode(ids, target)
        mode.time_left[:] = 1e8
        velocity.vel_command_b[:, 0] = vx
        velocity.vel_command_b[:, 1] = 0.
        velocity.vel_command_b[:, 2] = wz
        velocity.is_standing_env[:] = False
        velocity.time_left[:] = 1e8
        obs = env.get_observations()
        errs = []
        lifted = []
        for step in range(steps_per_phase):
          obs, _, done, _ = env.step(policy(obs))
          failed |= done.bool()
          if step >= steps_per_phase // 2:
            data = raw.scene["robot"].data
            errs.append((data.root_link_lin_vel_b[:, 0] - vx).abs() + (data.root_link_ang_vel_b[:, 2] - wz).abs())
            lifted.append(data.body_link_pos_w[:, body_ids, 2].min(dim=1).values > .105)
        height_fraction = torch.stack(lifted).float().mean(dim=0)
        appropriate = height_fraction > .8 if target else height_fraction < .2
        phase_results.append({"target": int(target), "success": float((appropriate & ~failed).float().mean()), "velocity_error": float(torch.stack(errs).mean())})
      results[name] = phase_results
  env.close()
  success = sum(p["success"] for phases in results.values() for p in phases) / 12
  error = sum(p["velocity_error"] for phases in results.values() for p in phases) / 12
  return {"score": success - min(error, 1.0) * 0.2, "success": success, "velocity_error": error, "scenarios": results}


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("checkpoint")
  parser.add_argument("--output", required=True)
  parser.add_argument("--task", default=TASK)
  parser.add_argument("--num-envs", type=int, default=32)
  parser.add_argument("--steps", type=int, default=200)
  args = parser.parse_args()
  TASK = args.task
  result = evaluate(args.checkpoint, num_envs=args.num_envs, steps_per_phase=args.steps)
  Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))
