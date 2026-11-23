"""Probe gradual two-wheel velocity commands after a stationary lift."""
import argparse, json
from dataclasses import asdict
from pathlib import Path
import torch
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.tasks.gensong_easywheel.mdp.rewards import _contact_body_indices
from unified_stage1_warm import make_warm_cfg

p=argparse.ArgumentParser(); p.add_argument('checkpoint');p.add_argument('output');p.add_argument('--seed',type=int,default=5001);p.add_argument('--vx',type=float,default=0.);p.add_argument('--wz',type=float,default=0.);a=p.parse_args()
cfg=make_warm_cfg(play=True);cfg.scene.num_envs=32;cfg.seed=a.seed
cfg.commands['wheel_mode'].resampling_time_range=(1e8,1e8);cfg.commands['base_velocity'].resampling_time_range=(1e8,1e8)
task='Mjlab-Gensong-EasyWheel-ModeSwitch'; agent=load_rl_cfg(task);raw=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');env=RslRlVecEnvWrapper(raw,clip_actions=agent.clip_actions);runner=MjlabOnPolicyRunner(env,asdict(agent),device='cuda:0');runner.load(a.checkpoint,load_cfg={'actor':True},strict=True,map_location='cuda:0');policy=runner.get_inference_policy(device='cuda:0')
robot=raw.scene['robot'];sensor=raw.scene['contact_forces'];rear=_contact_body_indices(sensor,('left_wheel_1','right_wheel_1'));bodies,_=robot.find_bodies(('left_wheel_2','right_wheel_2'));ids=torch.arange(32,device='cuda:0');mode=raw.command_manager.get_term('wheel_mode');vel=raw.command_manager.get_term('base_velocity');obs,_=env.reset();dead=torch.zeros(32,dtype=torch.bool,device='cuda:0');eligible=torch.ones_like(dead);speeds=[];yaws=[];heights=[];rear_ok=[];alive=[]
with torch.inference_mode():
 for t in range(1200):
  target=0. if t<300 else 1.
  if t in (0,300):mode.set_mode(ids,target);mode.time_left[:]=1e8
  ramp=max(0.,min(1.,(t-600)/200.));vel.vel_command_b[:]=0.;vel.vel_command_b[:,0]=a.vx*ramp;vel.vel_command_b[:,2]=a.wz*ramp;vel.is_standing_env[:]=False;vel.time_left[:]=1e8
  obs,_,done,_=env.step(policy(obs));dead |= done.bool()
  if t==599:
   contacts=torch.linalg.vector_norm(sensor.data.force,dim=-1)>1.; eligible=(~dead)&contacts[:,rear].all(1)&(robot.data.body_link_pos_w[:,bodies,2].min(1).values>.105)
  if t>=1000:
   contacts=torch.linalg.vector_norm(sensor.data.force,dim=-1)>1.;speeds.append(robot.data.root_link_lin_vel_b[:,0].clone());yaws.append(robot.data.root_link_ang_vel_b[:,2].clone());heights.append(robot.data.body_link_pos_w[:,bodies,2].min(1).values.clone());rear_ok.append(contacts[:,rear].all(1));alive.append((~dead).clone())
speed=torch.stack(speeds);yaw=torch.stack(yaws);h=torch.stack(heights);r=torch.stack(rear_ok);live=torch.stack(alive);valid=eligible&(~dead);mask=live&eligible.unsqueeze(0)
result={'seed':a.seed,'vx_target':a.vx,'wz_target':a.wz,'ramp_s':4.,'eligible_lift_count':int(eligible.sum()),'survived_count':int(valid.sum()),'mean_vx_surviving':float((speed*mask).sum()/mask.sum().clamp_min(1)),'mean_wz_surviving':float((yaw*mask).sum()/mask.sum().clamp_min(1)),'mean_abs_vx_error':float(((speed-a.vx).abs()*mask).sum()/mask.sum().clamp_min(1)),'mean_abs_wz_error':float(((yaw-a.wz).abs()*mask).sum()/mask.sum().clamp_min(1)),'two_wheel_valid_fraction_surviving':float((((h>.105)&r)&mask).sum()/mask.sum().clamp_min(1))}
Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print('RESULT_JSON='+json.dumps(result),flush=True);env.close()
