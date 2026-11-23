from dataclasses import asdict
import json, torch, sys, os
from pathlib import Path
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner,RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg
from mjlab.tasks.gensong_easywheel.mdp.rewards import _contact_body_indices
T='Mjlab-Gensong-EasyWheel-TwoWheel';c=load_env_cfg(T,play=True);c.scene.num_envs=32;c.seed=int(sys.argv[5]) if len(sys.argv)>5 else 1234;c.commands['base_velocity'].resampling_time_range=(1e8,1e8);c.commands['base_velocity'].rel_standing_envs=0.;c.events['reset_robot_base'].params['velocity_range']['pitch']=(0.,0.)
a=load_rl_cfg(T);raw=ManagerBasedRlEnv(cfg=c,device='cuda:0');env=RslRlVecEnvWrapper(raw,clip_actions=a.clip_actions);runner=MjlabOnPolicyRunner(env,asdict(a),device='cuda:0');runner.load(os.environ.get('GENSONG_LIFT_CHECKPOINT', 'logs/rsl_rl/gensong_two_wheel_v1/2026-11-16_16-45-53_lift_stationary_push_v1/model_11995.pt'),load_cfg={'actor':True},strict=True,map_location='cuda:0');policy=runner.get_inference_policy(device='cuda:0');runner_return=MjlabOnPolicyRunner(env,asdict(a),device='cuda:0');runner_return.load(os.environ.get('GENSONG_RETURN_CHECKPOINT', 'logs/rsl_rl/gensong_two_wheel_v1/2026-11-17_08-39-32_return_stationary_replay_v1/model_19991.pt'),load_cfg={'actor':True},strict=True,map_location='cuda:0');policy_return=runner_return.get_inference_policy(device='cuda:0');robot=raw.scene['robot'];term=raw.action_manager.get_term('joint_pos');sensor=raw.scene['contact_forces'];front=_contact_body_indices(sensor,('left_wheel_2','right_wheel_2'));rear=_contact_body_indices(sensor,('left_wheel_1','right_wheel_1'));b,_=robot.find_bodies(('left_wheel_2','right_wheel_2'));ids=torch.arange(32,device='cuda:0');obs,_=env.reset();root=robot.data.default_root_state.clone();root[:,:3]+=raw.scene.env_origins;root[:,2]+=1.4-1.3243434;root[:,3:7]=torch.tensor([1.,0.,0.,0.],device='cuda:0');root[:,7:]=0;pos=robot.data.default_joint_pos.clone();q={'joint_left_leg_3':0.,'joint_left_leg_4':.6544984695,'joint_left_leg_5':-1.308996939,'joint_right_leg_3':0.,'joint_right_leg_4':-.6544984695,'joint_right_leg_5':1.308996939}
for name,val in q.items():
 j,_=robot.find_joints((name,));pos[:,j[0]]=val
robot.write_root_state_to_sim(root,env_ids=ids);robot.write_joint_state_to_sim(pos,torch.zeros_like(pos),env_ids=ids);raw.scene.write_data_to_sim();raw.sim.forward();raw.sim.sense();raw.observation_manager.reset(ids);v=raw.command_manager.get_term('base_velocity');v.vel_command_b[:]=0;v.is_standing_env[:]=False;v.time_left[:]=1e8;raw.observation_manager.compute(update_history=True);obs=env.get_observations();target=robot.data.default_joint_pos[:,term.target_ids].clone()
for i,name in enumerate(term.target_names):
 if name in q: target[:,i]=q[name]
manual=(target-term.offset)/term.scale
runner_speed=MjlabOnPolicyRunner(env,asdict(a),device='cuda:0')
runner_speed.load(os.environ.get('GENSONG_SPEED_CHECKPOINT', 'logs/rsl_rl/gensong_two_wheel_v1/2026-11-17_00-30-24_two_wheel_speed_v1/model_11995.pt'),load_cfg={'actor':True},strict=True,map_location='cuda:0')
speed_policy=runner_speed.get_inference_policy(device='cuda:0')
speed=float(sys.argv[2]);blend_steps=int(sys.argv[4]);stop_blend_steps=int(os.environ.get('GENSONG_STOP_BLEND_STEPS', str(blend_steps)));dead=torch.zeros(32,dtype=torch.bool,device='cuda:0')
if not 1 <= stop_blend_steps <= 175:
 raise ValueError('GENSONG_STOP_BLEND_STEPS must be between 1 and 175')
heights=[];contacts=[];alive=[];velocities=[];planar_velocities=[];yaw_rates=[];commands=[]
stable_steps=torch.zeros(32,dtype=torch.long,device='cuda:0');balance_alpha=torch.zeros(32,device='cuda:0');lower_alpha=torch.zeros(32,device='cuda:0');balance_started=torch.zeros(32,dtype=torch.bool,device='cuda:0');balance_held=torch.zeros(32,dtype=torch.long,device='cuda:0')
with torch.inference_mode():
 for t in range(1725):
  if t<475: cmd=0.
  elif t<575: cmd=speed*(t-475)/100
  elif t<875: cmd=speed
  elif t<975: cmd=speed*(975-t)/100
  else: cmd=0.
  v.vel_command_b[:,0]=cmd;v.vel_command_b[:,2]=0.;v.time_left[:]=1e8
  if t<150:
   action=torch.zeros((32,raw.action_manager.total_action_dim),device='cuda:0');action[:,:term.action_dim]=manual
  elif t<450: action=policy(obs)
  elif t<450+blend_steps:
   alpha=(t-449)/blend_steps;action=(1-alpha)*policy(obs)+alpha*speed_policy(obs)
  else:
   planar_now=torch.linalg.vector_norm(robot.data.root_link_lin_vel_b[:,:2],dim=1)
   yaw_now=robot.data.root_link_ang_vel_b[:,2].abs()
   stationary=(planar_now<.1)&(yaw_now<.1)&(~dead)
   if t>=975: stable_steps=torch.where(stationary,stable_steps+1,torch.zeros_like(stable_steps))
   if t>=1125: balance_started|=stable_steps>=10
   balance_alpha=torch.where(balance_started,torch.clamp(balance_alpha+1./stop_blend_steps,max=1.),balance_alpha)
   speed_action=speed_policy(obs);balance_action=policy(obs)
   action=(1.-balance_alpha[:,None])*speed_action+balance_alpha[:,None]*balance_action
   balance_held=torch.where(balance_alpha>=1.,balance_held+1,torch.zeros_like(balance_held))
   ready=(balance_held>=75)&(stable_steps>=10)&(t>=1300)
   lower_alpha=torch.where(ready|(lower_alpha>0.),torch.clamp(lower_alpha+1./blend_steps,max=1.),lower_alpha)
   action=(1.-lower_alpha[:,None])*action+lower_alpha[:,None]*policy_return(obs)
  obs,_,done,_=env.step(action);dead|=done.bool();alive.append((~dead).clone())
  h=robot.data.body_link_pos_w[:,b,2].min(1).values;heights.append((h>.105).clone())
  f=sensor.data.force;contacts.append(((torch.linalg.vector_norm(f[:,front],dim=-1)>1).all(1)&(torch.linalg.vector_norm(f[:,rear],dim=-1)>1).all(1)).clone())
  velocities.append(robot.data.root_link_lin_vel_b[:,0].clone());planar_velocities.append(torch.linalg.vector_norm(robot.data.root_link_lin_vel_b[:,:2],dim=1).clone());yaw_rates.append(robot.data.root_link_ang_vel_b[:,2].abs().clone());commands.append(cmd)
alive=torch.stack(alive);height=torch.stack(heights);contact=torch.stack(contacts);vel=torch.stack(velocities);planar=torch.stack(planar_velocities);yaw_rates=torch.stack(yaw_rates)
grounded=(contact[100:150].float().mean(0)>.8)&(planar[100:150].mean(0)<.1)&(yaw_rates[100:150].mean(0)<.1)&alive[149]
lift=grounded&(height[350:450].float().mean(0)>.8)&alive[449]
run=lift&(height[675:875].float().mean(0)>.8)&alive[874]
stop=(planar[1250:1300].mean(0)<.1)&(yaw_rates[1250:1300].mean(0)<.1)&alive[1299]
returned=run&stop&(contact[1625:1725].float().mean(0)>.8)&alive[-1]
results={'seed':c.seed,'speed':speed,'num_envs':32,'grounded_count':int(grounded.sum()),'lift_count':int(lift.sum()),'high_speed_two_wheel_count':int(run.sum()),'stopped_count':int((run&stop).sum()),'returned_count':int(returned.sum()),'survival_count':int(alive[-1].sum()),'mean_speed_error_cruise':float(((vel[675:875]-speed).abs()*alive[675:875]).sum()/alive[675:875].sum().clamp_min(1)),'two_wheel_height_fraction_cruise':float((height[675:875]&alive[675:875]).float().mean()),'stop_mean_planar_speed':float(planar[1250:1300].mean()),'stop_mean_abs_yaw_rate':float(yaw_rates[1250:1300].mean()),'blend_steps':blend_steps,'stop_blend_steps':stop_blend_steps,'balance_started_count':int(balance_started.sum()),'return_started_count':int((lower_alpha>0).sum())}
Path(sys.argv[1]).write_text(json.dumps(results,indent=2)+'\n');print('RESULT_JSON='+json.dumps(results));env.close()
