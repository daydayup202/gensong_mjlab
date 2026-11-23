import os
from dataclasses import asdict
from pathlib import Path
import json,torch,sys
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner,RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg
T='Mjlab-Gensong-EasyWheel-TwoWheel';cfg=load_env_cfg(T,play=True);cfg.scene.num_envs=32;cfg.seed=int(os.environ.get("EVAL_SEED", "1234"));cfg.commands['base_velocity'].resampling_time_range=(1e8,1e8);cfg.commands['base_velocity'].rel_standing_envs=0.;cfg.events['reset_robot_base'].params['velocity_range']['pitch']=(0.,0.)
a=load_rl_cfg(T);raw=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');env=RslRlVecEnvWrapper(raw,clip_actions=a.clip_actions);runner=MjlabOnPolicyRunner(env,asdict(a),device='cuda:0');runner.load(sys.argv[1],load_cfg={'actor':True},strict=True,map_location='cuda:0');policy=runner.get_inference_policy(device='cuda:0');robot=raw.scene['robot'];b,_=robot.find_bodies(('left_wheel_2','right_wheel_2'));ids=torch.arange(32,device='cuda:0');obs,_=env.reset();fractions=[0.];weights=torch.tensor(fractions,device='cuda:0').repeat_interleave(32)
root=robot.data.default_root_state.clone();root[:,:3]+=raw.scene.env_origins;root[:,2]+=(1.4-1.3243434)*weights;q2=root[:,3:7].clone();q4=torch.tensor([1.,0.,0.,0.],device='cuda:0');q=q2*(1-weights[:,None])+q4*weights[:,None];root[:,3:7]=q/q.norm(dim=1,keepdim=True);root[:,7:]=0;pos=robot.data.default_joint_pos.clone();velj=torch.zeros_like(pos)
targets={'joint_left_leg_3':0.,'joint_left_leg_4':.6544984695,'joint_left_leg_5':-1.308996939,'joint_right_leg_3':0.,'joint_right_leg_4':-.6544984695,'joint_right_leg_5':1.308996939}
for n,x in targets.items():
 j,_=robot.find_joints((n,));pos[:,j[0]]=pos[:,j[0]]*(1-weights)+x*weights
robot.write_root_state_to_sim(root,env_ids=ids);robot.write_joint_state_to_sim(pos,velj,env_ids=ids);raw.scene.write_data_to_sim();raw.sim.forward();raw.sim.sense();raw.observation_manager.reset(ids);v=raw.command_manager.get_term('base_velocity');v.vel_command_b[:]=0.;v.vel_command_b[:,0]=float(sys.argv[3]);v.vel_command_b[:,2]=float(sys.argv[4]);v.is_standing_env[:]=False;v.time_left[:]=1e8;raw.observation_manager.compute(update_history=True);obs=env.get_observations();dead=torch.zeros(32,dtype=torch.bool,device='cuda:0');heights=[];survive=[];errors=[];torques=[];jointforces=[]
with torch.inference_mode():
 generator=torch.Generator(device='cuda:0').manual_seed(cfg.seed+987)
 for i in range(1500):
  if i in (250, 750, 1250):
   angle=torch.rand(32,device='cuda:0',generator=generator)*2*torch.pi
   vel=robot.data.root_link_vel_w.clone();vel[:,0]+=.25*torch.cos(angle);vel[:,1]+=.25*torch.sin(angle);robot.write_root_link_velocity_to_sim(vel,env_ids=ids)
  obs,_,done,_=env.step(policy(obs));dead|=done.bool();survive.append((~dead).clone());heights.append(robot.data.body_link_pos_w[:,b,2].min(dim=1).values.clone());errors.append((robot.data.root_link_lin_vel_b[:,0]-float(sys.argv[3])).abs().add((robot.data.root_link_ang_vel_b[:,2]-float(sys.argv[4])).abs()).clone());torques.append(robot.data.qfrc_actuator.abs().amax(dim=1).clone());jointforces.append(robot.data.qfrc_actuator.abs().clone())
h=torch.stack(heights);v=torch.stack(survive);res={}
for k in range(1):
 sl=slice(k*32,(k+1)*32);alive=v[:,sl];lift=h[:,sl]>.105;res[str(fractions[k])]={'mean_velocity_error_last_2s':(float((torch.stack(errors)[-100:,sl]*alive[-100:]).sum()/alive[-100:].sum()) if alive[-100:].any() else None),'peak_actuator_force_all_joints':float(torch.stack(torques)[:,sl].masked_fill(~alive,0).max()),'survive_30s':float(alive[-1].float().mean()),'full_run_both_above_0105_fraction':float((lift&alive).float().mean()),'last_2s_both_above_0105_and_surviving':float((lift[-100:]&alive[-100:]).float().mean())}

forces=torch.stack(jointforces)
for k in range(1):
 sl=slice(k*32,(k+1)*32);alive=v[:,sl];per_joint={}
 for name in ('joint_left_leg_3','joint_left_leg_4','joint_right_leg_3','joint_right_leg_4'):
  j=robot.joint_names.index(name);f=forces[:,sl,j];per_joint[name]={'peak_nm':float(f.masked_fill(~alive,0).max()),'fraction_near_limit':float(((f>=264.33)&alive).sum()/alive.sum().clamp_min(1))}
 res[str(fractions[k])]['leg_motor_forces']=per_joint
Path(sys.argv[2]).write_text(json.dumps(res,indent=2)+'\n');print('RESULT_JSON='+json.dumps(res));env.close()
