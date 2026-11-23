from dataclasses import asdict
import json, torch, sys, os
from pathlib import Path
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner,RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg
from mjlab.tasks.gensong_easywheel.mdp.rewards import _contact_body_indices
T='Mjlab-Gensong-EasyWheel-TwoWheel';c=load_env_cfg(T,play=True);c.scene.num_envs=32;c.seed=int(sys.argv[5]) if len(sys.argv)>5 else 1234;c.commands['base_velocity'].resampling_time_range=(1e8,1e8);c.commands['base_velocity'].rel_standing_envs=0.;c.events['reset_robot_base'].params['velocity_range']['pitch']=(0.,0.)
a=load_rl_cfg(T);raw=ManagerBasedRlEnv(cfg=c,device='cuda:0');env=RslRlVecEnvWrapper(raw,clip_actions=a.clip_actions);runner=MjlabOnPolicyRunner(env,asdict(a),device='cuda:0');runner.load(os.environ.get('GENSONG_LIFT_CHECKPOINT', 'logs/rsl_rl/gensong_two_wheel_v1/2026-11-13_13-27-21_curriculum_stage3/model_9996.pt'),load_cfg={'actor':True},strict=True,map_location='cuda:0');policy=runner.get_inference_policy(device='cuda:0');runner_return=MjlabOnPolicyRunner(env,asdict(a),device='cuda:0');runner_return.load(os.environ.get('GENSONG_RETURN_CHECKPOINT', 'logs/rsl_rl/gensong_two_wheel_v1/2026-11-13_19-02-36_return_four_v2/model_13994.pt'),load_cfg={'actor':True},strict=True,map_location='cuda:0');policy_return=runner_return.get_inference_policy(device='cuda:0');robot=raw.scene['robot'];term=raw.action_manager.get_term('joint_pos');sensor=raw.scene['contact_forces'];front=_contact_body_indices(sensor,('left_wheel_2','right_wheel_2'));rear=_contact_body_indices(sensor,('left_wheel_1','right_wheel_1'));b,_=robot.find_bodies(('left_wheel_2','right_wheel_2'));ids=torch.arange(32,device='cuda:0');obs,_=env.reset();root=robot.data.default_root_state.clone();root[:,:3]+=raw.scene.env_origins;root[:,2]+=1.4-1.3243434;root[:,3:7]=torch.tensor([1.,0.,0.,0.],device='cuda:0');root[:,7:]=0;pos=robot.data.default_joint_pos.clone();q={'joint_left_leg_3':0.,'joint_left_leg_4':.6544984695,'joint_left_leg_5':-1.308996939,'joint_right_leg_3':0.,'joint_right_leg_4':-.6544984695,'joint_right_leg_5':1.308996939}
for name,val in q.items():
 j,_=robot.find_joints((name,));pos[:,j[0]]=val
robot.write_root_state_to_sim(root,env_ids=ids);robot.write_joint_state_to_sim(pos,torch.zeros_like(pos),env_ids=ids);raw.scene.write_data_to_sim();raw.sim.forward();raw.sim.sense();raw.observation_manager.reset(ids);v=raw.command_manager.get_term('base_velocity');v.vel_command_b[:]=0;v.is_standing_env[:]=False;v.time_left[:]=1e8;raw.observation_manager.compute(update_history=True);obs=env.get_observations();target=robot.data.default_joint_pos[:,term.target_ids].clone()
for i,name in enumerate(term.target_names):
 if name in q: target[:,i]=q[name]
manual=(target-term.offset)/term.scale;dead=torch.zeros(32,dtype=torch.bool,device='cuda:0');contact=[];heights=[];alive=[];forces=[];vx=[];yaw=[];action_jumps=[];previous=None;saved_root=[];saved_q=[];saved_qd=[];saved_cmd=[]
with torch.inference_mode():
 for t in range(450):
  if t==150: v.vel_command_b[:,0]=float(sys.argv[2]);v.vel_command_b[:,2]=float(sys.argv[3]);v.time_left[:]=1e8
  blend_steps=int(sys.argv[4])
  if t<450: action=policy(obs)
  elif t<450+blend_steps:
   alpha=(t-449)/blend_steps;action=(1-alpha)*policy(obs)+alpha*policy_return(obs)
  else: action=policy_return(obs)
  if t<150: action[:]=0;action[:,:term.action_dim]=manual
  if previous is not None: action_jumps.append((action-previous).abs().amax(dim=1).clone())
  previous=action.clone()
  obs,_,done,_=env.step(action);dead|=done.bool();alive.append((~dead).clone()); f=sensor.data.force;contact.append(((torch.linalg.vector_norm(f[:,front],dim=-1)>1).all(1)&(torch.linalg.vector_norm(f[:,rear],dim=-1)>1).all(1)).clone());heights.append(robot.data.body_link_pos_w[:,b,2].min(1).values.clone());forces.append(robot.data.qfrc_actuator.abs().clone());vx.append(robot.data.root_link_lin_vel_b[:,0].clone());yaw.append(robot.data.root_link_ang_vel_b[:,2].clone())
  if t in (349,399,449):
   selected=(~dead)&(robot.data.body_link_pos_w[:,b,2].min(1).values>.105)
   pose=robot.data.root_link_pose_w.clone();pose[:,:3]-=raw.scene.env_origins
   root=torch.cat((pose,robot.data.root_link_vel_w),dim=1)
   saved_root.append(root[selected].cpu());saved_q.append(robot.data.joint_pos[selected].cpu());saved_qd.append(robot.data.joint_vel[selected].cpu());saved_cmd.append(v.vel_command_b[selected].cpu())
data={'root':torch.cat(saved_root),'joint_pos':torch.cat(saved_q),'joint_vel':torch.cat(saved_qd),'command':torch.cat(saved_cmd),'joint_names':list(robot.joint_names),'source_seed':c.seed};torch.save(data,sys.argv[1]);print('SAVED',len(data['root']),flush=True);env.close()
