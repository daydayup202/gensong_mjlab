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
manual=(target-term.offset)/term.scale;dead=torch.zeros(32,dtype=torch.bool,device='cuda:0');contact=[];heights=[];alive=[];forces=[];vx=[];yaw=[];action_jumps=[];previous=None;push_dv=float(os.environ.get("GENSONG_PUSH_DV", "0.15"));push_steps=tuple(int(s) for s in os.environ.get('GENSONG_PUSH_STEPS', '300,525').split(','));push_generator=torch.Generator(device="cuda:0").manual_seed(c.seed+1000)
with torch.inference_mode():
 for t in range(750):
  if t in push_steps:
   angle=torch.rand(32,device="cuda:0",generator=push_generator)*(2*torch.pi);velocity=robot.data.root_link_vel_w.clone();velocity[:,0]+=push_dv*torch.cos(angle);velocity[:,1]+=push_dv*torch.sin(angle);robot.write_root_link_velocity_to_sim(velocity,env_ids=ids)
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
valid=torch.stack(alive);contact=torch.stack(contact);h=torch.stack(heights);f=torch.stack(forces);vx=torch.stack(vx);yaw=torch.stack(yaw);jumps=torch.stack(action_jumps);eligible=(contact[100:150].float().mean(0)>.8)&valid[149];lift=(h[350:450]>.105).float().mean(0)>.8;lift &= valid[449];returned=(contact[650:750].float().mean(0)>.8)&valid[749];complete=eligible&lift&returned;results={'push_delta_velocity_m_s':push_dv,'push_steps':list(push_steps),'blend_steps':int(sys.argv[4]),'seed':c.seed,'num_envs':32,'vx_command':float(sys.argv[2]),'yaw_command':float(sys.argv[3]),'grounded_count':int(eligible.sum()),'lift_count':int((eligible&lift).sum()),'returned_count':int(complete.sum()),'survival_count':int((eligible&valid[-1]).sum()),'return_contact_fraction_last_2s_surviving':float((contact[-100:]&valid[-100:]).sum()/valid[-100:].sum().clamp_min(1)),'mean_vx_abs_error_return':float(((vx[450:]-float(sys.argv[2])).abs()*valid[450:]).sum()/valid[450:].sum().clamp_min(1)),'mean_yaw_abs_error_return':float(((yaw[450:]-float(sys.argv[3])).abs()*valid[450:]).sum()/valid[450:].sum().clamp_min(1)),'max_raw_action_jump_at_policy_switch':float(jumps[449].max()),'leg_force_peaks_nm':{n:float(f[:,:,robot.joint_names.index(n)].masked_fill(~valid,0).max()) for n in ('joint_left_leg_3','joint_left_leg_4','joint_right_leg_3','joint_right_leg_4')}};Path(sys.argv[1]).write_text(json.dumps(results,indent=2)+'\n');print('RESULT_JSON='+json.dumps(results));env.close()
