from dataclasses import asdict
import json, torch, sys
from pathlib import Path
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner,RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg
from mjlab.tasks.gensong_easywheel.mdp.rewards import _contact_body_indices
T='Mjlab-Gensong-EasyWheel-TwoWheel';c=load_env_cfg(T,play=True);c.scene.num_envs=32;c.seed=1234;c.commands['base_velocity'].resampling_time_range=(1e8,1e8);c.commands['base_velocity'].rel_standing_envs=0.;c.events['reset_robot_base'].params['velocity_range']['pitch']=(0.,0.)
a=load_rl_cfg(T);raw=ManagerBasedRlEnv(cfg=c,device='cuda:0');env=RslRlVecEnvWrapper(raw,clip_actions=a.clip_actions);runner=MjlabOnPolicyRunner(env,asdict(a),device='cuda:0');runner.load(sys.argv[1],load_cfg={'actor':True},strict=True,map_location='cuda:0');policy=runner.get_inference_policy(device='cuda:0');robot=raw.scene['robot'];term=raw.action_manager.get_term('joint_pos');sensor=raw.scene['contact_forces'];front=_contact_body_indices(sensor,('left_wheel_2','right_wheel_2'));rear=_contact_body_indices(sensor,('left_wheel_1','right_wheel_1'));b,_=robot.find_bodies(('left_wheel_2','right_wheel_2'));ids=torch.arange(32,device='cuda:0');obs,_=env.reset();q={'joint_left_leg_3':0.,'joint_left_leg_4':.6544984695,'joint_left_leg_5':-1.308996939,'joint_right_leg_3':0.,'joint_right_leg_4':-.6544984695,'joint_right_leg_5':1.308996939};v=raw.command_manager.get_term('base_velocity');v.vel_command_b[:]=0;v.vel_command_b[:,0]=float(sys.argv[3]);v.vel_command_b[:,2]=float(sys.argv[4]);v.is_standing_env[:]=False;v.time_left[:]=1e8;obs=env.get_observations();target=robot.data.default_joint_pos[:,term.target_ids].clone()
for i,name in enumerate(term.target_names):
 if name in q: target[:,i]=q[name]
manual=(target-term.offset)/term.scale;dead=torch.zeros(32,dtype=torch.bool,device='cuda:0');contact=[];heights=[];alive=[];forces=[]
with torch.inference_mode():
 for t in range(500):
  action=policy(obs)
  obs,_,done,_=env.step(action);dead|=done.bool();alive.append((~dead).clone()); f=sensor.data.force;contact.append(((torch.linalg.vector_norm(f[:,front],dim=-1)>1).all(1)&(torch.linalg.vector_norm(f[:,rear],dim=-1)>1).all(1)).clone());heights.append(robot.data.body_link_pos_w[:,b,2].min(1).values.clone());forces.append(robot.data.qfrc_actuator.abs().clone())
valid=torch.stack(alive);contact=torch.stack(contact);h=torch.stack(heights);f=torch.stack(forces);eligible=torch.ones(32,dtype=torch.bool,device='cuda:0');success=(contact[-100:].float().mean(0)>.8)&valid[-1];res={'eligible_two_wheel_count':int(eligible.sum()),'eligible_total':32,'successful_four_contact_count':int((success&eligible).sum()),'survived_count':int((valid[-1]&eligible).sum()),'mean_four_contact_fraction_last_2s':float(contact[-100:,eligible].float().mean()) if eligible.any() else None,'leg_force_peaks_nm':{n:float(f[:,eligible,robot.joint_names.index(n)].max()) if eligible.any() else None for n in ('joint_left_leg_3','joint_left_leg_4','joint_right_leg_3','joint_right_leg_4')}};Path(sys.argv[2]).write_text(json.dumps(res,indent=2)+'\n');print('RESULT_JSON='+json.dumps(res));env.close()
