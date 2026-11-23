import json, sys, torch, mjlab.tasks
from dataclasses import asdict
from pathlib import Path
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner,RslRlVecEnvWrapper
TASK='Mjlab-Gensong-EasyWheel-TwoWheelFolded'; ckpt=sys.argv[1]
results={}
for disturbed in (False,True):
 cfg=load_env_cfg(TASK,play=True);cfg.scene.num_envs=64;cfg.seed=2026; cfg.commands['base_velocity'].resampling_time_range=(1e8,1e8);cfg.commands['base_velocity'].rel_standing_envs=0.0
 if disturbed:
  cfg.events['reset_robot_base'].params['pose_range'].update({'roll':(-.05,.05),'pitch':(-.05,.05)})
  cfg.events['reset_robot_base'].params['velocity_range'].update({'x':(-.15,.15),'pitch':(-.3,.3)})
 a=load_rl_cfg(TASK); raw=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');env=RslRlVecEnvWrapper(raw,clip_actions=a.clip_actions);runner=MjlabOnPolicyRunner(env,asdict(a),device='cuda:0');runner.load(ckpt,load_cfg={'actor':True},strict=True,map_location='cuda:0'); policy=runner.get_inference_policy(device='cuda:0');cmd=raw.command_manager.get_term('base_velocity');idx,_=raw.scene['robot'].find_bodies(('left_wheel_2','right_wheel_2')); jidx,_=raw.scene['robot'].find_joints(('joint_left_leg_5','joint_right_leg_5'),preserve_order=True)
 for name,vx,wz in [('stationary',0.,0.),('forward',.4,0.),('backward',-.4,0.),('left',0.,.4),('right',0.,-.4)]:
  obs,_=env.reset();cmd.vel_command_b[:]=torch.tensor([vx,0.,wz],device='cuda:0');cmd.is_standing_env[:]=False;cmd.time_left[:]=1e8;obs=env.get_observations();failed=torch.zeros(64,dtype=torch.bool,device='cuda:0');valid=torch.zeros(64,device='cuda:0');errx=torch.zeros(64,device='cuda:0');errz=torch.zeros(64,device='cuda:0');n=0
  with torch.no_grad():
   for step in range(500):
    obs,_,done,_=env.step(policy(obs));failed|=done.bool();data=raw.scene['robot'].data
    if step>=100:
     valid+=((data.body_link_pos_w[:,idx,2].min(dim=1).values>.078) & (torch.abs(data.joint_pos[:,jidx] - torch.tensor([-.1,.1],device='cuda:0')).max(dim=1).values < .25)).float();errx+=(data.root_link_lin_vel_b[:,0]-vx).abs();errz+=(data.root_link_ang_vel_b[:,2]-wz).abs();n+=1
  results[f'{"perturbed" if disturbed else "nominal"}_{name}']={'survival':float((~failed).float().mean()),'survival_and_clearance':float(((~failed)&(valid/n>.9)).float().mean()),'mean_velocity_error_x':float((errx/n).mean()),'mean_velocity_error_yaw':float((errz/n).mean())}
  print('RESULT',name,disturbed,results[list(results)[-1]],flush=True)
 env.close()
Path('logs/training/gensong_folded_robustness.json').write_text(json.dumps(results,indent=2)+'\n')
