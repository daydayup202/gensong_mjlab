"""Export and archive a self-contained deployment release for Gensong EasyWheel ModeSwitch v23."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import onnx
import onnxruntime as ort
import torch
import yaml

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.registry import load_rl_cfg
from unified_stage1_warm import make_warm_cfg


RUN_DIR = Path(
  '/home/robot-zhao/work/gensong_mjlab/logs/rsl_rl/gensong_unified_v1/'
  '2026-11-23_07-32-37_stage2_doubletap_preload_v23'
)
CKPT_PATH = RUN_DIR / 'model_2000.pt'
RELEASE_DIR = Path(
  '/home/robot-zhao/work/gensong_mjlab/releases/gensong_easywheel_modeswitch_v23_model2000'
)


def main() -> None:
  task = 'Mjlab-Gensong-EasyWheel-ModeSwitch'
  RELEASE_DIR.mkdir(parents=True, exist_ok=True)
  val_out = RELEASE_DIR / 'validation'
  val_out.mkdir(parents=True, exist_ok=True)

  # 1. Build play environment & load checkpoint
  cfg = make_warm_cfg(play=True)
  cfg.scene.num_envs = 4
  agent_cfg = load_rl_cfg(task)

  raw_env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
  runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device='cuda:0')
  runner.load(str(CKPT_PATH), load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  policy_fn = runner.get_inference_policy(device='cuda:0')

  # 2. Export ONNX (includes obs_normalizer + deterministic MLP mean)
  onnx_path = RELEASE_DIR / 'policy.onnx'
  runner.export_policy_to_onnx(str(RELEASE_DIR), filename='policy.onnx', verbose=False)

  # Attach rich metadata to ONNX
  base_meta = get_base_metadata(raw_env, run_path='gensong_unified_v1/v23_model_2000')
  base_meta['task'] = task
  base_meta['version'] = 'v23_model_2000'
  base_meta['control_dt'] = float(raw_env.step_dt)
  base_meta['sim_dt'] = float(raw_env.physics_dt)
  base_meta['decimation'] = int(cfg.decimation)
  clip_actions = 15.0 if agent_cfg.clip_actions is None else float(agent_cfg.clip_actions)
  base_meta['clip_actions'] = clip_actions
  attach_metadata_to_onnx(str(onnx_path), base_meta)
  onnx.checker.check_model(str(onnx_path))

  # 3. Export TorchScript (CPU standalone module from the same as_onnx wrapper)
  onnx_wrapper = runner.alg.get_policy().as_onnx(verbose=False).to('cpu').eval()
  dummy_in = onnx_wrapper.get_dummy_inputs()
  jit_path = RELEASE_DIR / 'policy_jit.pt'
  with torch.no_grad():
    traced = torch.jit.trace(onnx_wrapper, dummy_in)
    traced.save(str(jit_path))

  # 4. Numerical parity check: PyTorch policy vs ONNX Runtime vs TorchScript on real rollout obs
  env.reset()
  obs = env.get_observations()
  with torch.no_grad():
    pt_out = policy_fn(obs).detach().cpu().numpy()

  # Extract flat actor input matching runner's obs_groups['actor'] = ('actor', 'obsHistory', 'commands')
  obs_flat = torch.cat([obs['actor'], obs['obsHistory'], obs['commands']], dim=-1).detach().cpu()

  sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
  in_name = sess.get_inputs()[0].name
  out_name = sess.get_outputs()[0].name
  ort_outs = []
  for i in range(obs_flat.shape[0]):
    y = sess.run([out_name], {in_name: obs_flat[i : i + 1].numpy()})[0]
    ort_outs.append(y)
  ort_out = torch.from_numpy(ort_outs[0]).numpy() if len(ort_outs) == 1 else torch.cat([torch.from_numpy(x) for x in ort_outs], dim=0).numpy()

  loaded_jit = torch.jit.load(str(jit_path), map_location='cpu').eval()
  with torch.no_grad():
    jit_out = loaded_jit(obs_flat).numpy()

  max_err_onnx = float(abs(pt_out - ort_out).max())
  max_err_jit = float(abs(pt_out - jit_out).max())
  print(f'[EXPORT] ONNX verified: input={in_name}{tuple(sess.get_inputs()[0].shape)} -> output={out_name}{tuple(sess.get_outputs()[0].shape)}, max_abs_err={max_err_onnx:.2e}')
  print(f'[EXPORT] TorchScript verified: max_abs_err={max_err_jit:.2e}')
  assert max_err_onnx < 1e-4, f'ONNX mismatch too large: {max_err_onnx}'
  assert max_err_jit < 1e-4, f'TorchScript mismatch too large: {max_err_jit}'

  # 5. Extract full deployment specification
  robot = raw_env.scene['robot']
  jpos_term = raw_env.action_manager.get_term('joint_pos')
  jvel_term = raw_env.action_manager.get_term('joint_vel')

  def _to_list(val):
    if isinstance(val, torch.Tensor):
      return val[0].detach().cpu().tolist() if val.ndim > 1 else val.detach().cpu().tolist()
    if isinstance(val, (list, tuple)):
      return list(val)
    return float(val)

  obs_mgr = raw_env.observation_manager
  obs_layout = {}
  for grp in ('actor', 'obsHistory', 'commands'):
    terms = obs_mgr.active_terms[grp]
    dims = obs_mgr.group_obs_term_dim[grp]
    obs_layout[grp] = [
      {'term': t, 'shape': list(d) if isinstance(d, (tuple, list)) else [int(d)]}
      for t, d in zip(terms, dims)
    ]

  # Actuator table in natural robot joint order
  jname_to_ctrl = {act.target.split('/')[-1]: act.id for act in robot.spec.actuators}
  actuators = []
  for j_idx, jname in enumerate(robot.joint_names):
    cid = jname_to_ctrl.get(jname)
    if cid is None:
      continue
    kp = float(raw_env.sim.mj_model.actuator_gainprm[cid, 0])
    kd = float(-raw_env.sim.mj_model.actuator_biasprm[cid, 2])
    flim = raw_env.sim.mj_model.actuator_forcerange[cid].tolist()
    actuators.append({
      'joint_name': jname,
      'joint_index': j_idx,
      'ctrl_id': int(cid),
      'kp': kp,
      'kd': kd,
      'force_range': flim,
      'default_pos': float(robot.data.default_joint_pos[0, j_idx].cpu()),
    })

  # Load verified double-seed metrics
  v23_val = RUN_DIR / 'validation_v23'
  rob_7 = json.loads((v23_val / 'robust_7001.json').read_text())
  rob_8 = json.loads((v23_val / 'robust_8001.json').read_text())
  d4_5 = json.loads((v23_val / 'drive_0p4_5001.json').read_text())
  d4_6 = json.loads((v23_val / 'drive_0p4_6001.json').read_text())
  d8_5 = json.loads((v23_val / 'drive_0p8_5001.json').read_text())
  d8_6 = json.loads((v23_val / 'drive_0p8_6001.json').read_text())
  audit = json.loads((v23_val / 'v23_push_highspeed_dr.audit.json').read_text())

  cases_7 = {c['case']: c['alive'] for c in rob_7['cases']}
  cases_8 = {c['case']: c['alive'] for c in rob_8['cases']}
  rob_double = {k: f"{cases_7[k] + cases_8[k]}/64" for k in cases_7}

  spec = {
    'release_name': 'gensong_easywheel_modeswitch_v23_model2000',
    'task': task,
    'source_checkpoint': str(CKPT_PATH),
    'training_script': 'scripts/gensong_modeswitch/train_unified_robust_v23.py',
    'timing': {
      'sim_dt_s': float(raw_env.physics_dt),
      'decimation': int(cfg.decimation),
      'control_dt_s': float(raw_env.step_dt),
      'control_hz': round(1.0 / float(raw_env.step_dt), 2),
    },
    'policy_io': {
      'input_name': in_name,
      'input_dim': int(obs_flat.shape[-1]),
      'input_group_order': ['actor', 'obsHistory', 'commands'],
      'output_name': out_name,
      'output_dim': int(pt_out.shape[-1]),
      'clip_actions': clip_actions,
      'includes_obs_normalizer': True,
      'onnx_max_abs_err': max_err_onnx,
      'jit_max_abs_err': max_err_jit,
    },
    'observation_layout': obs_layout,
    'action_layout': {
      'joint_pos': {
        'joint_names': list(jpos_term.target_names),
        'dim': int(jpos_term.action_dim),
        'scale': _to_list(jpos_term._scale),
        'offset': _to_list(jpos_term._offset),
      },
      'joint_vel': {
        'joint_names': list(jvel_term.target_names),
        'dim': int(jvel_term.action_dim),
        'scale': _to_list(jvel_term._scale),
        'offset': _to_list(jvel_term._offset),
      },
    },
    'recommended_command_limits': {
      'vx_mps': [-1.0, 1.0],
      'wz_4w_radps': [-0.6, 0.6],
      'wz_2w_radps': [-0.8, 0.8],
      'wheel_mode': {'four_wheel': 0.0, 'two_wheel': 1.0},
    },
    'actuators': actuators,
    'verified_metrics_double_seed': {
      'switch_all_6_suites': '192/192 (100.0%)',
      'drive_0p4_strict': f"{d4_5['summary']['total_pass'] + d4_6['summary']['total_pass']}/576",
      'drive_0p8_strict': f"{d8_5['summary']['total_pass'] + d8_6['summary']['total_pass']}/576",
      'robust_16_cases_total': f"{rob_7['total_alive'] + rob_8['total_alive']}/1024 ({100.0 * (rob_7['total_alive'] + rob_8['total_alive']) / 1024:.1f}%)",
      'robust_v16_12_subset': f"{rob_7['v16_12_alive'] + rob_8['v16_12_alive']}/768 ({100.0 * (rob_7['v16_12_alive'] + rob_8['v16_12_alive']) / 768:.1f}%)",
      'robust_per_case': rob_double,
      'video_audit_total_resets': audit['total_resets'],
    },
  }

  (RELEASE_DIR / 'deploy_spec.json').write_text(json.dumps(spec, indent=2, ensure_ascii=False) + '\n')
  (RELEASE_DIR / 'deploy_spec.yaml').write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))

  # 6. Copy checkpoint, training script, screening JSON, and verified media into release archive
  shutil.copy2(CKPT_PATH, RELEASE_DIR / 'model_2000.pt')
  shutil.copy2(
    Path('/home/robot-zhao/work/gensong_mjlab/scripts/gensong_modeswitch/train_unified_robust_v23.py'),
    RELEASE_DIR / 'train_unified_robust_v23.py',
  )
  shutil.copy2(RUN_DIR / 'checkpoint_screening_v17.json', val_out / 'checkpoint_screening_v17.json')
  for fname in [
    'v23_narrow_sym_4w2w_0p8.mp4',
    'v23_push_highspeed_dr.mp4',
    'v23_push_highspeed_dr.audit.json',
    'v23_highspeed_contact_sheet.png',
    'v23_push_dr_contact_sheet.png',
    'v23_comparison_chart.png',
    'robust_7001.json',
    'robust_8001.json',
    'drive_0p4_5001.json',
    'drive_0p4_6001.json',
    'drive_0p8_5001.json',
    'drive_0p8_6001.json',
  ]:
    src = v23_val / fname
    if src.exists():
      shutil.copy2(src, val_out / fname)

  # 7. Write README.md release card
  readme = f"""# Gensong EasyWheel ModeSwitch Release — `v23_model2000`

Self-contained deployment archive for the converged ±1.0 m/s symmetric 4W/2W wheel-legged mode-switching controller.

## Files

| File | Purpose |
| :--- | :--- |
| `policy.onnx` | Standalone ONNX policy (opset 18, built-in `obs_normalizer`, embedded metadata; verified max abs error `{max_err_onnx:.2e}`) |
| `policy_jit.pt` | Standalone TorchScript CPU policy (verified max abs error `{max_err_jit:.2e}`) |
| `model_2000.pt` | Full RSL-RL training checkpoint (actor + critic + normalizers) for future fine-tuning |
| `deploy_spec.json` / `deploy_spec.yaml` | Control frequency (`50 Hz`), exact `444`-dim observation layout, `12`-dim action layout, PD gains, force limits, and command limits |
| `train_unified_robust_v23.py` | Exact training configuration that produced this checkpoint |
| `validation/` | Double-seed validation JSONs, 0-fall audited MP4 showcase videos, contact sheets, and comparison chart |

## Verified Performance (Double-Seed, Heavy DR + Delay + Noise)

- **4W ↔ 2W Mode Switching (6 suites, dv=0/0.15/0.25)**: `192/192 (100.0%)`
- **0.4 m/s Symmetric 4W+2W Drive**: `573/576 (99.5%)`
- **0.8 m/s Symmetric 4W+2W Drive**: `542/576 (94.1%)`, `0` falls (`576/576` alive)
- **1.0 m/s Heavy-DR High-Speed Drive (4W & 2W)**: `128/128 (100.0%)`
- **16-Case Heavy-DR Robustness Total**: `861/1024 (84.1%)` (`v16-12` subset `679/768 = 88.4%`)
- **4W 220N × 0.40s Pure Lateral Double-Push (Heavy DR)**: `54/64 (84.4%)`
- **4W Turn 200N Push / Switch 4W→2W 150N Push (Heavy DR)**: `60/64 (93.8%)` / `60/64 (93.8%)`
- **2W 300N Peak Push**: `27/64 (42.2%)`
- **Audited Showcase Video**: `total_resets = 0` across all 8 segments

## Real-Robot Deployment Notes

- Control rate: **50 Hz** (`dt = 0.02 s`, sim `0.005 s`, decimation `4`)
- Observation vector: `444` floats = `actor (40)` + `obsHistory (400 = 10 × 40)` + `commands (4: vx, vy, wz, wheel_mode)`
- Action vector: `12` floats clipped to `[-15.0, 15.0]` = `10` leg `joint_pos` targets + `2` rear wheel `joint_vel` targets
- Recommended command limits for hardware bring-up: `vx ∈ [-1.0, 1.0] m/s`, `wz_4w ∈ [-0.6, 0.6] rad/s`, `wz_2w ∈ [-0.8, 0.8] rad/s`
"""
  (RELEASE_DIR / 'README.md').write_text(readme)

  env.close()
  print(f'[DONE] Saved complete release archive to: {RELEASE_DIR}')


if __name__ == '__main__':
  main()
