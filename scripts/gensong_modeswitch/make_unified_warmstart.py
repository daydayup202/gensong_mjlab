"""Extend a two-wheel checkpoint with one initially ignored mode input."""
import argparse
from pathlib import Path
import torch

parser = argparse.ArgumentParser()
parser.add_argument('teacher')
parser.add_argument('template')
parser.add_argument('output')
args = parser.parse_args()
teacher = torch.load(args.teacher, map_location='cpu', weights_only=False)
template = torch.load(args.template, map_location='cpu', weights_only=False)
for model in ('actor_state_dict', 'critic_state_dict'):
  source, target = teacher[model], template[model]
  for key, value in source.items():
    if not isinstance(value, torch.Tensor):
      target[key] = value
    elif key == 'mlp.0.weight':
      assert target[key].shape[1] == value.shape[1] + 1
      target[key] = torch.cat((value, torch.zeros_like(value[:, :1])), dim=1)
    elif key in ('obs_normalizer._mean', 'obs_normalizer._var', 'obs_normalizer._std'):
      assert target[key].shape[1] == value.shape[1] + 1
      extra = torch.zeros_like(value[:, :1]) if key.endswith('_mean') else torch.ones_like(value[:, :1])
      target[key] = torch.cat((value, extra), dim=1)
    else:
      assert key in target and target[key].shape == value.shape, (model, key)
      target[key] = value.clone()
  # Keep the teacher's count: resetting it would replace the pretrained
  # normalization on the first training batch and break the warm start.
template['optimizer_state_dict']['state'] = {}
template['iter'] = 0
template['infos'] = {}
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
torch.save(template, args.output)
print(f'WARMSTART_SAVED {args.output}')
