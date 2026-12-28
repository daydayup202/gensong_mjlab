"""P7.4 training distribution and privileged system-identification channels."""

from dataclasses import dataclass, fields

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.tasks.gensong_unit01_tracking.config.env_cfgs import (
  gensong_unit01_sim2real_p73_tracking_env_cfg,
)
from mjlab.tasks.gensong_unit01_tracking.config.rl_cfg import (
  gensong_unit01_tracking_ppo_runner_cfg,
)
from mjlab.tasks.gensong_unit01_tracking.mdp.p73_workspace_payload import (
  Unit01P73TrackingCommand,
  Unit01P73TrackingCommandCfg,
)
from mjlab.tasks.gensong_unit01_tracking.mdp.sim2real import (
  Unit01Sim2RealResidualPDAction,
)
from mjlab.tasks.registry import register_mjlab_task

TASK = "Mjlab-Tracking-Gensong-Unit01-Sim2Real-P74-RMA-100Hz"
EXPERIMENT = "gensong_unit01_sim2real_p74_rma_100hz"


class FastCommand(Unit01P73TrackingCommand):
  """Add high-speed wrist excitation to screened, unloaded upright resets."""

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    if self._ext_q is not None or not len(env_ids):
      return
    # Use the neutral arm pose only. The sinusoid stays within +/-0.85 rad.
    ids = env_ids[
      (self.payload_state.regime[env_ids] == 0)
      & (self._q_base[env_ids].abs().amax(dim=1) == 0)
      & (self.command_counter[env_ids] == 0)
      & (self.stage_id[env_ids] == 2)
    ]
    if not len(ids):
      return
    n = len(ids)
    cols = torch.randint(0, 2, (n,), device=self.device) + 10
    cols += 7 * torch.randint(0, 2, (n,), device=self.device)
    wave = torch.rand(n, device=self.device) * 0.6 + 2.4
    # Retain trajectory screening for these extra commands. Sample the full
    # range of the modified wrist against the original arm motion.
    t = torch.linspace(0, self.cfg.horizon_s, 16, device=self.device)
    q, _ = self.sample_reference_at(t.expand(self.num_envs, -1))
    check = q[ids]
    check[torch.arange(n, device=self.device), :, cols] = 0.85 * torch.sin(
      wave[:, None] / 0.85 * t - 1.4
    )
    if self.screener is not None:
      ok = ~self.screener.has_collision(check).any(dim=1)
      ids, cols, wave = ids[ok], cols[ok], wave[ok]
    self._dq_shift[ids, cols] = 0.0
    self._amp1[ids, cols] = 0.85
    self._phase1[ids, cols] = -1.4
    self._omega1[ids, cols] = wave / 0.85
    self._amp2[ids, cols] = 0.0
    self._chirp1[ids, cols] = 0.0


@dataclass(kw_only=True)
class FastCommandCfg(Unit01P73TrackingCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> FastCommand:
    return FastCommand(self, env)


def dynamics(env: ManagerBasedRlEnv) -> torch.Tensor:
  """38 per-joint ratios and two transport delays in policy periods."""
  cmd = env.command_manager.get_term("tracking")
  act = env.action_manager.get_term("body_residual")
  assert isinstance(cmd, Unit01P73TrackingCommand)
  assert isinstance(act, Unit01Sim2RealResidualPDAction)
  dof = env.scene["robot"].indexing.joint_v_adr[cmd.body_joint_ids]
  parts = []
  for name in ("dof_frictionloss", "dof_damping"):
    values = getattr(env.sim.model, name)[:, dof].expand(env.num_envs, -1)
    parts.append(values / env.sim.get_default_field(name)[dof].clamp_min(1e-6))
  return torch.cat(
    (
      *parts,
      act.obs_delay_substeps[:, None] / 5,
      act.action_delay_substeps[:, None] / 5,
    ),
    dim=1,
  )


def p74_env(*, play: bool) -> ManagerBasedRlEnvCfg:
  cfg = gensong_unit01_sim2real_p73_tracking_env_cfg(
    play=play, num_envs=2048, enable_dr=not play, enable_curriculum=False
  )
  cmd = cfg.commands["tracking"]
  assert isinstance(cmd, Unit01P73TrackingCommandCfg)
  fast = FastCommandCfg(**{f.name: getattr(cmd, f.name) for f in fields(cmd) if f.init})
  fast.nominal_upright_prob = 0.40
  fast.stage_probs = (0.12, 0.13, 0.75)
  fast.base_regime_probs = (0.20, 0.40, 0.12, 0.28)
  cfg.commands["tracking"] = fast
  if not play:
    payload = cfg.events["p73_payload_dr"]
    assert payload is not None
    payload.params.update(
      unloaded_prob=0.40,
      tier_a_prob=0.32,
      tier_b_forearm_prob=0.10,
      tier_b_hang_prob=0.10,
    )
  cfg.observations["critic"].terms["dynamics"] = ObservationTermCfg(func=dynamics)
  return cfg


register_mjlab_task(
  task_id=TASK,
  env_cfg=p74_env(play=False),
  play_env_cfg=p74_env(play=True),
  rl_cfg=gensong_unit01_tracking_ppo_runner_cfg(
    experiment_name=EXPERIMENT, max_iterations=1600, save_interval=200
  ),
)
