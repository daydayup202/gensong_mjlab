"""RSL-RL PPO runner configuration for Unit-01 V3 19-axis whole-body tracking."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def gensong_unit01_tracking_ppo_runner_cfg(
  experiment_name: str = "gensong_unit01_sim2real_p72_100hz",
  max_iterations: int = 2500,
  save_interval: int = 250,
  entropy_coef: float = 0.002,
  desired_kl: float = 0.015,
  learning_rate: float = 3.0e-4,
) -> RslRlOnPolicyRunnerCfg:
  """PPO hyperparameters matching Unit-00 P7.2 architecture (512/256/128 ELU)."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.15,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=entropy_coef,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=learning_rate,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=desired_kl,
      max_grad_norm=1.0,
    ),
    experiment_name=experiment_name,
    save_interval=save_interval,
    num_steps_per_env=24,
    max_iterations=max_iterations,
    logger="tensorboard",
  )
