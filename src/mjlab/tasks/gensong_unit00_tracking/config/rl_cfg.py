"""RSL-RL PPO runner configuration for Unit00 V2.2 19-axis whole-body tracking."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def gensong_unit00_tracking_ppo_runner_cfg(
  experiment_name: str = "gensong_unit00_tracking",
  max_iterations: int = 3000,
  save_interval: int = 100,
  entropy_coef: float = 0.001,
  desired_kl: float = 0.01,
) -> RslRlOnPolicyRunnerCfg:
  """Initial PPO hyperparameters matching confirmed P3 specification."""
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
      learning_rate=3.0e-4,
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
