"""RL configuration for Gensong GS 2W skating/motion imitation."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def gensong_2w_skate_tracking_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """PPO runner config tuned for Gensong GS 2W motion imitation on 16GB GPU."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.8,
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
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="gensong_2w_skate_tracking",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=5_000,
    logger="tensorboard",
  )


def gensong_2w_skate_multi_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Higher-capacity PPO runner config for unified multi-motion 2W skating tracking."""
  cfg = gensong_2w_skate_tracking_ppo_runner_cfg()
  cfg.actor.hidden_dims = (512, 512, 256)
  cfg.critic.hidden_dims = (512, 512, 256)
  cfg.experiment_name = "gensong_2w_skate_multi"
  return cfg
