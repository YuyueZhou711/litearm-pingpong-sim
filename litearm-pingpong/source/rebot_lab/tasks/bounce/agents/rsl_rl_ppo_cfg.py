from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

try:  # rsl-rl >= 4 (Isaac Lab 3.0): separate actor / critic model configs
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg
except ImportError:  # rsl-rl 3.x (Isaac Lab 2.3)
    RslRlMLPModelCfg = None


@configclass
class BouncePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24  # steps per env per iteration (0.48 s at 50 Hz)
    max_iterations = 3000
    save_interval = 100
    experiment_name = "rebot_b601_bounce"
    run_name = ""
    # asymmetric actor-critic: actor sees real-robot observations (24), critic sees ground truth (30)
    # rsl-rl >= 4 calls the actor's observation set "actor", rsl-rl 3.x called it "policy"
    obs_groups = {"actor" if RslRlMLPModelCfg is not None else "policy": ["policy"], "critic": ["critic"]}
    if RslRlMLPModelCfg is not None:
        # obs_normalization OFF: the exported ONNX eats raw observations, no mean/std file on the robot
        actor = RslRlMLPModelCfg(
            hidden_dims=[256, 128, 64],
            activation="elu",
            obs_normalization=False,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        )
        critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=False)
    else:
        policy = RslRlPpoActorCriticCfg(
            init_noise_std=1.0,
            actor_obs_normalization=False,  # raw observations in the exported ONNX (no mean/std file on the robot)
            critic_obs_normalization=False,
            actor_hidden_dims=[256, 128, 64],
            critic_hidden_dims=[256, 128, 64],
            activation="elu",
        )
    algorithm = RslRlPpoAlgorithmCfg(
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
    )
