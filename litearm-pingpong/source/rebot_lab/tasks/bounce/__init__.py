import gymnasium as gym

# BounceEnvCfg (v0) is the base task; v5..v10 each inherit the previous one (bounce_v5_env_cfg.py):
#   v5 real-setup randomization (latency, friction, perception noise, two start kinds), v6 joint-deviation penalty,
#   v7 resting-ball start, v8 predicted ball observation, v9 Kalman ball observation (the deployed one),
#   v10 hidden paddle tilt (joint zero errors)
# *Play ids: 16 envs, no observation noise (for viewing / export)
# strings only: imported before the Isaac Sim app starts
gym.register(
    id="Rebot-B601-Bounce-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_env_cfg:BounceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

gym.register(
    id="Rebot-B601-Bounce-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_env_cfg:BounceEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v5: full sim2real randomization (spec.BOUNCE_V5): hand drop or launch from the paddle, latency, friction, ...
gym.register(
    id="Rebot-B601-Bounce-v5",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV5EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

gym.register(
    id="Rebot-B601-Bounce-v5-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV5EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v6: stay in the home posture (spec.BOUNCE_V6)
gym.register(
    id="Rebot-B601-Bounce-v6",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV6EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v7: launching a ball that lies still on the face (spec.BOUNCE_V7)
gym.register(
    id="Rebot-B601-Bounce-v7",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV7EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v8: the ball observation as the real pipeline (camera latency, missing frames, BallEKF prediction) delivers it
gym.register(
    id="Rebot-B601-Bounce-v8",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV8EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v9: a Kalman-filtered ball estimate (noisy, delayed, partly missing positions -> velocity settles over frames)
gym.register(
    id="Rebot-B601-Bounce-v9",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV9EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)

# v10: a hidden paddle tilt (joint zero errors the policy cannot read: the true level is unknown on the real arm)
gym.register(
    id="Rebot-B601-Bounce-v10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.bounce_v5_env_cfg:BounceV10EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:BouncePPORunnerCfg",
    },
)
