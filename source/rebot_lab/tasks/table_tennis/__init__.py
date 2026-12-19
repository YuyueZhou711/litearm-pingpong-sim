import gymnasium as gym

# table-tennis returns (spec.RETURN): the player pushes the ball from 1.5-2 m in front, the robot blocks it back
gym.register(
    id="Rebot-B601-Return-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.return_env_cfg:ReturnEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:ReturnPPORunnerCfg",
    },
)

gym.register(
    id="Rebot-B601-Return-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.return_env_cfg:ReturnEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:ReturnPPORunnerCfg",
    },
)

# spec.RETURN_V4: only balls through the safe hitting zone are played; the paddle never leaves the motion zone
gym.register(
    id="Rebot-B601-Return-v4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.return_v4_env_cfg:ReturnV4EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:ReturnPPORunnerCfg",
    },
)

gym.register(
    id="Rebot-B601-Return-v4-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.return_v4_env_cfg:ReturnV4EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:ReturnPPORunnerCfg",
    },
)
