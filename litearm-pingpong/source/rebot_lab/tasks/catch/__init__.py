import gymnasium as gym

# strings only: imported before the Isaac Sim app starts
gym.register(
    id="Rebot-B601-Catch-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.catch_env_cfg:CatchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:CatchPPORunnerCfg",
    },
)

gym.register(
    id="Rebot-B601-Catch-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.catch_env_cfg:CatchEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:CatchPPORunnerCfg",
    },
)
