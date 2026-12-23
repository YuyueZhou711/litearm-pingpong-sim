"""Importing this package registers all gym task ids of the project (no isaaclab import)."""

import gymnasium as gym

from . import bounce, catch, reach, table_tennis  # noqa: F401

for task in ("Bounce", "Return"):
    gym.register(
        id=f"LiteArm-{task}-Newton-v0",
        entry_point=f"{__name__}.litearm_newton:LiteArmEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.litearm_newton:Lite{task}Cfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.litearm_newton:Lite{task}PPO",
        },
    )
