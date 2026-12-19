"""PPO for the table-tennis return task: bounce networks, but entropy_coef is 10x smaller.

With 0.005 the action noise std kept growing (0.72 -> 1.44) while the return score stayed flat; actions are
clipped to [-1, 1], so the extra noise cost almost nothing and the entropy bonus kept pushing it up.
"""

from isaaclab.utils import configclass

from rebot_lab.tasks.bounce.agents.rsl_rl_ppo_cfg import BouncePPORunnerCfg


@configclass
class ReturnPPORunnerCfg(BouncePPORunnerCfg):
    max_iterations = 3000
    experiment_name = "rebot_b601_return"

    def __post_init__(self):
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        self.algorithm.entropy_coef = 0.0005
