from isaaclab.utils import configclass

from rebot_lab.tasks.bounce.agents.rsl_rl_ppo_cfg import BouncePPORunnerCfg


@configclass
class CatchPPORunnerCfg(BouncePPORunnerCfg):
    """Same network and PPO settings as the bounce task (same observation and action)."""

    max_iterations = 1500
    experiment_name = "rebot_b601_catch"
