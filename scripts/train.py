#!/usr/bin/env python3
"""Train with RSL-RL PPO. Run from the project root so logs land in ./logs:

    bash il.sh scripts/train.py --task Rebot-B601-Reach-v0

All of Isaac Lab's train.py options work (--num_envs, --max_iterations, --checkpoint, --video ...).
Resume or fine-tune with --checkpoint <model_*.pt>.
"""

# forwards all args to Isaac Lab's train.py (see _isaaclab_runner.py); extra Hydra overrides go last, e.g. env.rewards.hit.weight=30
from _isaaclab_runner import run

run("train.py")
