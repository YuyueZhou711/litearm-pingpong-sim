"""Run Isaac Lab's own rsl_rl training / play entry point with this project's tasks registered.

The original entry point is called as is after registering our gym ids, so an Isaac Lab upgrade does not need
changes here.

  * Isaac Lab 3.0: the unified CLI (isaaclab_rl.entrypoints) with --rl_library rsl_rl.
  * Isaac Lab 2.3: <IsaacLab>/scripts/reinforcement_learning/rsl_rl/{train,play}.py.
"""

from __future__ import annotations

import importlib.util
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_unified(script_name: str) -> None:
    from isaaclab_rl.entrypoints import run_play_cli, run_train_cli

    fn = {"train.py": run_train_cli, "play.py": run_play_cli}[script_name]
    argv = sys.argv[1:]
    if "--rl_library" not in argv:
        argv = ["--rl_library", "rsl_rl", *argv]
    raise SystemExit(fn(argv))


def run(script_name: str) -> None:
    # importing rebot_lab.tasks runs the gym.register calls, so Isaac Lab finds the task ids given by --task
    sys.path.insert(0, str(ROOT / "source"))
    import rebot_lab.tasks  # noqa: F401  (gym.register only, no isaaclab import)

    # Isaac Lab 3.0: official unified entry point (run_train_cli / run_play_cli); _run_unified exits via SystemExit
    if importlib.util.find_spec("isaaclab_rl.entrypoints") is not None:
        _run_unified(script_name)

    # Isaac Lab 2.3: run <IsaacLab>/scripts/reinforcement_learning/rsl_rl/{train,play}.py directly
    candidates: list[Path] = []
    if os.environ.get("ISAACLAB_PATH"):
        candidates.append(Path(os.environ["ISAACLAB_PATH"]))
    found = importlib.util.find_spec("isaaclab")
    if found is not None and found.origin:
        # <IsaacLab>/source/isaaclab/isaaclab/__init__.py -> <IsaacLab>
        candidates.append(Path(found.origin).resolve().parents[3])

    for root in candidates:
        script = root / "scripts" / "reinforcement_learning" / "rsl_rl" / script_name
        if script.exists():
            break
    else:
        raise SystemExit(
            f"Could not find Isaac Lab's rsl_rl/{script_name}. Run through <IsaacLab>/isaaclab.sh -p, "
            "or export ISAACLAB_PATH=<path to your IsaacLab checkout>."
        )

    sys.path.insert(0, str(script.parent))  # Isaac Lab scripts `import cli_args` from their own folder
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")
