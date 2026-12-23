#!/usr/bin/env python3
"""Step-response test for system identification (stage 2).

    python real/sysid_real.py --backend mujoco --joints 2 3            # rehearse first
    python real/sysid_real.py --backend real --joints 2 3 --out logs/sysid/real.csv

For each chosen joint (1-based numbers) the target jumps base -> +amp -> -amp -> base around the
default reach pose, holding each value --hold seconds, while joint angles are recorded at the inner
loop rate. Replay the recording in Isaac Lab with scripts/sysid_sim.py and overlay both with
tools/compare_sysid.py.

Start small (--amp 0.1) and only increase once you have watched the arm do it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from drivers import add_driver_args, make_driver  # noqa: E402

from rebot_lab import spec, sysid  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--joints", type=int, nargs="+", default=[2, 3], help="1-based joint numbers")
    parser.add_argument("--amp", type=float, default=0.1, help="step size (rad)")
    parser.add_argument("--hold", type=float, default=1.5, help="seconds per step")
    parser.add_argument("--out", type=Path, default=Path("logs/sysid/real.csv"))
    add_driver_args(parser)
    args = parser.parse_args()
    if args.amp > 0.4:
        raise SystemExit("--amp > 0.4 rad is not allowed in this script")
    # steps must not be smoothed by the safety rate limiter, otherwise the limiter would be identified instead
    args.max_joint_speed = max(args.max_joint_speed, 20.0)

    base = spec.REACH.DEFAULT_JOINT_POS
    targets = sysid.step_test_targets(base, [j - 1 for j in args.joints], args.amp, args.hold)
    print(f"[sysid] joints {args.joints}, amp {args.amp} rad, {len(targets) * spec.CONTROL_DT:.1f} s")

    driver = make_driver(args)
    driver.start()
    rows = []
    try:
        driver.ramp_to(base, max_vel=0.4)
        driver.start_recording()
        for tgt in targets:
            driver.command(tgt)
            driver.tick()
        rows = driver.stop_recording()
    except KeyboardInterrupt:
        print("\n[sysid] Ctrl+C")
        rows = driver.stop_recording()
    finally:
        driver.max_joint_speed = spec.REACH.MAX_JOINT_SPEED
        driver.shutdown()
    if rows:
        out = args.out if args.backend == "real" or args.out.name != "real.csv" else args.out.with_name("mujoco.csv")
        sysid.save_csv(out, rows)
        print(f"[sysid] {len(rows)} samples -> {out}")


if __name__ == "__main__":
    main()
