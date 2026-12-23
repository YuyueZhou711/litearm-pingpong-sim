#!/usr/bin/env python3
"""Write the TRUE level found with the ball (real/goto_pose.py --level-check) into the joint leveling offset that
every deploy uses (logs/bounce/camera_to_base.json, "level_offset_deg", joints 4 and 6), with a backup.

The level check saved the measured joints q while the real face was truly level (the ball stayed put). The new offset
d' = d + delta makes the model's face level at that q: FK(q + d') has a vertical normal.

    python3 tools/apply_level_check.py              # the newest logs/calib/level_check_*.json: show, ask, write
    python3 tools/apply_level_check.py <file> --yes

Prints how much the model's paddle centre moves with the new offset (a J4 change of 2 deg moves it ~1 cm down): compare
with the change of the bounce impact heights (tools/bounce_impacts.py) to see that it is a real change of the arm.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "source"))
from deploy_bounce import CAL_FILE, Model  # noqa: E402


def tilt(n):
    return float(np.degrees(np.arctan2(n[0], n[2]))), float(np.degrees(np.arctan2(n[1], n[2])))


def main() -> None:
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    found = sorted((ROOT / "logs" / "calib").glob("level_check_*.json"))
    if not args and not found:
        sys.exit("no logs/calib/level_check_*.json yet: run real/goto_pose.py --backend real --target bounce --level-check first")
    f = Path(args[0]) if args else found[-1]
    r = json.loads(f.read_text())
    # first leveling on a new setup: no file yet, the deploys use a zero offset then
    cal = json.loads(CAL_FILE.read_text()) if CAL_FILE.exists() else {"level_offset_deg": [0.0] * 6}
    q = np.array(r["q_meas"], float)
    d_used = np.array(r["level_offset_d"], float)
    d_file = np.radians(np.array(cal["level_offset_deg"], float))
    if np.max(np.abs(d_used - d_file)) > 1e-4:
        raise SystemExit(f"{f.name} was measured with another offset than {CAL_FILE.name} holds now "
                         f"({np.degrees(d_used).round(2).tolist()} vs {np.degrees(d_file).round(2).tolist()} deg): "
                         "already applied? Run the level check again.")
    m = Model()
    c0, n0 = m.paddle(q + d_used)
    delta = m.level_offset(q + d_used, np.array([0.0, 0.0, 1.0]), iters=5)
    d_new = d_used + delta
    c1, n1 = m.paddle(q + d_new)
    ax, ay = tilt(n0)
    print(f"{f.name}: at the true level the model saw the face {ax:+.2f} deg front-low, {ay:+.2f} deg left-low")
    print(f"offset (deg) J4 {np.degrees(d_used[3]):+.2f} -> {np.degrees(d_new[3]):+.2f}, J6 {np.degrees(d_used[5]):+.2f} -> "
          f"{np.degrees(d_new[5]):+.2f}; check: model tilt now {tilt(n1)[0]:+.3f} / {tilt(n1)[1]:+.3f} deg; "
          f"model paddle centre moves {np.round(1000 * (c1 - c0), 1).tolist()} mm")
    if "--yes" not in sys.argv and input("write it? [type yes] ").strip().lower() != "yes":
        print("not written")
        return
    backup = CAL_FILE.with_name(f"{CAL_FILE.stem}_before_level_{time.strftime('%Y%m%d_%H%M%S')}.json")
    if CAL_FILE.exists():
        shutil.copy(CAL_FILE, backup)
    CAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    cal["level_offset_deg"] = [round(float(x), 4) for x in np.degrees(d_new)]
    cal["level_offset_note"] = f"{time.strftime('%Y-%m-%d %H:%M')}: from {f.name} (tools/apply_level_check.py)"
    CAL_FILE.write_text(json.dumps(cal, indent=1))
    print(f"written: {CAL_FILE}" + (f" (backup {backup.name})" if backup.exists() else ""))


if __name__ == "__main__":
    main()
