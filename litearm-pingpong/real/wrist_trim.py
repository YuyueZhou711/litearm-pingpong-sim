#!/usr/bin/env python3
"""Move the point where the ball is held (wrist-camera mode) by a few millimetres on the paddle.

    python real/wrist_trim.py --move-mm -15 5     # 15 mm toward the arm, 5 mm to the (robot's) left

Paddle frame: +x toward the tip (away from the arm), +y to the robot's left. The controller holds the ball where its
wrist-camera pixel equals ball_ref_px (logs/camera/wrist_face.json); this shifts that reference by the pixel image of
the requested move (same model as real/balance_ball.py WristPrimary: 20 mm / r_px per pixel horizontally, divided by
the face foreshortening vertically; the camera is upside down: image down = +x, image right = +y).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--move-mm", type=float, nargs=2, required=True, metavar=("DX", "DY"))
    ap.add_argument("--r-px", type=float, default=51.5, help="apparent ball radius in the wrist image near the centre")
    ap.add_argument("--file", type=Path, default=ROOT / "logs" / "camera" / "wrist_face.json")
    a = ap.parse_args()
    fj = json.loads(a.file.read_text())
    w, h = fj["axes"]
    fore = min(w, h) / max(w, h)
    s = 0.020 / a.r_px  # m per pixel at the ball
    dx, dy = a.move_mm[0] / 1000.0, a.move_mm[1] / 1000.0
    du, dv = dy / s, dx * fore / s
    old = list(fj["ball_ref_px"])
    fj["ball_ref_px"] = [old[0] + du, old[1] + dv]
    fj.setdefault("trims", []).append({"move_mm": a.move_mm, "from": old, "to": fj["ball_ref_px"],
                                       "when": time.strftime("%Y-%m-%d %H:%M:%S")})
    a.file.write_text(json.dumps(fj, indent=1))
    print(f"ball_ref_px ({old[0]:.1f}, {old[1]:.1f}) -> ({fj['ball_ref_px'][0]:.1f}, {fj['ball_ref_px'][1]:.1f}) "
          f"[move {a.move_mm[0]:+.0f} mm x, {a.move_mm[1]:+.0f} mm y]. Restart the controller to use it.")


if __name__ == "__main__":
    main()
