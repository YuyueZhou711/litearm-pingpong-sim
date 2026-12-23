#!/usr/bin/env python3
"""Stage 1 — Smoothly move LiteArm SE to the Plan A top-bottom clamp ready pose (+ optional ball leveling).

Always test with `--backend mujoco` first before running on `--backend real`.
On exit or Ctrl+C, the arm smoothly ramps back to its starting park pose at <= 0.35 rad/s before disabling.

Usage:
    python real/litearm_goto_ready.py --backend mujoco --yes
    python real/litearm_goto_ready.py --backend real --speed 0.30
    python real/litearm_goto_ready.py --backend real --level-check
"""

from __future__ import annotations

import argparse
import json
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "source"))

from litearm_driver import (  # noqa: E402
    DEFAULT_RAMP_SPEED,
    MAX_RAMP_SPEED,
    LiteArmMujocoDriver,
    RealLiteArmDriver,
    level_ready,
    load_level_offset,
    load_model_pose,
)
from litegrip_hold import check_grip
from rebot_lab import spec  # noqa: E402

CALIB_FILE = ROOT / "logs" / "litearm" / "real_calib.json"


def _read_key_nonblocking() -> str:
    import select

    if not select.select([sys.stdin], [], [], 0.0)[0]:
        return ""
    ch = sys.stdin.read(1)
    if ch == "\x1b" and select.select([sys.stdin], [], [], 0.01)[0]:
        ch += sys.stdin.read(2)
    return ch


def run_level_check(driver, pose) -> np.ndarray:
    """Estimate the model correction q_model - q_measured at a physically level pose."""
    tilt = np.zeros(2)  # [nx, ny] horizontal normal tilt (rad)
    q_cmd = pose.ready.copy()
    print("\nLevel check active (external feeder only, keep clear of the arm):")
    print("  w/s = pitch +-0.2 deg (+x/-x)   a/d = roll +-0.2 deg (+y/-y)")
    print("  W/S/A/D or arrow keys = +-1.0 deg   r = reset   q = save & park")
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            key = _read_key_nonblocking()
            step_small = np.radians(0.2)
            step_big = np.radians(1.0)
            if key == "w":
                tilt[0] += step_small
            elif key == "s":
                tilt[0] -= step_small
            elif key == "a":
                tilt[1] += step_small
            elif key == "d":
                tilt[1] -= step_small
            elif key in ("W", "\x1b[A"):
                tilt[0] += step_big
            elif key in ("S", "\x1b[B"):
                tilt[0] -= step_big
            elif key in ("A", "\x1b[D"):
                tilt[1] += step_big
            elif key in ("D", "\x1b[C"):
                tilt[1] -= step_big
            elif key == "r":
                tilt[:] = 0.0
            elif key in ("q", "\x03"):
                print()
                break
            tilt = np.clip(tilt, -np.radians(8.0), np.radians(8.0))
            q_cmd = pose.target(q_cmd, tilt)
            driver.command(q_cmd)
            driver.tick()
            if key:
                offset_deg = np.degrees(q_cmd - pose.ready)
                print(f"\rtilt=({np.degrees(tilt[0]):+5.2f}, {np.degrees(tilt[1]):+5.2f}) deg  "
                      f"max |dq|={np.max(np.abs(offset_deg)):4.2f} deg   ", end="", flush=True)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return pose.ready - driver.state()[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mujoco", "real"], default="mujoco")
    parser.add_argument("--port", default=None, help="Real LiteArm serial port or tcp://host:port")
    parser.add_argument("--speed", type=float, default=DEFAULT_RAMP_SPEED,
                        help=f"Slow ramp speed in rad/s (default {DEFAULT_RAMP_SPEED}, max {MAX_RAMP_SPEED})")
    parser.add_argument("--hold-s", type=float, default=1.0, help="Hold time at ready pose in non-interactive mode")
    parser.add_argument("--level-check", action="store_true", help="Interactive keyboard paddle leveling trim")
    parser.add_argument("--no-payload", action="store_true",
                        help="Skip writing combined LiteGrip+paddle RAM payload (0.7163 kg)")
    parser.add_argument("--kp-scale", type=float, default=1.0, help="Scale factor on firmware factory kp")
    parser.add_argument("--kd-scale", type=float, default=1.0, help="Scale factor on firmware factory kd")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt")
    args = parser.parse_args()

    if not 0 < args.speed <= MAX_RAMP_SPEED:
        parser.error(f"--speed must be in (0, {MAX_RAMP_SPEED}] rad/s")

    pose, _ = load_model_pose()
    print(f"Target Plan A (top-bottom clamp) ready pose (rad): {np.round(pose.ready, 4)}")
    if args.backend == "real" and not args.yes:
        ans = input("Type 'yes' to enable real LiteArm and move slowly to ready pose: ").strip().lower()
        if ans != "yes":
            print("Aborted.")
            return

    if args.backend == "real":
        print("LiteGrip:", check_grip())
        driver = RealLiteArmDriver(
            motion_check=check_grip,
            port=args.port,
            max_joint_speed=args.speed,
            kp_scale=args.kp_scale,
            kd_scale=args.kd_scale,
            set_paddle_payload=not args.no_payload,
        )
    else:
        driver = LiteArmMujocoDriver(with_ball=False, max_joint_speed=args.speed, realtime=args.level_check)

    offset = np.zeros(7)
    if args.backend == "real" and not args.level_check:
        offset = load_level_offset(CALIB_FILE, pose.ready)
    with driver:
        print(f"Ramping to ready pose at {args.speed:.2f} rad/s ...")
        if args.level_check:
            driver.ramp_to(pose.ready, max_vel=args.speed)
        else:
            goal = level_ready(driver, pose, offset)
        _, q_now, _ = driver.state()
        c, R = pose.face(q_now + offset)
        err_deg = float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
        print(f"Arrived: paddle center={np.round(c * 1000, 1)} mm, tilt={err_deg:.2f} deg, "
              f"max |q - ready|={np.max(np.abs(q_now - pose.ready)):.4f} rad")
        if hasattr(driver, "torques"):
            print(f"Measured torques (Nm): {np.round(driver.torques(), 3)}")

        if args.level_check:
            offset = run_level_check(driver, pose)
            if args.backend != "real":
                print("Simulation only. Hardware trim unchanged.")
                return
            CALIB_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = json.loads(CALIB_FILE.read_text()) if CALIB_FILE.exists() else {}
            data["ready_rad"] = pose.ready.tolist()
            data["level_offset_rad"] = offset.tolist()
            data["level_offset_deg"] = np.degrees(offset).tolist()
            data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            CALIB_FILE.write_text(json.dumps(data, indent=2) + "\n")
            print(f"Saved leveling offset to {CALIB_FILE}")
        else:
            for _ in range(int(round(args.hold_s / spec.CONTROL_DT))):
                driver.command(goal)
                driver.tick()


if __name__ == "__main__":
    main()
