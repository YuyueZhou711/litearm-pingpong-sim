#!/usr/bin/env python3
"""Run the trained reach policy on the B601-RS (or on the MuJoCo stand-in first).

    # 1) dry run on the official MuJoCo model, with a viewer
    python real/deploy_reach.py --onnx logs/rsl_rl/rebot_b601_reach/<run>/exported/policy.onnx --viewer
    # 2) real arm, policy computed but NOT applied (arm holds the default pose): check the printout
    python real/deploy_reach.py --onnx ... --backend real --shadow
    # 3) real arm
    python real/deploy_reach.py --onnx ... --backend real

Targets are visited in order and changed every --hold seconds (same as the 4 s resampling in training).
Ctrl+C at any time: the arm goes back to the default pose, then to the folded rest pose, then the
motors are disabled.

Safety layers (in this order):
  1. policy targets are clamped to spec.REACH.JOINT_LIMITS (same as training)
  2. targets whose forward kinematics put gripper_end below REACH.MIN_EE_Z are rejected
  3. the driver rate-limits the commanded target to --max-joint-speed rad/s
  4. if any measured joint speed exceeds --abort-speed, the policy is stopped
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from drivers import add_driver_args, make_driver  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets, build_reach_obs, quat_from_euler_xyz  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

R = spec.REACH
DEFAULT_TARGETS = "0.40,0.00,0.40; 0.35,0.15,0.30; 0.42,-0.15,0.45; 0.32,0.00,0.28; 0.40,0.10,0.48"


def parse_targets(text: str) -> np.ndarray:
    pts = np.array([[float(v) for v in p.split(",")] for p in text.split(";") if p.strip()])
    box_lo = np.array([R.TARGET_X[0], R.TARGET_Y[0], R.TARGET_Z[0]])
    box_hi = np.array([R.TARGET_X[1], R.TARGET_Y[1], R.TARGET_Z[1]])
    for p in pts:
        if np.any(p < box_lo - 1e-9) or np.any(p > box_hi + 1e-9):
            raise SystemExit(f"target {p} is outside the training box {box_lo} .. {box_hi}: the policy never saw it")
    return pts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--targets", default=DEFAULT_TARGETS, help='"x,y,z; x,y,z; ..." in the robot base frame (m)')
    parser.add_argument("--hold", type=float, default=R.RESAMPLE_S, help="seconds per target")
    parser.add_argument("--loops", type=int, default=1, help="how many times to go through the target list")
    parser.add_argument("--shadow", action="store_true", help="compute the policy but keep the arm at the default pose")
    parser.add_argument("--abort-speed", type=float, default=4.0, help="rad/s, stop if any joint moves faster")
    parser.add_argument("--log", type=Path, default=None, help="CSV log of every control step")
    add_driver_args(parser)
    args = parser.parse_args()

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    if inp.shape[-1] != R.OBS_DIM:
        raise SystemExit(f"policy expects {inp.shape[-1]} observations, this script builds {R.OBS_DIM}")

    targets = parse_targets(args.targets)
    target_quat = quat_from_euler_xyz(*R.TARGET_RPY)
    chain = UrdfChain(spec.REACH_URDF, tip_link=spec.EE_LINK)
    proc = EmaJointTargets(R.JOINT_LIMITS, R.EMA_ALPHA)

    driver = make_driver(args)
    log_rows: list[list[float]] = []
    driver.start()
    try:
        print("[deploy] moving to the default pose ...")
        driver.ramp_to(R.DEFAULT_JOINT_POS, max_vel=0.4)
        _, q, _ = driver.state()
        proc.reset(q)
        q_safe = proc.prev_target.copy()
        steps_per_target = int(round(args.hold / spec.CONTROL_DT))
        print(f"[deploy] running policy {'(SHADOW: not applied) ' if args.shadow else ''}"
              f"on {len(targets)} targets x {args.loops} loops, {args.hold:.1f} s each. Ctrl+C to stop.")
        t_start = time.perf_counter()
        for loop_i in range(args.loops):
            for k, tgt in enumerate(targets):
                errs = []
                for i in range(steps_per_target):
                    t, q, dq = driver.state()
                    if np.any(np.abs(dq) > args.abort_speed):
                        raise RuntimeError(f"joint speed {np.round(dq, 2)} exceeds --abort-speed {args.abort_speed}")
                    obs = build_reach_obs(q, dq, R.DEFAULT_JOINT_POS, tgt, target_quat, proc.last_raw)
                    raw = sess.run(None, {inp.name: obs[None]})[0][0]
                    q_cmd = proc(raw)
                    ee_cmd_z = chain.fk(q_cmd)[2, 3]
                    if ee_cmd_z < R.MIN_EE_Z:
                        print(f"  [safety] rejected target: gripper_end z = {ee_cmd_z:.3f} m < {R.MIN_EE_Z} m")
                        q_cmd = q_safe
                    else:
                        q_safe = q_cmd
                    driver.command(R.DEFAULT_JOINT_POS if args.shadow else q_cmd)

                    ee = chain.fk(q)[:3, 3]
                    err = float(np.linalg.norm(ee - tgt))
                    errs.append(err)
                    if args.log is not None:
                        log_rows.append([t, k, *tgt, *q, *dq, *raw, *q_cmd, *ee, err])
                    if i % 25 == 0:
                        extra = f" | policy q_cmd {np.round(q_cmd, 2)}" if args.shadow else ""
                        print(f"  loop {loop_i} target {k} {np.round(tgt, 3)}  ee {np.round(ee, 3)}  "
                              f"error {err * 100:5.1f} cm{extra}")
                    driver.tick()
                settle = np.array(errs[len(errs) // 2:])
                print(f"  -> target {k}: mean error over the 2nd half of the hold = {settle.mean() * 100:.1f} cm")
        print(f"[deploy] done in {time.perf_counter() - t_start:.1f} s")
    except KeyboardInterrupt:
        print("\n[deploy] Ctrl+C")
    except Exception as e:  # noqa: BLE001
        print(f"\n[deploy] STOPPED: {e}")
    finally:
        try:
            _, q, _ = driver.state()
            driver.command(q)  # freeze where we are before moving away
            driver.ramp_to(R.DEFAULT_JOINT_POS, max_vel=0.3)
        finally:
            driver.shutdown()
        if args.log is not None and log_rows:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            with open(args.log, "w", newline="") as f:
                w = csv.writer(f)
                n = spec.NUM_JOINTS
                w.writerow(["t", "target_idx", "tx", "ty", "tz"] + [f"q{i}" for i in range(n)]
                           + [f"dq{i}" for i in range(n)] + [f"a{i}" for i in range(n)]
                           + [f"qcmd{i}" for i in range(n)] + ["ee_x", "ee_y", "ee_z", "err"])
                w.writerows(log_rows)
            print(f"[deploy] log written to {args.log}")


if __name__ == "__main__":
    main()
