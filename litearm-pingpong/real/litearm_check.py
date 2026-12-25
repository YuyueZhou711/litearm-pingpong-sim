#!/usr/bin/env python3
"""Stage 0 — 100% READ-ONLY diagnostic for physical LiteArm SE (never enables motors).

Checks:
  1. Serial/TCP connection and firmware version (requires Litearm >= 1.5.0, 7J).
  2. Live 7-DOF joint positions, velocities, torques, temperatures, and fault flags.
  3. Firmware factory joint parameters (kp, kd, tau_max, q_min, q_max) vs simulation model.
  4. Forward kinematics cross-check: firmware get_tcp() (ee_link flange) vs local URDF FK.

Usage:
    python real/litearm_check.py                         # auto-detect USB CDC (1d50:606f)
    python real/litearm_check.py --port /dev/ttyACM0     # explicit serial port
    python real/litearm_check.py --port tcp://host:port  # TCP bridge
    python real/litearm_check.py --watch                 # live 10 Hz joint stream (Ctrl+C to quit)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "source"))

from litearm_driver import (  # noqa: E402
    NUM_JOINTS,
    PADDLE_PAYLOAD_COM_EE,
    PADDLE_PAYLOAD_MASS_KG,
    import_litearm_sdk,
    load_model_pose,
)
from rebot_lab import litearm as arm_cfg  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=None, help="Serial device or tcp://host:port (default: auto-detect CDC)")
    parser.add_argument("--watch", action="store_true", help="Continuously stream read-only joint angles at 10 Hz")
    args = parser.parse_args()

    sdk = import_litearm_sdk()
    pose, model_limits = load_model_pose()
    flange_chain = UrdfChain(arm_cfg.URDF, "ee_link")

    arm = sdk.Arm(port=args.port)
    arm.connect(args.port)
    try:
        print(f"Firmware : {arm.firmware} (n={arm.n})")
        st_msg = arm.get_status_now(timeout=1.0)
        st = st_msg.value
        if st is None:
            raise RuntimeError("No status frame received")
        q = np.asarray(st.q, dtype=float)
        dq = np.asarray(st.dq, dtype=float)
        tau = np.asarray(st.tau, dtype=float)
        print(f"State    : mode={st.mode_name} enabled={st.enabled} faults={st.fault_axes} flags={st.flag_names}")
        print(f"q  (rad) : {np.round(q, 4)}")
        print(f"q  (deg) : {np.round(np.degrees(q), 2)}")
        print(f"dq (r/s) : {np.round(dq, 3)}")
        print(f"tau (Nm) : {np.round(tau, 3)}")
        if st.joints:
            t_mos = [round(j.t_mos, 1) for j in st.joints]
            t_coil = [round(j.t_coil, 1) for j in st.joints]
            print(f"temp (C) : mos={t_mos}  coil={t_coil}")

        # Firmware joint parameters vs local MJCF limits & Plan A ready ± window.
        print("\nFirmware joint parameters (vs model URDF limits & ready ± window):")
        print("  Joint |    kp |   kd | tau_max |   fw [q_min, q_max]  | model [q_min, q_max] | ready margin")
        jparams = arm.params.all_joint_params()
        spans = np.broadcast_to(np.asarray(arm_cfg.BOUNCE_SPAN, dtype=float), (7,))
        for idx, jp in enumerate(jparams):
            lo_m, hi_m = model_limits[idx]
            r = float(pose.ready[idx])
            win = float(spans[idx])
            margin = min((r - win) - jp.q_min, jp.q_max - (r + win))
            flag = "OK" if margin >= 0.0 else "EXCEEDS FW LIMIT!"
            print(f"   J{idx + 1}   | {jp.kp:5.1f} | {jp.kd:4.1f} | {jp.tau_max:7.2f} | "
                  f"[{jp.q_min:+6.3f}, {jp.q_max:+6.3f}] | [{lo_m:+6.3f}, {hi_m:+6.3f}] | "
                  f"{margin:+6.3f} rad ({flag})")

        # Read-only feedforward / payload / dynamics model status.
        print("\nFirmware dynamics & payload (read-only):")
        try:
            ff_mask = arm.get_ff_mask(timeout=1.0)
            p_mass = float(arm.get_ff_scalar(4, 0, timeout=1.0).value)
            p_com = [float(arm.get_ff_scalar(5, k, timeout=1.0).value) for k in range(3)]
            g_vec = [float(arm.get_ff_scalar(6, k, timeout=1.0).value) for k in range(3)]
            print(f"  ff_mask          : 0x{ff_mask:03X}")
            print(f"  current payload  : mass={p_mass:.4f} kg, com={np.round(p_com, 4)} m")
            print(f"  gravity vector   : {np.round(g_vec, 3)} m/s^2")
        except Exception as exc:
            print(f"  ff readback unavailable: {exc}")
        try:
            mstat = arm.model.status(timeout=1.0).value
            print(f"  model.status     : {mstat}")
            g_cur = np.asarray(arm.model.get_gravity(q, timeout=1.0).value, dtype=float)
            g_rdy = np.asarray(arm.model.get_gravity(pose.ready, timeout=1.0).value, dtype=float)
            print(f"  G(q_cur)   (Nm)  : {np.round(g_cur, 3)}")
            print(f"  G(q_ready) (Nm)  : {np.round(g_rdy, 3)}")
        except Exception as exc:
            print(f"  model readback unavailable: {exc}")

        # Cross-check firmware flange FK against local URDF ee_link FK.
        tcp_msg = arm.get_tcp(timeout=1.0)
        if tcp_msg.value is not None:
            fw_xyz = np.asarray(tcp_msg.value[:3], dtype=float)
            fw_rpy = np.asarray(tcp_msg.value[3:6], dtype=float)
            urdf_T = flange_chain.fk(q)
            urdf_xyz = urdf_T[:3, 3]
            err_mm = float(np.linalg.norm(fw_xyz - urdf_xyz) * 1000.0)
            print(f"\nFlange FK check (ee_link):")
            print(f"  firmware get_tcp xyz : {np.round(fw_xyz * 1000, 2)} mm  rpy={np.round(np.degrees(fw_rpy), 2)} deg")
            print(f"  local URDF FK xyz    : {np.round(urdf_xyz * 1000, 2)} mm")
            print(f"  position delta       : {err_mm:.2f} mm  "
                  f"({'OK' if err_mm < 5.0 else 'CHECK JOINT SIGNS / ZERO OFFSETS!'})")

        paddle_c, paddle_R = pose.face(q)
        print(f"\nCurrent paddle face center (URDF FK): {np.round(paddle_c * 1000, 1)} mm, "
              f"normal={np.round(paddle_R[:, 2], 3)}")
        print(f"Plan A ready pose (rad)             : {np.round(pose.ready, 4)}")
        print(f"Delta from ready (deg)              : {np.round(np.degrees(pose.ready - q), 1)}")
        print(f"Paddle payload (ee_link frame)      : mass={PADDLE_PAYLOAD_MASS_KG:.4f} kg, "
              f"com={np.round(PADDLE_PAYLOAD_COM_EE, 4)} m")

        if args.watch:
            print("\nStreaming live joints (read-only, motors stay disabled). Ctrl+C to quit.")
            while True:
                st = arm.get_state(refresh=True, timeout=0.5).value
                if st is not None:
                    q = np.asarray(st.q, dtype=float)
                    cells = " ".join(f"J{i + 1}:{np.degrees(v):+6.1f}" for i, v in enumerate(q))
                    print(f"\rdeg  {cells}  faults={st.fault_axes}  ", end="", flush=True)
                time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        arm.close()


if __name__ == "__main__":
    main()
