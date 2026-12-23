"""Hold the Plan A paddle on can0 independently of arm parking and calibration."""

import argparse
import fcntl
import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "logs" / "litearm" / "grip_status.json"
FORCE_N = 20.0
MAX_TEMP_C = 80


def check_grip():
    """Require recent feedback from the sole CAN owner before moving the arm."""
    try:
        status = json.loads(STATUS.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError("No LiteGrip hold feedback. Check the can0 holder before moving.") from exc
    age = time.monotonic() - status["monotonic"]
    if not 0 <= age < 0.5 or not status["stable"]:
        raise RuntimeError(f"LiteGrip hold unavailable (age {age:.2f}s): {status}")
    return status


def hold(grip):
    grip.motion_config.grasp_speed_mm_s = 10.0
    grip.motion_config.hold_interval = 0.05
    stable_since = None
    reference_mm = None
    last_log = 0.0
    previous = None

    def monitor(progress):
        nonlocal stable_since, reference_mm, last_log, previous
        if progress.phase != "hold":
            return
        # Drain the replies from the last slice before checking jaw travel.
        for _ in range(64):
            if not grip.poll():
                break
        state = grip.get_state(wait=False)
        now = time.monotonic()
        # One late slice can occur under load. Request a fresh reading without
        # changing the commanded force. Never act on stale data or re-enable a fault.
        if state.is_stale(0.2) and state.is_enabled:
            STATUS.unlink(missing_ok=True)
            stable_since = None
            if grip.refresh_status():
                state = grip.get_state()
        if state.is_stale(0.2) or not state.is_enabled:
            raise RuntimeError(f"Lost grip feedback: {state}")
        if state.position_mm < 10:
            raise RuntimeError(f"Jaws closed past paddle thickness: {state}")
        # Allow for compliant finger pads around the 23.73 mm handle.
        good = (17 <= state.position_mm <= 29 and state.force_n >= 0.6 * FORCE_N
                and max(state.temperature_coil, state.temperature_mos) < MAX_TEMP_C)
        if good and reference_mm is None:
            reference_mm = state.position_mm
        if reference_mm is not None and abs(state.position_mm - reference_mm) > 2:
            good = False
        if not good:
            stable_since = None
        elif stable_since is None:
            stable_since = now
        stable = stable_since is not None and now - stable_since >= 1.0
        status = dict(pid=os.getpid(), monotonic=now - state.data_age_s, stable=stable,
                      opening_mm=round(state.position_mm, 2), force_n=round(state.force_n, 2),
                      coil_c=state.temperature_coil, mos_c=state.temperature_mos)
        tmp = STATUS.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(status) + "\n")
            tmp.replace(STATUS)
        except OSError as exc:
            # A failed telemetry write must not drop a paddle held above the table.
            if now - last_log >= 2:
                print(f"Cannot publish grip status: {exc}", flush=True)
        if stable != previous or now - last_log >= 5:
            print(status, flush=True)
            previous = stable
            last_log = now

    result = grip.grasp(force_n=FORCE_N, hold_s=0, progress=monitor)
    raise RuntimeError(f"Grasp ended: {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engage", action="store_true", help="Close on a seated handle and hold until stopped")
    if not parser.parse_args().engage:
        print(check_grip())
        return

    sys.path.insert(0, str(ROOT.parent / "Litearm-SDK" / "litegrip-python" / "src"))
    from litegrip import LiteGrip

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        STATUS.unlink(missing_ok=True)
        with LiteGrip("can0", disable_on_disconnect=False) as grip:
            if not grip.load_calibration() or not grip.refresh_status():
                raise RuntimeError("LiteGrip calibration or status unavailable")
            state = grip.get_state()
            print(state, flush=True)
            if (not state.fresh or state.error_code != 0 or not 17 <= state.position_mm <= 40
                    or max(state.temperature_coil, state.temperature_mos) >= MAX_TEMP_C):
                raise RuntimeError("Check motor state, temperature and handle seating before enabling")
            grip.disable_on_disconnect = True
            try:
                if not grip.enable().ok:
                    raise RuntimeError("LiteGrip enable failed")
                hold(grip)
            except KeyboardInterrupt:
                print("Stopping LiteGrip", flush=True)
            finally:
                STATUS.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
