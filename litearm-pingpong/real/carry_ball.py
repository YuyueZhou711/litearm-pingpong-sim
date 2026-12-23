#!/usr/bin/env python3
"""Carry the ball on the paddle along spatial paths while keeping it at the center ("waiter task").

    # MuJoCo (arm + paddle + ball + simulated camera with unknown yaw, IMU error, joint zero error, latency)
    python real/carry_ball.py --backend mujoco --yes [--viewer]
    # real arm: terminal A = camera, terminal B = this (system python)
    python tools/d435_ball_tracker.py --udp 127.0.0.1:9870 --polarity dark
    python real/carry_ball.py --backend real --paths line side --size 0.05

Control (50 Hz), see source/rebot_lab/carry.py:
  1. trajectory: rest-to-rest segments, time-scaled to |a_h| <= a_max and |jerk| <= j_max
  2. feed-forward tilt: face normal along a + g e_z (the tray leans into the acceleration)
  3. ball feedback: the ball-on-plate controller (rebot_lab.balance) adds a small tilt
  4. tilt loop: the camera-measured face normal slowly corrects the commanded orientation (PD sag of the big
     joints along the path, joint zero errors, IMU error)
  5. IK of the paddle pose (position + orientation) -> joint targets (+ velocity feed-forward in the driver)
The path is slowed down / paused when the ball drifts > 2.5 cm or is not seen; it resumes when the ball is back.
Same start / calibration as real/balance_ball.py (zero pose -> catch pose -> camera calibration with the paddle EMPTY).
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
sys.path.insert(0, str(ROOT / "real"))

import balance_ball as bb  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.balance import BalanceGains, BallPlateController, ball_offset  # noqa: E402
from rebot_lab.carry import (PaddleIK, Trajectory, frame_from_normal, normal_ff, path_library)  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

DT = spec.CONTROL_DT
LIMITS = spec.CATCH.JOINT_LIMITS if hasattr(spec.CATCH, "JOINT_LIMITS") else spec.URDF_JOINT_LIMITS


def camera_to_base(J_cam: np.ndarray, ik: PaddleIK, q_level: np.ndarray, step: float = 0.01) -> np.ndarray:
    """2x2 rotation from the camera's horizontal frame to the robot base horizontal frame, from the measured
    tilt map (camera) and the same map computed with the robot model (base): M = J_cam J_fk^-1 ~ yaw rotation."""
    n0 = ik.fk(q_level)[1][:, 2]
    Jf = np.zeros((2, 2))
    for k, j in enumerate((bb.J4, bb.J6)):
        q = q_level.copy()
        q[j] += step
        Jf[:, k] = (ik.fk(q)[1][:, 2] - n0)[:2] / step
    M = J_cam @ np.linalg.inv(Jf)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        raise RuntimeError(f"camera / robot tilt maps disagree (reflection): M = {np.round(M, 2).tolist()}")
    return R  # v_cam = R @ v_base


class Carrier:
    def __init__(self, arm, vis: bb.Vision, a, J_cam, q_level, sim=None, log=None, wr=None):
        self.arm, self.vis, self.a, self.sim, self.log = arm, vis, a, sim, log
        self.ik = PaddleIK(UrdfChain(spec.BOUNCE_URDF, spec.PADDLE_LINK), LIMITS)
        self.q_level = q_level.copy()
        # The camera leveling moved joint4 / joint6 away from the catch pose (real arm: joint4 +8 deg = zero error +
        # sag). That is a JOINT offset, so it is kept as one: the IK works in the robot model (level = the catch pose)
        # and the offset is added to joint4 / joint6 of every solution. (Treating it as a constant paddle
        # orientation error instead gave up to 3 deg tilt errors along a large path in MuJoCo.)
        self.dq_lev = q_level - bb.Q_BASE
        self.p_level, R_level = self.ik.fk(bb.Q_BASE)
        self.x_ref = R_level[:, 0]
        self.off_xy = R_level[:, 2][:2].copy()  # the model's own normal at the catch pose (~0)
        self.Rcb = camera_to_base(J_cam, self.ik, q_level)  # v_cam = Rcb @ v_base
        yaw = np.degrees(np.arctan2(self.Rcb[1, 0], self.Rcb[0, 0]))
        print(f"leveling offset kept on the joints: joint4 {np.degrees(self.dq_lev[bb.J4]):+.2f} deg, joint6 "
              f"{np.degrees(self.dq_lev[bb.J6]):+.2f} deg")
        print(f"camera -> robot base: yaw {yaw:.1f} deg; model normal at the catch pose "
              f"({self.off_xy[0]:+.3f}, {self.off_xy[1]:+.3f}) = {np.degrees(np.arcsin(np.linalg.norm(self.off_xy))):.1f} "
              "deg (joint zero errors + sag, compensated)")
        self.wr = wr
        if wr is not None:  # wrist camera: 30 fps -> the softer gains found for balance_ball.py --ball-source wrist
            kp, kd, ki = (a.kp if a.kp != 6.0 else 4.0), (a.kd if a.kd != 4.0 else 3.5), (a.ki if a.ki != 3.0 else 1.5)
        else:
            kp, kd, ki = a.kp, a.kd, a.ki
        gains = BalanceGains(kp=kp, kd=kd, ki=ki, max_tilt=np.radians(a.max_fb_tilt), act_delay=a.act_delay_ms / 1000)
        # wrist: the real detections are several pixels noisy -> trust the motion model more (MuJoCo, 6 px noise)
        self.ctrl = BallPlateController(gains, sigma_meas=0.006 if wr is not None else 0.0015,
                                        q_acc=0.3 if wr is not None else 0.6)
        if wr is not None and sim is None and a.level_file.exists():
            # learned level correction (camera frame, saved by a previous run) -> paddle frame
            Jp = bb.tilt_jacobian(self.ik, q_level)
            U_, _, Vt_ = np.linalg.svd(J_cam @ np.linalg.inv(Jp))
            lv = __import__("json").loads(a.level_file.read_text())
            self.ctrl.integ[:] = (U_ @ Vt_).T @ np.asarray(lv["integral"], float)
            print(f"level correction from {a.level_file.name} applied ({np.round(lv['bias_deg'], 2)} deg, camera frame)")
        self.corr = np.zeros(2)  # tilt-loop correction (base frame, horizontal normal part)
        self.n_filt = None
        self.q_cmd = q_level.copy()
        self.q_path = bb.Q_BASE.copy()
        self.diag = []
        self.last_seen = -1e9
        self.e_cam = None

    # ---- one control step ---------------------------------------------------------------------------------
    def step(self, now: float, disp: np.ndarray, acc: np.ndarray, use_ball: bool = True, acc_ff=None):
        """acc: acceleration now; acc_ff: acceleration used for the feed-forward tilt (sampled a little AHEAD, to
        make up for the time the arm needs to tilt the paddle)."""
        if acc_ff is None:
            acc_ff = acc
        a = self.a
        vis = self.vis
        if self.wr is not None:
            vis.poll()  # D435i: the paddle normal for the tilt loop only
            for t, e in self.wr.poll():  # wrist camera: ball offset in the PADDLE frame
                if np.linalg.norm(e) > 0.08:
                    continue
                if now - self.last_seen > 0.4:
                    self.ctrl.reset()
                self.ctrl.measure(t, e)
                self.last_seen, self.e_cam = max(self.last_seen, t), e
        else:
            for t, b, c, n, h_st in vis.poll():
                e = ball_offset(b, c, n)
                if (b - c) @ n < 0 or (b - c) @ n > 0.045 or not vis.is_ball(e, h_st):
                    continue
                if now - self.last_seen > 0.4:
                    self.ctrl.reset()
                self.ctrl.measure(t, e)
                self.last_seen, self.e_cam = t, e
        ball_ok = use_ball and now - self.last_seen < 0.4
        # without a ball the tilt returns to (true) level smoothly (shaped), never in one step
        d_ctrl = self.ctrl.command(now) if ball_ok else self.ctrl.idle(now)
        # wrist: already in the paddle frame = base horizontal axes on these paths (no yaw); D435i: camera -> base
        d_fb_b = d_ctrl if self.wr is not None else self.Rcb.T @ d_ctrl
        n_true = normal_ff(acc) + np.r_[d_fb_b, 0.0]
        n_true /= np.linalg.norm(n_true)
        # tilt loop: compare the camera-measured face normal with the wanted one (both gravity frames)
        if vis.pad_n is not None and now - vis.pad_t < 0.15 and a.tilt_gain > 0:
            meas_b = self.Rcb.T @ vis.pad_n[:2]
            # the camera's face normal jumps by degrees when the ball / a hand disturbs the outline: ignore jumps
            if self.n_filt is None:
                self.n_filt = meas_b.copy()
            if np.linalg.norm(meas_b - self.n_filt) < np.radians(1.5):
                self.n_filt += 0.2 * (meas_b - self.n_filt)
                want_b = n_true[:2]
                self.corr = np.clip(self.corr + a.tilt_gain * (want_b - self.n_filt) * DT, -0.06, 0.06)
            else:
                self.n_filt += 0.02 * (meas_b - self.n_filt)  # follow a real change slowly
        # slow layer: IK (all joints) for the path position + feed-forward tilt + slow tilt-loop correction
        n_slow = normal_ff(self.a.ff_scale * np.asarray(acc_ff))
        n_model = np.r_[n_slow[:2] + self.off_xy + self.corr, n_slow[2]]
        n_model /= np.linalg.norm(n_model)
        R_des = frame_from_normal(n_model, self.x_ref)
        q, err = self.ik.solve(self.q_path, self.p_level + disp, R_des, iters=3)
        reach_ok = np.linalg.norm(err[:3]) < 0.01 and np.linalg.norm(err[3:]) < np.radians(3)
        self.q_path = q
        # fast layer: the ball feedback tilt goes straight to the two wrist joints (as in balance_ball.py):
        # the big joints (kp 150, heavy, sagging) would add lag and make the ball loop oscillate
        n0 = self.ik.fk(q)[1][:, 2]
        J46 = np.zeros((2, 2))
        for k, j in enumerate((bb.J4, bb.J6)):
            qq = q.copy()
            qq[j] += 0.01
            J46[:, k] = (self.ik.fk(qq)[1][:, 2] - n0)[:2] / 0.01
        dq = np.linalg.solve(J46, d_fb_b)
        q_cmd = q + self.dq_lev
        q_cmd[bb.J4] += dq[0]
        q_cmd[bb.J6] += dq[1]
        self.q_cmd = np.clip(q_cmd, LIMITS[:, 0], LIMITS[:, 1])
        self.arm.command(self.q_cmd)
        self.arm.tick()
        st = self.ctrl.state
        if self.sim is not None:  # diagnostics: wanted (feed-forward + feedback) vs actual face normal, base frame
            R = self.sim.d.xmat[self.sim.pid].reshape(3, 3)
            self.diag.append((now, *n_true, *R[:, 2], *(self.p_level + disp), *self.sim.d.xpos[self.sim.pid]))
        if self.log is not None:
            self.log.writerow([f"{now:.4f}", *[f"{x:.4f}" for x in disp], *[f"{x:.3f}" for x in acc],
                               *(["", ""] if st is None else [f"{x:.5f}" for x in st[0]]),
                               *[f"{np.degrees(x):.3f}" for x in d_fb_b], *[f"{np.degrees(x):.3f}" for x in self.corr],
                               int(ball_ok)])
        return ball_ok, (None if st is None else st[0]), reach_ok


def parse_waypoints(text: str) -> list[np.ndarray]:
    """'x,y,z; x,y,z; ...' in cm, relative to the start pose (x forward, y left, z up)."""
    pts = []
    for chunk in text.split(";"):
        if chunk.strip():
            v = [float(c) for c in chunk.split(",")]
            if len(v) != 3:
                raise ValueError(f"waypoint '{chunk}': need x,y,z in cm")
            pts.append(np.array(v) / 100.0)
    return pts


def paths_for(name: str, a) -> list:
    """Named test path, or 'custom': straight rest-to-rest segments through --waypoints and back to the start."""
    if name != "custom":
        return path_library(name, a.size)
    pts = [np.zeros(3)] + parse_waypoints(a.waypoints) + [np.zeros(3)]
    for p in pts:
        if np.linalg.norm(p[:2]) > 0.15 or abs(p[2]) > 0.10:
            raise ValueError(f"waypoint {np.round(100 * p, 1)} cm is outside the allowed box (15 cm around, 10 cm up/down)")
    return [(lambda d: (lambda u: np.outer(u, d)))(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)]


def run(arm, vis, a, J_cam, q_level, sim=None, log=None, wr=None):
    car = Carrier(arm, vis, a, J_cam, q_level, sim, log, wr=wr)
    run.car = car
    now = vis.now
    results = []

    def hold(seconds, need_settle=False):
        """Balance at the current end point; with need_settle: until the ball is seen within --start-radius-mm of
        the centre for --start-hold-s (it does not have to be still; max seconds)."""
        t_end, t_in = now() + seconds, None
        while now() < t_end:
            ok, e, _ = car.step(now(), hold.disp, np.zeros(3))
            if need_settle:
                if ok and e is not None and np.linalg.norm(e) < a.start_radius_mm / 1000.0:
                    t_in = now() if t_in is None else t_in
                    if now() - t_in > a.start_hold_s:
                        return True
                else:
                    t_in = None
        return not need_settle

    hold.disp = np.zeros(3)
    if sim is not None:
        sim.place_ball(np.zeros(2) if a.no_settle else np.array([0.01, -0.005]))
    else:
        print("put the ball on the paddle near the center; the path starts once it sits still at the center")
    if a.no_settle and sim is not None:
        hold(0.3)
    elif not hold(30.0 if sim is None else 6.0, need_settle=True):
        print(f"the ball was not seen within {a.start_radius_mm:.0f} mm of the centre: stopping")
        return results
    ladder = [float(x) for x in a.speed_ladder.split(",")] if a.speed_ladder else [a.a_max]
    plan = [(name, am) for am in ladder for name in a.paths]
    for name, a_max in plan:
        if results and (not results[-1][5] or (len(ladder) > 1 and results[-1][2] > a.ladder_stop_mm / 1000)):
            print(f"\nstopping the speed ladder: last run {'FELL' if not results[-1][5] else f'max offset {1000 * results[-1][2]:.0f} mm'}")
            break
        j_max = max(a.j_max, 10.0 * a_max) if len(ladder) > 1 else a.j_max
        tr = Trajectory(paths_for(name, a), a_max=a_max, j_max=j_max)
        print(f"\npath '{name}' at a_max {a_max:.2f} m/s^2: {tr.duration:.2f} s", flush=True)
        tau, r, rdot = 0.0, 0.0, 0.0
        emax, etrue_max, fell, paused = 0.0, 0.0, False, 0.0
        t0 = now()
        while tau < tr.duration - 1e-6:
            if now() - t0 > 6 * tr.duration + 20:
                print("  path takes too long (ball keeps drifting): stopping it here")
                break
            e = car.e_cam
            ball_ok = now() - car.last_seen < 0.4
            # keep going unless the ball is near the rim or not seen; resume a bit inside (hysteresis)
            lim = a.pause_mm / 1000.0 * (0.8 if r < 0.5 else 1.0)
            want = 1.0 if (a.no_settle or (ball_ok and e is not None and np.linalg.norm(e) < lim)) else 0.0
            # path speed r: critically damped 2nd order (r_dot continuous) -> the path acceleration
            # p'' r^2 + p' r_dot has no steps when the path slows down / resumes (a linear ramp gave a jolt)
            w = 2.0 * a.r_rate
            rddot = float(np.clip(w * w * (want - r) - 2.0 * w * rdot, -3.0 * a.r_rate * w, 3.0 * a.r_rate * w))
            rdot = float(np.clip(rdot + rddot * DT, -a.r_rate, a.r_rate))
            r = r + rdot * DT
            if r <= 0.0 or r >= 1.0:
                r, rdot = float(np.clip(r, 0.0, 1.0)), 0.0
            if r < 0.02:
                paused += DT
            tau = min(tau + r * DT, tr.duration)
            p, v, acc_path = tr.sample(tau)
            acc = acc_path * r * r + v * rdot  # time warp tau(t): real acceleration = p'' r^2 + p' r_dot
            hold.disp = p
            _, v_l, a_l = tr.sample(min(tau + r * a.ff_lead_ms / 1000.0, tr.duration))
            acc_lead = a_l * r * r + v_l * rdot
            ok, e, reach_ok = car.step(now(), p, acc, acc_ff=acc_lead)
            if not reach_ok:
                print("  IK: target out of reach -> stopping this path")
                break
            if e is not None and ok:
                emax = max(emax, float(np.linalg.norm(e)))
            if sim is not None:
                et, h, _ = sim.truth()
                etrue_max = max(etrue_max, float(np.linalg.norm(et)))
                if h < -0.01 or np.linalg.norm(et) > 0.085:
                    fell = True
                    print("  ball FELL OFF")
                    break
        if fell:
            results.append((f"{name}@{a_max:g}", tr.duration, emax, etrue_max, paused, False))
            break
        hold(2.0)
        et_final = None if sim is None else np.linalg.norm(sim.truth()[0])
        results.append((f"{name}@{a_max:g}", tr.duration, emax, etrue_max, paused, True))
        print(f"  done: max offset (camera) {1000 * emax:.1f} mm" + ("" if sim is None else
              f", true max {1000 * etrue_max:.1f} mm, at the end {1000 * et_final:.1f} mm") +
              f", paused {paused:.1f} s", flush=True)
    # back to the start point of all paths (they all end where they start) and level
    hold(1.0)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mujoco", "real"], default="mujoco")
    ap.add_argument("--paths", nargs="+", default=["line", "side", "updown", "circle", "square", "helix3d"],
                    help="line side updown circle square helix3d figure8, or custom (with --waypoints)")
    ap.add_argument("--size", type=float, default=0.08, help="path size (m): line length, square side, ...")
    ap.add_argument("--speed-ladder", default="", help="e.g. 0.2,0.3,0.4,0.5,0.6: run the paths again and again "
                                                       "with these a_max (slow -> fast); stops when the ball fell or "
                                                       "drifted more than --ladder-stop-mm")
    ap.add_argument("--ladder-stop-mm", type=float, default=50.0)
    ap.add_argument("--start-radius-mm", type=float, default=30.0,
                    help="the path starts once the ball is seen within this distance of the centre ...")
    ap.add_argument("--start-hold-s", type=float, default=0.3, help="... for this long (it need not be still)")
    ap.add_argument("--pause-mm", type=float, default=45.0,
                    help="the path slows to a stop only when the ball is farther than this from the centre "
                         "(near the rim) or not seen; it resumes inside 80%% of it")
    ap.add_argument("--waypoints", default="", help="with --paths custom: 'x,y,z; x,y,z; ...' in cm relative to the "
                                                    "start (x forward, y left, z up); back to the start at the end")
    ap.add_argument("--a-max", type=float, default=0.5, help="max horizontal acceleration (m/s^2): ~2.9 deg tilt")
    ap.add_argument("--j-max", type=float, default=5.0, help="max jerk (m/s^3): tilt rate ~ jerk / g")
    ap.add_argument("--ff-lead-ms", type=float, default=0.0,
                    help="feed-forward tilt taken this much ahead on the path (arm lag)")
    ap.add_argument("--ff-scale", type=float, default=1.0, help="feed-forward tilt scale (test: 0 = no feed-forward)")
    ap.add_argument("--r-rate", type=float, default=1.5, help="how fast the path slows down / resumes (1/s)")
    ap.add_argument("--tilt-gain", type=float, default=1.5, help="camera tilt loop (1/s), 0 = off")
    ap.add_argument("--max-fb-tilt", type=float, default=5.0, help="ball feedback tilt limit (deg)")
    ap.add_argument("--udp-port", type=int, default=9870)
    ap.add_argument("--ball-source", choices=["wrist", "d435"], default="wrist")
    ap.add_argument("--wrist-udp-port", type=int, default=9873)
    ap.add_argument("--level-file", type=Path, default=ROOT / "logs" / "balance" / "level_correction.json")
    ap.add_argument("--kp", type=float, default=6.0)
    ap.add_argument("--kd", type=float, default=4.0)
    ap.add_argument("--ki", type=float, default=3.0)
    ap.add_argument("--act-delay-ms", type=float, default=40.0)
    ap.add_argument("--calib-step-deg", type=float, default=3.0)
    ap.add_argument("--max-joint-speed", type=float, default=1.5)
    ap.add_argument("--zero-tol", type=float, default=0.15)
    ap.add_argument("--vel-ff", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--wrist-kd", type=float, default=None)
    ap.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True,
                    help="spline playback of the joint targets in the 200 Hz motor loop (default on)")
    ap.add_argument("--friction-ff", type=float, default=0.7,
                    help="joint friction compensation torque, x the identified values (real/drivers.py); 0 = off")
    ap.add_argument("--yes", action="store_true", help="mujoco only: no confirmations")
    g = ap.add_argument_group("mujoco test")
    g.add_argument("--sim-latency-ms", type=float, default=25.0)
    g.add_argument("--sim-cmd-delay-ms", type=float, default=10.0)
    g.add_argument("--sim-ball-noise-mm", type=float, default=0.8)
    g.add_argument("--sim-camera-yaw-deg", type=float, default=35.0)
    g.add_argument("--sim-zero-error-deg", type=float, default=5.0)
    g.add_argument("--sim-joint-friction", type=float, default=0.3)
    g.add_argument("--sim-imu-error-deg", type=float, default=0.0)
    g.add_argument("--sim-phantom", action="store_true")
    g.add_argument("--sim-wrist-latency-ms", type=float, default=60.0)
    g.add_argument("--sim-wrist-flip-x", action="store_true")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--sim-ideal-gravity", action="store_true", help="test: exact gravity torque feed-forward")
    g.add_argument("--no-settle", action="store_true", help="test: ball placed at the center, path starts at once, "
                                                             "never paused (feed-forward only checks)")
    g.add_argument("--viewer", action="store_true")
    a = ap.parse_args()

    def ask(prompt: str) -> bool:
        if a.backend == "mujoco" and a.yes:
            print(prompt, "[auto yes]")
            return True
        try:
            return input(f"{prompt} [type yes] ").strip().lower() == "yes"
        except EOFError:
            return False

    sim = None
    if a.backend == "mujoco":
        sim = bb.SimRig(a)
        if a.sim_ideal_gravity:  # test only: MuJoCo's exact gravity torque (no ball) as feed-forward
            def _g(rig):
                return rig.d.qfrc_bias[rig.vadr] - 0.0
            sim.grav_comp = _g
        arm, src, now_fn = sim, sim, (lambda: sim.d.time)
    else:
        from drivers import RealRebotDriver

        arm = RealRebotDriver(hw_yaml=str(bb.ARM_ONLY_YAML), max_joint_speed=a.max_joint_speed)
        src, now_fn = bb.VisionUDP(a.udp_port), time.time
    arm.fric_scale = a.friction_ff
    vis = bb.Vision(src, now_fn)
    log_path = ROOT / "logs" / "carry" / f"carry_{a.backend}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flog = open(log_path, "w", newline="")
    log = csv.writer(flog)
    log.writerow(["t", "dx", "dy", "dz", "ax", "ay", "az", "ex_cam", "ey_cam", "fb_tilt_x_deg", "fb_tilt_y_deg",
                  "corr_x_deg", "corr_y_deg", "ball_ok"])
    arm.start()
    marks = {}
    clock = getattr(arm, "clock", time.perf_counter)  # the motor log's time base
    servo_log = log_path.with_name(log_path.stem + "_servo.npz")
    if hasattr(arm, "start_servo_log"):
        arm.start_servo_log()
        marks["start"] = clock()
    try:
        _, q0, _ = arm.state()
        print(f"start pose {np.round(q0, 3)} rad")
        if a.backend == "real" and np.any(np.abs(q0) > a.zero_tol):
            print(f"REFUSING: the arm is not at the zero pose (|q| > {a.zero_tol} rad). Put it back and run again.")
            return
        if not ask("move slowly (0.3 rad/s) to the catch pose? Keep a hand on the emergency stop."):
            return
        marks["ramp_to_catch_pose"] = clock()
        arm.ramp_to(bb.Q_BASE, max_vel=0.3)
        bb.apply_servo(arm, a.vel_ff, bb.wrist_kd(a), smooth=a.smooth)
        marks["calibration"] = clock()
        J_cam, q_level = bb.calibrate(arm, vis, bb.Q_BASE, np.radians(a.calib_step_deg), ask)
        tr_info = ", ".join(f"{p} {Trajectory(paths_for(p, a), a.a_max, a.j_max).duration:.1f} s" for p in a.paths)
        if not ask(f"carry the ball along: {tr_info} (size {100 * a.size:.0f} cm)? The arm moves the paddle in space."):
            return
        wr = None
        if a.ball_source == "wrist":
            wr = bb.WristPrimary(sim if sim is not None else bb.VisionUDP(a.wrist_udp_port),
                                 None if sim is not None else ROOT / "logs" / "camera" / "wrist_face.json",
                                 ref_px=bb.SimRig.SIM_REF if sim is not None else None)
            print("ball sensor: wrist camera (paddle frame)")
        marks["carry"] = clock()
        res = run(arm, vis, a, J_cam, q_level, sim, log, wr=wr)
        marks["end"] = clock()
        if res:
            print(f"\n{'path @ a_max':14s} {'time s':>6} {'max offset mm (camera)':>22} {'true max mm':>11} {'paused s':>8} result")
            for name, T, em, et, pz, ok in res:
                print(f"{name:14s} {T:6.2f} {1000 * em:22.1f} {('%11.1f' % (1000 * et)) if sim else '          -'} "
                      f"{pz:8.1f} {'ok' if ok else 'FELL'}")
    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        flog.close()
        print("log:", log_path)
        arm.shutdown()
        if hasattr(arm, "save_servo_log"):
            arm.save_servo_log(servo_log, marks)
            print(f"motor loop log: {servo_log}  (python3 tools/servo_report.py {servo_log.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
