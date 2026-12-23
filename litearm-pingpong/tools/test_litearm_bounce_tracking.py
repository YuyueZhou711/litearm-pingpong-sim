"""Offline regressions for LiteArm bounce tracking. No camera, motors or UDP traffic."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from litearm_deploy_bounce import (
    BounceTrack, CAMERA_COMMAND, Paddle, PaddleHistory, WAIT_TILT_HARD_DEG, WAIT_TILT_LIMIT_TICKS,
    _cluster_static, arm_cfg, check_wait_tilt, learn_empty, level_ready,
    load_model_pose, main as deploy_main, run_real_episodes, static_min_count, tilt_deg,
)


class BounceTrackTest(unittest.TestCase):
    def setUp(self):
        self.pad = Paddle(arm_cfg.READY_CENTER, np.array([0., 0., 1.]), np.zeros(3), arm_cfg.FACE_RADIUS)
        self.track = BounceTrack(0., lambda t: self.pad)

    def measure(self, t, height, dx=0., delay=0.011):
        point = self.pad.center + np.array([dx, 0., height])
        return self.track.update(t + delay, t, point, None, active=True)

    def test_placement_and_lift_do_not_consume_an_episode(self):
        # Heights from the spurious second Shadow episode, followed by a lift.
        heights = [0.0133, 0.0122, 0.0123, 0.0110, 0.0102, 0.0165, 0.0169, 0.0160]
        for i, height in enumerate(heights + [0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15]):
            t = i / 90
            self.measure(t, height)
            self.assertNotEqual(self.track.drop_gate(t + 0.011, -1.0), "drop")

    def test_drop_requires_recent_descent_and_downward_velocity(self):
        for i, height in enumerate([0.180, 0.166, 0.151, 0.135]):
            self.measure(i * 0.011, height)
        self.assertEqual(self.track.drop_gate(0.044, -1.3), "drop")
        self.assertEqual(self.track.drop_gate(0.044, -1.3, vxy=0.55), "drop")
        self.assertEqual(self.track.drop_gate(0.044, -1.3, vxy=0.80), "too_fast_xy")
        self.assertEqual(self.track.drop_gate(0.044, -0.4), "not_falling")
        self.assertEqual(self.track.drop_gate(0.044, 1.0), "not_falling")
        self.assertEqual(self.track.drop_gate(0.080, -1.3), "stale")
        self.measure(0.044, 0.12, dx=0.25)
        self.assertEqual(self.track.drop_gate(0.055, -1.3), "unconfirmed")

    def test_release_from_rest_eventually_triggers(self):
        for i in range(15):
            t = i / 90
            self.measure(t, 0.18 - 4.795 * t**2)
            _, v = self.track.ekf.query(t + 0.011, self.pad)
            if self.track.drop_gate(t + 0.011, v[2]) == "drop":
                self.assertGreaterEqual(i, 4)
                return
        self.fail("A centered 18 cm release was missed")

    def test_jump_breaks_confirmation_without_moving_track(self):
        for i in range(3):
            self.measure(i * 0.02, 0.20 - 4.795 * (i * 0.02)**2)
        self.assertEqual(self.track.streak, 3)
        self.assertEqual(self.measure(0.06, 0.19, dx=0.257), "jump")
        self.assertEqual(self.track.ekf.last_meas_t, 0.04)
        self.assertEqual(self.measure(0.08, 0.17), "accepted")
        self.assertEqual(self.track.streak, 1)

    def test_late_frames_cannot_refresh_or_bridge_a_gap(self):
        self.measure(0.01, 0.18)
        self.assertEqual(self.measure(0.01, 0.18), "old")
        self.assertEqual(self.measure(0.02, 0.18, delay=-0.01), "future")
        self.assertEqual(self.measure(0.03, 0.18, delay=0.18), "stale")
        self.assertEqual(self.track.ekf.last_meas_t, 0.01)
        self.assertEqual(self.measure(0.20, 0.18), "reset")
        self.assertEqual(self.track.streak, 1)

    def test_ekf_reinitialization_does_not_inherit_impact_gate(self):
        ekf = self.track.ekf
        ekf.t_impact = 0.01
        self.measure(0.02, 0.02)
        self.assertLess(ekf.t_impact, 0.)
        for i in range(1, 9):
            self.measure(0.02 + i * 0.01, 0.02)
        decisions = [self.measure(t, 0.02, dx=0.06) for t in (0.11, 0.12, 0.13)]
        self.assertEqual(decisions, ["outlier", "outlier", "reset"])
        self.assertEqual(self.track.streak, 1)

    def drop(self, dx):
        for i in range(19):
            dt = i / 90 - 0.21
            self.measure(i / 90, 0.02 - 2.02 * dt - 4.795 * dt**2, dx)
        _, velocity = self.track.ekf.query(0.23, self.pad)
        self.assertGreater(velocity[2], 1.4)
        self.assertEqual(self.track.hits, 0)
        for i in range(19, 28):
            dt = i / 90 - 0.21
            self.measure(i / 90, 0.02 + 1.72 * dt - 4.795 * dt**2, dx)

    def test_measured_rebound_scores_once(self):
        self.drop(0.)
        self.assertEqual(self.track.hits, 1)
        self.assertEqual(self.track.rebounds, 1)

    def test_lower_speed_rebound_does_not_change_scoring(self):
        for i in range(30):
            dt = i / 90 - 0.21
            speed = -2.02 if dt < 0 else 1.15
            self.measure(i / 90, 0.02 + speed * dt - 4.795 * dt**2)
        self.assertEqual(self.track.rebounds, 1)
        self.assertEqual(self.track.hits, 0)

    def test_rebound_outside_face_does_not_score(self):
        self.drop(0.086)
        self.assertEqual(self.track.hits, 0)
        self.assertEqual(self.track.rebounds, 0)

    def test_rest_requires_a_fresh_continuous_stationary_ball(self):
        for i in range(60):
            t = i / 90
            self.track.update(t + .01, t, self.pad.center + [0., 0., .02], None, False)
            if t < .60:
                self.assertNotEqual(self.track.rest_gate(t + .01), "rest")
        self.assertEqual(self.track.rest_gate(t + .01), "rest")
        self.assertNotEqual(self.track.rest_gate(t + .05), "rest")
        self.track.update(t + .07, t + .06, self.pad.center + [0., 0., .02], None, False)
        self.assertNotEqual(self.track.rest_gate(t + .07), "rest")

    def test_rolling_off_center_and_hovering_balls_cannot_start(self):
        for dx, speed, height in [(-.015, .04, .02), (.04, 0., .02), (0., 0., .045)]:
            track = BounceTrack(0., lambda t: self.pad)
            for i in range(70):
                t = i / 90
                track.update(t + .01, t, self.pad.center + [dx + t * speed, 0., height], None, False)
                self.assertNotEqual(track.rest_gate(t + .01), "rest")


class LevelTest(unittest.TestCase):
    def test_feedback_trim_and_unresponsive_arm(self):
        pose, _ = load_model_pose()
        driver = Mock()
        bias = np.radians([.14, -.13, -.18, -.37, -.29, -.16, .27])
        driver.state.side_effect = lambda: (0., driver.command.call_args.args[0] + bias, np.zeros(7))
        target = level_ready(driver, pose, np.zeros(7))
        self.assertGreater(driver.ramp_to.call_count, 1)
        self.assertLessEqual(tilt_deg(pose.face(target + bias)[1][:, 2]), .15)
        driver.state.side_effect = lambda: (0., pose.ready + bias, np.zeros(7))
        with self.assertRaisesRegex(RuntimeError, "调平未通过"):
            level_ready(driver, pose, np.zeros(7))


class BackgroundTest(unittest.TestCase):
    @patch("litearm_deploy_bounce.socket.socket")
    def test_ready_waits_for_camera(self, socket_factory):
        cmd = socket_factory.return_value.__enter__.return_value
        cmd.recvfrom.side_effect = [BlockingIOError(), (b"empty_ready", CAMERA_COMMAND)]
        driver = Mock()
        learn_empty(driver, np.zeros(7))
        self.assertEqual(cmd.recvfrom.call_count, 2)
        self.assertEqual(driver.tick.call_count, driver.command.call_count)

    @patch("litearm_deploy_bounce.socket.socket")
    def test_no_background_ack_aborts_before_ready(self, socket_factory):
        cmd = socket_factory.return_value.__enter__.return_value
        cmd.recvfrom.side_effect = BlockingIOError
        with self.assertRaisesRegex(RuntimeError, "未收到空拍面背景确认"):
            learn_empty(Mock(), np.zeros(7))


class SafetyLockTest(unittest.TestCase):
    def test_real_rest_start_is_locked(self):
        with self.assertRaisesRegex(RuntimeError, "已暂停锁定"):
            run_real_episodes(Mock(), Mock(), load_model_pose()[0], np.zeros(7), 9870, 1, 5.0, 0.75, "shadow",
                              rest_start=True)
        with patch.object(sys, "argv", ["litearm_deploy_bounce.py", "--backend", "real",
                                        "--rest-start", "--remote-feed"]):
            with self.assertRaises(SystemExit) as ctx:
                deploy_main()
            self.assertNotEqual(ctx.exception.code, 0)

    def test_active_candidate_disambiguation(self):
        pad = Paddle(arm_cfg.READY_CENTER, np.array([0., 0., 1.]), np.zeros(3), arm_cfg.FACE_RADIUS)
        track = BounceTrack(0., lambda t: pad)
        real_ball = np.array([0.489, -0.072, 0.510])
        wall_blob = np.array([0.463, 0.056, 0.349])
        # Uninitialized track never disambiguates.
        self.assertIsNone(track.choose_active_candidate(0.02, 0.01, [(wall_blob, None), (real_ball, None)]))
        track.update(0.011, 0.0, np.array([0.471, -0.059, 0.498]), None, active=True)
        picked = track.choose_active_candidate(0.022, 0.011, [(wall_blob, None), (real_ball, None)])
        self.assertIsNotNone(picked)
        np.testing.assert_allclose(picked[0], real_ball)
        # Two nearby candidates are ambiguous and rejected (never guess).
        twin = real_ball + np.array([0.01, 0.0, 0.0])
        self.assertIsNone(track.choose_active_candidate(0.022, 0.011, [(real_ball, None), (twin, None)]))

    def test_static_blacklist_filters_repeated_spots(self):
        spot = self.pad_spot()
        clustered = _cluster_static([spot + np.array([0.001 * i, 0.0, 0.0]) for i in range(6)])
        self.assertEqual(len(clustered), 1)
        track = BounceTrack(0., lambda t: self._pad(), black_b=clustered)
        self.assertEqual(track.update(0.011, 0.0, spot + np.array([0.005, 0.0, 0.0]), None, active=False), "static")
        real = self._pad().center + np.array([0.0, 0.0, 0.18])
        self.assertEqual(track.update(0.022, 0.011, real, None, active=False), "start")

    def test_paddle_history_midpoint_velocity_and_ekf_overlap(self):
        pose, _ = load_model_pose()
        hist = PaddleHistory(pose, np.zeros(7))
        c0 = np.array([0.44, 0.0, 0.36])
        n0 = np.array([0.0, 0.0, 1.0])
        # Constant acceleration z(t) = 0.5 * a * t^2 -> midpoint velocity = a * t.
        hist.buf.append((0.00, c0.copy(), n0.copy(), np.zeros(3)))
        hist.buf.append((0.02, c0 + np.array([0.0, 0.0, 0.002]), n0.copy(), np.array([0.0, 0.0, 0.10])))
        hist.buf.append((0.04, c0 + np.array([0.0, 0.0, 0.008]), n0.copy(), np.array([0.0, 0.0, 0.30])))
        hist.buf.append((0.06, c0 + np.array([0.0, 0.0, 0.018]), n0.copy(), np.array([0.0, 0.0, 0.50])))
        # Midpoint of [0.02, 0.04] is 0.03 -> exact velocity 0.30 m/s.
        pad = hist.at(0.03)
        self.assertAlmostEqual(pad.velocity[2], 0.30, places=3)
        # Ball fully below paddle face must not rebound upward when require_overlap=True.
        track = BounceTrack(0., lambda t: self._pad())
        self.assertTrue(track.ekf.min_contact_h < 0.0)
        self.assertAlmostEqual(track.ekf.impact_gate_s, 0.1)
        x = np.array([0.44, 0.0, 0.30, 0.0, 0.0, -1.0])
        out = track.ekf._propagate_state(x, 0.0, 0.01, self._pad(), False)
        self.assertLess(out[5], -1.0)

    def test_wait_tilt_guard_allows_single_tick_jitter(self):
        # Single micro-jitter slightly above LEVEL_TOLERANCE_DEG (0.20 deg) must not abort.
        bad, abort = check_wait_tilt(0.25, 0)
        self.assertEqual((bad, abort), (1, False))
        # Recovery resets the consecutive counter.
        bad, abort = check_wait_tilt(0.10, bad)
        self.assertEqual((bad, abort), (0, False))
        # Sustained tilt over LEVEL_TOLERANCE_DEG aborts on tick WAIT_TILT_LIMIT_TICKS.
        for i in range(1, WAIT_TILT_LIMIT_TICKS):
            bad, abort = check_wait_tilt(0.25, bad)
            self.assertEqual((bad, abort), (i, False))
        bad, abort = check_wait_tilt(0.25, bad)
        self.assertEqual((bad, abort), (WAIT_TILT_LIMIT_TICKS, True))
        # Hard bump/slip exceeds WAIT_TILT_HARD_DEG immediately.
        _, abort = check_wait_tilt(WAIT_TILT_HARD_DEG + 0.01, 0)
        self.assertTrue(abort)

    def test_static_blacklist_ignores_brief_apex_pass(self):
        # 3 s at 90 fps requires >= 81 frames; a brief 15-frame hover must NOT poison the apex zone.
        min_n = static_min_count(3.0)
        self.assertEqual(min_n, 81)
        spot = self.pad_spot()
        self.assertEqual(_cluster_static([spot.copy() for _ in range(15)], min_count=min_n), [])
        self.assertEqual(len(_cluster_static([spot.copy() for _ in range(min_n)], min_count=min_n)), 1)

    def test_ball_stream_epipolar_ncc_recovers_split_right_ball(self):
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import cv2
        import ball_stream as bs

        cal = {
            "points": [{"P": [0.44, 0.0, 0.38]}],
            "ball_radius_m": 0.020,
            "d435": {"ir1": {"R_cam_from_base": np.eye(3).tolist(), "t_cam_from_base": [-0.44, 0.0, 0.14]}},
        }
        loc = bs.IrBallLocator(cal, {"g_lo": 84, "g_hi": 255, "r_ref": 17.0}, 430.0, 430.0, 424.0, 240.0, 0.05)
        loc.volume = "bounce"
        # Empty scene with a bright horizontal band matching ball gray level in right camera (like EP4).
        eL = np.full((480, 848), 50, dtype=np.uint8)
        eR = np.full((480, 848), 50, dtype=np.uint8)
        eR[233:247, :] = 160
        L, R = eL.copy(), eR.copy()
        # Ball at z_cam = 0.50 m -> disp = 43.0 px, expected r = 17.2 px, uL=424, vL=240, uR=381, vR=240.
        cv2.circle(L, (424, 240), 17, 165, -1)
        cv2.circle(R, (381, 240), 17, 165, -1)
        # Empty frame must produce zero detections.
        loc.set_empty(eL, eR)
        self.assertEqual(loc.locate(eL, eR)[0], [])
        # Split right ball must be recovered near (0.44, 0.0, 0.36) m.
        pts, _, _ = loc.locate(L, R)
        self.assertEqual(len(pts), 1)
        np.testing.assert_allclose(pts[0][0], np.array([0.44, 0.0, 0.36]), atol=0.015)

    def test_active_track_survives_reset_and_keeps_running(self):
        # Verify an active episode does NOT abort when a 0.18 s gap triggers decision == "reset".
        pose, _ = load_model_pose()
        actor = Mock(return_value=np.zeros(7))
        driver = Mock()
        q_ready = pose.ready
        driver.state.side_effect = lambda: (0.0, q_ready.copy(), np.zeros(7))
        now = [100.0]
        # 5 frames falling to trigger drop, then a 0.18 s gap (> 0.15 s MAX_TRACK_GAP, < 0.30 s BALL_LOST_TIMEOUT),
        # then 2 frames inside workspace, then let time expire via max_s.
        batches = [
            [(now[0] - 0.01, np.array([0.44, 0.0, 0.56]), None, 1, None)],
            [(now[0] + 0.00, np.array([0.44, 0.0, 0.54]), None, 2, None)],
            [(now[0] + 0.01, np.array([0.44, 0.0, 0.52]), None, 3, None)],
            [(now[0] + 0.02, np.array([0.44, 0.0, 0.49]), None, 4, None)],
            [(now[0] + 0.03, np.array([0.44, 0.0, 0.46]), None, 5, None)],
            [(now[0] + 0.21, np.array([0.44, -0.05, 0.46]), None, 21, None)],
            [(now[0] + 0.22, np.array([0.44, -0.05, 0.44]), None, 22, None)],
        ]
        times = [100.00, 100.01, 100.02, 100.03, 100.04, 100.22, 100.23, 100.60]
        idx = [0]
        def fake_poll():
            i = idx[0]
            return batches[i] if i < len(batches) else []
        def fake_tick():
            idx[0] += 1
            now[0] = times[min(idx[0], len(times) - 1)]
        def fake_time():
            return now[0]
        driver.tick.side_effect = fake_tick
        src = Mock()
        src.poll.side_effect = fake_poll
        import tempfile, io, contextlib
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with (patch("litearm_deploy_bounce.UdpBallSource", return_value=src),
                  patch("litearm_deploy_bounce.level_ready", return_value=q_ready),
                  patch("litearm_deploy_bounce.learn_empty"),
                  patch("litearm_deploy_bounce.learn_static", return_value=([], [])),
                  patch("litearm_deploy_bounce.LOG_DIR", Path(tmp)),
                  patch("litearm_deploy_bounce.time.time", side_effect=fake_time),
                  contextlib.redirect_stdout(buf)):
                run_real_episodes(driver, actor, pose, np.zeros(7), 9870, 1, 5.0, 1.0, "shadow", learn_static_s=0.0)
            out = buf.getvalue()
        self.assertIn("ball lost (camera)", out)
        self.assertNotIn("-> track reset", out)
        self.assertIn("(1 resets)", out)

    @staticmethod
    def _pad():
        return Paddle(arm_cfg.READY_CENTER, np.array([0., 0., 1.]), np.zeros(3), arm_cfg.FACE_RADIUS)

    @classmethod
    def pad_spot(cls):
        return arm_cfg.READY_CENTER + np.array([0.05, 0.04, 0.15])


if __name__ == "__main__":
    unittest.main()
