#!/usr/bin/env python3
"""Live D435i infrared view for placing / aiming the camera and checking the black ball's contrast.

Shows IR left | IR right (848x480, 90 fps by default) with a crosshair, a rule-of-thirds grid, the frame rate,
exposure / gain / emitter state and the image brightness. With detection on (key d): every dark blob in yellow,
the stereo-consistent ball (epipolar line + size matching its distance) in red with its distance; an attached
shadow is split off (sharper rim = ball, shadow direction learned) and drawn in blue. Raw frames
are saved every 3 s to logs/camera/latest_[LR].png.

    python tools/d435_live_view.py          # any env with pyrealsense2 + opencv

Keys: g grab background (ball out of view!) | c show all candidates | e emitter | + / - exposure | ] / [ gain |
      d ball detection | b bright/dark ball | s save raw pair | q quit
Only the infrared stream is opened, so a program that holds the RGB camera can keep running.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab.perception.camera import StereoCamera  # noqa: E402
from rebot_lab.perception.detector import BallDetector  # noqa: E402
from rebot_lab.perception.stereo_match import match_stereo  # noqa: E402

BALL_RADIUS = 0.020


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=848)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=90)
    ap.add_argument("--exposure-us", type=float, default=2000.0)
    ap.add_argument("--gain", type=float, default=64.0)
    ap.add_argument("--emitter", type=int, default=0)
    ap.add_argument("--polarity", choices=["dark", "bright"], default="dark")
    ap.add_argument("--shadow-dir", type=float, nargs=2, default=None,
                    help="image direction ball -> shadow (e.g. 0.3 1 = shadow below); default: learned while running")
    ap.add_argument("--snap-dir", type=Path, default=ROOT / "logs" / "camera")
    a = ap.parse_args()

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.infrared, 1, a.width, a.height, rs.format.y8, a.fps)
    cfg.enable_stream(rs.stream.infrared, 2, a.width, a.height, rs.format.y8, a.fps)
    prof = pipe.start(cfg)
    dev = prof.get_device()
    depth = dev.first_depth_sensor()
    depth.set_option(rs.option.emitter_enabled, float(a.emitter))
    depth.set_option(rs.option.enable_auto_exposure, 0.0)
    exposure, gain, emitter = a.exposure_us, a.gain, a.emitter
    depth.set_option(rs.option.exposure, exposure)
    depth.set_option(rs.option.gain, gain)
    ir1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    K = ir1.get_intrinsics()
    baseline = abs(ir1.get_extrinsics_to(ir2).translation[0])
    print(f"device {dev.get_info(rs.camera_info.name)} fw {dev.get_info(rs.camera_info.firmware_version)} "
          f"usb {dev.get_info(rs.camera_info.usb_type_descriptor)}")
    print(f"IR {a.width}x{a.height}@{a.fps}: fx {K.fx:.1f} fy {K.fy:.1f} cx {K.ppx:.1f} cy {K.ppy:.1f}, baseline {baseline * 1000:.1f} mm")
    det_on, polarity = True, a.polarity
    cam = StereoCamera(width=a.width, height=a.height, fx=K.fx, fy=K.fy, cx=K.ppx, cy=K.ppy, baseline=baseline)

    # plausible ball size: 40 mm ball at 0.4 - 1.5 m from the camera
    r_min, r_max = 0.8 * K.fx * BALL_RADIUS / 1.5, 1.4 * K.fx * BALL_RADIUS / 0.4
    bgL = bgR = None

    shadow_dir = None if a.shadow_dir is None else np.asarray(a.shadow_dir, float)
    shadow_samples: list[np.ndarray] = []

    def make_det(pol, bg=None):
        return BallDetector(polarity=pol, method="local", min_radius_px=r_min, max_radius_px=r_max, min_fill=0.45,
                            min_score=0.08, background=bg, shadow_dir=shadow_dir)

    detL, detR = make_det(polarity), make_det(polarity)
    show_cands, bg_frames, last_hit, t_hit = False, None, None, 0.0
    last_raw_save = 0.0
    a.snap_dir.mkdir(parents=True, exist_ok=True)
    t_last, n, fps_meas = time.time(), 0, 0.0
    win = "D435i IR left | right   (g background, c candidates, q quit, e emitter, +/- exposure, [/] gain, s save)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 2 * a.width, a.height)
    try:
        while True:
            fs = pipe.wait_for_frames(2000)
            L = np.asanyarray(fs.get_infrared_frame(1).get_data())
            R = np.asanyarray(fs.get_infrared_frame(2).get_data())
            n += 1
            if time.time() - t_last > 1.0:
                fps_meas, n, t_last = n / (time.time() - t_last), 0, time.time()
            vis = [cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) for img in (L, R)]
            if time.time() - last_raw_save > 3.0:  # raw frames (no overlay) for offline tuning
                cv2.imwrite(str(a.snap_dir / "latest_L.png"), L)
                cv2.imwrite(str(a.snap_dir / "latest_R.png"), R)
                last_raw_save = time.time()
            if bg_frames is not None:  # collecting the background (median of 15 frames without the ball)
                bg_frames.append((L.copy(), R.copy()))
                if len(bg_frames) >= 15:
                    bgL = np.median(np.stack([f[0] for f in bg_frames]), axis=0).astype(np.uint8)
                    bgR = np.median(np.stack([f[1] for f in bg_frames]), axis=0).astype(np.uint8)
                    detL, detR, bg_frames = make_det(polarity, bgL), make_det(polarity, bgR), None
                    cv2.imwrite(str(a.snap_dir / "background_L.png"), bgL)
                    cv2.imwrite(str(a.snap_dir / "background_R.png"), bgR)
                    print("background captured", flush=True)
            dets, cands, hit = [None, None], ([], []), None
            if det_on:
                if last_hit is not None and time.time() - t_hit < 0.3:  # track: search around the last position
                    (uL, vL, uR, r0) = last_hit
                    cands = (detL.detect_all(L, center=(uL, vL), half=int(max(40, 5 * r0)), expected_radius=r0),
                             detR.detect_all(R, center=(uR, vL), half=int(max(40, 5 * r0)), expected_radius=r0))
                else:
                    cands = (detL.detect_all(L), detR.detect_all(R))
                hit = match_stereo(cam, cands[0], cands[1], BALL_RADIUS, max_dv_px=3.0, size_tol=0.3,
                                   workspace=((-2.0, 2.0), (-2.0, 2.0), (0.4, 1.5)))
                if hit is not None:
                    dets = [hit[1], hit[2]]
                    last_hit, t_hit = (hit[1].u, hit[1].v, hit[2].u, hit[1].radius_px), time.time()
                # ball + attached shadow: draw the shadow disc and learn its direction (ball -> shadow)
                for img, dd, dt_ in zip(vis, dets, (detL, detR)):
                    if dd is not None and dt_.last_pair is not None:
                        (bx, by), (sx, sy) = dt_.last_pair
                        if np.hypot(bx - dd.u, by - dd.v) < 4:
                            cv2.circle(img, (int(sx), int(sy)), int(dd.radius_px), (255, 120, 0), 1)
                            vec = np.array([sx - bx, sy - by], float)
                            if np.linalg.norm(vec) > 3 and a.shadow_dir is None:
                                shadow_samples.append(vec / np.linalg.norm(vec))
                    dt_.last_pair = None
                if a.shadow_dir is None and len(shadow_samples) >= 5 and len(shadow_samples) % 5 == 0:
                    m = np.mean(shadow_samples[-50:], axis=0)
                    if np.linalg.norm(m) > 0.7:  # consistent direction
                        shadow_dir = m / np.linalg.norm(m)
                        detL.shadow_dir = detR.shadow_dir = shadow_dir
            if show_cands:
                for img, cc in zip(vis, cands):
                    for c in cc:  # every candidate blob (debug view, key c)
                        cv2.circle(img, (int(c.u), int(c.v)), int(c.radius_px) + 2, (0, 200, 255), 1)
            for img, dd in zip(vis, dets):
                h, w = img.shape[:2]
                for k in (1, 2):
                    cv2.line(img, (w * k // 3, 0), (w * k // 3, h), (80, 80, 80), 1)
                    cv2.line(img, (0, h * k // 3), (w, h * k // 3), (80, 80, 80), 1)
                cv2.drawMarker(img, (w // 2, h // 2), (0, 200, 255), cv2.MARKER_CROSS, 30, 1)
                if dd is not None:  # exact (sub-pixel) circle: drawn with 4x sub-pixel precision
                    c = (int(round(dd.u * 4)), int(round(dd.v * 4)))
                    cv2.circle(img, c, int(round(dd.radius_px * 4)), (0, 0, 255), 1, cv2.LINE_AA, shift=2)
                    cv2.drawMarker(img, (int(round(dd.u)), int(round(dd.v))), (0, 0, 255), cv2.MARKER_CROSS, 5, 1)
            info = (f"{fps_meas:5.1f} fps | exp {exposure:.0f} us | gain {gain:.0f} | emitter {'ON' if emitter else 'off'} | "
                    f"gray {L.mean():.0f} | {polarity} ball | bg {'yes' if bgL is not None else 'no (g)'} | shadow dir "
                    f"{'-' if shadow_dir is None else f'({shadow_dir[0]:+.2f},{shadow_dir[1]:+.2f})'}")
            if hit is not None:
                p, dl, dr = hit
                info += (f" | BALL at {p[2]:.2f} m (disparity {dl.u - dr.u:.1f}px, radius {dl.radius_px:.1f}px, "
                         f"expected {cam.radius_px(p, BALL_RADIUS):.1f})")
            elif det_on and cands[0] and cands[1]:
                info += f" | no stereo match (best L u={cands[0][0].u:.0f} R u={cands[1][0].u:.0f})"
            cv2.putText(vis[0], info, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow(win, np.hstack(vis))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("e"):
                emitter = 1 - emitter
                depth.set_option(rs.option.emitter_enabled, float(emitter))
            if key in (ord("+"), ord("=")):
                exposure = min(exposure * 1.25, 10000.0)
                depth.set_option(rs.option.exposure, exposure)
            if key == ord("-"):
                exposure = max(exposure / 1.25, 100.0)
                depth.set_option(rs.option.exposure, exposure)
            if key == ord("]"):
                gain = min(gain + 16, 248)
                depth.set_option(rs.option.gain, gain)
            if key == ord("["):
                gain = max(gain - 16, 16)
                depth.set_option(rs.option.gain, gain)
            if key == ord("d"):
                det_on = not det_on
            if key == ord("b"):
                polarity = "bright" if polarity == "dark" else "dark"
                detL, detR = make_det(polarity, bgL), make_det(polarity, bgR)
            if key == ord("c"):
                show_cands = not show_cands
            if key == ord("g"):
                bg_frames = []
                print("capturing the background: keep the ball OUT of the view for half a second", flush=True)
            if key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(a.snap_dir / f"ir_{stamp}_L.png"), L)
                cv2.imwrite(str(a.snap_dir / f"ir_{stamp}_R.png"), R)
                print("saved raw pair", a.snap_dir / f"ir_{stamp}_[LR].png", flush=True)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
