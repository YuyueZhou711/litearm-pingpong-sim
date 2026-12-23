#!/usr/bin/env python3
"""After moving the D435i: where is the bounce volume in the infrared image, and what is behind it?

No camera-to-robot calibration needed: the paddle is found in the image (the tracker's PaddleDetector gives its 3D
centre), "up" comes from the camera's own accelerometer, so the column of points 0-50 cm above the paddle centre can
be projected into the image. For each height: image position, ball radius in pixels, and the brightness of the
background there (the ball has to be brighter than the background in infrared, so a dark background is best).

Put the arm at the bounce start pose first (real/goto_pose.py --backend real) so the paddle is where it bounces.
Camera only; stop the infrared tracker first.

    python tools/view_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
from d435_ball_tracker import measure_gravity, world_from_cam  # noqa: E402

from rebot_lab.perception.camera import StereoCamera  # noqa: E402
from rebot_lab.perception.paddle_detector import PaddleDetector  # noqa: E402


def main() -> None:
    out = ROOT / "logs" / "camera" / "view_check.png"
    up, g = measure_gravity(1.0)
    Rw = world_from_cam(up)
    tilt = np.degrees(np.arcsin(max(-1.0, min(1.0, -up[2]))))
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 90)
    cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 90)
    prof = pipe.start(cfg)
    dev = prof.get_device().first_depth_sensor()
    dev.set_option(rs.option.emitter_enabled, 0.0)
    dev.set_option(rs.option.enable_auto_exposure, 0.0)
    dev.set_option(rs.option.exposure, 1000.0)
    dev.set_option(rs.option.gain, 64.0)
    Ls, Rs = [], []
    for k in range(70):
        fs = pipe.wait_for_frames(2000)
        if k >= 30:
            Ls.append(np.asanyarray(fs.get_infrared_frame(1).get_data()).copy())
            Rs.append(np.asanyarray(fs.get_infrared_frame(2).get_data()).copy())
    ir1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    K = ir1.get_intrinsics()
    base = abs(ir1.get_extrinsics_to(ir2).translation[0])
    pipe.stop()
    L = np.median(np.array(Ls), axis=0).astype(np.uint8)
    R = np.median(np.array(Rs), axis=0).astype(np.uint8)
    T = np.eye(4)
    T[:3, :3] = Rw
    cam = StereoCamera(width=848, height=480, fx=K.fx, fy=K.fy, cx=K.ppx, cy=K.ppy, baseline=base, T_base_cam=T)
    print(f"camera looks {tilt:.0f} deg below the horizon (accelerometer |a| = {g:.2f} m/s^2)")
    vis = cv2.cvtColor(L, cv2.COLOR_GRAY2BGR)
    obs = PaddleDetector(cam, radius=0.0733).detect(L, R, acquire=True)
    if obs is None:
        print("paddle NOT found in the infrared image (seen too flat from the side, hidden, or not lit?)")
    else:
        c = obs.center
        dist = float(np.linalg.norm(c))
        print(f"paddle found: {dist:.2f} m from the camera, face tilt {obs.tilt_deg:.1f} deg, image ellipse "
              f"{np.round(obs.ellL[0], 0)} size {np.round(obs.ellL[1], 0)}")
        cv2.ellipse(vis, (tuple(int(x) for x in obs.ellL[0]), tuple(int(x / 2) for x in obs.ellL[1]), obs.ellL[2]),
                    (255, 128, 0), 1)
        print(f"{'above the face':>15s} {'image (u, v)':>14s} {'ball r px':>9s} {'background':>10s}")
        for h in np.arange(0.0, 0.501, 0.05):
            p = c + np.array([0.0, 0.0, h + 0.02])
            uL, v, _, _ = cam.project(p)
            r = cam.radius_px(p, 0.02)
            inside = 0 <= uL < 848 and 0 <= v < 480
            bg = None
            if inside:
                yy, xx = np.mgrid[0:480, 0:848]
                m = ((xx - uL) ** 2 + (yy - v) ** 2 < (2.5 * r) ** 2) & ((xx - uL) ** 2 + (yy - v) ** 2 > (1.2 * r) ** 2)
                bg = float(np.median(L[m]))
                cv2.circle(vis, (int(uL), int(v)), int(r), (0, 255, 0), 1)
                cv2.putText(vis, f"{int(round(100 * h))}", (int(uL + r + 3), int(v + 4)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 255, 0), 1)
            print(f"{100 * h:12.0f} cm {('(%4.0f, %4.0f)' % (uL, v)) if inside else 'outside':>14s} {r:9.1f} "
                  f"{('%10.0f' % bg) if bg is not None else '         -'}")
    cv2.imwrite(str(out), vis)
    print("image:", out)


if __name__ == "__main__":
    main()
