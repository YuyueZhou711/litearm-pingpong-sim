#!/usr/bin/env python3
"""Has a camera moved since its calibration? Compare a fresh image with the reference image saved by the
calibration (real/calibrate_cams.py): image shift of the STATIC upper part of the view (window frame, curtain
edges, wall -- the arm, the table and people are mostly in the lower part), by phase correlation.

    from cam_check import image_shift, check_against_calibration
    dx, dy, response = image_shift(ref_gray, now_gray)
    msgs = check_against_calibration({"ir": ir_left_img, "top": top_img})   # -> list of warnings (Chinese)

A shift above ~2 px means the camera (or its stand) was moved: its calibration no longer holds.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "logs" / "calib" / "cams_to_base.json"
LIMIT_PX = 2.0


def gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def image_shift(ref, now, top_fraction: float = 0.5):
    """(dx, dy, response) of `now` relative to `ref` over the upper `top_fraction` of the image."""
    a, b = gray(ref).astype(np.float32), gray(now).astype(np.float32)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    h = int(a.shape[0] * top_fraction)
    a, b = a[:h], b[:h]
    a = cv2.GaussianBlur(a - a.mean(), (5, 5), 0)  # edges of the static scene dominate, not the lighting
    b = cv2.GaussianBlur(b - b.mean(), (5, 5), 0)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return float(dx), float(dy), float(resp)


def check_against_calibration(images: dict, cal_path: Path = CAL):
    """images: {"ir": left infrared image, "color": D435i colour, "top": top camera} (any subset).
    Returns (warnings, shifts)."""
    if not cal_path.exists():
        return ["还没有外参标定（logs/calib/cams_to_base.json）"], {}
    cal = json.loads(cal_path.read_text())
    refs = cal.get("ref_frames") or {}
    warn, shifts = [], {}
    names = {"ir": "D435i（红外）", "color": "D435i（彩色）", "top": "顶部相机"}
    for key, img in images.items():
        if img is None or key not in refs or not Path(refs[key]).exists():
            continue
        dx, dy, resp = image_shift(cv2.imread(refs[key]), img)
        shifts[key] = (dx, dy, resp)
        if np.hypot(dx, dy) > LIMIT_PX:
            warn.append(f"{names[key]}和标定时相比移动了 {np.hypot(dx, dy):.1f} px（dx {dx:+.1f}, dy {dy:+.1f}）："
                        "相机或支架被碰过，标定作废，要重新运行 real/calibrate_cams.py")
    return warn, shifts


def main() -> None:
    """Quick check without the arm: grab the D435i (left infrared + colour) and the top camera now and compare
    with the calibration's reference images."""
    import time

    import pyrealsense2 as rs

    from calib_top_intrinsics import find_top_device, open_top

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 30)
    prof = pipe.start(cfg)
    prof.get_device().first_depth_sensor().set_option(rs.option.emitter_enabled, 0)
    for _ in range(40):  # auto exposure settles
        fs = pipe.wait_for_frames(2000)
    col = np.asanyarray(fs.get_color_frame().get_data()).copy()
    ir = np.asanyarray(fs.get_infrared_frame(1).get_data()).copy()
    pipe.stop()
    top = None
    dev = find_top_device()
    if dev is not None:
        cap = open_top(dev)
        for _ in range(10):
            ok, f = cap.read()
            if ok:
                top = f
        cap.release()
    warns, shifts = check_against_calibration({"ir": ir, "color": col, "top": top})
    for k, (dx, dy, r) in shifts.items():
        print(f"{k:5s}: 和标定时相比移动 {np.hypot(dx, dy):5.1f} px（dx {dx:+.1f}, dy {dy:+.1f}）")
    if warns:
        print("\n".join("！" + w for w in warns))
    elif shifts:
        print("两个相机都没动（< 2 px）：标定有效，可以直接录制")
    time.sleep(0.1)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    main()
