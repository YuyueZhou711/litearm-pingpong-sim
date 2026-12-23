#!/usr/bin/env python3
"""Vision step 1: does the ball stand out in the D435i infrared image -- everywhere it will be?

Robust, precise ball detection needs the ball to differ from whatever is BEHIND it by a large margin, with the
SAME sign everywhere (in the air and lying on the paddle), without saturating. 2026-12-06 measurement (orange ball,
lamp, exposure 1 ms): on the white paddle the ball was 45 gray levels DARKER than the face, in the air only 18
levels BRIGHTER than the dark room -- the sign flips and the margin is small, so no detector can be reliable.

This tool measures that, per ball / paddle surface / light / exposure you want to compare. The arm stays folded
(the paddle lies in the camera view); only the camera runs. STOP the tracker first (the camera can only be opened
by one program).

    python tools/vision_contrast_test.py --exposure-us 1000 --gain 64

Per test it records a clean background (empty scene), then
  "on"   the ball lying on the paddle (hands out of view): 30 frames
  "drop" the ball dropped from ~25 cm onto the paddle: 2 s at 90 fps, every frame where the ball is found
and prints, for each frame: ball gray level (inner 70 %), the gray level of what is BEHIND the ball (same pixels in
the empty background), their difference ("contrast"), and how often the ball was found. Pass: |contrast| >= 50
with the same sign in "on" and "drop", ball p95 < 250 (not saturated). Crops of the frames are saved next to the
log so you can see what was measured.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sys

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
OUT = ROOT / "logs" / "camera" / "contrast"


def open_camera(exposure_us: float, gain: float, fps: int = 90):
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, fps)
    cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, fps)
    prof = pipe.start(cfg)
    dev = prof.get_device().first_depth_sensor()
    dev.set_option(rs.option.emitter_enabled, 0.0)
    dev.set_option(rs.option.enable_auto_exposure, 0.0)
    dev.set_option(rs.option.exposure, exposure_us)
    dev.set_option(rs.option.gain, gain)
    for _ in range(30):  # let the exposure settle
        pipe.wait_for_frames(2000)
    from rebot_lab.perception.camera import StereoCamera

    ir1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    K = ir1.get_intrinsics()
    cam = StereoCamera(width=848, height=480, fx=K.fx, fy=K.fy, cx=K.ppx, cy=K.ppy,
                       baseline=abs(ir1.get_extrinsics_to(ir2).translation[0]), T_base_cam=np.eye(4))
    return pipe, cam


def grab(pipe, n: int):
    L, R = [], []
    for _ in range(n):
        fs = pipe.wait_for_frames(2000)
        L.append(np.asanyarray(fs.get_infrared_frame(1).get_data()).copy())
        R.append(np.asanyarray(fs.get_infrared_frame(2).get_data()).copy())
    return L, R


def find_paddle(bgL: np.ndarray, bgR: np.ndarray, cam):
    """The paddle face in the EMPTY stereo pair, with the tracker's own detector (perception.PaddleDetector: the
    visible rim, 73.3 mm radius). cv2 ellipse ((cx, cy), (w, h), angle) in the left image, or None."""
    from rebot_lab.perception.paddle_detector import PaddleDetector

    obs = PaddleDetector(cam, radius=0.0733).detect(bgL, bgR, acquire=True)
    return None if obs is None else obs.ellL


def in_ellipse(u, v, el, scale=1.0) -> bool:
    (cx, cy), (w, h), ang = el
    c, s_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    x, y = (u - cx) * c + (v - cy) * s_, -(u - cx) * s_ + (v - cy) * c
    return (x / (scale * w / 2)) ** 2 + (y / (scale * h / 2)) ** 2 <= 1.0


def find_ball(img: np.ndarray, bg: np.ndarray, r_range=(7.0, 30.0), accept=None):
    """Ball by background difference: the roundest blob of a ball's size that differs from the empty scene
    (brighter OR darker), optionally only where accept(u, v) is True. Returns (u, v, r) or None."""
    d = cv2.absdiff(img, bg)
    d = cv2.GaussianBlur(d, (5, 5), 1.0)
    thr = max(12.0, 4.0 * float(np.median(d)) + 6.0)
    m = (d > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best, best_s = None, 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        r = np.sqrt(area / np.pi)
        if not r_range[0] <= r <= r_range[1] or len(c) < 8:
            continue
        circ = 4 * np.pi * area / max(1.0, cv2.arcLength(c, True) ** 2)  # 1 for a circle (ragged edges lower it)
        (u, v), r_enc = cv2.minEnclosingCircle(c)
        fill = area / max(1.0, np.pi * r_enc ** 2)  # 1 for a disk: the ball 0.61-0.89, hands / clutter <= ~0.57
        if circ < 0.3 or fill < 0.6:
            continue
        if accept is not None and not accept(u, v):
            continue
        s = fill * np.sqrt(circ)
        if s > best_s:
            best, best_s = (float(u), float(v), float(r)), s
    return best


def measure(img: np.ndarray, bg: np.ndarray, ball):
    u, v, r = ball
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    d2 = (xx - u) ** 2 + (yy - v) ** 2
    inner = d2 < (0.7 * r) ** 2
    ring = (d2 > (1.3 * r) ** 2) & (d2 < (2.0 * r) ** 2)
    ball_g = float(np.median(img[inner]))
    behind = float(np.median(bg[inner]))  # what the ball hides: what a detector must tell it apart from
    around = float(np.median(img[ring]))
    return {"ball": ball_g, "behind": behind, "around": around, "contrast": ball_g - behind,
            "local": ball_g - around, "p95": float(np.percentile(img[inner], 95)), "r": r, "u": u, "v": v}


def crop(img, ball, s=60):
    u, v, _ = ball
    x0, y0 = int(max(0, u - s)), int(max(0, v - s))
    c = img[y0:y0 + 2 * s, x0:x0 + 2 * s]
    out = np.zeros((2 * s, 2 * s), np.uint8)
    out[:c.shape[0], :c.shape[1]] = c
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exposure-us", type=float, default=1000.0)
    ap.add_argument("--gain", type=float, default=64.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    pipe, cam = open_camera(a.exposure_us, a.gain)
    results = []
    bg = None
    try:
        while True:
            label = input("\n这一组测什么？输入一个英文名字（例如 cyan white），直接回车或 q 结束: ").strip()
            if label.lower() in ("q", "quit", ""):
                break
            if bg is None or input("  场景变了吗（贴了胶带 / 换了灯 / 拍子动了）？变了输入 y 回车，没变直接回车: "
                                   ).strip().lower().startswith("y"):
                input("  >> 拍空画面：拍子上【不要有球】，手离开画面，然后回车 ")
                Lb, Rb = grab(pipe, 45)
                bg = np.median(np.array(Lb), axis=0).astype(np.uint8)
                bgR = np.median(np.array(Rb), axis=0).astype(np.uint8)
                pad = find_paddle(bg, bgR, cam)
                if pad is None:
                    print("     没在空画面里找到拍子（亮的椭圆）：拍子要在相机画面里。请再试一次。")
                    bg = None
                    continue
                (pcx, pcy), (pw, ph), _ = pad
                r_ball = 0.5 * max(pw, ph) * 20.0 / 73.3  # ball radius in px at the paddle's distance
                print(f"     空画面已记录；拍子在画面 ({pcx:.0f}, {pcy:.0f})，宽 {max(pw, ph):.0f} px -> 球半径约 "
                      f"{r_ball:.0f} px（之后各组都用它，除非你说场景变了）")
            input("  >> 把球【放】在拍子中间（不用固定），手离开画面，然后回车 ")
            L, _ = grab(pipe, 30)
            r_rng = (0.65 * r_ball, 1.6 * r_ball)
            on_face = lambda u, v: in_ellipse(u, v, pad, 1.05)  # noqa: E731
            on = [measure(x, bg, b) for x in L if (b := find_ball(x, bg, r_rng, on_face)) is not None]
            on_crop = next((crop(x, b) for x in L if (b := find_ball(x, bg, r_rng, on_face)) is not None), None)
            if not on:
                print("     （拍面上没找到球：球在拍子上吗？手离开画面了吗？）")
            ans = input("  >> 把球拿起来举到拍子上方约 25 cm，回车后 1 秒内松手让它落下（输入 s 回车 = 跳过这一步）: ")
            drop, crops = [], []
            # the falling ball is above the paddle (smaller v in the picture) or on it, never far to the side:
            # blobs of the sleeve or hand elsewhere in the picture are not the ball
            half_w = 0.5 * max(pw, ph)
            above = lambda u, v: abs(u - pcx) < 1.2 * half_w and v < pcy + 0.5 * min(pw, ph)  # noqa: E731
            if not ans.strip().lower().startswith("s"):
                L, _ = grab(pipe, 180)
                for x in L:
                    b = find_ball(x, bg, (0.65 * r_ball, 2.0 * r_ball), above)
                    if b is not None:
                        drop.append(measure(x, bg, b))
                        if len(crops) < 12 and len(drop) % 3 == 1:
                            crops.append(crop(x, b))

            def summ(rows, name):
                if not rows:
                    print(f"     {name}: 没找到球")
                    return None
                c = np.array([r_["contrast"] for r_ in rows])
                g = np.array([r_["ball"] for r_ in rows])
                be = np.array([r_["behind"] for r_ in rows])
                p95 = np.array([r_["p95"] for r_ in rows])
                print(f"     {name}: {len(rows)} 帧找到球 | 球的亮度 {np.median(g):4.0f} | 球后面的背景 {np.median(be):4.0f} | "
                      f"亮度差 {np.median(c):+4.0f}（最弱的 10% 帧 {np.percentile(np.abs(c), 10):3.0f}）| 球最亮处 "
                      f"{np.median(p95):3.0f}{' 过曝' if np.median(p95) >= 250 else ''}")
                return {"n": len(rows), "contrast": float(np.median(c)), "weak": float(np.percentile(np.abs(c), 10)),
                        "p95": float(np.median(p95))}

            print(f"  【{label}】结果：")
            s_on, s_drop = summ(on, "球在拍上"), summ(drop, "球在下落") if drop or not ans.strip().lower().startswith("s") else None
            ok = (s_on is not None and s_drop is not None and np.sign(s_on["contrast"]) == np.sign(s_drop["contrast"])
                  and min(abs(s_on["contrast"]), s_drop["weak"]) >= 50 and max(s_on["p95"], s_drop["p95"]) < 250)
            print(f"     -> {'通过' if ok else '不够好'}（要求：亮度差绝对值 >= 50，在拍上和下落中方向相同，不过曝）")
            tiles = ([on_crop] if on_crop is not None else []) + crops
            if tiles:
                name = OUT / f"{stamp}_{len(results) + 1:02d}_{''.join(ch if ch.isalnum() else '_' for ch in label)[:40]}.png"
                cv2.imwrite(str(name), np.hstack(tiles))
                print(f"     截图: {name}")
            results.append({"label": label, "exposure_us": a.exposure_us, "gain": a.gain, "on": s_on, "drop": s_drop,
                            "pass": bool(ok)})
    finally:
        pipe.stop()
        if results:
            (OUT / f"{stamp}_results.json").write_text(json.dumps(results, indent=1))
            print(f"\n全部结果: {OUT / (stamp + '_results.json')}")


if __name__ == "__main__":
    main()
