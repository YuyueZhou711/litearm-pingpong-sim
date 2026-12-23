#!/usr/bin/env python3
"""Vision step 1b: can the D435i COLOR camera find the cyan ball reliably -- by its colour, whatever the background?

The infrared (black-and-white) images need a bright background behind a dark ball everywhere (white backdrop,
lighting): too restrictive. The D435i also has a colour camera (848x480 @ 60 fps, rolling shutter, hardware
timestamps). A cyan ball is easy to separate by colour: almost nothing in the room is cyan (skin is orange-red).

Camera only (the arm stays folded). STOP the infrared tracker first (one program per camera device).

    python tools/color_ball_test.py --exposure 30 --gain 64

--exposure is in 0.1 ms (30 = 3 ms; the camera's default 166 = 16.6 ms smears a flying ball over several cm).
Phases (Chinese prompts): empty scene (false detections?), ball lying on the paddle, ball dropped from ~25 cm in the
bounce area, free tosses above the paddle. Per phase: how many frames the ball was found in, how continuous the
track is while it moves, its colour (H, S, V), size and motion blur. A live window shows what is detected.
Pass: 0 false detections in the empty scene, >= 95 % of the frames with the ball found while it is in view.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "camera" / "color_test"
WIN = "color test (cyan ball)"


def open_color(exposure: int, gain: int, wb: int):
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 60)
    prof = pipe.start(cfg)
    s = prof.get_device().first_color_sensor()
    s.set_option(rs.option.enable_auto_exposure, 0)
    s.set_option(rs.option.exposure, exposure)
    s.set_option(rs.option.gain, gain)
    s.set_option(rs.option.enable_auto_white_balance, 0)
    s.set_option(rs.option.white_balance, wb)
    for _ in range(30):
        pipe.wait_for_frames(2000)
    return pipe


class Detector:
    """Coloured blob of a ball's size and roundness. Thresholds start generic and are tightened to the measured ball.
    orange: hue wraps around 0 (OpenCV 0-180); measured on the D435i colour image: H 3, S 151, V 164
    (the dark wooden table V 27, the pale paddle S 51; red objects -- a screwdriver handle, an LED -- are close)."""

    def __init__(self, color: str = "cyan"):
        self.color = color
        if color == "orange":
            self.h_lo, self.h_hi, self.s_min, self.v_min = -12, 18, 100, 80  # negative low end = wraps around 180
        else:
            self.h_lo, self.h_hi, self.s_min, self.v_min = 78, 108, 70, 45

    def mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lo, hi = self.h_lo, self.h_hi
        if lo < 0:
            m = (cv2.inRange(hsv, (0, self.s_min, self.v_min), (hi, 255, 255))
                 | cv2.inRange(hsv, (180 + lo, self.s_min, self.v_min), (180, 255, 255)))
        else:
            m = cv2.inRange(hsv, (lo, self.s_min, self.v_min), (hi, 255, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), hsv

    def find(self, bgr):
        m, hsv = self.mask(bgr)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best, best_a = None, 0.0
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 40 or len(c) < 8:
                continue
            (u, v), r = cv2.minEnclosingCircle(c)
            fill = area / max(1.0, np.pi * r * r)
            if not 4 <= r <= 60 or fill < 0.45:  # a ball smeared by motion is an elongated blob: fill ~0.5
                continue
            if area > best_a:
                el = cv2.fitEllipse(c) if len(c) >= 5 else ((u, v), (2 * r, 2 * r), 0)
                elong = max(el[1]) / max(1.0, min(el[1]))
                sel = np.zeros(m.shape, np.uint8)
                cv2.drawContours(sel, [c], -1, 255, -1)
                hvals = hsv[..., 0][sel > 0].astype(float)
                if self.color == "orange":
                    hvals = np.where(hvals > 90, hvals - 180, hvals)
                hh = float(np.median(hvals))
                ss, vv = (float(np.median(hsv[..., k][sel > 0])) for k in (1, 2))
                best, best_a = {"u": u, "v": v, "r": r, "fill": fill, "elong": elong, "H": hh, "S": ss, "V": vv}, area
        return best

    def tune(self, rows):
        """Tighten the thresholds around the measured ball colour (lying on the paddle)."""
        if not rows:
            return
        Hs = np.array([r["H"] for r in rows], float)
        if self.color == "orange":
            Hs = np.where(Hs > 90, Hs - 180, Hs)  # around 0
        H = float(np.median(Hs))
        S = np.median([r["S"] for r in rows])
        V = np.median([r["V"] for r in rows])
        self.h_lo, self.h_hi = int(H - 12), int(H + 12)
        if self.color != "orange":
            self.h_lo, self.h_hi = max(0, self.h_lo), min(180, self.h_hi)
        self.s_min, self.v_min = int(max(40, 0.45 * S)), int(max(25, 0.35 * V))


def capture(pipe, n, det, show, title):
    frames, rows = [], []
    for k in range(n):
        fs = pipe.wait_for_frames(2000)
        img = np.asanyarray(fs.get_color_frame().get_data()).copy()
        b = det.find(img)
        frames.append(img)
        rows.append(b)
        if show:
            vis = img.copy()
            if b is not None:
                cv2.circle(vis, (int(b["u"]), int(b["v"])), int(b["r"]) + 3, (0, 0, 255), 2)
            cv2.putText(vis, f"{title}  {k + 1}/{n}  {'BALL' if b else '-'}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2)
            cv2.imshow(WIN, vis)
            cv2.waitKey(1)
    return frames, rows


def crop(img, b, s=50):
    x0, y0 = int(max(0, b["u"] - s)), int(max(0, b["v"] - s))
    c = img[y0:y0 + 2 * s, x0:x0 + 2 * s]
    out = np.zeros((2 * s, 2 * s, 3), np.uint8)
    out[:c.shape[0], :c.shape[1]] = c
    return out


def continuity(rows):
    """Frames with the ball between its first and last detection (the ball was in view all that time)."""
    idx = [i for i, r in enumerate(rows) if r is not None]
    if len(idx) < 2:
        return len(idx), 0, 0.0
    span = idx[-1] - idx[0] + 1
    return len(idx), span, len(idx) / span


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exposure", type=int, default=40, help="0.1 ms units (40 = 4 ms)")
    ap.add_argument("--gain", type=int, default=64)
    ap.add_argument("--white-balance", type=int, default=4600)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--color", choices=["orange", "cyan"], default="orange")
    a = ap.parse_args()
    show = not a.no_window and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    pipe = open_color(a.exposure, a.gain, a.white_balance)
    det = Detector(a.color)
    print(f"彩色相机 848x480 @ 60 fps，曝光 {a.exposure / 10:.1f} ms，增益 {a.gain}，白平衡 {a.white_balance} K")
    img = np.asanyarray(pipe.wait_for_frames(2000).get_color_frame().get_data())
    mean = float(img.mean())
    print(f"画面平均亮度 {mean:.0f}（0-255）" + ("  -> 太暗：请打开房间的灯，或者用白光 LED 台灯照亮颠球区域，"
                                              "然后重新运行（或加大 --exposure / --gain）" if mean < 40 else "  -> 亮度够用"))
    res = {"exposure_ms": a.exposure / 10, "gain": a.gain}
    tiles = []
    try:
        input("\n1) 空画面：球【不要】出现在相机画面里（手也离开），然后回车 ")
        empty_frames, _ = capture(pipe, 60, det, show, "empty")
        input("2) 把青色球【放】在拍子中间，手离开画面，然后回车 ")
        _, on = capture(pipe, 60, det, show, "on paddle")
        on_ok = [r for r in on if r is not None]
        det.tune(on_ok)  # thresholds from the real ball colour under this light
        fp = sum(det.find(f) is not None for f in empty_frames)
        print(f"   空画面误检：{fp} / 60 帧（用调整后的颜色阈值：H {det.h_lo}-{det.h_hi}，S >= {det.s_min}，V >= {det.v_min}）")
        if on_ok:
            print(f"   球在拍上：{len(on_ok)} / 60 帧找到 | 颜色 H {np.median([r['H'] for r in on_ok]):.0f} "
                  f"S {np.median([r['S'] for r in on_ok]):.0f} V {np.median([r['V'] for r in on_ok]):.0f} | 半径 "
                  f"{np.median([r['r'] for r in on_ok]):.1f} px")
        else:
            print("   球在拍上：没找到（光太暗？球在画面里吗？）")
        res["empty_false"], res["on_found"] = fp, len(on_ok)
        input("3) 在【颠球的位置】（机械臂伸出去时拍子所在的地方，台灯旁）把球举到约 25 cm 高；回车后 1 秒内松手 ")
        frames, drop = capture(pipe, 120, det, show, "drop")
        n, span, cont = continuity(drop)
        el = [r["elong"] for r in drop if r is not None]
        print(f"   下落：{n} 帧找到，球在画面里的 {span} 帧中找到 {100 * cont:.0f}% | 拖影（长/短轴）中位数 "
              f"{np.median(el) if el else float('nan'):.2f}，最大 {max(el) if el else float('nan'):.2f}")
        res["drop_found"], res["drop_cont"] = n, cont
        tiles += [crop(f, r) for f, r in zip(frames, drop) if r is not None][::6][:8]
        input("4) 在拍子上方把球轻轻抛起再接住，连续做 3 秒：回车开始 ")
        frames, toss = capture(pipe, 180, det, show, "toss")
        n, span, cont = continuity(toss)
        print(f"   抛接：{n} 帧找到，球在画面里的 {span} 帧中找到 {100 * cont:.0f}%")
        res["toss_found"], res["toss_cont"] = n, cont
        tiles += [crop(f, r) for f, r in zip(frames, toss) if r is not None][::10][:8]
        ok = fp == 0 and len(on_ok) >= 57 and res["drop_cont"] >= 0.95 and res["toss_cont"] >= 0.9
        print(f"\n结论：{'通过' if ok else '还不够'}（要求：空画面 0 误检；拍上 >= 95%；下落 >= 95%；抛接 >= 90%）")
        res["pass"] = bool(ok)
    finally:
        pipe.stop()
        if show:
            cv2.destroyAllWindows()
        if tiles:
            name = OUT / f"{stamp}_crops.png"
            cv2.imwrite(str(name), np.hstack(tiles))
            print(f"截图：{name}")
        (OUT / f"{stamp}_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"结果：{OUT / (stamp + '_results.json')}")


if __name__ == "__main__":
    main()
