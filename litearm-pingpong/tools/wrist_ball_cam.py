#!/usr/bin/env python3
"""Wrist camera (LRCP H-720P, colour, 30 fps, rigid with the paddle): the ball's position ON the paddle.

The camera moves with the paddle, so the face is always at the same place in the image and the ball's pixel
position IS its position relative to the paddle -- no paddle detection per frame, no extrinsics, and the background
is always the light-grey face (an orange / yellow ball is found by colour; a black ball by darkness).

    python tools/wrist_ball_cam.py --udp 127.0.0.1:9873      # window + UDP
    python tools/wrist_ball_cam.py --headless --seconds 10   # rate check

UDP message per frame (JSON): t (host time of the exposure ~ grab time - --latency-ms), found, px (u, v), r_px,
face (ellipse of the face in the image). The controller (real/balance_ball.py --ball-source wrist) maps pixels to
the D435i's paddle-plane offsets with an affine map it fits itself from both cameras (see there).
Every second the annotated view is saved to logs/camera/wrist_live.png (monitoring).
"""

from __future__ import annotations

import argparse
import json
import socket
import threading
import time
from pathlib import Path

import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab.perception.paddle_detector import refine_ellipse  # noqa: E402
DEV = "/dev/v4l/by-id/usb-LRCP_H-720P_LRCP_H-720P_SN0001-video-index0"


class Grabber:
    """Background capture: always the newest frame with its host timestamp (the driver queue is drained)."""

    def __init__(self, dev: str, w: int, h: int, fps: int):
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open {dev}")
        self.cv = threading.Condition()
        self.frame, self.t, self.n = None, 0.0, 0
        self.alive = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.alive:
            ok, f = self.cap.read()
            t = time.time()
            if not ok:
                time.sleep(0.005)
                continue
            with self.cv:
                self.frame, self.t, self.n = f, t, self.n + 1
                self.cv.notify_all()

    def get(self, last_n: int, timeout: float = 1.0):
        with self.cv:
            if self.n == last_n:
                self.cv.wait(timeout)
            return self.frame, self.t, self.n

    def close(self):
        self.alive = False
        time.sleep(0.05)
        self.cap.release()


def find_face(bgr: np.ndarray):
    """The paddle face: the largest bright, roughly elliptical region (light grey print on a darker table)."""
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best, best_s = None, 0.0
    for c in cnts:
        if len(c) < 50:
            continue
        ell = cv2.fitEllipse(c)
        area = cv2.contourArea(c)
        e_area = np.pi * ell[1][0] * ell[1][1] / 4
        if e_area < 0.05 * g.size:
            continue
        s = area * min(area / e_area, e_area / area)  # big and elliptical
        if s > best_s:
            best, best_s = ell, s
    if best is not None:
        # the bright region can merge with light objects behind the face: refine on the face's own rim
        # (first strong step outward from the centre, robust ellipse fit)
        (cx, cy), (w, h), ang = best
        seed = ((cx, cy), (0.8 * w, 0.8 * h), ang)
        r = refine_ellipse(g, seed, band=0.35)
        if r is not None and r[1] > 0.4:
            best = r[0]
    return best


def contact_point(ball, face):
    """Where the ball TOUCHES the face, in the image. The face ellipse describes the face plane, but the ball's
    centre is one radius above it: seen from the wrist camera (oblique) the centre appears shifted 'up' by
    r * sin(view angle) -- about 0.9 r here, i.e. ~3 cm on the face. The contact point is on the plane, so mapping it
    with the face ellipse is right. View angle from the ellipse: cos = minor / major. The face normal projects
    along the minor axis, toward the image top (camera above and behind), so the contact is below the centre."""
    u, v, r = ball[0], ball[1], ball[2]
    (cx, cy), (w, h), ang = face
    major, minor = max(w, h), min(w, h)
    k = np.sqrt(max(0.0, 1.0 - (minor / major) ** 2))
    th = np.radians(ang) + (0.0 if w < h else np.pi / 2)  # direction of the minor axis
    d = np.array([np.cos(th), np.sin(th)])
    if d[1] < 0:
        d = -d  # pointing down in the image
    return float(u + k * r * d[0]), float(v + k * r * d[1])


def find_ball(bgr: np.ndarray, face, color: str):
    """Ball blob inside the (enlarged) face ellipse: by colour (orange / yellow) or darkness (black)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if color == "orange":  # measured 2026-12-05 under the desk lamp: H 0-22, S 87-253, V 202-255 (face: S ~19)
        m = cv2.inRange(hsv, (0, 70, 140), (30, 255, 255)) | cv2.inRange(hsv, (170, 70, 140), (180, 255, 255))
    elif color == "cyan":
        m = cv2.inRange(hsv, (75, 60, 80), (105, 255, 255))
    else:  # black
        m = cv2.inRange(hsv, (0, 0, 0), (180, 255, 60))
    if face is not None:
        fm = np.zeros(m.shape, np.uint8)
        (cx, cy), (w, h), ang = face
        cv2.ellipse(fm, ((cx, cy), (w * 1.15, h * 1.15), ang), 255, -1)
        m &= fm
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    area = st[k, cv2.CC_STAT_AREA]
    if area < 150:
        return None
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    P = cnts[0][:, 0, :].astype(float)
    h, w = m.shape
    # circle through the blob's outline, without the points on the image border (a ball at the far rim is cut off)
    keep = (P[:, 0] > 2) & (P[:, 0] < w - 3) & (P[:, 1] > 2) & (P[:, 1] < h - 3)
    P = P[keep]
    if len(P) < 20:
        return None
    A = np.c_[2 * P[:, 0], 2 * P[:, 1], np.ones(len(P))]
    u, v, c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
    r = float(np.sqrt(max(c + u * u + v * v, 1.0)))
    if not (20.0 <= r <= 120.0):
        return None
    fill = area / (np.pi * r * r)
    if fill < 0.3:
        return None
    return float(u), float(v), r, float(fill)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", default=DEV)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--color", choices=["orange", "cyan", "black"], default="orange")
    ap.add_argument("--latency-ms", type=float, default=60.0, help="exposure -> grab delay assumed for the timestamp")
    ap.add_argument("--udp", default="", help="HOST:PORT for the JSON messages (e.g. 127.0.0.1:9873)")
    ap.add_argument("--refit-face", action="store_true", help="find the face ellipse in the image (paddle EMPTY) and "
                                                                "save it to logs/camera/wrist_face.json")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=0.0)
    a = ap.parse_args()

    gr = Grabber(a.dev, a.width, a.height, 30)
    sock = None
    if a.udp:
        host, port = a.udp.rsplit(":", 1)
        sock, addr = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))
    face, t_face = None, 0.0
    face_file = ROOT / "logs" / "camera" / "wrist_face.json"
    if face_file.exists() and not a.refit_face:
        fj = json.loads(face_file.read_text())
        face, t_face = (tuple(fj["center"]), tuple(fj["axes"]), float(fj["angle"])), float("inf")
        print(f"face ellipse from {face_file.name} (fixed: the camera moves with the paddle)")
    n_last, n_proc, n_found, t0, t_snap = 0, 0, 0, time.time(), 0.0
    dts = []
    win = "wrist camera (q quit)"
    if not a.headless:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while not (a.seconds and time.time() - t0 > a.seconds):
            f, t_grab, n = gr.get(n_last)
            if f is None or n == n_last:
                continue
            if n_last and n > n_last + 1:
                pass
            n_last = n
            tp = time.perf_counter()
            if face is None or (a.refit_face and time.time() - t_face > 2.0):
                ff = find_face(f)
                if ff is not None:
                    face, t_face = ff, time.time()
                    if a.refit_face:
                        face_file.write_text(json.dumps({"center": list(face[0]), "axes": list(face[1]),
                                                         "angle": face[2], "saved": time.strftime("%Y-%m-%d %H:%M:%S")}))
            ball = find_ball(f, face, a.color)
            dts.append(1000 * (time.perf_counter() - tp))
            n_proc += 1
            n_found += ball is not None
            if sock is not None:
                msg = {"t": t_grab - a.latency_ms / 1000.0, "n": n, "found": ball is not None}
                if ball is not None:
                    msg["px"], msg["r_px"] = [ball[0], ball[1]], ball[2]
                    if face is not None:
                        msg["px_contact"] = list(contact_point(ball, face))
                if face is not None:
                    msg["face"] = [face[0][0], face[0][1], face[1][0], face[1][1], face[2]]
                sock.sendto(json.dumps(msg).encode(), addr)
            if not a.headless or time.time() - t_snap > 1.0:
                vis = f.copy()
                if face is not None:
                    cv2.ellipse(vis, face, (255, 160, 0), 1, cv2.LINE_AA)
                    cv2.drawMarker(vis, (int(face[0][0]), int(face[0][1])), (255, 160, 0), cv2.MARKER_CROSS, 12)
                if ball is not None:
                    cv2.circle(vis, (int(ball[0]), int(ball[1])), int(ball[2]), (0, 0, 255), 2, cv2.LINE_AA)
                    if face is not None:
                        cu, cv_ = contact_point(ball, face)
                        cv2.drawMarker(vis, (int(cu), int(cv_)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
                el = time.time() - t0
                cv2.putText(vis, f"{n_proc / max(el, 1e-6):4.1f} fps | found {100 * n_found / max(n_proc, 1):4.1f}% | "
                            f"proc {np.median(dts[-60:]):.1f} ms", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                if time.time() - t_snap > 1.0:
                    t_snap = time.time()
                    cv2.imwrite(str(ROOT / "logs" / "camera" / "wrist_live.png"), vis)
                if not a.headless:
                    cv2.imshow(win, vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        gr.close()
        if not a.headless:
            cv2.destroyAllWindows()
    el = time.time() - t0
    print(f"{n_proc} frames in {el:.1f} s ({n_proc / max(el, 1e-6):.1f} fps), ball found {100 * n_found / max(n_proc, 1):.1f}%, "
          f"processing median {np.median(dts) if dts else 0:.1f} ms")


if __name__ == "__main__":
    main()
