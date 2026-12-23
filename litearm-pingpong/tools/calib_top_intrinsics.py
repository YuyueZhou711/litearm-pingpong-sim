#!/usr/bin/env python3
"""Top camera intrinsics (focal length, image centre, lens distortion) from the printed ChArUco board.

Print hardware/calibration/charuco_A4.pdf at 100 % (not "fit to page": the scale bar must measure 100 mm and 5 squares must
be as long across as down), stick it FLAT on a stiff board. The arm can stay folded; nothing else may use the top
camera (close tools/two_cam_live_view.py first). Then:

    python tools/calib_top_intrinsics.py [--square-mm 34.9]

Hold the board under the top camera, 30-60 cm below the lens, or lay it on the table / on boxes (some views TILTED
20-40 deg towards different sides, propped up on a book: all-flat views cannot separate focal length and distance).
Hold it still for a moment at each place: a view is taken automatically when the board is still and different from
the views already taken (the counter goes up, the frame flashes green). Every view is SAVED at once
(logs/calib/top_intrinsics_views/<session>/), nothing is lost if the program stops.
End: c / q / Esc in the window, closing the window, or typing c + Enter in the terminal; it ends by itself at 30
views. Then it calibrates (needs >= 12 views). SPACE takes a view by hand, u removes the last one.
  --resume          continue the newest session (keeps its views)
  --from-saved      calibrate again from the saved views, no camera (e.g. after a crash)

The square size does NOT change the intrinsics (it only scales distances), so the nominal size is fine; flatness
and an undistorted print are what matter. Result: logs/calib/top_intrinsics.json (1280x720, the resolution used
later: intrinsics belong to a resolution) + leave-one-view-out error (< 0.5 px good, < 1 px usable).

Wrongly numbered corners: with strong perspective (board close and tilted) plus the lens distortion, OpenCV's corner
interpolation can snap to the NEIGHBOURING chessboard corner (seen on the first real run: 13 of 30 views wrong).
Every detection is therefore checked to lie on ONE plane (board -> image homography, RANSAC): views that fail are
not taken. The final calibration runs twice on the saved images: (1) plane-consistent views only; (2) detection again
WITH the first intrinsics (corners interpolated through the real lens), corners that fit the view's pose within 3 px.
Distortion model k1, k2 only: the views rarely reach the image border, higher terms would extrapolate wildly there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
BOARD_JSON = ROOT / "hardware" / "calibration" / "charuco_board.json"
OUT = ROOT / "logs" / "calib"
TOP_JSON = OUT / "top_intrinsics.json"
W, H = 1280, 720
GRID = (3, 3)  # coverage cells across / down


def make_board(square_mm: float | None = None):
    spec = json.loads(BOARD_JSON.read_text())
    sq = (square_mm or spec["square_mm_nominal"]) / 1000.0
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    board = cv2.aruco.CharucoBoard((spec["squares_x"], spec["squares_y"]), sq, sq * spec["marker_to_square"], d)
    return board, spec, sq


def find_top_device(name: str = "5MP USB Camera"):
    if os.environ.get("REBOT_TOP_CAMERA"):  # another camera model: its /dev/videoN
        return int(os.environ["REBOT_TOP_CAMERA"])
    for q in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda x: int(x.name[5:])):
        try:
            if name in (q / "name").read_text():
                return int(q.name[5:])
        except OSError:
            pass
    return None


def who_uses(dev: int) -> str:
    """Programs that have /dev/videoN open (a camera can stream to one program only)."""
    import subprocess

    try:
        out = subprocess.run(["fuser", f"/dev/video{dev}"], capture_output=True, text=True, timeout=3).stdout
        pids = [int(x) for x in out.split() if x.strip().isdigit()]
    except Exception:  # noqa: BLE001
        pids = []
    names = []
    for pid in pids:
        try:
            names.append(f"PID {pid}: " + Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode().strip())
        except OSError:
            pass
    return "；".join(names)


def open_top(dev: int, tries: int = 3):
    """cv2.VideoCapture of the top camera (1280x720 MJPG @ 30), with retries and a clear message when it is busy."""
    for k in range(tries):
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for _ in range(20):
                ok, _ = cap.read()
                if ok:
                    return cap
                time.sleep(0.05)
            cap.release()
        time.sleep(1.0)
    users = who_uses(dev)
    raise RuntimeError(f"顶部相机 /dev/video{dev} 打不开或没有画面。"
                       + (f"正在占用它的程序：{users} → 先把它关掉（实时预览在它的窗口里按 q）。" if users else
                          "没有别的程序占用它：拔插一下顶部相机的 USB 再试。"))


class Grabber:
    """Latest frame of the top camera from a background thread (no stale buffered frames)."""

    def __init__(self, dev: int):
        self.cap = open_top(dev)
        self.img, self.n, self.run = None, 0, True
        self.lock = threading.Lock()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.img, self.n = f, self.n + 1
            else:
                time.sleep(0.01)

    def latest(self):
        with self.lock:
            return self.img, self.n

    def close(self):
        self.run = False
        self.th.join(timeout=1.0)
        self.cap.release()


def detect(detector, gray):
    cc, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < 4:
        return None, None
    return cc.reshape(-1, 2).astype(np.float32), ids.ravel().astype(np.int32)


def obj_img(board, cc, ids):
    """Board-plane 3D points (m) of the detected ChArUco corners, looked up by corner id. (Board.matchImagePoints in
    OpenCV 4.7 treats ChArUco corners as ArUco marker corners and returns wrong pairs: not used.)"""
    cb = np.asarray(board.getChessboardCorners(), np.float32)
    return cb[ids].reshape(-1, 1, 3), cc.reshape(-1, 1, 2).astype(np.float32)


def signature(board, cc, ids, f_guess: float):
    """Where the board is in the image and how it is tilted (rough pose with a guessed focal length): used only to
    decide whether a view adds something new."""
    obj, img = obj_img(board, cc, ids)
    if len(obj) < 6:
        return None
    K = np.array([[f_guess, 0, W / 2], [0, f_guess, H / 2], [0, 0, 1]], float)
    ok, rvec, _ = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    n = cv2.Rodrigues(rvec)[0][:, 2]
    tilt = float(np.degrees(np.arccos(min(1.0, abs(n[2])))))
    az = float(np.arctan2(n[1], n[0]))
    c = cc.mean(axis=0)
    size = float(np.sqrt(max(1.0, cv2.contourArea(cv2.convexHull(cc)))))
    return {"cx": float(c[0]), "cy": float(c[1]), "tilt": tilt, "az": az, "size": size,
            "vec": np.array([c[0] / W, c[1] / H, tilt / 45 * np.cos(az), tilt / 45 * np.sin(az), 0.0])}


def cell_of(sig):
    return min(GRID[0] - 1, int(sig["cx"] / W * GRID[0])), min(GRID[1] - 1, int(sig["cy"] / H * GRID[1]))


DIST_FLAGS = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST  # k1, k2 only


class Quiet:
    """Silence C++ prints on stdout (OpenCV 4.7's CharucoDetector with a camera matrix prints debug lines)."""

    def __enter__(self):
        sys.stdout.flush()
        self.fd, self.null = os.dup(1), os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 1)

    def __exit__(self, *exc):
        import ctypes

        ctypes.CDLL(None).fflush(None)  # the C++ prints sit in the C stdio buffer: flush them into /dev/null first
        os.dup2(self.fd, 1)
        os.close(self.fd)
        os.close(self.null)


def square_px(board, cc, ids):
    """Median image distance between horizontally neighbouring corners (the chessboard square size in pixels)."""
    nx = board.getChessboardSize()[0] - 1
    d = {int(i): c for i, c in zip(ids, cc)}
    L = [np.hypot(*(d[i] - d[i + 1])) for i in d if (i + 1) in d and (i % nx) != nx - 1]
    return float(np.median(L)) if L else 30.0


def plane_check(board, cc, ids, thr: float | None = None):
    """The detected corners must lie on ONE plane: board-plane -> image homography (RANSAC, threshold a quarter
    square: a wrongly numbered corner is off by a whole square). Returns (inlier mask, inlier rms px)."""
    cb = np.asarray(board.getChessboardCorners(), np.float32)
    if len(ids) < 6:
        return np.zeros(len(ids), bool), 99.0
    thr = thr or max(3.0, 0.25 * square_px(board, cc, ids))
    obj = cb[ids][:, :2]
    Hm, mask = cv2.findHomography(obj, cc, cv2.RANSAC, thr)
    if Hm is None:
        return np.zeros(len(ids), bool), 99.0
    m = mask.ravel().astype(bool)
    ph = cv2.perspectiveTransform(obj.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return m, (float(np.sqrt(np.mean(np.sum((ph[m] - cc[m]) ** 2, 1)))) if m.any() else 99.0)


def plane_ok(board, cc, ids):
    """Usable view: >= 12 corners on one plane, >= 70 % of the detected ones, fitting within 1 px (or 10 % of a
    square). Only the inliers are used: a view with a few wrongly numbered corners still counts."""
    m, r = plane_check(board, cc, ids)
    ok = m.sum() >= 12 and m.mean() >= 0.7 and r < max(1.0, 0.1 * square_px(board, cc, ids))
    return bool(ok), m


def run_calib(board, views, flags=DIST_FLAGS):
    objs, imgs = [], []
    for cc, ids in views:
        o, i = obj_img(board, cc, ids)
        objs.append(o)
        imgs.append(i)
    rms, K, dist, rv, tv = cv2.calibrateCamera(objs, imgs, (W, H), None, None, flags=flags)
    per = []
    for o, i, r, t in zip(objs, imgs, rv, tv):
        pr, _ = cv2.projectPoints(o, r, t, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1)))))
    return rms, K, dist, np.array(per)


def leave_one_out(board, views, flags=DIST_FLAGS):
    """Calibrate without view i, solve view i's pose with that, reprojection rms of view i (px)."""
    es = []
    for i in range(len(views)):
        _, K, d, _ = run_calib(board, [v for j, v in enumerate(views) if j != i], flags)
        o, im = obj_img(board, *views[i])
        ok, rv, tv = cv2.solvePnP(o, im, K, d)
        pr = cv2.projectPoints(o, rv, tv, K, d)[0].reshape(-1, 2)
        es.append(float(np.sqrt(np.mean(np.sum((pr - im.reshape(-1, 2)) ** 2, 1)))))
    return np.array(es)


def calibrate_images(board, images):
    """Two rounds on the saved images (see the module doc). Returns a dict, or None if < 8 good views."""
    det0 = cv2.aruco.CharucoDetector(board)
    v1 = {}
    for k, g in enumerate(images):
        cc, ids = detect(det0, g)
        if cc is None:
            continue
        ok, m = plane_ok(board, cc, ids)
        if ok:
            v1[k] = (cc[m], ids[m])
    if len(v1) < 8:
        return {"n_images": len(images), "n_round1": len(v1)}
    _, K1, d1, _ = run_calib(board, list(v1.values()))
    cp = cv2.aruco.CharucoParameters()
    cp.cameraMatrix, cp.distCoeffs = K1, d1
    det1 = cv2.aruco.CharucoDetector(board, cp)
    v2 = {}
    for k, g in enumerate(images):
        with Quiet():
            cc, ids = detect(det1, g)
        if cc is None:
            continue
        o, im = obj_img(board, cc, ids)
        ok, rv, tv = cv2.solvePnP(o, im, K1, d1)
        e = np.hypot(*(cv2.projectPoints(o, rv, tv, K1, d1)[0].reshape(-1, 2) - cc).T)
        m = e < 3.0
        if m.mean() >= 0.85 and m.sum() >= 12:
            v2[k] = (cc[m], ids[m])
    views = [v2[k] if k in v2 else v1[k] for k in sorted(set(v1) | set(v2))]  # round 2 first, else round 1
    rnd = 2
    loo = leave_one_out(board, views)
    bad = loo > max(1.0, 3.0 * float(np.median(loo)))  # a view the others cannot predict: drop it once
    if bad.any() and (~bad).sum() >= 8:
        views = [v for v, b in zip(views, bad) if not b]
        loo = leave_one_out(board, views)
    rms, K, dist, per = run_calib(board, views)
    allc = np.vstack([cc for cc, _ in views])
    return {"views": views, "rms": rms, "K": K, "dist": dist, "per": per, "loo": loo, "round": rnd,
            "n_images": len(images), "n_round1": len(v1), "n_round2": len(v2), "n_dropped": int(bad.sum()),
            "bbox": [float(allc[:, 0].min()), float(allc[:, 1].min()), float(allc[:, 0].max()), float(allc[:, 1].max())]}


def calibrate(board, views):
    """views: list of (corners Nx2, ids N). Returns rms, K, dist, per-view rms; drops views > 3x the median error
    once and calibrates again."""
    def run(vs):
        objs, imgs = [], []
        for cc, ids in vs:
            o, i = obj_img(board, cc, ids)
            objs.append(o)
            imgs.append(i)
        rms, K, dist, rv, tv = cv2.calibrateCamera(objs, imgs, (W, H), None, None)
        per = []
        for o, i, r, t in zip(objs, imgs, rv, tv):
            p, _ = cv2.projectPoints(o, r, t, K, dist)
            per.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1)))))
        return rms, K, dist, np.array(per)

    rms, K, dist, per = run(views)
    keep = per <= max(1.0, 3.0 * np.median(per))
    if keep.sum() < len(views) and keep.sum() >= 10:
        rms, K, dist, per2 = run([v for v, k in zip(views, keep) if k])
        per = np.where(keep, 0.0, per)
        per[keep] = per2
    return rms, K, dist, per, keep


SESS_ROOT = OUT / "top_intrinsics_views"


def stdin_cmd():
    """A line typed in the terminal (e.g. c + Enter), without blocking."""
    import select

    try:
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.readline().strip().lower()
    except (OSError, ValueError):
        pass
    return None


def save_view(sess: Path, k: int, img, cc, ids, sig):
    cv2.imwrite(str(sess / f"{k:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (sess / f"{k:02d}.json").write_text(json.dumps(
        {"ids": ids.tolist(), "corners": cc.tolist(), "cx": sig["cx"], "cy": sig["cy"], "tilt": sig["tilt"],
         "az": sig["az"], "size": sig["size"], "vec": sig["vec"].tolist()}))


def load_views(sess: Path):
    views, sigs = [], []
    for f in sorted(sess.glob("[0-9][0-9].json")):
        d = json.loads(f.read_text())
        views.append((np.array(d["corners"], np.float32), np.array(d["ids"], np.int32)))
        sigs.append({**{k: d[k] for k in ("cx", "cy", "tilt", "az", "size")}, "vec": np.array(d["vec"])})
    return views, sigs


def newest_session():
    ds = sorted(p for p in SESS_ROOT.glob("*") if p.is_dir() and any(p.glob("*.json"))) if SESS_ROOT.exists() else []
    return ds[-1] if ds else None


def paddle_of(sess, top_paddle):
    """Paddle position in the top image: this session's file, else the newest other session's, else the live view's."""
    files = ([sess / "paddle.json"] if sess else []) + sorted(SESS_ROOT.glob("*/paddle.json"), reverse=True)
    for f in files:
        if f.exists():
            return json.loads(f.read_text())
    return top_paddle


def finish(board, views, spec, sq, dev, top_paddle, sess):
    files = sorted(sess.glob("[0-9][0-9].jpg"))
    if len(files) < 12:
        print(f"只有 {len(files)} 张，至少要 12 张。拍好的已经存在 {sess}，下次加 --resume 接着拍。")
        return
    print(f"\n计算中（{len(files)} 张，两轮，约 1 分钟）...")
    r = calibrate_images(board, [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files])
    if "K" not in r:
        print(f"只有 {r['n_round1']} 张的角点在一个平面上（要 8 张以上）：板子离得太近 / 太斜？用 --resume 再拍一些"
              "（离镜头远一点、倾斜 20-35°）。")
        return
    report_and_save(r, spec, sq, dev, paddle_of(sess, top_paddle), sess)


def report_and_save(r, spec, sq, dev, top_paddle=None, sess=None):
    K, dist, loo = r["K"], r["dist"], r["loo"]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    hfov = np.degrees(2 * np.arctan(W / 2 / fx))
    vfov = np.degrees(2 * np.arctan(H / 2 / fy))
    n_used = len(r["views"])
    print(f"\n{r['n_images']} 张里：第 1 轮 {r['n_round1']} 张的角点在一个平面上；第 2 轮（用第 1 轮的内参重新识别）"
          f"{r['n_round2']} 张可用 → 合起来用了 {n_used} 张" + (f"（另有 {r['n_dropped']} 张和其他照片对不上，去掉了）" if r.get("n_dropped") else ""))
    med, mx = float(np.median(loo)), float(np.max(loo))
    verdict = "很好" if med < 0.5 and mx < 1.5 else ("可以用" if med < 1.0 else "不够好：重拍（板子要平、拍时别动）")
    print(f"重投影误差 RMS {r['rms']:.3f} px；留一张检验（没参与计算的那张）：中位 {med:.2f} px，最大 {mx:.2f} px → {verdict}")
    print(f"焦距 fx {fx:.1f} px, fy {fy:.1f} px（视场 {hfov:.1f}° x {vfov:.1f}°），图像中心 ({cx:.1f}, {cy:.1f}) px；"
          f"畸变 k1 {dist.ravel()[0]:+.4f} k2 {dist.ravel()[1]:+.4f}")
    x0, y0, x1, y1 = r["bbox"]
    print(f"标定用到的画面范围：x {x0:.0f}–{x1:.0f}，y {y0:.0f}–{y1:.0f}（画面 {W}x{H}），这个范围里可靠。")
    if top_paddle and top_paddle.get("u"):
        pu, pv = top_paddle["u"], top_paddle["v"]
        bx0, by0, bx1, by1 = max(0, pu - 200), max(0, pv - 200), min(W, pu + 200), min(H, pv + 200)
        ix = max(0.0, min(x1, bx1) - max(x0, bx0)) * max(0.0, min(y1, by1) - max(y0, by0))
        frac = ix / ((bx1 - bx0) * (by1 - by0))
        res_cov = frac
        miss = [n for n, c in (("左边", x0 > bx0 + 20), ("右边", x1 < bx1 - 20), ("上边", y0 > by0 + 20), ("下边", y1 < by1 - 20)) if c]
        print(f"颠球区域（拍子 ({pu:.0f}, {pv:.0f}) 周围 ±200 px）覆盖了 {100 * frac:.0f}%"
              + (f"；还缺拍子的{'、'.join(miss)} → 用 --resume 把板子放到那边补拍几张" if miss else "：够用"))
    else:
        res_cov = None
        if not (x0 < 0.12 * W and x1 > 0.88 * W and y0 < 0.12 * H and y1 > 0.88 * H):
            print("画面边缘没覆盖到：那里的畸变是外推的。要整个画面都准，用 --resume 在画面边缘补拍几张。")
    res = {"width": W, "height": H, "K": K.tolist(), "dist": dist.ravel().tolist(), "rms_px": float(r["rms"]),
           "loo_px_median": med, "loo_px_max": mx, "n_views": n_used, "n_images": r["n_images"], "round": r["round"],
           "valid_bbox_px": r["bbox"], "bounce_area_coverage": res_cov, "dist_model": "k1,k2", "hfov_deg": float(hfov), "vfov_deg": float(vfov),
           "square_mm": sq * 1000.0, "board": spec, "device": None if dev is None else f"/dev/video{dev}",
           "views_dir": str(sess) if sess else None, "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    if top_paddle and top_paddle.get("diameter_px"):
        h = fx * 0.15 / top_paddle["diameter_px"]
        res["lens_above_paddle_m_from_live_view"] = float(h)
        print(f"（顶部预览里量到拍子直径 {top_paddle['diameter_px']:.0f} px → 镜头在拍面上方约 {h:.2f} m，可以和卷尺对一下）")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "top_intrinsics.json").write_text(json.dumps(res, indent=1))
    print("保存：", OUT / "top_intrinsics.json")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--square-mm", type=float, default=None, help="measured square side (default: the nominal size)")
    ap.add_argument("--top-device", type=int, default=None, help="/dev/videoN (default: by name)")
    ap.add_argument("--target", type=int, default=30, help="views to take before calibrating by itself")
    ap.add_argument("--resume", action="store_true", help="continue the newest session (keep its views)")
    ap.add_argument("--add", type=int, default=15, help="with --resume: how many more views to take")
    ap.add_argument("--from-saved", nargs="?", const="latest", default=None,
                    help="calibrate from saved views (a session folder; default: the newest), without the camera")
    a = ap.parse_args()
    board, spec, sq = make_board(a.square_mm)
    tp_file = ROOT / "logs" / "camera" / "layout_live" / "top_paddle.json"
    top_paddle = json.loads(tp_file.read_text()) if tp_file.exists() else None
    if a.from_saved:
        sess = newest_session() if a.from_saved == "latest" else Path(a.from_saved)
        if sess is None:
            print("没有存盘的视图")
            raise SystemExit(1)
        views, _ = load_views(sess)
        print(f"从 {sess} 读到 {len(views)} 张")
        finish(board, views, spec, sq, None, top_paddle, sess)
        return
    detector = cv2.aruco.CharucoDetector(board)
    n_inner = (spec["squares_x"] - 1) * (spec["squares_y"] - 1)
    dev = a.top_device if a.top_device is not None else find_top_device()
    if dev is None:
        print("没找到顶部相机（'5MP USB Camera'）：用 --top-device N 或 REBOT_TOP_CAMERA=N 指定 /dev/videoN")
        raise SystemExit(1)
    if a.resume and newest_session() is not None:
        sess = newest_session()
        views, sigs = load_views(sess)
        a.target = len(views) + a.add
        print(f"接着 {sess} 拍：已有 {len(views)} 张，再拍 {a.add} 张（到 {a.target} 张自动结束）")
    else:
        sess = SESS_ROOT / time.strftime("%Y%m%d_%H%M%S")
        sess.mkdir(parents=True, exist_ok=True)
        views, sigs = [], []
    f_guess = 900.0
    print(f"顶部相机 /dev/video{dev}，{W}x{H}；方格 {sq * 1000:.2f} mm（内参与方格大小无关）")
    print("板子拿在相机下方 30-60 cm，或放在桌上 / 盒子上；要有平放的，也要有向不同方向倾斜 20-40° 的；每个位置停一下。")
    print(f"每拍一张立刻存盘（{sess}）。结束：在窗口里按 c，或在这个终端输入 c 回车；拍满 {a.target} 张自动结束。")
    win = "top camera intrinsics  -  c = finish & calibrate   SPACE take   u undo"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1120, 630)
    wait = np.zeros((H, W, 3), np.uint8)
    cv2.putText(wait, "waiting for the top camera ...", (40, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    cv2.imshow(win, wait)
    cv2.waitKey(1)
    try:
        grab = Grabber(dev)
    except RuntimeError as e:
        print(e)
        cv2.destroyAllWindows()
        raise SystemExit(1)
    print("顶部相机已打开：窗口里应该能看到画面。")
    det_k = None
    if TOP_JSON.exists():  # known (even rough) intrinsics: corners interpolated through the real lens = right numbers
        ki = json.loads(TOP_JSON.read_text())
        cp = cv2.aruco.CharucoParameters()
        cp.cameraMatrix, cp.distCoeffs = np.array(ki["K"]), np.array(ki["dist"])
        det_k = cv2.aruco.CharucoDetector(board, cp)
        print("用已有的内参辅助识别角点（远离画面中心时编号更不容易认错）")
    rej_dir, last_rej, n_rej = sess / "rejected", 0.0, 0
    pad = paddle_of(sess, None)
    if pad is None:
        from two_cam_live_view import find_paddle_top

        t_end = time.time() + 2.0
        while pad is None and time.time() < t_end:
            im0, _ = grab.latest()
            if im0 is not None:
                f = find_paddle_top(im0)
                if f is not None:
                    pad = {"u": f[0], "v": f[1], "diameter_px": 2 * f[2], "source": "found at the start"}
                    (sess / "paddle.json").write_text(json.dumps(pad))
            time.sleep(0.1)
    print("颠球区域（拍子周围 ±200 px，橙色框）：" + (f"拍子在 ({pad['u']:.0f}, {pad['v']:.0f})" if pad else
                                              "没找到拍子（被挡住了？）→ 不画框"))
    taken = [cc[plane_ok(board, cc, ids)[1]] for cc, ids in views if plane_ok(board, cc, ids)[0]]
    prev, still, last_take, flash, last_n = None, 0, 0.0, 0, -1
    last_frame_t = time.time()
    shown = False
    try:
        while True:
            cmd = stdin_cmd()
            if cmd in ("c", "q"):
                print("结束采集（终端输入）")
                break
            img, n = grab.latest()
            if img is None or n == last_n:
                if time.time() - last_frame_t > 5.0:
                    users = who_uses(dev)
                    print("顶部相机 5 秒没有新画面（USB 松了？被别的程序抢走了？）" + (f" 占用者：{users}" if users else ""))
                    break
                cv2.waitKey(5)
                continue
            last_frame_t = time.time()
            last_n = n
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            cands = [detect(detector, gray)]
            if det_k is not None:
                with Quiet():
                    cands.append(detect(det_k, gray))
            best = None  # the detection with the most corners on one plane
            for cc_, ids_ in cands:
                if cc_ is None:
                    continue
                ok_, m_ = plane_ok(board, cc_, ids_)
                if best is None or (ok_, m_.sum()) > (best[2], best[3].sum()):
                    best = (cc_, ids_, ok_, m_)
            cc = ids = None
            p_ok, n_det = False, 0
            if best is not None:
                cc0, ids0, p_ok, m_ = best
                n_det = len(ids0)
                cc, ids = (cc0[m_], ids0[m_]) if p_ok else (cc0, ids0)
            vis = img.copy()
            sig = None
            if cc is not None:
                cv2.aruco.drawDetectedCornersCharuco(vis, cc.reshape(-1, 1, 2), ids.reshape(-1, 1), (0, 255, 0))
                d = {int(i): c for i, c in zip(ids, cc)}
                if prev is not None:
                    common = [i for i in d if i in prev]
                    move = np.median([np.hypot(*(d[i] - prev[i])) for i in common]) if len(common) >= 4 else 99.0
                    still = still + 1 if move < 0.7 else 0
                prev = d
                sig = signature(board, cc, ids, f_guess) if len(ids) >= 8 else None
                m_all, r_fit = plane_check(board, best[0], best[1])
                txt = f"on one plane {int(m_all.sum())}/{n_det} corners, fit {r_fit:.2f} px"
                if not p_ok:
                    sig = None  # too few corners on one plane: never take this view
                    cv2.putText(vis, txt + "  -> NOT usable: hold it further away / tilt less / show more of it",
                                (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    if time.time() - last_rej > 3.0 and n_rej < 20:  # a few rejected frames, for diagnosis
                        rej_dir.mkdir(exist_ok=True)
                        cv2.imwrite(str(rej_dir / f"{time.strftime('%H%M%S')}_{int(m_all.sum())}of{n_det}.jpg"), img)
                        last_rej, n_rej = time.time(), n_rej + 1
                else:
                    cv2.putText(vis, txt, (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                prev, still = None, 0
            # every corner taken so far (green dots) and the bounce area (orange): fill the area with dots
            for cc_ in taken:
                for x_, y_ in cc_:
                    cv2.circle(vis, (int(x_), int(y_)), 3, (0, 255, 0), -1)
            if pad:
                cv2.rectangle(vis, (int(pad["u"] - 200), int(pad["v"] - 200)), (int(pad["u"] + 200), int(pad["v"] + 200)),
                              (0, 140, 255), 2)
                cv2.putText(vis, "bounce area", (int(pad["u"] - 195), int(pad["v"] - 210)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 140, 255), 2)
            # coverage grid
            cov = np.zeros(GRID[::-1], int)
            tilted = np.zeros(GRID[::-1], int)
            for s_ in sigs:
                cx_, cy_ = cell_of(s_)
                cov[cy_, cx_] += 1
                tilted[cy_, cx_] += s_["tilt"] > 15
            for gy in range(GRID[1]):
                for gx in range(GRID[0]):
                    x0, y0 = gx * W // GRID[0], gy * H // GRID[1]
                    col = (0, 200, 0) if cov[gy, gx] >= 2 and tilted[gy, gx] >= 1 else ((0, 200, 255) if cov[gy, gx] else (0, 0, 255))
                    cv2.rectangle(vis, (x0 + 4, y0 + 4), (x0 + W // GRID[0] - 4, y0 + H // GRID[1] - 4), col, 2)
                    cv2.putText(vis, f"{cov[gy, gx]} ({tilted[gy, gx]} tilted)", (x0 + 12, y0 + 34),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            # take a view?
            now = time.time()
            novel = sig is not None and (not sigs or min(np.linalg.norm(sig["vec"] - s_["vec"]) for s_ in sigs) > 0.18)
            manual = False
            k = -1
            if (cc is not None and len(ids) >= 12 and still >= 4 and now - last_take > 0.8 and novel):
                manual = None  # automatic
            if flash > 0:
                cv2.rectangle(vis, (0, 0), (W - 1, H - 1), (0, 255, 0), 18)
                flash -= 1
            status = (f"views {len(views)}/{a.target}   corners {0 if ids is None else len(ids)}/{n_inner}   "
                      + ("still" if still >= 4 else "moving") + ("" if sig is None else f"   tilt {sig['tilt']:.0f} deg")
                      + "    c = finish")
            cv2.putText(vis, status, (12, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(vis, status, (12, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imshow(win, vis)
            shown = True
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" ") and cc is not None and len(ids) >= 8 and sig is not None:
                manual = True
            if manual is None or manual is True:
                save_view(sess, len(views), img, cc, ids, sig)
                taken.append(cc)
                views.append((cc, ids))
                sigs.append(sig)
                last_take, flash = now, 6
                print(f"  第 {len(views)} 张{'（手动）' if manual else ''}：{len(ids)} 个角点，位置 ({sig['cx']:.0f}, {sig['cy']:.0f})，"
                      f"倾斜 {sig['tilt']:.0f}°")
            if k == ord("u") and views:
                j = len(views) - 1
                for ext in ("jpg", "json"):
                    (sess / f"{j:02d}.{ext}").unlink(missing_ok=True)
                views.pop()
                sigs.pop()
                if taken:
                    taken.pop()
                print(f"  撤销，剩 {len(views)} 张")
            if k in (ord("c"), ord("q"), 27):
                print("结束采集")
                break
            if len(views) >= a.target:
                print(f"拍满 {a.target} 张，结束采集")
                break
            try:
                if shown and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    print("窗口关了：结束采集")
                    break
            except cv2.error:
                break
    except KeyboardInterrupt:
        print("\nCtrl+C：结束采集")
    finally:
        grab.close()
        cv2.destroyAllWindows()
    cov = np.zeros(GRID[::-1], int)
    for s_ in sigs:
        cx_, cy_ = cell_of(s_)
        cov[cy_, cx_] += 1
    print("各区域张数（3x3，上到下）：" + " | ".join(" ".join(str(x) for x in row) for row in cov))
    finish(board, views, spec, sq, dev, top_paddle, sess)


if __name__ == "__main__":
    main()
