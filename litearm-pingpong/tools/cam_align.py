#!/usr/bin/env python3
"""Put a bumped camera back where it was: live view with DASHED guide lines (straight edges of the remembered view:
window frame, curtain, table edges, ...) and plain instructions (move left 8 mm, turn up 0.3 deg, ...).

    python tools/cam_align.py              # D435i -> back to the calibrated pose
    python tools/cam_align.py --cam top    # top camera
    python tools/cam_align.py --save       # remember the current views of both cameras
    python tools/cam_align.py --target latest   # guide back to the last --save
    # offline check without a camera: render one guide frame from saved images
    python tools/cam_align.py --test left.jpg right.jpg --out guide.png

Target ("where to go back to"): by default the views saved by the extrinsic calibration (real/calibrate_cams.py,
logs/calib/extrinsic_*/ref_ir.png, ref_top.png): that is the pose the calibration describes. --save stores the current
views as another target (logs/calib/align_targets/<time>/).

How far off the camera is comes from tools/cam_motion.py (background tiles against the target view):
  D435i: tiles + its own stereo depth -> turn AND shift (PnP + RANSAC)
  top  : tiles -> turn only (one camera cannot see a shift: align the dashed lines on the TABLE for that)
"Ball error" = how far the ball above the paddle would be placed with the calibration as is; < 3 mm = aligned. (The
live ball tracker tools/ball_stream.py corrects a moved D435i by itself; this tool is for putting it back.)

Referenced to the ROBOT and the TABLE (tools/cam_arm_reference.py, made from the calibration): an orange dashed
outline shows where the arm must appear (--arm-pose zero: the folded arm, motors off; calib0: the first calibration
pose); cyan dashed lines are the long straight edges (table edges, walls). The exact pose afterwards always comes from
the arm itself: real/calibrate_cams.py.
--markers (optional): the table's ArUco markers recorded at the calibration give the top camera's turn AND shift by
PnP -- only while they stay exactly where they were and lie on the table. With the three small markers of 2026-12-06
it was NOT accurate (12 mm "ball error" on the calibration's own image: turn and shift trade off), and the user moves
them out of the workspace (a bumped marker = a wrong pose). Default: off.
Keys: b reference image blended in on/off | e reference edges on/off | q / Esc quit.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from cam_motion import camera_motion, fit_rotation, rodrigues, tile_shifts  # noqa: E402

CAL = ROOT / "logs" / "calib" / "cams_to_base.json"
TARGETS = ROOT / "logs" / "calib" / "align_targets"
CAM_REFS = ROOT / "logs" / "calib" / "cam_refs"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
POS_OK_MM, ANG_OK_DEG, BALL_OK_MM = 2.0, 0.1, 3.0


# ----------------------------------------------------------------------------------------------------------------
def guide_lines(ref, top_fraction=1.0, n=12):
    """The longest straight edges of the target view (in its upper `top_fraction`: the arm is lower down)."""
    g = ref if ref.ndim == 2 else cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(cv2.equalizeHist(g), (5, 5), 0)
    e = cv2.Canny(g, 50, 140)
    e[int(top_fraction * e.shape[0]):] = 0
    ls = cv2.HoughLinesP(e, 1, np.pi / 360, threshold=60, minLineLength=0.08 * g.shape[1], maxLineGap=4)
    if ls is None:
        return []
    ls = sorted((tuple(map(int, x)) for x in ls[:, 0]), key=lambda x: -np.hypot(x[2] - x[0], x[3] - x[1]))
    out = []
    for x1, y1, x2, y2 in ls:
        m, a = np.array([(x1 + x2) / 2, (y1 + y2) / 2]), np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        if all(np.linalg.norm(m - np.array([(o[0] + o[2]) / 2, (o[1] + o[3]) / 2])) > 30
               or min(abs(a - ao), 180 - abs(a - ao)) > 8 for o, ao in out_ang(out)):
            out.append((x1, y1, x2, y2))
        if len(out) >= n:
            break
    return out


def out_ang(lines):
    return [(o, np.degrees(np.arctan2(o[3] - o[1], o[2] - o[0])) % 180) for o in lines]


def dashed(img, p1, p2, color, thick=2, dash=14, gap=9):
    p1, p2 = np.array(p1, float), np.array(p2, float)
    L = np.linalg.norm(p2 - p1)
    if L < 1:
        return
    d = (p2 - p1) / L
    s = 0.0
    while s < L:
        a, b = p1 + d * s, p1 + d * min(L, s + dash)
        cv2.line(img, tuple(int(round(x)) for x in a), tuple(int(round(x)) for x in b), color, thick, cv2.LINE_AA)
        s += dash + gap


def put_text(img, lines, origin=(12, 10), size=22):
    """Chinese text via PIL (OpenCV cannot draw it). lines: [(text, (b, g, r))]."""
    try:
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.truetype(FONT, size, index=2)
    except Exception:  # noqa: BLE001
        y = origin[1] + 20
        for t, c in lines:
            cv2.putText(img, t.encode("ascii", "replace").decode(), (origin[0], y), 0, 0.6, c, 2)
            y += 26
        return img
    h = (size + 8) * len(lines) + 12
    w = min(img.shape[1] - origin[0], max(int(font.getlength(t)) for t, _ in lines) + 24)
    roi = img[origin[1]:origin[1] + h, origin[0]:origin[0] + w]
    roi[:] = (0.35 * roi).astype(np.uint8)  # dark panel behind the text
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    y = origin[1] + 6
    for t, c in lines:
        dr.text((origin[0] + 12, y), t, font=font, fill=(c[2], c[1], c[0]))
        y += size + 8
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def advice(R, t_mm, ball_mm, has_shift=True):
    """Instructions from the camera's pose relative to the target (R: now -> target frame, t: camera centre in the
    target frame, mm; camera axes: x right, y down, z forward = looking direction)."""
    a = R[:, 2]
    pan = float(np.degrees(np.arctan2(a[0], a[2])))  # + = looks too far right
    tilt = float(np.degrees(np.arctan2(a[1], a[2])))  # + = looks too far down
    roll = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))  # + = turned clockwise (seen from behind the camera)
    G, Y = (80, 220, 80), (0, 200, 255)
    rows = []
    if has_shift:
        for v, pos, neg in ((t_mm[0], "往左移", "往右移"), (t_mm[1], "往上抬", "往下放"), (t_mm[2], "往后退", "往前推")):
            rows.append((abs(v), POS_OK_MM, f"{pos if v > 0 else neg} {abs(v):.1f} mm"))
    for v, pos, neg in ((pan, "镜头往左转", "镜头往右转"), (tilt, "镜头往上抬", "镜头往下压"), (roll, "逆时针拧", "顺时针拧")):
        rows.append((abs(v), ANG_OK_DEG, f"{pos if v > 0 else neg} {abs(v):.2f}°"))
    ok = ball_mm < BALL_OK_MM
    head = (f"对准了：球的位置误差 {ball_mm:.1f} mm" if ok else f"还差：按现在的位置，拍子上方的球会算偏 {ball_mm:.0f} mm",
            G if ok else Y)
    # largest corrections first; the ones already within tolerance get a tick
    rows.sort(key=lambda r: -r[0] / r[1])
    body = [(("✓ " if v < tol else "→ ") + txt, G if v < tol else Y) for v, tol, txt in rows]
    return [head] + body


# ----------------------------------------------------------------------------------------------------------------
class Target:
    def __init__(self, cam: str, target: str, arm_pose: str = "zero", use_markers: bool = False):
        cal = json.loads(CAL.read_text())
        self.cal = cal
        # robot / table reference (tools/cam_arm_reference.py): arm outline, table markers in the base frame
        self.arm, self.markers = [], []
        refs = sorted(CAM_REFS.glob("2*.json")) if CAM_REFS.exists() else []
        if refs:
            rr = json.loads(refs[-1].read_text())
            if rr.get("calibration") != cal.get("when"):
                print(f"！{refs[-1].name} 不是按现在的标定做的：重新运行 tools/cam_arm_reference.py")
            self.arm = rr.get(cam, {}).get("arm", {}).get(arm_pose, []) if arm_pose != "none" else []
            self.markers = rr.get("top", {}).get("markers", []) if cam == "top" and use_markers else []
        if target == "calib":
            refs = cal.get("ref_frames") or {}
            path = refs.get("ir" if cam == "d435" else "top")
            if not path or not Path(path).exists():
                raise SystemExit("标定里没有参考画面（ref_frames）：用 --save 先记住一个目标")
            self.src = f"外参标定的参考画面（{Path(path).parent.name}）"
        else:
            d = sorted(TARGETS.glob("2*"))[-1] if target == "latest" else Path(target)
            path = d / ("ir_left.png" if cam == "d435" else "top.png")
            if not path.exists():
                raise SystemExit(f"{path} 不存在")
            self.src = f"--save 记住的画面（{d.name}）"
        self.img = cv2.imread(str(path), 0 if cam == "d435" else 1)
        if cam == "d435":
            ir = cal["d435"]["ir1"]
            self.K, self.B = np.array(ir["K"], float), ir["baseline_m"]
            R, t = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
            self.lines = guide_lines(self.img, top_fraction=0.6)
        else:
            top = cal["top"]
            self.K, self.D = np.array(top["K"], float), np.array(top["dist"], float)
            R, t = np.array(top["R_cam_from_base"]), np.array(top["t_cam_from_base"])
            self.img = cv2.undistort(self.img, self.K, self.D)
            self.lines = guide_lines(self.img)
        # a point 15 cm above the paddle centre, in this camera's (target) coordinates: for the "ball error"
        P0 = np.array(cal["points"][0]["P"]) + np.array([0.0, 0.0, 0.13])
        self.p_ball = R @ P0 + t
        self.R_cal, self.t_cal = np.asarray(R, float), np.asarray(t, float)


def markers_pose(T: Target, img):
    """Top camera pose from the table's ArUco markers (undistorted image, K): (Rm, tm, n) with p_target = Rm p_now + tm,
    or None. Needs >= 2 of the reference markers."""
    if len(T.markers) < 2:
        return None
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    obj, imgp, n = [], [], 0
    for name in sorted({m["dict"] for m in T.markers}):
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)))
        corners, ids, _ = det.detectMarkers(g)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            for m in T.markers:
                if m["dict"] == name and m["id"] == int(i):
                    obj += m["corners_3d"]
                    imgp += c.reshape(4, 2).tolist()
                    n += 1
    if n < 2:
        return None
    ok, rv, tv = cv2.solvePnP(np.array(obj, np.float64), np.array(imgp, np.float64), T.K, None,
                              flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    Rn, _ = cv2.Rodrigues(rv)
    Rm = T.R_cal @ Rn.T  # now-camera -> target-camera
    tm = T.t_cal - Rm @ tv.ravel()
    return Rm, tm, n


def estimate(cam, T: Target, L, R=None):
    """-> (instructions, ok). L: D435i left infrared (R: right) or the top camera image (BGR, undistorted)."""
    if cam == "d435":
        r = camera_motion(T.K, T.B, T.img, L, R)
        if r["R"] is None or not r["ok"]:
            return [(f"不能确定相机偏了多少（{r['reason']}）：先按虚线大致对齐", (60, 60, 255))], False
        Rm, tm = r["R"], r["t"]  # p_target = Rm p_now + tm
        p_now = Rm.T @ (T.p_ball - tm)
        ball = float(1000 * np.linalg.norm(p_now - T.p_ball))
        return advice(Rm, 1000 * tm, ball) + [(f"（{r['inliers']}/{r['tiles']} 块背景吻合）", (200, 200, 200))], True
    mp = markers_pose(T, L)
    if mp is not None:  # the table markers: turn AND shift relative to the robot
        Rm, tm, n = mp
        p_now = Rm.T @ (T.p_ball - tm)
        ball = float(1000 * np.linalg.norm(p_now - T.p_ball))
        return advice(Rm, 1000 * tm, ball) + [(f"（按桌上 {n} 个码算：转动和平移都测）", (200, 200, 200))], True
    g = cv2.cvtColor(L, cv2.COLOR_BGR2GRAY)
    sh = tile_shifts(cv2.cvtColor(T.img, cv2.COLOR_BGR2GRAY), g)
    w, inl, rms = fit_rotation(T.K, sh, thr=1.0)
    if w is None or inl.sum() < 10 or inl.sum() < 0.4 * len(sh):
        n = 0 if inl is None else int(inl.sum())
        return [(f"不能确定相机转了多少（{n}/{len(sh)} 块吻合）：先按虚线大致对齐", (60, 60, 255))], False
    Q = rodrigues(w)  # p_now = Q p_target
    ball = float(1000 * np.linalg.norm(Q @ T.p_ball - T.p_ball))
    return advice(Q.T, np.zeros(3), ball, has_shift=False) + [
        ("（顶部相机只能测转动；平移看机械臂的橙色虚线和桌边的虚线，精确位置之后用 calibrate_cams.py）", (200, 200, 200)),
        (f"（{int(inl.sum())}/{len(sh)} 块背景吻合）", (200, 200, 200))], True


def render(cam, T: Target, live, info, blend=False, edges=False):
    base = live if live.ndim == 3 else cv2.cvtColor(cv2.equalizeHist(live), cv2.COLOR_GRAY2BGR)
    out = base.copy()
    ref = T.img if T.img.ndim == 3 else cv2.cvtColor(cv2.equalizeHist(T.img), cv2.COLOR_GRAY2BGR)
    if blend:
        out = cv2.addWeighted(out, 0.5, ref, 0.5, 0)
    if edges:
        e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 140)
        out[e > 0] = (255, 0, 255)
    for x1, y1, x2, y2 in T.lines:
        dashed(out, (x1, y1), (x2, y2), (255, 255, 0), 3)
    for c in T.arm:  # where the arm must appear (robot reference)
        c = np.array(c, float)
        for p1, p2 in zip(c, np.roll(c, -1, 0)):
            dashed(out, p1, p2, (0, 165, 255), 2, dash=10, gap=6)
    if T.markers:  # where the table markers must appear
        rv, _ = cv2.Rodrigues(T.R_cal)
        for m in T.markers:
            uv, _ = cv2.projectPoints(np.array(m["corners_3d"], float), rv, T.t_cal, T.K, None)
            cv2.polylines(out, [uv.reshape(-1, 2).astype(np.int32)], True, (0, 255, 0), 2)
    s = 1.0 if out.shape[1] <= 900 else 0.7
    if s != 1.0:
        out = cv2.resize(out, None, fx=s, fy=s)
    # instructions in a panel BELOW the image (the guide lines are mostly in its upper part)
    lines = [("让画面里的直线落到青色虚线上、机械臂落到橙色虚线里" + ("（桌上的码落到绿框里）" if T.markers else "")
              + "。目标：" + T.src, (255, 255, 0))] + info
    panel = np.zeros((30 * len(lines) + 16, out.shape[1], 3), np.uint8)
    panel = put_text(panel, lines, origin=(0, 0), size=21)
    return np.vstack([out, panel])


# ----------------------------------------------------------------------------------------------------------------
def save_targets() -> None:
    from ball_stream import IrPair
    from calib_top_intrinsics import find_top_device, open_top

    out = TARGETS / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    cam = IrPair(1000, 80)
    fr = [cam.grab() for _ in range(15)]
    cam.close()
    L = np.median(np.array([f[2] for f in fr]), axis=0).astype(np.uint8)
    R = np.median(np.array([f[3] for f in fr]), axis=0).astype(np.uint8)
    cv2.imwrite(str(out / "ir_left.png"), L)
    cv2.imwrite(str(out / "ir_right.png"), R)
    dev = find_top_device()
    if dev is not None:
        cap = open_top(dev)
        img = None
        for _ in range(15):
            ok, f = cap.read()
            img = f if ok else img
        cap.release()
        if img is not None:
            cv2.imwrite(str(out / "top.png"), img)
    # how this target relates to the calibration (0 = the calibrated pose)
    T = Target("d435", "calib")
    info, ok = estimate("d435", T, L, R)
    (out / "info.json").write_text(json.dumps({"saved": time.strftime("%Y-%m-%d %H:%M:%S"),
                                               "d435_vs_calibration": [x[0] for x in info]}, ensure_ascii=False, indent=1))
    print(f"已记住当前两个相机的画面：{out}\n  D435i 和标定时相比：{info[0][0]}")


def live_d435(T: Target):
    from ball_stream import IrPair

    cam = IrPair(1000, 80)
    state = {"pair": None, "info": [("正在估计……", (200, 200, 200))], "run": True}

    def worker():
        while state["run"]:
            p = state["pair"]
            if p is None:
                time.sleep(0.05)
                continue
            state["info"], _ = estimate("d435", T, p[0], p[1])

    threading.Thread(target=worker, daemon=True).start()
    return cam, state


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", choices=["d435", "top"], default="d435")
    ap.add_argument("--target", default="calib", help="calib (default) | latest | a directory from --save")
    ap.add_argument("--save", action="store_true", help="remember the current views of both cameras as a target")
    ap.add_argument("--test", nargs="+", default=None, help="offline: image(s) instead of the live camera")
    ap.add_argument("--out", default="cam_align_test.png")
    ap.add_argument("--arm-pose", choices=["zero", "calib0", "none"], default="zero",
                    help="the arm outline to show: zero = folded arm (motors off), calib0 = first calibration pose")
    ap.add_argument("--markers", action="store_true",
                    help="top: use the table ArUco markers of the calibration for turn + shift (see the notes above)")
    a = ap.parse_args()
    if a.save:
        save_targets()
        return
    T = Target(a.cam, a.target, a.arm_pose, a.markers)
    if a.test:
        if a.cam == "d435":
            L, R = cv2.imread(a.test[0], 0), cv2.imread(a.test[1], 0)
            info, _ = estimate("d435", T, L, R)
            img = render("d435", T, L, info)
        else:
            live = cv2.undistort(cv2.imread(a.test[0]), T.K, T.D)
            info, _ = estimate("top", T, live)
            img = render("top", T, live, info)
        cv2.imwrite(a.out, img)
        print("\n".join(t for t, _ in info))
        return
    blend = edges = False
    if a.cam == "d435":
        cam, state = live_d435(T)
        try:
            while True:
                _, _, L, R = cam.grab()
                state["pair"] = (L, R)
                cv2.imshow("cam_align (D435i left infrared)", render("d435", T, L, state["info"], blend, edges))
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                blend ^= k == ord("b")
                edges ^= k == ord("e")
        finally:
            state["run"] = False
            cam.close()
        return
    from calib_top_intrinsics import Grabber, find_top_device

    dev = find_top_device()
    if dev is None:
        raise SystemExit("找不到顶部相机（5MP USB Camera）")
    gr = Grabber(dev)
    state = {"img": None, "info": [("正在估计……", (200, 200, 200))], "run": True}

    def worker():
        while state["run"]:
            img = state["img"]
            if img is None:
                time.sleep(0.05)
                continue
            state["info"], _ = estimate("top", T, img)

    threading.Thread(target=worker, daemon=True).start()
    try:
        while True:
            f, _ = gr.latest()
            if f is None:
                time.sleep(0.02)
                continue
            img = cv2.undistort(f, T.K, T.D)
            state["img"] = img
            cv2.imshow("cam_align (top camera)", render("top", T, img, state["info"], blend, edges))
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), 27):
                break
            blend ^= k == ord("b")
            edges ^= k == ord("e")
    finally:
        state["run"] = False
        gr.close()


if __name__ == "__main__":
    main()
