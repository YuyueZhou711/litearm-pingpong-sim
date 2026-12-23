#!/usr/bin/env python3
"""Camera -> robot calibration (extrinsics) of the D435i and the top camera, with the ARM as the calibration tool.

Tape the orange ball to the paddle CENTRE. The arm moves the paddle (face level) through ~20 known positions around
the bounce home pose; at each one both cameras find the ball. The ball centre in the robot base frame comes from the
MEASURED joint angles (forward kinematics: paddle centre + 2 cm along the face normal), so every position gives one
"3D point <-> pixel" pair per camera:
  D435i   colour camera, factory intrinsics -> pose by PnP (6 DOF), checked against its own accelerometer; the left
          infrared camera's pose follows from the factory colour->infrared extrinsics (saved too).
  top     intrinsics from tools/calib_top_intrinsics.py (logs/calib/top_intrinsics.json) -> pose by PnP; without
          that file, focal length + 1 distortion term are estimated from the arm points too (fine near the paddle).
Checks: reprojection error (px); leave-one-out error (mm: every point predicted from all the others); both cameras
together: the ball triangulated from the two viewing rays vs forward kinematics (mm). Goal: < 5 mm.
Saves logs/calib/cams_to_base.json (+ the ArUco markers seen by the top camera, to notice later if it was moved).

    python real/calibrate_cams.py            # real arm (arm-only yaml)
    python real/calibrate_cams.py --sim      # no hardware: test of the whole chain

Before: nothing else may use can0 or the cameras (close two_cam_live_view.py, goto_pose.py). For the D435i colour
image the halogen lamp should be OFF (its infrared light turns the colours purple; room LED light is fine).
Safety like real/goto_pose.py: starts only at the zero pose, you confirm with yes, slow minimum-jerk moves, never
touches motor 7, Ctrl+C at any time = slow move back to the zero pose, then the motors are disabled.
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
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "tools"))

from deploy_bounce import CAL_FILE, HOME, Model  # noqa: E402
from ball_fit import fit_ball  # noqa: E402
from color_ball import BallColor, learn  # noqa: E402
from two_camera_capture import DEFAULT_BOX, BallFinder, find_top_device  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.carry import frame_from_normal  # noqa: E402

R_BALL = 0.020
OUT = ROOT / "logs" / "calib"
TOP_INTR = OUT / "top_intrinsics.json"
ARM_ONLY_YAML = ROOT / "real" / "config" / "rebotarm_rs_arm_only.yaml"
TW, TH = 1280, 720
# paddle-centre offsets from the home paddle (m, robot base frame), face level; small moves first
OFFSETS = [(0, 0, 0), (0.015, 0, 0), (0, 0.015, 0), (-0.015, 0, 0), (0, -0.015, 0), (0, 0, 0.02),  # tiny first:
           (0.03, 0, 0), (0, 0.035, 0), (-0.03, 0, 0), (0, -0.035, 0),                       # the ball stays
           (0.06, 0.07, 0), (0.06, 0, 0), (0.06, -0.07, 0), (0, -0.07, 0), (-0.05, -0.07, 0), (-0.05, 0, 0),  # near
           (-0.05, 0.07, 0), (0, 0.07, 0),                                                    # the predicted
           (0.04, 0.05, 0.05), (-0.04, -0.05, 0.05), (0, 0, 0.08), (0.05, -0.05, 0.08), (-0.04, 0.05, 0.08),  # pixel
           (0, 0, -0.04), (0.05, 0.05, -0.04), (-0.04, -0.05, -0.04)]


# cameras
class D435Cam:
    """Colour 848x480 @ 30 (auto exposure / white balance: the ball is still) + both infrared cameras (laser off,
    for their factory geometry) + accelerometer. Latest frames kept by the librealsense callback."""

    def __init__(self, *, use_imu=True):
        import pyrealsense2 as rs

        self.rs = rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 30)
        cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 30)
        if use_imu:
            cfg.enable_stream(rs.stream.accel)
        self.lock = threading.Lock()
        self.color, self.ir, self.n, self.acc = None, None, 0, []
        prof = self.pipe.start(cfg, self._cb)
        dev = prof.get_device()
        dev.first_depth_sensor().set_option(rs.option.emitter_enabled, 0)
        cs = dev.first_color_sensor()
        cs.set_option(rs.option.enable_auto_exposure, 1)
        cs.set_option(rs.option.enable_auto_white_balance, 1)
        pc = prof.get_stream(rs.stream.color).as_video_stream_profile()
        p1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        p2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        kc, k1 = pc.get_intrinsics(), p1.get_intrinsics()
        self.K = np.array([[kc.fx, 0, kc.ppx], [0, kc.fy, kc.ppy], [0, 0, 1.0]])
        self.dist = np.zeros(5)  # OpenCV's model = librealsense 'brown_conrady' only (not the inverse one)
        if str(kc.model).split(".")[-1] == "brown_conrady":
            self.dist = np.array(kc.coeffs[:5], float)
        elif any(abs(c) > 1e-6 for c in kc.coeffs):
            print(f"  (D435i colour distortion model {kc.model} with non-zero coefficients: ignored)")
        self.K_ir = np.array([[k1.fx, 0, k1.ppx], [0, k1.fy, k1.ppy], [0, 0, 1.0]])
        e = pc.get_extrinsics_to(p1)
        self.R_ir_c = np.asarray(e.rotation, float).reshape(3, 3).T  # librealsense rotation is column-major
        self.t_ir_c = np.asarray(e.translation, float)
        self.baseline = float(abs(p1.get_extrinsics_to(p2).translation[0]))
        if use_imu:
            ea = prof.get_stream(rs.stream.accel).get_extrinsics_to(pc)
            self.R_c_acc = np.asarray(ea.rotation, float).reshape(3, 3).T
        self.model = str(kc.model)

    def _cb(self, f):
        try:
            if f.is_frameset():
                fs = f.as_frameset()
                c, i1 = fs.get_color_frame(), fs.get_infrared_frame(1)
                with self.lock:
                    if c:
                        self.color, self.n = np.asanyarray(c.get_data()).copy(), self.n + 1
                    if i1:
                        self.ir = np.asanyarray(i1.get_data()).copy()
            elif f.is_motion_frame():
                d = f.as_motion_frame().get_motion_data()
                with self.lock:
                    self.acc.append((d.x, d.y, d.z))
                    del self.acc[:-400]
        except Exception:  # noqa: BLE001
            pass

    def latest(self):
        with self.lock:
            return self.color, self.n

    def latest_ir(self):
        with self.lock:
            return self.ir

    def up(self):
        with self.lock:
            a = np.mean(self.acc, axis=0) if self.acc else None
        if a is None:
            return None
        u = self.R_c_acc @ a
        return u / np.linalg.norm(u)

    def close(self):
        self.pipe.stop()


class TopCam:
    def __init__(self, dev: int):
        from calib_top_intrinsics import Grabber

        self.g = Grabber(dev)

    def latest(self):
        return self.g.latest()

    def close(self):
        self.g.close()


# no hardware: arm that follows the command (with a constant sag) + cameras that draw the ball where it really is
class FakeArm:
    SAG = np.radians([0.0, 0.4, -2.8, -2.6, 0.0, 0.0])

    def __init__(self):
        self._target = np.zeros(6)

    def start(self):
        pass

    def state(self):
        return time.time(), self._target + self.SAG + np.random.normal(0, 2e-4, 6), np.zeros(6)

    def command(self, q):
        self._target = np.asarray(q, float).copy()

    def tick(self):
        time.sleep(0.002)

    def ramp_to(self, q, max_vel=0.3):
        self.command(q)

    def shutdown(self):
        print("[sim] arm back to zero")


class SimCam:
    """Draws an orange ball (and an orange distractor) at the projection of the TRUE ball centre."""

    def __init__(self, arm, model, K, dist, R, t, size, distractor):
        self.arm, self.model, self.K, self.dist, self.R, self.t, self.size = arm, model, K, dist, R, t, size
        self.distractor, self.n = distractor, 0
        self.rng = np.random.default_rng(3)

    def latest(self):
        q = self.arm.state()[1]
        c, n = self.model.paddle(q)
        p = c + R_BALL * n
        pc = self.R @ p + self.t
        uv = cv2.projectPoints(p.reshape(1, 3), cv2.Rodrigues(self.R)[0], self.t, self.K, self.dist)[0].ravel()
        r = self.K[0, 0] * R_BALL / pc[2]
        img = np.full((self.size[1], self.size[0], 3), 85, np.uint8)
        x_, y_ = self.distractor  # an orange but NOT ball-shaped thing (a strip): the size / roundness rule drops it
        cv2.rectangle(img, (x_ - 40, y_ - 8), (x_ + 40, y_ + 8), (30, 100, 235), -1)
        cv2.circle(img, (int(round(uv[0] * 8)), int(round(uv[1] * 8))), int(round(r * 8)), (30, 100, 235), -1,
                   cv2.LINE_AA, shift=3)
        img = np.clip(img + self.rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        self.n += 1
        return img, self.n

    def close(self):
        pass


def make_sim(model):
    arm = FakeArm()
    ph = model.paddle(HOME)[0]
    # D435i at the side (-y), level, 0.65 m away, 5 cm above the paddle, looking at it (+y)
    eye = ph + np.array([0.02, -0.65, 0.05])
    f = np.array([0.0, 1.0, 0.0])
    r_ = np.cross(f, [0, 0, 1.0])
    d_ = np.cross(f, r_)
    Rcw = np.vstack([r_, d_, f])  # rows: camera axes in the base frame -> p_cam = Rcw (p - eye)
    Kd = np.array([[610.0, 0, 424], [0, 610.0, 240], [0, 0, 1]])
    d435 = SimCam(arm, model, Kd, np.zeros(5), Rcw, -Rcw @ eye, (848, 480), (120, 400))
    # top camera 1.05 m above, image "down" = robot +x
    eye_t = ph + np.array([-0.07, -0.05, 1.05])
    Rt = np.vstack([[0, 1.0, 0], [1.0, 0, 0], [0, 0, -1.0]])  # x_img = +y_robot, y_img = +x_robot, z = down
    Kt = np.array([[760.0, 0, 646], [0, 760.0, 352], [0, 0, 1]])
    top = SimCam(arm, model, Kt, np.array([-0.10, 0.03, 0, 0, 0]), Rt, -Rt @ eye_t, (TW, TH), (1100, 120))
    truth = {"d435": (Kd, Rcw, -Rcw @ eye), "top": (Kt, Rt, -Rt @ eye_t)}
    return arm, d435, top, truth


# ball finding
def find_near(finder: BallFinder, img, pred=None, roi=None):
    """Best ball-like orange blob, inside a square ROI around pred if given (closest to pred wins)."""
    x0 = y0 = 0
    sub = img
    if pred is not None and roi is not None:
        x0, y0 = int(max(0, pred[0] - roi)), int(max(0, pred[1] - roi))
        sub = img[y0:int(pred[1] + roi), x0:int(pred[0] + roi)]
        if sub.size == 0:
            return None
    cs = finder.candidates(finder.mask(sub))
    if not cs:
        return None
    for c in cs:
        c["u"] += x0
        c["v"] += y0
    if pred is not None:
        return min(cs, key=lambda c: np.hypot(c["u"] - pred[0], c["v"] - pred[1]) - 20.0 * c["score"])
    return max(cs, key=lambda c: c["score"] * c["rs"])  # no hint: the roundest, larger blob


def ball_on_paddle_top(finder, img):
    """Top view: the ball sits in the middle of the pale paddle disc -> search only inside the paddle."""
    from two_cam_live_view import find_paddle_top

    pad = find_paddle_top(img)
    if pad is None:
        return None
    f = fit_ball(img, (pad[0], pad[1]), finder.r_ref or 0.28 * pad[2])  # ball r ~ 0.27 paddle r (2 / 7.5 cm)
    if f is None:
        return None
    return {"u": f["u"], "v": f["v"], "rs": f["r"], "r": f["r"], "score": f["inliers"], "paddle": pad}


# geometry
FACE_LAYER = [0.0]  # extra sheet stuck on the face (m): --face-layer-mm


def ball_center(model: Model, q, d):
    c, n = model.paddle(np.asarray(q) + d)
    return c + (R_BALL + FACE_LAYER[0]) * n


def pnp(P, uv, K, dist):
    P, uv = np.asarray(P, np.float64), np.asarray(uv, np.float64)
    ok, rv, tv, inl = cv2.solvePnPRansac(P, uv, K, dist, reprojectionError=4.0, iterationsCount=300,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    inl = inl.ravel() if inl is not None and len(inl) >= 4 else np.arange(len(P))
    rv, tv = cv2.solvePnPRefineLM(P[inl], uv[inl], K, dist, rv, tv)
    return rv, tv, inl


def fit_top_free(P, uv, f0):
    """Top camera without ChArUco intrinsics: focal length + k1 (centre fixed at the image centre) from the arm
    points (non-planar: different heights)."""
    K0 = np.array([[f0, 0, TW / 2], [0, f0, TH / 2], [0, 0, 1.0]])
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    rms, K, dist, rv, tv = cv2.calibrateCamera([np.asarray(P, np.float32)], [np.asarray(uv, np.float32)], (TW, TH),
                                               K0, np.zeros(5), flags=flags)
    return K, dist.ravel(), rv[0], tv[0]


def solve_cam(name, P, uv, intr):
    """-> (K, dist, rvec, tvec, inliers). intr: (K, dist) or None (top camera without ChArUco intrinsics)."""
    if intr is not None:
        r = pnp(P, uv, *intr)
        if r is None:
            return None
        return intr[0], intr[1], r[0], r[1], r[2]
    K, dist, rv, tv = fit_top_free(P, uv, 800.0)
    return K, dist, rv, tv, np.arange(len(P))


def reproj(P, uv, K, dist, rv, tv):
    p = cv2.projectPoints(np.asarray(P, np.float64), rv, tv, K, dist)[0].reshape(-1, 2)
    return np.linalg.norm(p - np.asarray(uv), axis=1)


def ray(uv, K, dist, rv, tv):
    """Viewing ray in the base frame: (origin, unit direction)."""
    R = cv2.Rodrigues(rv)[0]
    x = cv2.undistortPoints(np.array([[uv]], np.float64), K, dist).ravel()
    d = R.T @ np.array([x[0], x[1], 1.0])
    return -R.T @ np.asarray(tv).ravel(), d / np.linalg.norm(d)


def closest_point(o1, d1, o2, d2):
    A = np.stack([d1, -d2], 1)
    s, *_ = np.linalg.lstsq(A, o2 - o1, rcond=None)
    return 0.5 * (o1 + s[0] * d1 + o2 + s[1] * d2)


def leave_one_out(P, uv, intr):
    """Per point: solution from all the OTHER points -> (pixel error, mm error at that point's depth, solution)."""
    out = []
    for i in range(len(P)):
        idx = [j for j in range(len(P)) if j != i]
        s = solve_cam("", [P[j] for j in idx], [uv[j] for j in idx], intr)
        if s is None:
            out.append((np.nan, np.nan, None))
            continue
        K, dist, rv, tv, _ = s
        e_px = reproj([P[i]], [uv[i]], K, dist, rv, tv)[0]
        o, dvec = ray(uv[i], K, dist, rv, tv)
        v = np.asarray(P[i]) - o
        e_mm = 1000.0 * np.linalg.norm(v - (v @ dvec) * dvec)  # distance of the true point from the viewing ray
        out.append((e_px, e_mm, s))
    return out


# arm helpers
def hold(drv, q, seconds):
    t_end = time.time() + seconds
    while time.time() < t_end:
        drv.command(q)
        drv.tick()


def ask(prompt: str) -> bool:
    try:
        return input(f"{prompt} [type yes] ").strip().lower() == "yes"
    except EOFError:
        return False


def collect(cam, n, timeout=4.0):
    frames, last = [], None
    t_end = time.time() + timeout
    while len(frames) < n and time.time() < t_end:
        img, k = cam.latest()
        if img is not None and k != last:
            frames.append(img)
            last = k
        else:
            time.sleep(0.004)
    return frames


def find_one(img, finder, pred, roi, top_paddle):
    """Ball in one frame. Top camera: the ball is taped to the paddle centre -> find the paddle, fit there (the
    prediction only has to agree roughly). Otherwise / as a fallback: fit right at the predicted pixel."""
    if top_paddle:
        b = ball_on_paddle_top(finder, img)
        if b is not None and (pred is None or np.hypot(b["u"] - pred[0], b["v"] - pred[1]) < max(2.0 * roi, 60)):
            return b["u"], b["v"], b["rs"]
    if pred is None:
        b = find_near(finder, img)
        if b is None:
            return None
        pred = (b["u"], b["v"])
    f = fit_ball(img, pred, finder.r_ref or 18.0, window=4.5 if roi > 60 else 3.0)
    return None if f is None else (f["u"], f["v"], f["r"])


def measure(cam, finder, pred, roi, n=12, top_paddle=False, save=None, frames=None):
    """Median ball pixel over n fresh frames (None if found in < 60 % of them or not steady). save = path for
    one frame (offline re-analysis); frames = given images instead of the camera."""
    frames = frames if frames is not None else collect(cam, n)
    if save is not None and frames:
        cv2.imwrite(str(save), frames[0])
    n = len(frames)
    hits = []
    for img in frames:
        h_ = find_one(img, finder, pred, roi, top_paddle)
        if h_ is not None:
            hits.append(h_)
    if n == 0 or len(hits) < 0.6 * n:
        return None, len(hits)
    h = np.array(hits)
    med = np.median(h, axis=0)
    good = np.hypot(h[:, 0] - med[0], h[:, 1] - med[1]) < 2.0
    if good.sum() < max(1, 0.6 * n):
        return None, int(good.sum())
    m = h[good].mean(axis=0)
    return {"u": float(m[0]), "v": float(m[1]), "r": float(m[2]), "std": float(h[good, :2].std(axis=0).max())}, len(hits)


def predict(name, Pn, pts, intr, seed):
    """Expected pixel of a new point from the points measured so far (PnP once there are 6; affine with 4-5;
    else the seed) and the ROI half size to search in."""
    if len(pts) >= 6:
        s = solve_cam(name, [p for p, _ in pts], [u for _, u in pts], intr)
        if s is not None:
            K, dist, rv, tv, _ = s
            uv = cv2.projectPoints(np.asarray(Pn, np.float64).reshape(1, 3), rv, tv, K, dist)[0].ravel()
            return uv, 45
    if len(pts) >= 4:
        A = np.array([np.r_[p, 1.0] for p, _ in pts])
        B = np.array([u for _, u in pts])
        X, *_ = np.linalg.lstsq(A, B, rcond=None)
        return np.r_[Pn, 1.0] @ X, 50
    # the first points are tiny moves (1.5-2 cm, ~12-16 px) from home: search around the seed in a wider window
    return seed, 80


# seed: the ball at the home pose, confirmed by the user in a window (click to correct)
def refine(img, rough, r_guess: float = 18.0):
    """rough: a colour blob dict or a clicked (x, y) -> precise ball (chroma + circle fit) as a blob-like dict."""
    if rough is None:
        return None
    if isinstance(rough, dict):
        g, r_guess = (rough["u"], rough["v"]), max(6.0, rough["rs"])
    else:
        g = rough
    f = fit_ball(img, g, r_guess)
    if f is None:
        return None
    return {"u": f["u"], "v": f["v"], "rs": f["r"], "r": f["r"], "score": f["inliers"]}


def confirm_seed(d435, top, f_d, f_t, auto: bool):
    win = "calibration: is the ball circled in BOTH cameras?  Enter = yes | click the ball to correct | q = stop"
    clicks = {"d435": None, "top": None}
    layout = {"wd": 848, "sc": 480 / TH}

    def on_mouse(ev, x, y, flags, param):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        if x < layout["wd"]:
            clicks["d435"] = (float(x), float(y))
        else:
            clicks["top"] = ((x - layout["wd"] - 6) / layout["sc"], y / layout["sc"])

    if not auto:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win, on_mouse)
    t0 = time.time()
    while True:
        di, _ = d435.latest()
        ti, _ = top.latest()
        if di is None or ti is None:
            if time.time() - t0 > 15:
                print("相机 15 秒没有画面：" + ("D435i" if di is None else "顶部相机"))
                return None, None
            time.sleep(0.05)
            continue
        bd = refine(di, clicks["d435"] or find_near(f_d, di))
        bt = refine(ti, clicks["top"] or ball_on_paddle_top(f_t, ti) or find_near(f_t, ti))
        if auto:
            if (bd and bt) or time.time() - t0 > 3:
                return bd, bt
            continue
        vd, vt = di.copy(), ti.copy()
        for v_, b in ((vd, bd), (vt, bt)):
            if b is not None:  # the fitted ball outline (should hug the ball, not its shadow) + its centre
                cv2.circle(v_, (int(round(b["u"])), int(round(b["v"]))), int(round(b["rs"])), (0, 255, 0), 1, cv2.LINE_AA)
                cv2.drawMarker(v_, (int(round(b["u"])), int(round(b["v"]))), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
        tt = cv2.resize(vt, (int(TW * layout["sc"]), 480))
        for v_, b, name in ((vd, bd, "D435i colour"), (tt, bt, "top")):
            cv2.putText(v_, f"{name}: {'ball found (green)' if b else 'NOT found - click on the ball'}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if b else (0, 0, 255), 2)
        cv2.imshow(win, np.hstack([vd, np.full((480, 6, 3), 255, np.uint8), tt]))
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10) and bd is not None and bt is not None:
            cv2.destroyWindow(win)
            return bd, bt
        if k == ord("q"):
            cv2.destroyWindow(win)
            return None, None


def confirm_colors(d435, top, auto: bool, f_d=None, f_t=None):
    """Click the ball once in each camera: its colour range is learned (tools/color_ball.py) and the window shows,
    under each image, what that colour range selects (white). Enter is accepted only when each camera sees exactly
    ONE ball-like blob. Returns (BallColor D435i, BallColor top) or (None, None)."""
    win = "calibration: click the ball in EACH camera | Enter = OK (needs exactly one ball each) | q = stop"
    clicks = {"d435": None, "top": None}
    layout = {"wd": 848, "sc": 480 / TH}

    def on_mouse(ev, x, y, flags, param):
        if ev != cv2.EVENT_LBUTTONDOWN or y >= 480:
            return
        if x < layout["wd"]:
            clicks["d435"] = (float(x), float(y))
        else:
            clicks["top"] = ((x - layout["wd"] - 6) / layout["sc"], y / layout["sc"])
        learned.pop("d435" if x < layout["wd"] else "top", None)

    learned = {}
    if not auto:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1400, 790)
        cv2.setMouseCallback(win, on_mouse)
    t0 = time.time()
    while True:
        di, _ = d435.latest()
        ti, _ = top.latest()
        if di is None or ti is None:
            if time.time() - t0 > 15:
                print("相机 15 秒没有画面：" + ("D435i" if di is None else "顶部相机"))
                return None, None
            time.sleep(0.05)
            continue
        if auto:  # simulation: "click" on the colour blob found by the old finder
            for name, img, f in (("d435", di, f_d), ("top", ti, f_t)):
                b = find_near(f, img)
                if b is not None:
                    clicks[name] = (b["u"], b["v"])
        for name, img in (("d435", di), ("top", ti)):
            if clicks[name] is not None and name not in learned:
                bc, info = learn(img, clicks[name])
                learned[name] = (bc, info)
                if bc is None:
                    print(f"  [{name}] 学不到颜色：{info}")
                else:
                    print(f"  [{name}] 颜色范围 H {bc.h0:.0f}±{bc.hw:.0f} S≥{bc.s_min:.0f} V≥{bc.v_min:.0f}，球半径 {bc.r:.1f} px；"
                          f"画面里其他像素 {100 * info['other_pixels']:.1f}% 也在这个颜色里，别的像球的块 {info['other_ballike']} 个")
        status, found = {}, {}
        for name, img in (("d435", di), ("top", ti)):
            bc = learned.get(name, (None, None))[0]
            if bc is None:
                status[name], found[name] = "click the ball", None
            else:
                b, why = bc.find(img)
                found[name] = b
                status[name] = "ONE ball - ok" if b is not None else f"NOT unique: {why}"
        if auto:
            if all(found.values()) or time.time() - t0 > 3:
                return learned.get("d435", (None,))[0], learned.get("top", (None,))[0]
            continue
        views, masks = [], []
        for name, img in (("d435", di), ("top", ti)):
            v_ = img.copy()
            bc = learned.get(name, (None, None))[0]
            m = bc.mask(img) if bc is not None else np.zeros(img.shape[:2], np.uint8)
            m3 = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
            b = found[name]
            if b is not None:
                for t_ in (v_, m3):
                    cv2.circle(t_, (int(b["u"]), int(b["v"])), int(b["r"]), (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.drawMarker(t_, (int(b["u"]), int(b["v"])), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
            if name == "top":
                v_ = cv2.resize(v_, (int(TW * layout["sc"]), 480))
                m3 = cv2.resize(m3, (int(TW * layout["sc"]), 480), interpolation=cv2.INTER_NEAREST)
            ok = b is not None
            cv2.putText(v_, f"{'D435i colour' if name == 'd435' else 'top'}: {status[name]}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0) if ok else (0, 0, 255), 2)
            cv2.putText(m3, "white = what the learned colour range selects", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 200, 255), 2)
            views.append(v_)
            masks.append(m3)
        sep = np.full((480, 6, 3), 255, np.uint8)
        cv2.imshow(win, np.vstack([np.hstack([views[0], sep, views[1]]), np.hstack([masks[0], sep, masks[1]])]))
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10) and all(found.values()):
            cv2.destroyWindow(win)
            return learned["d435"][0], learned["top"][0]
        if k == ord("q"):
            cv2.destroyWindow(win)
            return None, None


def measure_color(cam, bc: BallColor, n=12, save=None, frames=None):
    """The same fixed rule on n frames: exactly one ball-like blob of the learned colour per frame; median centre.
    None if fewer than 60 % of the frames have exactly one, or the centres disagree by > 2 px."""
    frames = frames if frames is not None else collect(cam, n)
    if save is not None and frames:
        cv2.imwrite(str(save), frames[0])
    hits, why = [], {}
    for img in frames:
        b, w = bc.find(img)
        why[w] = why.get(w, 0) + 1
        if b is not None:
            hits.append((b["u"], b["v"], b["r"]))
    n = len(frames)
    if n == 0 or len(hits) < 0.6 * n:
        return None, why
    h = np.array(hits)
    med = np.median(h, axis=0)
    good = np.hypot(h[:, 0] - med[0], h[:, 1] - med[1]) < 2.0
    if good.sum() < max(1, 0.6 * n):
        return None, why
    m = h[good].mean(axis=0)
    return {"u": float(m[0]), "v": float(m[1]), "r": float(m[2]), "std": float(h[good, :2].std(axis=0).max())}, why


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="no hardware: fake arm + simulated cameras (test)")
    ap.add_argument("--sim-known-top", action="store_true", help="sim: pretend the ChArUco intrinsics of the top exist")
    ap.add_argument("--max-vel", type=float, default=0.3)
    ap.add_argument("--settle", type=float, default=0.8, help="extra wait at each point before measuring (s)")
    ap.add_argument("--hw-config", default=str(ARM_ONLY_YAML))
    ap.add_argument("--top-device", type=int, default=None)
    ap.add_argument("--color", choices=["orange", "cyan"], default="orange")
    ap.add_argument("--out", default=str(OUT / "cams_to_base.json"))
    ap.add_argument("--face-layer-mm", type=float, default=0.0,
                    help="thickness of a sheet stuck on the paddle face (hardware/make_face_sheet.py: 0.8)")
    ap.add_argument("--from-saved", nargs="?", const=str(OUT / "cams_to_base.json"), default=None,
                    help="no arm, no camera: find the ball again in the frames saved by an earlier run and solve again")
    a = ap.parse_args()
    FACE_LAYER[0] = a.face_layer_mm / 1000.0
    if a.from_saved:
        offline(a)
        return

    model = Model()
    d = np.zeros(6)
    if not a.sim and CAL_FILE.exists():
        d = np.radians(np.array(json.loads(CAL_FILE.read_text())["level_offset_deg"], float))
    up_b = np.array([0.0, 0.0, 1.0])
    R_level = frame_from_normal(up_b, np.array([1.0, 0.0, 0.0]))
    p_home = model.paddle(HOME + d)[0]
    targets = []
    q_prev = HOME + d
    for off in OFFSETS:
        q, err = model.ik.solve(q_prev, p_home + np.array(off), R_level, iters=30)
        if np.linalg.norm(err[:3]) < 0.003:
            targets.append((off, q))
            q_prev = q
    print(f"{len(targets)} / {len(OFFSETS)} 个标定点可以到达")

    top_intr = None
    if TOP_INTR.exists():
        ti_ = json.loads(TOP_INTR.read_text())
        if (ti_["width"], ti_["height"]) == (TW, TH):
            top_intr = (np.array(ti_["K"]), np.array(ti_["dist"]))

    if a.sim:
        drv, d435, top, truth = make_sim(model)
        top_intr = (truth["top"][0], np.array([-0.10, 0.03, 0, 0, 0])) if a.sim_known_top else None
        d435_intr = (truth["d435"][0], np.zeros(5))
        up_c = None
    else:
        from drivers import RealRebotDriver

        dev = a.top_device if a.top_device is not None else find_top_device()
        if dev is None:
            print("没找到顶部相机（'5MP USB Camera'）：用 --top-device N 或 REBOT_TOP_CAMERA=N 指定 /dev/videoN")
            raise SystemExit(1)
        print("打开相机 ...")
        d435 = D435Cam()
        try:
            top = TopCam(dev)
        except RuntimeError as e:
            d435.close()
            print(e)
            raise SystemExit(1)
        d435_intr = (d435.K, d435.dist)
        drv = RealRebotDriver(hw_yaml=a.hw_config, max_joint_speed=1.0)
    print("顶部相机内参：" + ("用 ChArUco 标定结果" if top_intr is not None else
                          "没有 ChArUco 结果 → 从机械臂的点一起估计焦距 + 1 个畸变系数"))
    finder_d = BallFinder(*DEFAULT_BOX[a.color], r_range=(4, 40))
    finder_t = BallFinder(*DEFAULT_BOX[a.color], r_range=(4, 45))

    rows = []
    drv.start()
    try:
        _, q0, _ = drv.state()
        if not a.sim and np.any(np.abs(q0) > 0.15):
            print("REFUSING: the arm is not at the zero pose. Put it back (real/goto_pose.py --target rest) first.")
            return
        if not a.sim and not ask("球已经用胶带固定在拍子中心？机械臂移到颠球初始姿态（手放在急停上）"):
            print("not moving.")
            return
        drv.ramp_to(targets[0][1] - d, max_vel=a.max_vel)
        hold(drv, targets[0][1] - d, 1.0)
        if not a.sim:
            up_c = d435.up()
        print("\n在窗口里：两个相机各点一下球（上面一排是画面，下面一排白色 = 学到的颜色选中的地方）。"
              "两个都显示 ONE ball - ok 后在窗口里按回车；q = 停止")
        col_d, col_t = confirm_colors(d435, top, auto=a.sim, f_d=finder_d, f_t=finder_t)
        if col_d is None or col_t is None:
            print("没有确认两个相机的球，停止。")
            return
        bd = {"u": 0.0, "v": 0.0, "rs": col_d.r}
        bt = {"u": 0.0, "v": 0.0, "rs": col_t.r}
        # tighten the size gate on the ball's own size at home
        finder_d.r_ref, finder_t.r_ref = bd["rs"], bt["rs"]
        seeds = {"d435": np.array([bd["u"], bd["v"]]), "top": np.array([bt["u"], bt["v"]])}
        frames_dir = Path(a.out).parent / "sim_frames" if a.sim else OUT / ("extrinsic_" + time.strftime("%Y%m%d_%H%M%S"))
        if True:
            frames_dir.mkdir(parents=True, exist_ok=True)
            a.frames_dir = str(frames_dir)
            (frames_dir / "seed.json").write_text(json.dumps({"d435": bd, "top": bt, "color_d435": col_d.to_dict(),
                                                              "color_top": col_t.to_dict()}, default=float))
            if not a.sim:  # reference images: later recordings check that no camera has moved since
                ref = {"color": d435.latest()[0], "ir": d435.latest_ir(), "top": top.latest()[0]}
                a.ref_frames = {}
                for kk, im in ref.items():
                    if im is not None:
                        cv2.imwrite(str(frames_dir / f"ref_{kk}.png"), im)
                        a.ref_frames[kk] = str(frames_dir / f"ref_{kk}.png")
        pts = {"d435": [], "top": []}
        print(f"\n开始走 {len(targets)} 个点（每个点约 3 秒）...")
        for k, (off, qv) in enumerate(targets):
            drv.ramp_to(qv - d, max_vel=a.max_vel)
            hold(drv, qv - d, a.settle)
            qs = [drv.state()[1] for _ in range(5)]
            q_meas = np.mean(qs, axis=0)
            P = ball_center(model, q_meas, d)
            row = {"k": k, "offset": list(off), "q_cmd": (qv - d).tolist(), "q_meas": q_meas.tolist(), "P": P.tolist()}
            for name, cam, colr in (("d435", d435, col_d), ("top", top, col_t)):
                m, why = measure_color(cam, colr, save=frames_dir / f"{k:02d}_{name}.png" if frames_dir else None)
                if m is None:
                    row[name + "_why"] = why
                row[name] = m
                if m is not None:
                    pts[name].append((P, np.array([m["u"], m["v"]])))
            q_meas = np.mean([drv.state()[1] for _ in range(5)], axis=0)  # again after the measurement
            P2 = ball_center(model, q_meas, d)
            row["P_drift_mm"] = float(1000 * np.linalg.norm(P2 - P))
            rows.append(row)
            print(f"  点 {k + 1:2d}/{len(targets)} 偏移 ({100 * off[0]:+.0f}, {100 * off[1]:+.0f}, {100 * off[2]:+.0f}) cm："
                  f"D435i {'(%.1f, %.1f) ±%.2f' % (row['d435']['u'], row['d435']['v'], row['d435']['std']) if row['d435'] else '没找到 ' + str(row.get('d435_why'))}  |  "
                  f"顶部 {'(%.1f, %.1f) ±%.2f' % (row['top']['u'], row['top']['v'], row['top']['std']) if row['top'] else '没找到 ' + str(row.get('top_why'))}")
        drv.ramp_to(targets[0][1] - d, max_vel=a.max_vel)
        top_markers = record_markers(top) if not a.sim else []
        if not a.sim and getattr(a, "ref_frames", None):
            from cam_check import image_shift

            for kk, im in (("color", d435.latest()[0]), ("ir", d435.latest_ir()), ("top", top.latest()[0])):
                if im is not None and kk in a.ref_frames:
                    dx, dy, _ = image_shift(cv2.imread(a.ref_frames[kk]), im)
                    if np.hypot(dx, dy) > 2.0:
                        print(f"！标定过程中 {kk} 画面移动了 {np.hypot(dx, dy):.1f} px：相机被碰过，这次标定不可靠，请重跑")
    except KeyboardInterrupt:
        print("\nCtrl+C：停止")
        return
    finally:
        drv.shutdown()
        if not a.sim:
            d435.close()
            top.close()
    solve_and_save(rows, d435_intr, top_intr, up_c, d435 if not a.sim else None, top_markers, d, a,
                   truth if a.sim else None)


def offline(a):
    """Re-detect the ball in the frames saved by a real run (one per camera and point) and solve again."""
    from types import SimpleNamespace

    old = json.loads(Path(a.from_saved).read_text())
    fdir = old.get("frames_dir")
    if not fdir or not Path(fdir).exists():
        print("这次运行没有存照片（旧版本程序），只能重新运行标定。")
        return
    fdir = Path(fdir)
    seed = json.loads((fdir / "seed.json").read_text())
    K = np.array(old["d435_intrinsics"]["K"])
    d435_intr = (K, np.array(old["d435_intrinsics"]["dist"]))
    top_intr = None
    if TOP_INTR.exists():
        ti_ = json.loads(TOP_INTR.read_text())
        top_intr = (np.array(ti_["K"]), np.array(ti_["dist"]))
    finder_d = BallFinder(*DEFAULT_BOX[a.color], r_range=(4, 40))
    finder_t = BallFinder(*DEFAULT_BOX[a.color], r_range=(4, 45))
    cols = {"d435": BallColor.from_dict(seed["color_d435"]), "top": BallColor.from_dict(seed["color_top"])}
    rows = old["points"]
    for row in rows:
        for name in ("d435", "top"):
            f = fdir / f"{row['k']:02d}_{name}.png"
            img = cv2.imread(str(f)) if f.exists() else None
            row[name] = measure_color(None, cols[name], frames=[img] if img is not None else [])[0]
        print(f"  点 {row['k'] + 1:2d}: D435i {'找到' if row['d435'] else '没找到'} | 顶部 {'找到' if row['top'] else '没找到'}")
    fac = old.get("d435_factory")
    d435 = SimpleNamespace(R_ir_c=np.array(fac["R_ir_c"]), t_ir_c=np.array(fac["t_ir_c"]), K_ir=np.array(fac["K_ir"]),
                           baseline=fac["baseline"]) if fac else None
    up_c = np.array(old["up_color"]) if old.get("up_color") else None
    a.frames_dir = str(fdir)
    solve_and_save(rows, d435_intr, top_intr, up_c, d435, old.get("top_aruco_markers", []),
                   np.radians(np.array(old["level_offset_deg"])), a, None)


def record_markers(top):
    """ArUco markers lying on the table, as seen by the top camera now: compare later to notice a moved camera."""
    img = collect(top, 1)
    if not img:
        return []
    gray = cv2.cvtColor(img[0], cv2.COLOR_BGR2GRAY)
    found = []
    for name in ("DICT_4X4_50", "DICT_5X5_100", "DICT_6X6_250", "DICT_ARUCO_ORIGINAL"):
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)))
        corners, ids, _ = det.detectMarkers(gray)
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                found.append({"dict": name, "id": int(i), "corners": c.reshape(4, 2).tolist()})
    return found


def solve_and_save(rows, d435_intr, top_intr, up_c, d435, top_markers, d, a, truth):
    res = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "points": rows, "level_offset_deg": np.degrees(d).tolist(),
           "ball_radius_m": R_BALL, "face_layer_m": FACE_LAYER[0], "ref_frames": getattr(a, "ref_frames", {}), "frames_dir": getattr(a, "frames_dir", None), "up_color": None if up_c is None else list(up_c),
           "d435_intrinsics": {"K": np.asarray(d435_intr[0]).tolist(), "dist": np.asarray(d435_intr[1]).tolist()}}
    if d435 is not None:
        res["d435_factory"] = {"R_ir_c": np.asarray(d435.R_ir_c).tolist(), "t_ir_c": np.asarray(d435.t_ir_c).tolist(),
                               "K_ir": np.asarray(d435.K_ir).tolist(), "baseline": float(d435.baseline)}
    sols = {}
    print()
    for name, intr in (("d435", d435_intr), ("top", top_intr)):
        P = [np.array(r["P"]) for r in rows if r[name]]
        uv = [np.array([r[name]["u"], r[name]["v"]]) for r in rows if r[name]]
        if len(P) < 6:
            print(f"{name}：只有 {len(P)} 个点找到球，不够（至少 6 个）")
            continue
        s = solve_cam(name, P, uv, intr)
        if s is None:
            print(f"{name}：求解失败")
            continue
        K, dist, rv, tv, inl = s
        e = reproj(P, uv, K, dist, rv, tv)
        loo = leave_one_out(P, uv, intr)
        e_mm = np.array([x[1] for x in loo])
        R = cv2.Rodrigues(rv)[0]
        C = -R.T @ tv.ravel()
        sols[name] = (K, dist, rv, tv, loo)
        label = "D435i 彩色" if name == "d435" else ("顶部相机（内参：ChArUco）" if intr is not None else "顶部相机（内参：用机械臂的点估计）")
        print(f"{label}：{len(P)} 个点（RANSAC 用了 {len(inl)}），重投影误差 中位 {np.median(e):.2f} px / 最大 {e.max():.2f} px；"
              f"留一法 中位 {np.nanmedian(e_mm):.1f} mm / 最大 {np.nanmax(e_mm):.1f} mm")
        print(f"   相机在机器人坐标 ({C[0]:+.3f}, {C[1]:+.3f}, {C[2]:+.3f}) m，离拍子 {np.linalg.norm(C - np.array(rows[0]['P'])):.2f} m"
              + (f"；焦距 {K[0, 0]:.0f} px，k1 {dist[0]:+.3f}" if name == "top" else ""))
        out = {"K": K.tolist(), "dist": np.asarray(dist).ravel().tolist(), "R_cam_from_base": R.tolist(),
               "t_cam_from_base": tv.ravel().tolist(), "cam_pos_base": C.tolist(), "n_points": len(P),
               "reproj_px_median": float(np.median(e)), "reproj_px_max": float(e.max()),
               "loo_mm_median": float(np.nanmedian(e_mm)), "loo_mm_max": float(np.nanmax(e_mm))}
        if name == "d435":
            out["stream"] = "color 848x480"
            if up_c is not None:
                z_cam = R @ np.array([0, 0, 1.0])
                ang = float(np.degrees(np.arccos(np.clip(z_cam @ up_c, -1, 1))))
                out["imu_vs_calib_up_deg"] = ang
                print(f"   D435i 加速度计的“上”和标定算出的机器人“上”相差 {ang:.2f}°（底座水平时应 < 1°）")
            if d435 is not None:
                R_ir = d435.R_ir_c @ R
                t_ir = d435.R_ir_c @ tv.ravel() + d435.t_ir_c
                out["ir1"] = {"K": d435.K_ir.tolist(), "R_cam_from_base": R_ir.tolist(), "t_cam_from_base": t_ir.tolist(),
                              "baseline_m": d435.baseline, "note": "left infrared, from the factory colour->IR1 extrinsics"}
        else:
            out.update(width=TW, height=TH, intrinsics_from="charuco" if intr is not None else "arm points")
        if truth is not None:
            Kt, Rt, tt = truth[name]
            ang = np.degrees(np.linalg.norm(cv2.Rodrigues(R @ Rt.T)[0]))
            Ct = -Rt.T @ tt
            print(f"   [sim] 真值对比：位置差 {1000 * np.linalg.norm(C - Ct):.1f} mm，角度差 {ang:.2f}°，焦距 {K[0, 0]:.1f} / {Kt[0, 0]:.1f}")
        res[name] = out
    # both cameras: triangulate every point with the leave-one-out solutions
    if "d435" in sols and "top" in sols:
        errs = []
        Pd = [r for r in rows if r["d435"]]
        Pt = [r for r in rows if r["top"]]
        idx_d = {r["k"]: i for i, r in enumerate(Pd)}
        idx_t = {r["k"]: i for i, r in enumerate(Pt)}
        for r in rows:
            if r["k"] in idx_d and r["k"] in idx_t:
                sd = sols["d435"][4][idx_d[r["k"]]][2]
                st = sols["top"][4][idx_t[r["k"]]][2]
                if sd is None or st is None:
                    continue
                o1, d1 = ray((r["d435"]["u"], r["d435"]["v"]), sd[0], sd[1], sd[2], sd[3])
                o2, d2 = ray((r["top"]["u"], r["top"]["v"]), st[0], st[1], st[2], st[3])
                errs.append(1000 * np.linalg.norm(closest_point(o1, d1, o2, d2) - np.array(r["P"])))
        if errs:
            errs = np.array(errs)
            ok = np.median(errs) < 5.0 and errs.max() < 10.0
            print(f"\n两个相机一起定位球（每个点都用“没见过它”的标定结果）：误差 中位 {np.median(errs):.1f} mm，最大 {errs.max():.1f} mm"
                  f" → {'通过（要求中位 < 5 mm）' if ok else '不够准：看看哪个相机的留一法误差大'}")
            res["both"] = {"triangulation_mm_median": float(np.median(errs)), "triangulation_mm_max": float(errs.max()),
                           "n": int(len(errs)), "pass": bool(ok)}
    res["top_aruco_markers"] = top_markers
    if top_markers:
        print(f"顶部相机看到桌上 {len(top_markers)} 个 ArUco 标记（记下位置，以后用来检查相机有没有被碰过）")
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    print("保存：", out_path)


if __name__ == "__main__":
    main()
