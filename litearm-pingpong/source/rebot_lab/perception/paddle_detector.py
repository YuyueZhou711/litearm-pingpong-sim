"""Paddle (Ø150 mm round face) detection in the rectified IR stereo pair -> 3D face center, normal and radius.

1. 2D: the face outline is an ellipse in each image. Acquisition: Canny contours -> ellipse candidates of a plausible
   size. Refinement (also the tracking step, ~1 ms): rays from the ellipse center, the FIRST strong intensity step
   near the predicted outline on each ray (the face's top edge; the side wall / shadow below it gives a second, outer
   edge), then a robust ellipse fit (outliers = rays that hit the arm or the ball are dropped).
2. 3D from the SHAPE: the cone through an ellipse has two circular sections, i.e. two candidate normals, and with
   the known radius (75 mm) each gives a full pose (center + normal). That is far more precise than triangulating
   the rim row by row (where the outline runs nearly along the epipolar lines, tiny 2D errors become big depth
   errors). Each image gives two candidates; the left and right candidates that agree are the real pose.
3. Stereo check: the distance from the ellipse-center disparity must agree with the size (implied radius ~75 mm).

Accuracy to expect: center a few mm, normal ~1-2 deg (the visible outline also includes a bit of the side wall).
That is good for the overlay, for the ball's bounce plane in drop tests with the arm held still, and for the
camera-to-robot calibration (many poses, averaged); the CONTROL loop must take the paddle pose from the encoders (FK):
the catch needs the tilt to ~0.3 deg.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import StereoCamera


@dataclass
class PaddleObs:
    center: np.ndarray  # face center, base frame of the camera model (m)
    normal: np.ndarray  # unit face normal (toward the camera side), base frame
    radius: float  # radius implied by the stereo distance (m): ~0.075 if everything is consistent
    tilt_deg: float  # angle between the normal and base +z (gravity up for the tracker's world frame)
    ellL: tuple  # cv2 ellipse ((cx, cy), (w, h), angle) in the left image
    ellR: tuple
    lr_deg: float  # angle between the left-image and right-image normal estimates (consistency)
    n_rows: int  # unused (0)


# ellipse helpers
def ell_rho(ell, phi):
    """Distance from the ellipse center to its outline along image direction phi (rad)."""
    (_, _), (w, h), ang = ell
    a, b = 0.5 * w, 0.5 * h
    t = phi - np.radians(ang)
    return 1.0 / np.sqrt((np.cos(t) / a) ** 2 + (np.sin(t) / b) ** 2)


def ell_conic(ell) -> np.ndarray:
    """3x3 symmetric conic C (pixel coords): [u v 1] C [u v 1]^T = 0 on the outline."""
    (cx, cy), (w, h), ang = ell
    a, b = 0.5 * w, 0.5 * h
    th = np.radians(ang)
    c, s = np.cos(th), np.sin(th)
    A = (c / a) ** 2 + (s / b) ** 2
    B = 2 * c * s * (1 / a ** 2 - 1 / b ** 2)
    Cc = (s / a) ** 2 + (c / b) ** 2
    D = -2 * A * cx - B * cy
    E = -B * cx - 2 * Cc * cy
    F = A * cx ** 2 + B * cx * cy + Cc * cy ** 2 - 1
    return np.array([[A, B / 2, D / 2], [B / 2, Cc, E / 2], [D / 2, E / 2, F]])


def ell_row_hits(C: np.ndarray, v: np.ndarray):
    """Both u where the conic meets each row v: (u1, u2, ok)."""
    A = C[0, 0]
    Bv = 2 * C[0, 1] * v + 2 * C[0, 2]
    Cv = C[1, 1] * v * v + 2 * C[1, 2] * v + C[2, 2]
    disc = Bv * Bv - 4 * A * Cv
    ok = disc > 0
    sq = np.sqrt(np.where(ok, disc, 0.0))
    return (-Bv - sq) / (2 * A), (-Bv + sq) / (2 * A), ok


def circle_normals_from_conic(C_pix: np.ndarray, K: np.ndarray) -> list[np.ndarray]:
    """The two unit normals (camera frame, pointing to the camera) of a circle whose image is the conic C_pix."""
    Q = K.T @ C_pix @ K  # cone X^T Q X = 0 in camera coordinates
    lam, V = np.linalg.eigh(Q)
    if np.sum(lam > 0) == 1:  # want two positive, one negative
        lam, V = -lam[::-1], V[:, ::-1]
    order = np.argsort(-lam)  # l1 >= l2 > 0 > l3
    l1, l2, l3 = lam[order]
    v1, _, v3 = V[:, order[0]], V[:, order[1]], V[:, order[2]]
    a = np.sqrt(max(0.0, (l1 - l2) / (l1 - l3)))
    c = np.sqrt(max(0.0, (l2 - l3) / (l1 - l3)))
    out = []
    for s in (1.0, -1.0):
        n = s * a * v1 + c * v3
        n /= np.linalg.norm(n)
        out.append(n)
    return out


def _robust_fit(pts: np.ndarray, phis: np.ndarray):
    """Ellipse through edge points, dropping radial outliers. Returns (ell, inlier mask, rms) or None."""
    keep = np.ones(len(pts), bool)
    ell = None
    for _ in range(3):
        if keep.sum() < 12:
            return None
        ell = cv2.fitEllipse(pts[keep].astype(np.float32))
        if min(ell[1]) <= 2:
            return None
        c = np.array(ell[0])
        d = pts - c
        rho = np.hypot(d[:, 0], d[:, 1])
        res = np.abs(rho - ell_rho(ell, np.arctan2(d[:, 1], d[:, 0])))
        mad = np.median(res[keep]) + 1e-6
        new = res < max(1.0, 3.0 * 1.4826 * mad)
        if (new == keep).all():
            break
        keep = new
    rms = float(np.sqrt(np.mean(res[keep] ** 2))) if keep.any() else 1e9
    return ell, keep, rms


def refine_ellipse(img: np.ndarray, ell, n_rays: int = 120, band: float = 0.25, min_grad: float = 6.0):
    """Ray search for the outline around a predicted ellipse. Returns (ell, inlier fraction, rms px) or None."""
    (cx, cy), _, _ = ell
    phis = np.linspace(-np.pi, np.pi, n_rays, endpoint=False)
    rho0 = ell_rho(ell, phis)
    step = 0.25
    k = np.arange(0, 2 * band + 1e-9, step / rho0.mean())  # relative radius samples
    rel = (1 - band) + k
    R = rho0[:, None] * rel[None, :]
    X = (cx + R * np.cos(phis)[:, None]).astype(np.float32)
    Y = (cy + R * np.sin(phis)[:, None]).astype(np.float32)
    # local patch for the remap
    x0, y0 = int(max(0, np.floor(X.min()) - 3)), int(max(0, np.floor(Y.min()) - 3))
    x1, y1 = int(min(img.shape[1], np.ceil(X.max()) + 4)), int(min(img.shape[0], np.ceil(Y.max()) + 4))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    patch = cv2.GaussianBlur(img[y0:y1, x0:x1], (3, 3), 0.8).astype(np.float32)
    prof = cv2.remap(patch, X - x0, Y - y0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    inside = (X >= x0) & (X < x1 - 1) & (Y >= y0) & (Y < y1 - 1)
    g = np.abs(np.diff(prof, axis=1)) / (rho0[:, None] * (rel[1] - rel[0]))  # gray levels per pixel
    g[~(inside[:, 1:] & inside[:, :-1])] = 0
    gmax = g.max(axis=1)
    pts, phs = [], []
    for i in range(n_rays):
        if gmax[i] < min_grad:
            continue
        gi = g[i]
        strong = np.nonzero((gi >= 0.5 * gmax[i]) & (gi >= min_grad))[0]
        j = int(strong[0])
        while j + 1 < gi.size and gi[j + 1] >= gi[j]:  # climb to the local maximum of that first strong edge
            j += 1
        off = 0.0
        if 0 < j < gi.size - 1:
            den = gi[j - 1] - 2 * gi[j] + gi[j + 1]
            off = 0.5 * (gi[j - 1] - gi[j + 1]) / den if den < 0 else 0.0
        r = rho0[i] * ((1 - band) + (j + 0.5 + off) * (rel[1] - rel[0]))
        pts.append((cx + r * np.cos(phis[i]), cy + r * np.sin(phis[i])))
        phs.append(phis[i])
    if len(pts) < 20:
        return None
    fit = _robust_fit(np.array(pts), np.array(phs))
    if fit is None:
        return None
    ell2, keep, rms = fit
    return ell2, float(keep.sum()) / n_rays, rms


class PaddleDetector:
    def __init__(self, cam: StereoCamera, radius: float = 0.075, range_m: tuple[float, float] = (0.35, 1.5),
                 min_inliers: float = 0.45, max_rms_px: float = 1.2):
        self.cam, self.radius, self.range_m = cam, radius, range_m
        self.min_inliers, self.max_rms_px = min_inliers, max_rms_px
        self.min_axis_ratio = 0.35
        self.K = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1.0]])
        self.a_min = 0.8 * cam.fx * radius / range_m[1]  # semi-major axis range (px)
        self.a_max = 1.2 * cam.fx * radius / range_m[0]
        self.last: PaddleObs | None = None
        self.n_track_fail = 0

    # 2D
    def _candidates(self, img: np.ndarray, max_n: int = 6):
        """Full-image search: Canny contours whose robust ellipse fit has a plausible size."""
        e = cv2.Canny(cv2.GaussianBlur(img, (5, 5), 1.2), 25, 70)
        cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cnts = sorted([c for c in cnts if len(c) >= 2 * self.a_min], key=len, reverse=True)[:25]
        out = []
        for c in cnts:
            pts = c[:, 0, :].astype(np.float64)
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            if max(x1 - x0, y1 - y0) < 1.5 * self.a_min:
                continue
            fit = _robust_fit(pts, np.zeros(len(pts)))
            if fit is None:
                continue
            ell, keep, rms = fit
            a, b = 0.5 * max(ell[1]), 0.5 * min(ell[1])
            # b / a: the face seen from the camera (38 deg down) is a fat ellipse (0.6-0.75); thin arcs (other
            # objects' edges, b / a ~ 0.2-0.34) used to outrank the paddle in the left image
            if not (self.a_min <= a <= self.a_max) or b < self.min_axis_ratio * a or keep.sum() < 2.0 * a:
                continue
            r = refine_ellipse(img, ell)
            if r is None:
                continue
            ell2, inl, rms2 = r
            if min(ell2[1]) < self.min_axis_ratio * max(ell2[1]):
                continue
            if inl >= self.min_inliers and rms2 <= self.max_rms_px:
                out.append((inl / (0.3 + rms2), ell2))
        out.sort(key=lambda t: -t[0])
        # drop duplicates (both sides of the same edge line)
        res = []
        for s, ell in out:
            if all(np.hypot(ell[0][0] - o[0][0], ell[0][1] - o[0][1]) > 0.3 * max(o[1]) for o in res):
                res.append(ell)
        return res[:max_n]

    def _seed_other(self, img, ells, sign: int, max_n: int = 2):
        """Ellipses in img found by shifting each ellipse of the other image by every plausible disparity."""
        out = []
        cam = self.cam
        d_lo = cam.fx * cam.baseline / self.range_m[1]
        d_hi = cam.fx * cam.baseline / self.range_m[0]
        for ell in ells[:max_n]:
            (cx, cy), ax, ang = ell
            best, best_s = None, -1.0
            for d in np.arange(d_lo, d_hi, 3.0):
                r = refine_ellipse(img, ((cx + sign * d, cy), ax, ang))
                if r is None:
                    continue
                e2, inl, rms = r
                if inl < self.min_inliers or rms > self.max_rms_px or min(e2[1]) < self.min_axis_ratio * max(e2[1]):
                    continue
                if abs(e2[0][1] - cy) > 4 or abs(max(e2[1]) / max(ax) - 1) > 0.12:
                    continue
                s_ = inl / (0.3 + rms)
                if s_ > best_s:
                    best, best_s = e2, s_
            if best is not None:
                out.append(best)
        return out

    def _track2d(self, img, ell):
        r = refine_ellipse(img, ell)
        if r is None:
            return None
        ell2, inl, rms = r
        # tracking is more tolerant than the full search: a ball near the rim, its shadow or a fast tilt make the
        # outline noisier, and the previous ellipse already rules out confusions with other objects
        ok = inl >= 0.35 and rms <= 2.5 and min(ell2[1]) >= self.min_axis_ratio * max(ell2[1])
        return ell2 if ok else None

    # 3D
    def _mono(self, ell, K: np.ndarray, shift: float):
        """Both circle poses (center, normal; camera frame of the LEFT camera) that explain one image's ellipse,
        with the known radius. shift = this camera's x offset from the left camera (0 or the baseline)."""
        (cx, cy), (w, h), ang = ell
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        th = np.radians(ang)
        x, y = 0.5 * w * np.cos(t), 0.5 * h * np.sin(t)
        u = cx + x * np.cos(th) - y * np.sin(th)
        v = cy + x * np.sin(th) + y * np.cos(th)
        rays = np.c_[(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)]
        out = []
        for n in circle_normals_from_conic(ell_conic(ell), K):
            if n[2] > 0:  # face the camera: n . (camera - point) > 0 with the point in front (z > 0)
                n = -n
            Xs = rays / (rays @ n)[:, None] * -1.0  # rays meet the plane n . X = -1 (in front of the camera)
            e1 = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            c0 = Xs.mean(0)
            Q = np.c_[(Xs - c0) @ e1, (Xs - c0) @ e2]
            sol = np.linalg.lstsq(np.c_[2 * Q, np.ones(len(Q))], (Q ** 2).sum(1), rcond=None)[0]
            r1 = float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 1e-12)))
            c1 = c0 + sol[0] * e1 + sol[1] * e2
            scale = self.radius / r1  # the true circle has the known radius
            out.append((scale * c1 + np.array([shift, 0.0, 0.0]), n))
        return out

    def _pose(self, ellL, ellR) -> PaddleObs | None:
        """Pose from the ellipse SHAPES with the known radius, one solution pair per image; the left / right
        solutions that agree are the real one. Stereo (ellipse-center disparity) checks the distance."""
        cam = self.cam
        candL, candR = self._mono(ellL, self.K, 0.0), self._mono(ellR, self.K, cam.baseline)
        best, best_err = None, 1e9
        for cL, nL in candL:
            for cR, nR in candR:
                ang = np.degrees(np.arccos(np.clip(nL @ nR, -1, 1)))
                err = ang / 3.0 + np.linalg.norm(cL - cR) / 0.01  # 3 deg ~ 1 cm
                if err < best_err:
                    best, best_err = (cL, nL, cR, nR, ang), err
        cL, nL, cR, nR, ang = best
        if ang > 8.0 or np.linalg.norm(cL - cR) > 0.04:
            return None
        n = nL + nR
        n /= np.linalg.norm(n)
        center = 0.5 * (cL + cR)
        # stereo check of the distance (ellipse centers are not the circle center's image, but close)
        disp = ellL[0][0] - ellR[0][0]
        z_st = cam.fx * cam.baseline / disp if disp > 1 else np.inf
        rad_st = self.radius * z_st / center[2]  # radius implied by the stereo distance
        dist = np.linalg.norm(center)
        if not (0.8 * self.radius < rad_st < 1.2 * self.radius) or not (self.range_m[0] < dist < self.range_m[1]):
            return None
        Rb = cam.T_base_cam[:3, :3]
        cw, nw = cam.to_base(center), Rb @ n
        tilt = float(np.degrees(np.arccos(np.clip(nw[2], -1, 1))))
        return PaddleObs(cw, nw, float(rad_st), tilt, ellL, ellR, float(ang), 0)

    # public
    def detect(self, L: np.ndarray, R: np.ndarray, acquire: bool = True) -> PaddleObs | None:
        """Track from the last result if there is one, else (acquire=True) search both full images."""
        if self.last is not None:
            eL = self._track2d(L, self.last.ellL)
            eR = self._track2d(R, self.last.ellR) if eL is not None else None
            if eL is not None and eR is not None:
                obs = self._pose(eL, eR)
                if obs is not None:
                    self.last, self.n_track_fail = obs, 0
                    return obs
            # one bad frame does not end the track: retry from the same ellipse a few times (~0.3 s at 30 Hz)
            self.n_track_fail += 1
            if self.n_track_fail <= 8:
                return None
            self.last, self.n_track_fail = None, 0
        if not acquire:
            return None
        cl, cr = self._candidates(L), self._candidates(R)
        # the outline can merge with other edges in ONE image (arm root, lamp spot) so that only the other image has
        # a clean candidate: seed the missing side with that ellipse shifted along the epipolar line (disparity)
        cl = cl + self._seed_other(L, cr, +1)
        cr = cr + self._seed_other(R, cl, -1)
        best, best_s = None, -1.0
        for eL in cl:
            for eR in cr:
                if abs(eL[0][1] - eR[0][1]) > 4 or eL[0][0] - eR[0][0] <= 1:
                    continue
                if abs(max(eL[1]) / max(eR[1]) - 1) > 0.12 or abs(min(eL[1]) / min(eR[1]) - 1) > 0.15:
                    continue
                obs = self._pose(eL, eR)
                if obs is None:
                    continue
                s = -abs(obs.radius / self.radius - 1)
                if s > best_s:
                    best, best_s = obs, s
        self.last = best
        return best

    def draw(self, imgL_bgr, imgR_bgr, obs: PaddleObs, color=(255, 160, 0)) -> None:
        for img, ell in ((imgL_bgr, obs.ellL), (imgR_bgr, obs.ellR)):
            cv2.ellipse(img, ell, color, 1, cv2.LINE_AA)
        # center + normal arrow (5 cm) in the left image
        uL, v, _, _ = self.cam.project(obs.center)
        uL2, v2, _, _ = self.cam.project(obs.center + 0.05 * obs.normal)
        cv2.circle(imgL_bgr, (int(round(uL)), int(round(v))), 3, color, -1, cv2.LINE_AA)
        cv2.arrowedLine(imgL_bgr, (int(round(uL)), int(round(v))), (int(round(uL2)), int(round(v2))), color, 1,
                        cv2.LINE_AA, tipLength=0.25)
