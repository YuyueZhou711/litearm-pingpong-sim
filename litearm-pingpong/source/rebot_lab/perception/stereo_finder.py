"""Real-time stereo ball finder: one call per IR frame pair, sized for 90 fps (11.1 ms per frame in total).

Two paths:
  track    the EKF predicts where the ball is: detect only in a small window around that point in each image
           (left and right in parallel threads; OpenCV releases the GIL), at full resolution, with the polarity
           (dark / bright) the track was acquired with.
  acquire  no track: search the whole frame at HALF resolution (square-kernel black-/top-hat, ~0.1 ms), keep only
           the strongest blobs, pair them across the two images with the stereo constraints (same row, positive
           disparity, image size consistent with the triangulated distance), and refine only the best 1-2 pairs at
           full resolution. polarity="auto" tries a dark AND a bright ball (printed black ball / white ping-pong ball).

Background: a running average of the scene (update_background, every few frames, ~1 ms) with the tracked ball
masked out. Blobs that are already in the background (shiny static parts of the arm, a lamp reflection, ...) are
rejected, so a static look-alike can never win the acquisition. A ball that rests untracked for many seconds slowly
fades into the background; a tracked ball never does.

Every candidate that survives is a stereo-consistent 40 mm ball in the workspace; the EKF does the rest.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .camera import StereoCamera
from .detector import BallDetector, Detection
from .stereo_match import match_stereo


@dataclass
class Found:
    p: np.ndarray  # ball center, camera "base" frame of `cam` (m)
    left: Detection
    right: Detection
    polarity: str
    acquired: bool  # True = full-frame search, False = tracking window


class StereoBallFinder:
    def __init__(self, cam: StereoCamera, ball_radius: float = 0.020, polarity: str = "auto",
                 range_m: tuple[float, float] = (0.3, 1.6), shadow_dir=None, workspace=None,
                 threads: int = 2, coarse_max_blobs: int = 8, bg_tau_s: float = 3.0, min_bg_diff: float = 20.0):
        if polarity not in ("dark", "bright", "auto"):
            raise ValueError(polarity)
        self.cam, self.r_ball, self.polarity = cam, ball_radius, polarity
        self.range_m = range_m
        self.workspace = workspace if workspace is not None else ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
        fx = cam.fx
        self.r_min = 0.8 * fx * ball_radius / range_m[1]
        self.r_max = 1.4 * fx * ball_radius / range_m[0]
        self.shadow_dir = None if shadow_dir is None else np.asarray(shadow_dir, float)
        self.coarse_max_blobs = coarse_max_blobs
        self.pols = ["dark", "bright"] if polarity == "auto" else [polarity]
        self.track_pol = self.pols[0]
        self.bg: tuple[np.ndarray, np.ndarray] | None = None
        self.bg_tau_s, self.min_bg_diff = bg_tau_s, min_bg_diff
        self.exempt: tuple[np.ndarray, np.ndarray] | None = None  # full-res masks, left / right
        self._exempt_s: tuple[np.ndarray, np.ndarray] | None = None  # half-res
        self._bgf: list[np.ndarray] | None = None  # running background (float32), left / right
        self._bg_t: float | None = None
        self._build()
        self.pool = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
        self.last_cands: tuple[list[Detection], list[Detection]] = ([], [])
        # optional check of a 3D candidate (e.g. "not a flat spot on the paddle face"); None = accept all
        self.accept = None
        # cheap check of a COARSE pair (half resolution, ~2 cm depth error) before the full-resolution refinement
        self.accept_coarse = None
        self._n_acq = 0

    # detectors
    def _fine(self, pol: str, bg=None) -> BallDetector:
        # a bright ball has no attached dark shadow in a top-hat: smaller kernel is enough (and cheaper)
        k = 61 if pol == "dark" else 41
        return BallDetector(polarity=pol, method="local", min_radius_px=self.r_min, max_radius_px=self.r_max,
                            min_fill=0.45, min_score=0.08, background=bg, local_kernel=k, min_bg_diff=self.min_bg_diff,
                            shadow_dir=self.shadow_dir if pol == "dark" else None, max_components=6, border_px=1)

    def _coarse(self, pol: str, bg=None) -> BallDetector:
        k = 31 if pol == "dark" else 21
        return BallDetector(polarity=pol, method="local", min_radius_px=max(2.0, self.r_min / 2),
                            max_radius_px=self.r_max / 2, min_fill=0.45, min_score=0.05, background=bg,
                            min_bg_diff=self.min_bg_diff,
                            local_kernel=k, shadow_dir=self.shadow_dir if pol == "dark" else None,
                            refine=False, max_components=self.coarse_max_blobs, border_px=1)

    def _build(self) -> None:
        bgL = bgR = None
        if self.bg is not None:
            bgL, bgR = self.bg
        # one detector per (polarity, side): they keep per-image state (last_pair) and run in parallel threads
        self.fine = {(p, s): self._fine(p, b) for p in self.pols for s, b in (("L", bgL), ("R", bgR))}
        cL = None if bgL is None else cv2.pyrDown(bgL)
        cR = None if bgR is None else cv2.pyrDown(bgR)
        self.coarse = {(p, s): self._coarse(p, b) for p in self.pols for s, b in (("L", cL), ("R", cR))}
        if getattr(self, "exempt", None) is not None:  # new detectors keep the exempt regions
            self.set_exempt(*self.exempt)

    def set_background(self, bgL: np.ndarray | None, bgR: np.ndarray | None) -> None:
        """Static scene WITHOUT the ball (median of a few frames): blobs that are already there are ignored.
        The running background (update_background) continues from it."""
        self.bg = None if bgL is None else (bgL.copy(), bgR.copy())
        self._bgf = None if bgL is None else [bgL.astype(np.float32), bgR.astype(np.float32)]
        self._build()

    def set_exempt(self, mL: np.ndarray | None, mR: np.ndarray | None) -> None:
        """Image regions (uint8 masks, > 0 = inside) where the background does NOT reject a candidate, and that the
        full search covers every 10th frame even without image change: a ball resting there (and absorbed into the
        background) is still found. Used for the paddle face (+ ball height)."""
        if mL is None:
            self.exempt = self._exempt_s = None
        else:
            self.exempt = (mL, mR)
            self._exempt_s = (cv2.resize(mL, (mL.shape[1] // 2, mL.shape[0] // 2), interpolation=cv2.INTER_NEAREST),
                              cv2.resize(mR, (mR.shape[1] // 2, mR.shape[0] // 2), interpolation=cv2.INTER_NEAREST))
        for (p, s), d in self.fine.items():
            d.bg_exempt = None if self.exempt is None else self.exempt[0 if s == "L" else 1]
        for (p, s), d in self.coarse.items():
            d.bg_exempt = None if self._exempt_s is None else self._exempt_s[0 if s == "L" else 1]

    def update_background(self, t: float, L: np.ndarray, R: np.ndarray, ball: Found | None = None) -> None:
        """Running average of the scene with time constant bg_tau_s; the ball's disc (+ margin) is not updated.
        Call it every few frames (it is ~0.5 ms per image). The first call initialises it with the frame itself."""
        if self._bgf is None:
            self.set_background(L, R)
            self._bg_t = t
            return
        dt = 0.0 if self._bg_t is None else max(0.0, t - self._bg_t)
        self._bg_t = t
        alpha = float(min(1.0, dt / self.bg_tau_s))
        if alpha <= 0.0:
            return
        for k, (img, d) in enumerate(((L, None if ball is None else ball.left), (R, None if ball is None else ball.right))):
            mask = None
            if d is not None:
                mask = np.full(img.shape, 255, np.uint8)
                if d is not None:
                    cv2.circle(mask, (int(round(d.u)), int(round(d.v))), int(np.ceil(2.0 * d.radius_px + 4)), 0, -1)
            cv2.accumulateWeighted(img, self._bgf[k], alpha, mask)
            self.bg[k][:] = self._bgf[k]  # in place: the detectors hold these arrays
        for s, k in (("L", 0), ("R", 1)):
            small = cv2.pyrDown(self.bg[k])
            for p in self.pols:
                self.coarse[(p, s)].background[:] = small

    @property
    def shadow_pair(self):
        d = self.fine.get(("dark", "L"))
        return None if d is None else d.last_pair

    def _map(self, fn, args):
        if self.pool is None:
            return [fn(*a) for a in args]
        return list(self.pool.map(lambda a: fn(*a), args))

    def _match(self, cl, cr, size_tol=0.3, max_dv=3.0):
        hit = match_stereo(self.cam, cl, cr, self.r_ball, max_dv_px=max_dv, size_tol=size_tol, workspace=self.workspace)
        if hit is None:
            return None
        p, dl, dr = hit
        if not (self.range_m[0] < np.linalg.norm(self.cam.to_cam(p)) < self.range_m[1]):
            return None
        return hit

    # public
    def track(self, L: np.ndarray, R: np.ndarray, p_pred: np.ndarray) -> Found | None:
        """Search a window around the predicted ball center p_pred (cam base frame) in both images."""
        uL, v, uR, _ = self.cam.project(p_pred)
        rp = self.cam.radius_px(p_pred, self.r_ball)
        half = int(max(24, 2.6 * rp))  # ball + its shadow + a margin for the prediction error
        pol = self.track_pol
        cl, cr = self._map(lambda img, side, u: self.fine[(pol, side)].detect_all(
            img, center=(u, v), half=half, expected_radius=rp, max_n=3), [(L, "L", uL), (R, "R", uR)])
        self.last_cands = (cl, cr)
        hit = self._match(cl, cr)
        if hit is None or (self.accept is not None and not self.accept(hit[0])):
            return None
        return Found(hit[0], hit[1], hit[2], pol, False)

    def acquire(self, L: np.ndarray, R: np.ndarray) -> Found | None:
        """Full-frame search (no prediction)."""
        sL, sR = cv2.pyrDown(L), cv2.pyrDown(R)
        self._n_acq += 1
        masks = {"L": None, "R": None}
        if self.bg is not None:
            # change mask (half resolution, ~0.1 ms): a ball that enters the scene always changes the image there.
            # Nothing changed anywhere -> nothing to search (the static scene is the background).
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            for s_, img in (("L", sL), ("R", sR)):
                bg_s = self.coarse[(self.pols[0], s_)].background
                ch = cv2.threshold(cv2.absdiff(img, bg_s), 0.6 * self.min_bg_diff, 255, cv2.THRESH_BINARY)[1]
                masks[s_] = cv2.dilate(ch, k)
                if self._exempt_s is not None and self._n_acq % 10 == 0:
                    # every 10th search also covers the whole exempt region (paddle): a ball that has rested there
                    # untracked long enough to be in the background is still found (within ~0.1 s)
                    masks[s_] = cv2.bitwise_or(masks[s_], self._exempt_s[0 if s_ == "L" else 1])
            if cv2.countNonZero(masks["L"]) < 4 or cv2.countNonZero(masks["R"]) < 4:
                self.last_cands = ([], [])
                return None
        jobs = [(p, s, img) for p in self.pols for s, img in (("L", sL), ("R", sR))]
        res = self._map(lambda p, s, img: self.coarse[(p, s)].detect_all(img, max_n=self.coarse_max_blobs,
                                                                          mask=masks[s]), jobs)
        coarse = {(p, s): [replace(c, u=2 * c.u + 0.5, v=2 * c.v + 0.5, radius_px=2 * c.radius_px) for c in r]
                  for (p, s, _), r in zip(jobs, res)}
        # stereo pairs at coarse precision (loose tolerances), best few per polarity
        pairs = []
        for p in self.pols:
            cl, cr = list(coarse[(p, "L")]), list(coarse[(p, "R")])
            n_ok = 0
            for _ in range(6):  # up to 2 accepted pairs per polarity; rejected coarse pairs do not count
                hit = self._match(cl, cr, size_tol=0.5, max_dv=5.0)
                if hit is None:
                    break
                cl.remove(hit[1])
                cr.remove(hit[2])
                if self.accept_coarse is not None and not self.accept_coarse(hit[0]):
                    continue
                pairs.append((p, hit[1], hit[2]))
                n_ok += 1
                if n_ok == 2:
                    break
        self.last_cands = ([d for p in self.pols for d in coarse[(p, "L")]],
                           [d for p in self.pols for d in coarse[(p, "R")]])
        best, best_score = None, -1.0
        for p, dl, dr in pairs[:3]:
            jobs2 = [(L, "L", dl), (R, "R", dr)]
            fl, fr = self._map(lambda img, side, d: self.fine[(p, side)].detect_all(
                img, center=(d.u, d.v), half=int(max(16, 3 * d.radius_px)), expected_radius=d.radius_px, max_n=2), jobs2)
            hit = self._match(fl, fr)
            if hit is not None and (self.accept is None or self.accept(hit[0])):
                score = hit[1].score * hit[2].score
                if score > best_score:
                    best, best_score = Found(hit[0], hit[1], hit[2], p, True), score
        if best is not None:
            self.track_pol = best.polarity
        return best

    def find(self, L: np.ndarray, R: np.ndarray, p_pred: np.ndarray | None = None) -> Found | None:
        if p_pred is not None:
            hit = self.track(L, R, p_pred)
            if hit is not None:
                return hit
        return self.acquire(L, R)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=False)


def _circle_from_rays(img, u, v, r, polarity, n_rays: int = 64):
    """Edge-based circle around a seed for SOFT edges (a lit ball on a lit face): the strongest step of the right
    sign on each ray (threshold relative to this ball's own edges), robust least-squares circle. (u, v, r) or None."""
    step = 0.25
    rs = np.arange(0.4 * r, 1.8 * r, step, dtype=np.float32)
    ang = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
    d = np.c_[np.cos(ang), np.sin(ang)]
    R1 = int(np.ceil(rs[-1])) + 3
    x0, y0 = int(u) - R1, int(v) - R1
    if x0 < 0 or y0 < 0 or x0 + 2 * R1 + 1 > img.shape[1] or y0 + 2 * R1 + 1 > img.shape[0]:
        return None
    patch = cv2.GaussianBlur(img[y0:y0 + 2 * R1 + 1, x0:x0 + 2 * R1 + 1].astype(np.float32), (5, 5), 1.0)
    mx = (u - x0 + np.outer(d[:, 0], rs)).astype(np.float32)
    my = (v - y0 + np.outer(d[:, 1], rs)).astype(np.float32)
    prof = cv2.remap(patch, mx, my, cv2.INTER_LINEAR)
    g = (np.diff(prof, axis=1) if polarity == "dark" else -np.diff(prof, axis=1)) / step  # gray levels per px
    k = np.argmax(g, axis=1)
    gk = g[np.arange(len(d)), k]
    ok = gk >= max(4.0, 0.4 * float(np.median(gk)))
    P = np.c_[u + (rs[0] + (k + 0.5) * step) * d[:, 0], v + (rs[0] + (k + 0.5) * step) * d[:, 1]][ok]
    for _ in range(3):
        if len(P) < 16:
            return None
        A = np.c_[2.0 * P[:, 0], 2.0 * P[:, 1], np.ones(len(P))]
        cx, cy, c = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
        R = float(np.sqrt(max(c + cx * cx + cy * cy, 1e-9)))
        res = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - R)
        keep = res < max(1.0, 2.5 * np.median(res))
        if keep.all():
            break
        P = P[keep]
    if np.mean(res[keep] if not keep.all() else res) > 1.5 or np.hypot(cx - u, cy - v) > 0.9 * r:
        return None
    return float(cx), float(cy), R


def find_on_paddle(cam: StereoCamera, L: np.ndarray, R: np.ndarray, ellL, ellR, z_paddle: float,
                   polarity: str = "bright", ball_radius: float = 0.020, min_diff: float = 30.0):
    """Ball lying on a KNOWN paddle face. Inside each image's paddle ellipse (+ the ball's height): seeds = compact
    blobs clearly brighter (bright ball) / darker (dark ball) than the face's own median -- a lit ball often shows
    only its top cap that way, its lower half is in its own shade -- then the ball's silhouette by an edge fit from
    each seed. The left / right circles that sit on the same row with a disparity close to the paddle's are the
    ball. Much more selective than a full-frame search. Returns Found or None."""
    r_exp = cam.fx * ball_radius / max(z_paddle, 0.2)
    d_pad = cam.fx * cam.baseline / max(z_paddle, 0.2)
    cands = []
    for img, ell in ((L, ellL), (R, ellR)):
        (cx, cy), (w, h), ang = ell
        m = np.zeros(img.shape, np.uint8)
        cv2.ellipse(m, ((cx, cy - 0.6 * r_exp), (w + 1.2 * r_exp, h + 2.4 * r_exp), ang), 255, -1)
        face = np.zeros(img.shape, np.uint8)
        cv2.ellipse(face, ((cx, cy), (0.8 * w, 0.8 * h), ang), 255, -1)
        ys, xs = np.nonzero(m)
        if len(xs) < 50:
            return None
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        roi, mr, fr = img[y0:y1, x0:x1], m[y0:y1, x0:x1], face[y0:y1, x0:x1]
        med = float(np.median(roi[fr > 0])) if fr.any() else float(np.median(roi[mr > 0]))
        thr = max(min_diff, 0.2 * med)
        sel = (roi > med + thr) if polarity == "bright" else (roi < med - thr)
        sel = (sel & (mr > 0)).astype(np.uint8)
        sel = cv2.morphologyEx(sel, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(sel)
        out = []
        for k in range(1, n):
            area = st[k, cv2.CC_STAT_AREA]
            r_eq = np.sqrt(area / np.pi)
            if not (0.25 * r_exp <= r_eq <= 1.5 * r_exp) or max(st[k, 2], st[k, 3]) > 3.2 * r_exp:
                continue
            shift = 0.4 * r_exp if polarity == "bright" else -0.4 * r_exp  # toward the shaded half
            for su, sv in ((cen[k][0], cen[k][1]), (cen[k][0], cen[k][1] + shift)):
                fit = _circle_from_rays(roi, su, sv, r_exp, polarity)
                if fit is None or not (0.7 * r_exp <= fit[2] <= 1.3 * r_exp):
                    continue
                u, v = fit[0] + x0, fit[1] + y0
                if all(np.hypot(u - o.u, v - o.v) > 2.0 for o in out):
                    out.append(Detection(u, v, fit[2], 1.0, float(area)))
        if not out:
            return None
        cands.append(out)
    best, best_e = None, 1e9
    for dl in cands[0]:
        for dr in cands[1]:
            dv, disp = abs(dl.v - dr.v), dl.u - dr.u
            if dv > 3.0 or not (d_pad - 3.0 < disp < d_pad + 10.0):  # the ball is a little closer than the face
                continue
            e_ = dv + 0.3 * abs(dl.radius_px - dr.radius_px)
            if e_ < best_e:
                best, best_e = (dl, dr), e_
    if best is None:
        return None
    dl, dr = best
    p = cam.triangulate(dl.u, dl.v, dr.u, dr.v)
    return None if p is None else Found(p, dl, dr, polarity, False)
