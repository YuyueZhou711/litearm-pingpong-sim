#!/usr/bin/env python3
"""Has the D435i MOVED since its calibration, and by how much? Measured from the static background, so that a bump
of the camera (or its table) does not mean a new calibration.

A bump turns AND shifts the camera (recording 2026-12-06 21:24: the far wall moved 12.7 px, the near table 23 px ->
mostly a ~2.5 cm shift). Both are measured, with the infrared stereo pair:
  1. the image is cut into overlapping tiles; each tile's shift against the calibration's reference image (left
     infrared, saved by real/calibrate_cams.py) is measured by phase correlation (subpixel)
  2. at the tile's place in the CURRENT image, the left/right shift = disparity -> the tile's 3D point now
  3. 3D points now <-> pixels in the reference image -> PnP with RANSAC: the camera's motion (3 angles + 3 shifts).
     Tiles on things that moved (the arm in another pose, a hand, the ball) do not agree and are left out
  4. accepted only if >= 10 tiles and >= 40 % of them agree within 1.5 px; otherwise "unknown" (never a guess)
The corrected extrinsics (base -> camera now) follow from the calibrated ones: corrected_pose().

    python tools/cam_motion.py <left now.png> <right now.png>      # test
"""

from __future__ import annotations

import sys

import cv2
import numpy as np


def rodrigues(w):
    return cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0]


def project_flow(K, pts, w):
    """Pixel motion of image points pts (N, 2) when the scene's camera coordinates are rotated by Q = R(w)."""
    Ki = np.linalg.inv(K)
    b = (Ki @ np.c_[pts, np.ones(len(pts))].T).T
    q = (rodrigues(w) @ b.T).T
    uv = (K @ (q / q[:, 2:3]).T).T[:, :2]
    return uv - pts


def tile_shifts(ref, now, tiles=(6, 8), min_resp=0.08, mask=None):
    """[(u_centre, v_centre, du, dv, response)] of `now` against `ref` per tile (tiles masked out are skipped)."""
    a = ref.astype(np.float32) if ref.ndim == 2 else cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = now.astype(np.float32) if now.ndim == 2 else cv2.cvtColor(now, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = a.shape
    th, tw = H // tiles[0], W // tiles[1]
    win = cv2.createHanningWindow((2 * tw, 2 * th), cv2.CV_32F)
    out = []
    for i in range(tiles[0]):
        for j in range(tiles[1]):
            cu, cv_ = (j + 0.5) * tw, (i + 0.5) * th
            x0, y0 = int(cu - tw), int(cv_ - th)  # tiles overlap by half: each window is 2x the grid cell
            x0, y0 = min(max(0, x0), W - 2 * tw), min(max(0, y0), H - 2 * th)
            if mask is not None and mask[int(cv_), int(cu)] == 0:
                continue
            pa, pb = a[y0:y0 + 2 * th, x0:x0 + 2 * tw], b[y0:y0 + 2 * th, x0:x0 + 2 * tw]
            if pa.std() < 2.0:  # no texture: no information
                continue
            pa = cv2.GaussianBlur(pa - pa.mean(), (5, 5), 0)
            pb = cv2.GaussianBlur(pb - pb.mean(), (5, 5), 0)
            (du, dv), resp = cv2.phaseCorrelate(pa, pb, win)
            if resp >= min_resp:
                out.append((x0 + tw, y0 + th, du, dv, resp))
    return out


def fit_rotation(K, sh, thr=0.8, iters=300, rng=None):
    """RANSAC + Gauss-Newton: rotation vector w (rad) whose image flow matches the tile shifts.
    Returns (w, inlier mask, rms px) or (None, None, None)."""
    rng = rng or np.random.default_rng(0)
    if len(sh) < 6:
        return None, None, None
    S = np.array(sh, float)
    P, D = S[:, :2], S[:, 2:4]

    def solve(idx, w0=np.zeros(3)):
        w = w0.copy()
        for _ in range(8):
            f = project_flow(K, P[idx], w)
            r = (f - D[idx]).ravel()
            J = np.zeros((r.size, 3))
            for k in range(3):
                dw = np.zeros(3)
                dw[k] = 1e-5
                J[:, k] = ((project_flow(K, P[idx], w + dw) - D[idx]).ravel() - r) / 1e-5
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            w = w + step
            if np.abs(step).max() < 1e-7:
                break
        return w

    best = None
    for _ in range(iters):
        idx = rng.choice(len(S), 3, replace=False)
        w = solve(idx)
        err = np.linalg.norm(project_flow(K, P, w) - D, axis=1)
        inl = err < thr
        if best is None or inl.sum() > best[1].sum():
            best = (w, inl)
    w, inl = best
    if inl.sum() < 3:
        return None, None, None
    w = solve(np.nonzero(inl)[0], w)
    err = np.linalg.norm(project_flow(K, P, w) - D, axis=1)
    inl = err < thr
    return w, inl, float(np.sqrt(np.mean(err[inl] ** 2)))


def camera_rotation(K, ref, now, mask=None, min_inliers=10, min_frac=0.4):
    """-> dict(ok, w (rad), deg, inliers, tiles, rms_px, shift_px, reason)."""
    sh = tile_shifts(ref, now, mask=mask)
    w, inl, rms = fit_rotation(K, sh)
    res = {"ok": False, "w": None, "deg": None, "inliers": 0, "tiles": len(sh), "rms_px": rms, "shift_px": None,
           "reason": ""}
    if w is None:
        res["reason"] = f"too few textured tiles ({len(sh)})"
        return res
    n = int(inl.sum())
    res.update(w=w, deg=float(np.degrees(np.linalg.norm(w))), inliers=n,
               shift_px=float(np.median(np.linalg.norm(np.array(sh)[inl, 2:4], axis=1))))
    if n < min_inliers or n < min_frac * len(sh):
        res["reason"] = f"tiles disagree ({n} of {len(sh)} agree)"
        return res
    res["ok"] = True
    return res


def corrected_pose(R, t, w):
    """Extrinsics (base -> camera) after the camera turned by w (p_now = Q p_cal)."""
    Q = rodrigues(w)
    return Q @ np.asarray(R, float), Q @ np.asarray(t, float)


def tile_disparity(L, R, u, v, half=(106, 80)):
    """Left/right disparity (px) of the window centred at (u, v) in the current pair, or None."""
    hw, hh = half
    H, W = L.shape[:2]
    x0, y0 = int(round(u)) - hw, int(round(v)) - hh
    if x0 < 0 or y0 < 0 or x0 + 2 * hw > W or y0 + 2 * hh > H:
        return None
    a = L[y0:y0 + 2 * hh, x0:x0 + 2 * hw].astype(np.float32)
    b = R[y0:y0 + 2 * hh, x0:x0 + 2 * hw].astype(np.float32)
    if a.std() < 2.0:
        return None
    a = cv2.GaussianBlur(a - a.mean(), (5, 5), 0)
    b = cv2.GaussianBlur(b - b.mean(), (5, 5), 0)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((2 * hw, 2 * hh), cv2.CV_32F))
    if resp < 0.1 or abs(dy) > 1.0 or -dx < 2.0:  # rectified pair: same rows; right image content is to the left
        return None
    return float(-dx)


def camera_motion(K, B, ref_left, now_left, now_right, thr=1.5, min_inliers=10, min_frac=0.4):
    """Motion of the camera since the reference image. -> dict(ok, R, t (p_ref = R p_now + t), deg, mm, inliers,
    tiles, rms_px, reason)."""
    sh = tile_shifts(ref_left, now_left)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    obj, img = [], []
    for u, v, du, dv, _ in sh:
        uc, vc = u + du, v + dv  # where the tile's content is now
        disp = tile_disparity(now_left, now_right, uc, vc)
        if disp is None:
            continue
        Z = fx * B / disp
        obj.append(((uc - cx) * Z / fx, (vc - cy) * Z / fy, Z))
        img.append((u, v))
    res = {"ok": False, "R": None, "t": None, "deg": None, "mm": None, "inliers": 0, "tiles": len(obj), "rms_px": None,
           "reason": ""}
    if len(obj) < 6:
        res["reason"] = f"too few textured tiles with depth ({len(obj)})"
        return res
    obj, img = np.array(obj, float), np.array(img, float)
    ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, None, reprojectionError=thr, iterationsCount=500,
                                         flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inl is None or len(inl) < 4:
        res["reason"] = "PnP failed"
        return res
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rv, tv)
    proj = cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2)
    err = np.linalg.norm(proj - img, axis=1)
    inl = err < thr
    R = cv2.Rodrigues(rv)[0]
    res.update(R=R, t=tv.ravel(), deg=float(np.degrees(np.linalg.norm(rv))), mm=float(1000 * np.linalg.norm(tv)),
               inliers=int(inl.sum()), rms_px=float(np.sqrt(np.mean(err[inl] ** 2))) if inl.any() else None)
    if inl.sum() < min_inliers or inl.sum() < min_frac * len(obj):
        res["reason"] = f"tiles disagree ({int(inl.sum())} of {len(obj)} agree)"
        return res
    res["ok"] = True
    return res


def moved_pose(R_cal, t_cal, R, t):
    """Extrinsics (base -> camera NOW) from the calibrated ones and the motion (p_ref = R p_now + t)."""
    R_cal, t_cal = np.asarray(R_cal, float), np.asarray(t_cal, float)
    return R.T @ R_cal, R.T @ (t_cal - t)


if __name__ == "__main__":
    import json
    from pathlib import Path

    cal = json.loads((Path(__file__).resolve().parents[1] / "logs" / "calib" / "cams_to_base.json").read_text())
    ir = cal["d435"]["ir1"]
    r = camera_motion(np.array(ir["K"], float), ir["baseline_m"], cv2.imread(cal["ref_frames"]["ir"], 0),
                      cv2.imread(sys.argv[1], 0), cv2.imread(sys.argv[2], 0))
    print({k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()})
