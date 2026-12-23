#!/usr/bin/env python3
"""Live ball position for the bounce controller: D435i infrared stereo 90 fps -> the ball in the ROBOT BASE frame
(extrinsic calibration logs/calib/cams_to_base.json) -> UDP to real/deploy_bounce.py --cams calib.

    python tools/ball_stream.py            # live, sends to 127.0.0.1:9870
    python tools/ball_stream.py --show     # + a window (left infrared, candidates)
    python tools/ball_stream.py --replay logs/camera/two_cam/20261206_213724
                                                                          # offline check on a recording

Candidate extraction follows the drop recordings (tools/two_camera_capture.py + tools/drop_analysis.py):
  1. each infrared image: pixels in the ball's grey-level window AND changed vs the EMPTY scene (no ball, arm at
     home) -> blobs of the ball's size and roundness = candidates
  2. every left x right candidate pair on the same image row -> 3D point (disparity) -> robot base frame
     In bounce mode, reject truncated balls and check both image radii against the stereo depth.
  3. exactly ONE such point inside the work volume above the paddle (+-20 cm around it, -5 ... +70 cm above the
     face) = the ball -> sent; none or several -> nothing is sent for that frame (never a guess)
The grey-level window and the ball's size come from the newest infrared recording (its step 2: ball resting on the
paddle), or --box. The empty scene is taken at start, and again whenever real/deploy_bounce.py asks for it
({"cmd": "learn_empty"} on UDP 9871, sent while the arm holds the home pose with an empty paddle).

Message (JSON, one per frame with a ball): {"t": exposure time (s, host clock), "ball_base": [x, y, z] (m),
"ray": unit vector camera -> ball (base frame; the stereo error is along it), "n": frame number}.
"""

from __future__ import annotations

import argparse
import csv
import json
import queue
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from drop_analysis import COLUMN_HALF, COLUMN_Z, column, in_column  # noqa: E402  (same work volume)

# lob rally (real/deploy_return.py): the corridor from the player to the paddle, robot base frame (m)
RETURN_BOX = ((0.25, 1.15), (-0.45, 0.65), (0.05, 1.30))  # player at 1.0-1.4 m: their hand / racket stays out
from two_camera_capture import GrayFinder, changed  # noqa: E402  (same ball rule)

CAL = ROOT / "logs" / "calib" / "cams_to_base.json"
DEPLOY = ("127.0.0.1", 9870)
CMD_PORT = 9871
WIN_NAME = "ball_stream (left infrared)"
DEFAULT_IR_EXPOSURE_US = 1400
DEFAULT_IR_GAIN = 80


def newest_box():
    """Grey-level window + ball radius from the newest infrared recording's step 2."""
    for d in sorted((ROOT / "logs" / "camera" / "two_cam").glob("2*"), reverse=True):
        f = d / "summary.json"
        if not f.exists():
            continue
        try:
            S = json.loads(f.read_text())
        except ValueError:
            continue
        box = ((S.get("ref") or {}).get("d435") or {}).get("box")
        if S.get("d435_mode") == "ir" and box and "g_lo" in box:
            return box, d.name
    return None, None


class IrBallLocator:
    """Candidates in both infrared images -> base-frame points inside the work volume."""

    def __init__(self, cal: dict, box: dict, fx: float, fy: float, cx: float, cy: float, B: float, shape=(480, 848),
                 volume: str = "bounce"):
        ir = cal["d435"]["ir1"]
        self.R_cal, self.t_cal = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
        self.fx, self.fy, self.cx, self.cy, self.B = fx, fy, cx, cy, B
        self.shape = shape
        self.fin = GrayFinder(box["g_lo"], box["g_hi"], r_ref=box.get("r_ref"))
        self.margin = 2.5 * (box.get("r_ref") or 20.0)
        self.c0 = column(cal)
        self.ball_radius = cal.get("ball_radius_m", 0.020)
        self.volume = volume  # "bounce": +-20 cm around the paddle; "return": RETURN_BOX
        self.empty = (None, None)
        self.set_pose(self.R_cal, self.t_cal)

    def inside(self, p) -> bool:
        if self.volume == "return":
            return all(lo < x < hi for x, (lo, hi) in zip(p, RETURN_BOX))
        return in_column(p, self.c0)

    def _corners(self):
        if self.volume == "return":
            return [np.array([x, y, z]) for x in RETURN_BOX[0] for y in RETURN_BOX[1] for z in RETURN_BOX[2]]
        return [self.c0 + np.array([sx * COLUMN_HALF, sy * COLUMN_HALF, z])
                for sx in (-1, 1) for sy in (-1, 1) for z in COLUMN_Z]

    def set_pose(self, R, t):
        """Camera pose (base -> left infrared) + the regions of interest that follow from it; swapped in one go
        (the live loop may be reading it)."""
        R, t = np.asarray(R, float), np.asarray(t, float)
        H, W = self.shape
        uvL, uvR = [], []
        for p in self._corners():  # the work volume projected into each image (+ a ball radius of margin)
            pc = R @ p + t
            if pc[2] < 0.05:  # behind / beside the camera: clip to a near plane
                pc = pc * (0.05 / max(pc[2], 1e-6)) if pc[2] > 0 else np.array([np.sign(pc[0]) * 10, pc[1], 0.05])
            u, v = self.fx * pc[0] / pc[2] + self.cx, self.fy * pc[1] / pc[2] + self.cy
            uvL.append((u, v))
            uvR.append((u - self.fx * self.B / pc[2], v))
        m = self.margin

        def roi(uv):
            uv = np.array(uv)
            x0, y0 = int(max(0, uv[:, 0].min() - m)), int(max(0, uv[:, 1].min() - m))
            x1, y1 = int(min(W, uv[:, 0].max() + m)), int(min(H, uv[:, 1].max() + m))
            return x0, y0, x1, y1

        self.pose = (R, t, -R.T @ t, roi(uvL), roi(uvR))

    def pose_change_mm(self, R, t):
        """How far a point 15 cm above the paddle moves (camera coordinates) between the current pose and (R, t)."""
        Rc, tc = self.pose[0], self.pose[1]
        p = self.c0 + np.array([0.0, 0.0, 0.15])
        return float(1000 * np.linalg.norm((Rc @ p + tc) - (R @ p + t)))

    def set_empty(self, L, R):
        self.empty = (L.copy(), R.copy())

    def _cands(self, img, empty, roi, tight: bool = False, open_k: int = 3):
        return [(u, v, rs) for u, v, rs, _ in self._cands_scored(img, empty, roi, tight=tight, open_k=open_k)]

    def _cands_scored(self, img, empty, roi, tight: bool = False, open_k: int = 3):
        """Return (u, v, r_short, fill) using the ellipse center (less biased by side bridges than minEnclosingCircle)."""
        x0, y0, x1, y1 = roi
        crop = img[y0:y1, x0:x1]
        if tight:
            m = cv2.inRange(crop, self.fin.g_lo, self.fin.g_hi)
            if empty is not None:
                m &= ((cv2.absdiff(crop, empty[y0:y1, x0:x1]) > 15).astype(np.uint8) * 255)
            if open_k > 3:
                # Snap thin arm/shelf/paddle bridges off a round ball before fitting contours.
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern)
            else:
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        else:
            m = self.fin.mask(crop)
            if empty is not None:
                m &= changed(crop, empty[y0:y1, x0:x1])
        if self.fin.r_ref:
            rs_lo, rs_hi, r_hi = 0.5 * self.fin.r_ref, 1.7 * self.fin.r_ref, 3.0 * self.fin.r_ref
        else:
            rs_lo, rs_hi, r_hi = self.fin.r_range[0], self.fin.r_range[1], 2.5 * self.fin.r_range[1]
        a_min = max(12.0, 0.3 * np.pi * rs_lo ** 2)
        out = []
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(c)
            if area < a_min or len(c) < 5:
                continue
            (_, _), r = cv2.minEnclosingCircle(c)
            (eu, ev), (a1, a2), _ = cv2.fitEllipse(c)
            r_s = 0.5 * min(a1, a2)
            fill = area / max(1.0, np.pi * r * r)
            if not (rs_lo <= r_s <= rs_hi and r <= r_hi and fill >= 0.4):
                continue
            out.append((float(eu + x0), float(ev + y0), float(r_s), float(fill)))
        return out

    def _match_pairs_scored(self, cl, cr, Rc, tc):
        """Return scored (score, pb, uL, vL, rL, fL, r_err, dv) tuples inside the work volume."""
        pts = []
        self.size_rejected = self.edge_rejected = 0
        h, w = self.shape
        for uL, vL, rs, fL in cl:
            for uR, vR, rs_right, fR in cr:
                disp = uL - uR
                dv = abs(vL - vR)
                if dv < 4 and 2.0 < disp < 150:
                    Z = self.fx * self.B / disp
                    pc = np.array([(uL - self.cx) * Z / self.fx, (vL - self.cy) * Z / self.fy, Z])
                    pb = Rc.T @ (pc - tc)
                    if self.inside(pb):
                        r_err = 0.0
                        if self.volume == "bounce":
                            # The short ellipse axis is less sensitive to motion blur.
                            # Disparity predicts the image radius independently of segmentation.
                            expected = self.fx * self.ball_radius / Z
                            small, large = sorted((rs, rs_right))
                            if small < 0.65 * expected or large > 1.35 * expected or small < 0.75 * large:
                                self.size_rejected += 1
                                continue
                            if min(uL, w - uL, uR, w - uR, vL, h - vL, vR, h - vR) < expected:
                                self.edge_rejected += 1
                                continue
                            r_err = max(abs(rs - expected) / expected, abs(rs_right - expected) / expected)
                            sc = abs(rs - expected) / expected + abs(rs_right - expected) / expected + 0.08 * dv - 0.15 * (fL + fR)
                        else:
                            sc = dv - 0.15 * (fL + fR)
                        pts.append((float(sc), pb, uL, vL, rs, fL, float(r_err), float(dv)))
        return pts

    def _epipolar_ncc(self, L, R, eR, uL, vL, rL, Rc, tc, min_ncc: float = 0.75):
        """1D epipolar normalized cross-correlation with sub-pixel parabolic peak.

        Recovers right-camera balls split by same-brightness background stripes (and refines
        disparity when an edge bridge shifts the right blob centroid away from true depth).
        """
        if eR is None:
            return None
        H, W = R.shape
        rad = int(round(max(10, min(28, rL))))
        x0, x1 = int(round(uL)) - rad, int(round(uL)) + rad + 1
        y0, y1 = int(round(vL)) - rad, int(round(vL)) + rad + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            return None
        tpl = L[y0:y1, x0:x1]
        sx0, sx1 = max(0, x0 - 120), min(W, x1 - 18)
        sy0, sy1 = max(0, y0 - 4), min(H, y1 + 4)
        if sx1 - sx0 < tpl.shape[1] or sy1 - sy0 < tpl.shape[0]:
            return None
        res = cv2.matchTemplate(R[sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, (mx, my) = cv2.minMaxLoc(res)
        if max_val < min_ncc:
            return None
        dx = 0.0
        if 0 < mx < res.shape[1] - 1:
            a, b, c = float(res[my, mx - 1]), float(res[my, mx]), float(res[my, mx + 1])
            denom = a - 2.0 * b + c
            if abs(denom) > 1e-6:
                dx = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
        uR = sx0 + mx + dx + (uL - (x0 + rad)) + rad
        vR = sy0 + my + (vL - (y0 + rad)) + rad
        disp = uL - uR
        if not (2.0 < disp < 150 and abs(vL - vR) < 4):
            return None
        Z = self.fx * self.B / disp
        pc = np.array([(uL - self.cx) * Z / self.fx, (vL - self.cy) * Z / self.fy, Z])
        pb = Rc.T @ (pc - tc)
        if not self.inside(pb):
            return None
        exp = self.fx * self.ball_radius / Z
        if not (0.72 * exp <= rL <= 1.28 * exp):
            return None
        rx0, rx1 = int(round(uR)) - rad, int(round(uR)) + rad + 1
        ry0, ry1 = int(round(vR)) - rad, int(round(vR)) + rad + 1
        if rx0 < 0 or ry0 < 0 or rx1 > W or ry1 > H:
            return None
        patch_diff = cv2.absdiff(R[ry0:ry1, rx0:rx1], eR[ry0:ry1, rx0:rx1])
        if float(np.mean(patch_diff)) < 6.0 or float(np.mean(patch_diff > 10)) < 0.25:
            return None
        return (pb, uL, vL, rL)

    def _match_pairs(self, cl, cr, Rc, tc):
        pts = []
        self.size_rejected = self.edge_rejected = 0
        for uL, vL, rs in cl:
            for uR, vR, rs_right in cr:
                disp = uL - uR
                if abs(vL - vR) < 4 and 2.0 < disp < 150:
                    Z = self.fx * self.B / disp
                    pc = np.array([(uL - self.cx) * Z / self.fx, (vL - self.cy) * Z / self.fy, Z])
                    pb = Rc.T @ (pc - tc)
                    if self.inside(pb):
                        if self.volume == "bounce":
                            expected = self.fx * self.ball_radius / Z
                            small, large = sorted((rs, rs_right))
                            if small < 0.65 * expected or large > 1.35 * expected or small < 0.75 * large:
                                self.size_rejected += 1
                                continue
                            h, w = self.shape
                            if min(uL, w - uL, uR, w - uR, vL, h - vL, vR, h - vR) < expected:
                                self.edge_rejected += 1
                                continue
                        pts.append((pb, uL, vL, rs))
        return pts

    def locate(self, L, R):
        """-> (list of (p_base, uL, vL, rs) inside the work volume, n_left, n_right)."""
        self.frame_pose, self.frame_empty = self.pose, self.empty
        Rc, tc, _, roiL, roiR = self.frame_pose
        eL, eR = self.frame_empty
        if self.volume == "bounce":
            # 1) Tight diff avoids dilating nearby arm/paddle/cable edges into the ball mask.
            # 2) Disk opening snaps thin robot/shelf bridges off the ball. Compare against tight_3
            #    using radius/epipolar/roundness consistency when tight_3 isn't already crisp.
            cl3 = self._cands_scored(L, eL, roiL, tight=True, open_k=3)
            cr3 = self._cands_scored(R, eR, roiR, tight=True, open_k=3) if cl3 else []
            m3 = self._match_pairs_scored(cl3, cr3, Rc, tc)
            if len(m3) == 1 and m3[0][6] < 0.08 and m3[0][7] < 1.0:
                b = m3[0]
                return [(b[1], b[2], b[3], b[4])], len(cl3), len(cr3)
            cl11 = self._cands_scored(L, eL, roiL, tight=True, open_k=11)
            cr11 = self._cands_scored(R, eR, roiR, tight=True, open_k=11) if cl11 else []
            m11 = self._match_pairs_scored(cl11, cr11, Rc, tc)
            best = None
            nl, nr = len(cl3), len(cr3)
            if len(m3) == 1 and len(m11) == 1:
                if m11[0][0] < m3[0][0]:
                    best, nl, nr = m11[0], len(cl11), len(cr11)
                else:
                    best = m3[0]
            elif len(m3) == 1:
                best = m3[0]
            elif len(m11) == 1:
                best, nl, nr = m11[0], len(cl11), len(cr11)
            else:
                # 3) Legacy dilated diff catches low-contrast open-air frames.
                cl_b = self._cands_scored(L, eL, roiL, tight=False)
                cr_b = self._cands_scored(R, eR, roiR, tight=False)
                mb = self._match_pairs_scored(cl_b, cr_b, Rc, tc)
                nl, nr = len(cl_b), len(cr_b)
                if len(mb) == 1:
                    best = mb[0]
                elif len(mb) > 1:
                    return [(b[1], b[2], b[3], b[4]) for b in mb], nl, nr
            if best is not None:
                # Verify/refine disparity via sub-pixel epipolar NCC when blob radius disagrees with depth.
                if best[6] > 0.10 or best[7] > 1.5:
                    em = self._epipolar_ncc(L, R, eR, best[2], best[3], best[4], Rc, tc, min_ncc=0.80)
                    if em is not None:
                        return [em], nl, nr
                return [(best[1], best[2], best[3], best[4])], nl, nr
            # 4) Epipolar NCC rescue when background stripe splits the ball in the right IR image.
            cands_l = cl3 or cl11 or self._cands_scored(L, eL, roiL, tight=False)
            found = []
            for uL, vL, rL, fL in cands_l:
                if fL < 0.55:
                    continue
                em = self._epipolar_ncc(L, R, eR, uL, vL, rL, Rc, tc, min_ncc=0.75)
                if em is not None:
                    found.append(em)
            if len(found) == 1:
                return found, len(cands_l), 1
            return [], nl, nr
        cl = self._cands(L, eL, roiL)
        cr = self._cands(R, eR, roiR) if cl else []
        pts = self._match_pairs(cl, cr, Rc, tc)
        return pts, len(cl), len(cr)

    def message(self, t, p, n):
        ray = p - self.pose[2]
        return {"t": float(t), "ball_base": [round(float(x), 5) for x in p],
                "ray": [round(float(x), 4) for x in ray / np.linalg.norm(ray)], "n": int(n)}


# ----------------------------------------------------------------------------------------------------------------
def replay(d: Path, cal: dict, box: dict) -> None:
    """Offline: the saved frame pairs of a recording through the live code, compared with the analysis."""
    S = json.loads((d / "summary.json").read_text())
    Ki = S["d435_intrinsics"]
    loc = IrBallLocator(cal, box, Ki["fx"], Ki["fy"], Ki["ppx"], Ki["ppy"], S["baseline_m"])
    eL, eR = cv2.imread(str(d / "d435_empty.jpg"), 0), cv2.imread(str(d / "d435R_empty.jpg"), 0)
    loc.set_empty(eL, eR)
    fL = {int(f.name.split("_")[0]): f for f in (d / "d435").glob("*.jpg")}
    fR = {int(f.name.split("_")[0]): f for f in (d / "d435R").glob("*.jpg")}
    both = sorted(set(fL) & set(fR))
    from drop_analysis import stereo_points_gated

    tl = np.array(S["d435"]["t"], float)
    ref = {int(np.argmin(np.abs(tl - x[0]))): x[1] for x in stereo_points_gated(S, cal)}  # by frame index
    n1 = namb = n0 = agree = 0
    err, ms = [], []
    for i in both:
        L, R = cv2.imread(str(fL[i]), 0), cv2.imread(str(fR[i]), 0)
        t0 = time.perf_counter()
        pts, _, _ = loc.locate(L, R)
        ms.append(1000 * (time.perf_counter() - t0))
        r = ref.get(i)
        if len(pts) == 1:
            n1 += 1
            if r is not None:
                agree += 1
                err.append(np.linalg.norm(pts[0][0] - r))
        elif pts:
            namb += 1
        else:
            n0 += 1
    print(f"{d.name}: {len(both)} saved frame pairs (JPEG): exactly one ball {n1}, several {namb}, none {n0}; "
          f"the analysis had a ball in {sum(i in ref for i in both)} of them")
    if err:
        print(f"  same frames: {agree}; live vs analysis 3D difference median {1000 * np.median(err):.1f} mm, "
              f"90 % {1000 * np.percentile(err, 90):.1f} mm (JPEG vs raw frames)")
    print(f"  processing per frame pair: median {np.median(ms):.1f} ms, 95 % {np.percentile(ms, 95):.1f} ms "
          f"(budget 11.1 ms at 90 fps); ROI left {loc.pose[3]}, right {loc.pose[4]}")


# ----------------------------------------------------------------------------------------------------------------
class StereoRecorder:
    """Keep the lead-in and gaps around ball detections, without blocking the camera on disk I/O."""

    def __init__(self, path, cal, box, loc):
        self.path = path
        path.mkdir()
        metadata = dict(cal=cal, box=box, intrinsics=[loc.fx, loc.fy, loc.cx, loc.cy, loc.B])
        (path / "stereo.json").write_text(json.dumps(metadata))
        self.pending = queue.Queue(maxsize=128)
        self.history = deque(maxlen=45)
        self.until = -np.inf
        self.dropped = self.saved = 0
        self.error = None
        self.worker = threading.Thread(target=self._write, daemon=True)
        self.worker.start()

    def capture(self, t, n, L, R, pose, empty, detected, waiting=False):
        # grab() already owns both arrays. Retain ~0.5 s before and 1 s after detections.
        self.history.append((t, n, L, R, pose, empty))
        if detected:
            self.until = t + 1.0
        # Sample the idle scene too, so a completely missed stationary ball can be investigated.
        if t <= self.until:
            while self.history:
                self._enqueue(self.history.popleft())
        elif waiting and n % 15 == 0:
            self._enqueue(self.history.pop())

    def _enqueue(self, item):
        try:
            self.pending.put_nowait(item)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        previous = None
        while True:
            item = self.pending.get()
            if item is None:
                return
            if self.error:
                self.dropped += 1
                continue
            t, n, L, R, pose, empty = item
            try:
                if empty is not previous:
                    background = n
                    np.savez(self.path / f"empty_{n}.npz", left=empty[0], right=empty[1])
                    previous = empty
                np.savez(self.path / f"pair_{n:010d}.npz", t=t, n=n, left=L, right=R,
                         rotation=pose[0], translation=pose[1], background=background)
                self.saved += 1
            except OSError as exc:
                self.error = exc
                self.dropped += 1
                print(f"双目录制失败，停止写盘：{exc}", flush=True)

    def close(self):
        self.pending.put(None)
        self.worker.join()
        print(f"双目录制 {self.path}，保存 {self.saved} 帧对，写盘遗漏 {self.dropped} 对")


def replay_stereo(path):
    metadata = json.loads((path / "stereo.json").read_text())
    loc = IrBallLocator(metadata["cal"], metadata["box"], *metadata["intrinsics"])
    previous = None
    count = single = 0
    with (path / "replay.csv").open("w", newline="") as output:
        rows = csv.writer(output)
        rows.writerow(["t", "n", "left", "right", "size_rejected", "edge_rejected", "valid_pairs", "x", "y", "z"])
        for filename in sorted(path.glob("pair_*.npz")):
            with np.load(filename) as pair:
                background = int(pair["background"])
                if background != previous:
                    with np.load(path / f"empty_{background}.npz") as empty:
                        loc.set_empty(empty["left"], empty["right"])
                    previous = background
                loc.set_pose(pair["rotation"], pair["translation"])
                pts, nl, nr = loc.locate(pair["left"], pair["right"])
                point = pts[0][0] if len(pts) == 1 else ("", "", "")
                rows.writerow([float(pair["t"]), int(pair["n"]), nl, nr, loc.size_rejected,
                               loc.edge_rejected, len(pts), *point])
                count += 1
                single += len(pts) == 1
    print(f"{path}: {single}/{count} 帧对得到唯一三维坐标，结果见 replay.csv")


class IrPair:
    """Both D435i infrared cameras, 848x480 @ 90, laser off, fixed exposure / gain (same as the recordings)."""

    def __init__(self, exposure: int, gain: int):
        import pyrealsense2 as rs

        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 90)
        cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 90)
        prof = self.pipe.start(cfg)
        s = prof.get_device().first_depth_sensor()
        s.set_option(rs.option.emitter_enabled, 0)
        s.set_option(rs.option.enable_auto_exposure, 0)
        s.set_option(rs.option.exposure, exposure)
        s.set_option(rs.option.gain, gain)
        vp = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        vp2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        self.K = vp.get_intrinsics()
        self.B = float(abs(vp.get_extrinsics_to(vp2).translation[0]))
        for _ in range(20):
            self.pipe.wait_for_frames(2000)

    def grab(self):
        fs = self.pipe.wait_for_frames(2000)
        fl, fr = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
        self.domain = str(fl.get_frame_timestamp_domain())
        return (fl.get_timestamp() / 1000.0, fl.get_frame_number(), np.asanyarray(fl.get_data()).copy(),
                np.asanyarray(fr.get_data()).copy())

    def close(self):
        try:
            self.pipe.stop()
        except RuntimeError:
            pass  # pipeline may already be stopped after USB disconnect


def drop_prompt(status: dict, now: float) -> tuple[str, bool]:
    """Use the controller's local monotonic timestamp so delayed UDP cannot reopen a drop window."""
    if status.get("phase") == "parking":
        return "PARKING / STOPPED - NO DROP", False
    if status.get("phase") == "rest_ready" and 0 <= now - status["sent"] <= 0.35:
        return f"REMOTE FEED ONLY - AUTO START    {status['ep']} / {status['total']}", True
    if status.get("phase") == "ready" and 0 <= now - status["sent"] <= 0.35:
        return f"DROP ONE BALL    {status['ep']} / {status['total']}", True
    return "WAIT - NO DROP", False


class FeedBanner:
    """Large, always-on-top cue, independent of the position of the IR preview."""

    def __init__(self):
        import tkinter as tk

        self.window = tk.Tk()
        self.window.title("LiteArm 放球提示")
        self.window.attributes("-topmost", True)
        self.window.protocol("WM_DELETE_WINDOW", self.window.bell)
        self.label = tk.Label(self.window, font=("Noto Sans CJK SC", 28, "bold"), fg="white")
        self.label.pack(fill="both", expand=True)
        width = min(1100, self.window.winfo_screenwidth() - 40)
        x = (self.window.winfo_screenwidth() - width) // 2
        self.window.geometry(f"{width}x150+{x}+65")
        self.previous = None
        self.show({}, False)

    def show(self, status, ready, test=False):
        if test:
            text = "显示测试    请勿放球    机械臂未启动"
        elif ready:
            action = "仅用装置轻放一球，静止后自动触发" if status["phase"] == "rest_ready" else "仅落一球"
            text = f"{status['ep']} / {status['total']}    {action}\n请勿伸手"
        else:
            text = "禁止放球    保持距离"
        if (text, ready) != self.previous:
            self.label.configure(text=text, bg="#00753d" if ready else "#ae2020")
            self.window.deiconify()
            self.window.lift()
            color = "绿" if ready else "红"
            print(f"\n{time.strftime('%H:%M:%S')} 提示窗 {color} {text}", flush=True)
            self.previous = text, ready
        self.window.update()

    def close(self):
        self.window.destroy()


def _find_x11_window(win, title: str):
    try:
        if win.get_wm_name() == title:
            return win
    except Exception:
        pass
    for child in win.query_tree().children:
        found = _find_x11_window(child, title)
        if found is not None:
            return found
    return None


def pin_window_topmost(title: str, width: int, y: int = 40) -> bool:
    """Keep the OpenCV window above others and centered near the top of the screen."""
    cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
    try:
        from Xlib import X, display, protocol

        d = display.Display()
        try:
            scr = d.screen()
            cv2.moveWindow(title, max(0, (scr.width_in_pixels - width) // 2), y)
            win = _find_x11_window(scr.root, title)
            if win is None:
                return False
            ev = protocol.event.ClientMessage(
                window=win,
                client_type=d.intern_atom("_NET_WM_STATE"),
                data=(32, [1, d.intern_atom("_NET_WM_STATE_ABOVE"), 0, 1, 0]),
            )
            scr.root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
            d.sync()
            return True
        finally:
            d.close()
    except Exception:
        return True


def live(a, cal: dict, box: dict) -> None:
    cam = IrPair(a.exposure, a.gain)
    K = cam.K
    loc = IrBallLocator(cal, box, K.fx, K.fy, K.ppx, K.ppy, cam.B, volume=a.volume)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    from cam_motion import camera_motion, moved_pose

    ref_ir = cv2.imread(cal["ref_frames"]["ir"], 0) if cal.get("ref_frames", {}).get("ir") else None
    Kir = np.array([[K.fx, 0, K.ppx], [0, K.fy, K.ppy], [0, 0, 1.0]])

    def measure_motion(L, R):
        """-> (corrected pose or None, result dict). The D435i's motion since the calibration, from the background."""
        if ref_ir is None:
            return None, {"ok": False, "reason": "no calibration reference image"}
        r = camera_motion(Kir, cam.B, ref_ir, L, R)
        if not r["ok"]:
            return None, r
        return moved_pose(loc.R_cal, loc.t_cal, r["R"], r["t"]), r

    # empty scene: now, and again on {"cmd": "learn_empty"} from the deploy (arm at home, paddle empty)
    learn = {"on": False, "frames": [], "done": 0}
    status = {}
    lock = threading.Lock()

    def take_empty(frames):
        L = np.median(np.array([f[0] for f in frames]), axis=0).astype(np.uint8)
        R = np.median(np.array([f[1] for f in frames]), axis=0).astype(np.uint8)
        loc.set_empty(L, R)

    def cmd_rx():
        nonlocal status
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", CMD_PORT))
        while True:
            try:
                raw, peer = s.recvfrom(4096)
                m = json.loads(raw)
            except (ValueError, OSError):
                continue
            if not isinstance(m, dict):
                continue
            if m.get("cmd") == "bounce_phase":
                sent = m.get("sent")
                if (isinstance(sent, (float, int)) and status.get("sent", 0) < sent <= time.monotonic()
                        and isinstance(m.get("ep"), int) and isinstance(m.get("total"), int)):
                    status = m
                continue
            if m.get("cmd") == "learn_empty":
                with lock:
                    if m.get("on"):
                        learn["on"], learn["frames"] = True, []
                        learn["peer"] = peer
                    else:
                        can_ack = learn["on"] and learn.get("peer") == peer and m.get("ack")
                        learn["on"] = False
                        if len(learn["frames"]) >= 5:
                            take_empty(learn["frames"])
                            learn["done"] += 1
                            if can_ack:
                                s.sendto(b"empty_ready", peer)
                            print(f"\n已重新拍无球画面（{len(learn['frames'])} 帧，机械臂在初始姿态）", flush=True)

    if not a.no_send:
        threading.Thread(target=cmd_rx, daemon=True).start()
    print("开始时请确认：拍子上没有球、手不在画面里（3 秒）……", flush=True)
    fr = []
    t_end = time.time() + 3.0
    while time.time() < t_end:
        _, _, L, R = cam.grab()
        fr.append((L, R))
    take_empty(fr[::3])
    # has the D435i moved since the calibration? (a bump turns and shifts it; measured from the background)
    pose, r = measure_motion(*loc.empty)
    if pose is None:
        print(f"！没能确认 D435i 和标定时是否一致（{r.get('reason')}）：按原标定运行。"
              "如果相机被大幅挪动过，要重新标定（real/calibrate_cams.py）")
    else:
        ch = loc.pose_change_mm(*pose)
        if ch < 1.5:
            print(f"D435i 和标定时一致（转 {r['deg']:.2f}°、移 {r['mm']:.1f} mm，{r['inliers']}/{r['tiles']} 块背景吻合）")
        else:
            loc.set_pose(*pose)
            print(f"D435i 和标定时相比转了 {r['deg']:.2f}°、移了 {r['mm']:.1f} mm（{r['inliers']}/{r['tiles']} 块背景吻合）："
                  f"已自动修正（拍子上方的球位置变化 {ch:.0f} mm）")
        if r["deg"] > 5.0 or r["mm"] > 60:
            print("！相机动得很多：修正可能不准，建议重新标定（real/calibrate_cams.py）")

    # every 5 s in the background: the same check on the newest frames; a new pose is taken only when two checks in a
    # row agree (a hand or the arm in front of the background must not move the calibration)
    latest = {"pair": None}
    watch = {"pending": None, "fails": 0}

    def watcher():
        while True:
            time.sleep(5.0)
            pair = latest["pair"]
            if pair is None:
                continue
            pose, r = measure_motion(*pair)
            if pose is None:
                watch["fails"] += 1
                if watch["fails"] == 3:
                    print(f"\n！连续 3 次没能确认 D435i 的位置（{r.get('reason')}）：画面被挡住了？", flush=True)
                continue
            watch["fails"] = 0
            ch = loc.pose_change_mm(*pose)
            if ch < 3.0:
                watch["pending"] = None
                continue
            prev = watch["pending"]
            if prev is not None and float(1000 * np.linalg.norm((prev[0] @ loc.c0 + prev[1]) - (pose[0] @ loc.c0 + pose[1]))) < 2.0:
                loc.set_pose(*pose)
                watch["pending"] = None
                print(f"\n！D435i 被碰了：转 {r['deg']:.2f}°、移 {r['mm']:.1f} mm（相对标定），已自动修正（球位置变化 {ch:.0f} mm）。"
                      "无球画面已过时：下次启动部署程序时会重拍", flush=True)
            else:
                watch["pending"] = pose

    threading.Thread(target=watcher, daemon=True).start()
    print(f"无球画面已拍。认球规则：亮度 {box['g_lo']}–{box['g_hi']}、球半径约 {box.get('r_ref', 0):.1f} px（来自 {a.box_src}）；"
          + (f"工作空间（回球）：x {RETURN_BOX[0]}、y {RETURN_BOX[1]}、z {RETURN_BOX[2]} m（从人到拍子的通道）"
             if a.volume == "return" else
             f"工作空间：拍子中心 {np.round(loc.c0, 3)} 周围 ±{100 * COLUMN_HALF:.0f} cm、拍面上方 "
             f"{100 * COLUMN_Z[0]:.0f}…{100 * COLUMN_Z[1]:.0f} cm")
          + ("\n仅检测，不发送 UDP。 " if a.no_send else f"\n发送到 {DEPLOY[0]}:{DEPLOY[1]}。")
          + "Ctrl+C 结束。", flush=True)

    if "global" not in getattr(cam, "domain", "global").lower():
        print(f"！D435i 时间戳不是主机时钟（{cam.domain}）：部署程序会把所有测量当成过期的")
    n = n1 = namb = 0
    ms, lat = deque(maxlen=200), deque(maxlen=200)
    last_print = time.time()
    last_fn = None
    gaps = 0
    show_every = 9
    frame_file = None
    recorder = None
    topmost_applied = False
    topmost_tries = 0
    try:
        if getattr(a, "cue", False):
            print("提示：已取消独立的 LiteArm 放球提示弹窗，状态直接显示在置顶的 ball_stream 窗口底部。", flush=True)
        if a.show:
            cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
        if a.volume == "bounce":
            path = ROOT / "logs" / "camera" / time.strftime("bounce_frames_%Y%m%d_%H%M%S.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            frame_file = path.open("w", newline="")
            frames = csv.writer(frame_file)
            frames.writerow(["t", "n", "left", "right", "size_rejected", "edge_rejected",
                             "valid_pairs", "u", "v", "radius", "latency_ms", "dropped_total"])
            print(f"双目检测记录 {path}", flush=True)
            if getattr(a, "record_stereo", False):
                recorder = StereoRecorder(path.with_suffix(""), cal, box, loc)
        while True:
            t, fn, L, R = cam.grab()
            if last_fn is not None and fn > last_fn + 1:
                gaps += fn - last_fn - 1
            last_fn = fn
            latest["pair"] = (L, R)
            with lock:
                if learn["on"] and len(learn["frames"]) < 60:
                    learn["frames"].append((L, R))
            t0 = time.perf_counter()
            pts, nl, nr = loc.locate(L, R)
            ms.append(1000 * (time.perf_counter() - t0))
            n += 1
            if len(pts) == 1:
                n1 += 1
                if not a.no_send:
                    out.sendto(json.dumps(loc.message(t, pts[0][0], fn)).encode(), DEPLOY)
            elif pts:
                namb += 1
                if not a.no_send and a.volume == "bounce" and len(pts) <= 6:
                    cands = [loc.message(t, p[0], fn) for p in pts]
                    msg = {"t": float(t), "n": int(fn),
                           "cands": [{"ball_base": c["ball_base"], "ray": c["ray"]} for c in cands]}
                    out.sendto(json.dumps(msg).encode(), DEPLOY)
            lat.append(1000 * (time.time() - t))
            if recorder is not None:
                waiting = status.get("phase") == "rest_ready" and drop_prompt(status, time.monotonic())[1]
                recorder.capture(t, fn, L, R, loc.frame_pose, loc.frame_empty, bool(pts), waiting)
            if frame_file is not None:
                uv_radius = pts[0][1:] if len(pts) == 1 else ("", "", "")
                frames.writerow([f"{t:.6f}", fn, nl, nr, loc.size_rejected, loc.edge_rejected,
                                 len(pts), *uv_radius, round(lat[-1], 2), gaps])
            if a.show and n % show_every == 0:
                label, ready = drop_prompt(status, time.monotonic())
                img = cv2.cvtColor(L, cv2.COLOR_GRAY2BGR)
                x0, y0, x1, y1 = loc.pose[3]
                cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (80, 80, 80), 1)
                for p, u, v, rs in pts:
                    cv2.circle(img, (int(u), int(v)), int(max(3, rs)), (0, 255, 0) if len(pts) == 1 else (0, 0, 255), 2)
                txt = (f"ball {100 * (pts[0][0][2] - loc.c0[2]):.0f} cm above the face" if len(pts) == 1
                       else ("no ball" if not pts else f"{len(pts)} candidates: not used"))
                cv2.putText(img, txt, (10, 25), 0, 0.7, (0, 255, 255), 2)
                if a.volume == "bounce" and not a.no_send:
                    color = (25, 125, 30) if ready else (25, 25, 180)
                    cv2.rectangle(img, (0, img.shape[0] - 52), (img.shape[1], img.shape[0]), color, -1)
                    cv2.putText(img, label, (14, img.shape[0] - 15), 0, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(WIN_NAME, img)
                key = cv2.waitKey(1) & 0xFF
                if not topmost_applied and topmost_tries < 10:
                    # Qt5 ignores WND_PROP_TOPMOST on GNOME/Mutter; send EWMH _NET_WM_STATE_ABOVE after mapping.
                    topmost_applied = pin_window_topmost(WIN_NAME, img.shape[1], y=40)
                    topmost_tries += 1
                if key in (ord("q"), 27):
                    break
            if time.time() - last_print > 2.0:
                last_print = time.time()
                print(f"\r{n} 帧：恰好一个球 {100 * n1 / n:.0f}%、几个候选（不发） {100 * namb / n:.0f}%；"
                      f"处理 {np.median(ms):.1f} ms/帧（95% {np.percentile(ms, 95):.1f}）；"
                      f"曝光→处理完成 {np.median(lat):.0f} ms；相机丢帧 {gaps}   ",
                      end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if a.show:
            cv2.destroyAllWindows()
        if frame_file is not None:
            frame_file.close()
        out.close()
        cam.close()
        if recorder is not None:
            recorder.close()
        print(f"\n结束：{n} 帧，恰好一个球 {n1}，几个候选 {namb}，相机丢帧 {gaps}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", action="store_true", help="window: left infrared image with the candidates (10 Hz)")
    ap.add_argument("--cue", action="store_true",
                    help="deprecated (popup removed; status is shown on the topmost --show window)")
    ap.add_argument("--test-cue", action="store_true", help="preview the banner only, no devices or UDP")
    ap.add_argument("--no-send", action="store_true", help="camera check only, suppress ball UDP output")
    ap.add_argument("--box", type=Path, default=None,
                    help="JSON with g_lo, g_hi, r_ref (default: the newest infrared recording's step 2)")
    ap.add_argument("--exposure", type=int, default=DEFAULT_IR_EXPOSURE_US, help="us (same as the recordings)")
    ap.add_argument("--gain", type=int, default=DEFAULT_IR_GAIN)
    ap.add_argument("--replay", type=Path, default=None, help="offline check on a recording directory")
    ap.add_argument("--record-stereo", action="store_true", help="save lossless bounce IR pairs around detections")
    ap.add_argument("--volume", choices=["bounce", "return"], default="bounce",
                    help="return: the whole corridor from the player to the paddle (real/deploy_return.py)")
    a = ap.parse_args()
    if a.test_cue:
        banner = FeedBanner()
        for i in range(300):
            banner.show({}, 30 <= i < 260, test=True)
            time.sleep(0.1)
        banner.close()
        return
    if a.cue and (a.no_send or a.volume != "bounce"):
        ap.error("--cue requires live bounce streaming")
    if a.record_stereo and a.volume != "bounce":
        ap.error("--record-stereo requires --volume bounce")
    if a.replay is not None and (a.replay / "stereo.json").exists():
        replay_stereo(a.replay)
        return
    if not CAL.exists():
        raise SystemExit("没有外参标定 logs/calib/cams_to_base.json：先运行 real/calibrate_cams.py")
    cal = json.loads(CAL.read_text())
    if a.box is not None:
        box, a.box_src = json.loads(a.box.read_text()), a.box.name
    elif a.replay is not None:
        box, a.box_src = json.loads((a.replay / "summary.json").read_text())["ref"]["d435"]["box"], a.replay.name
    else:
        box, a.box_src = newest_box()
        if box is None:
            raise SystemExit("找不到红外录制的认球参数：先录一次（real/goto_pose.py --backend real --record 25），或给 --box")
    if a.replay is not None:
        replay(a.replay, cal, box)
        return
    live(a, cal, box)


if __name__ == "__main__":
    main()
