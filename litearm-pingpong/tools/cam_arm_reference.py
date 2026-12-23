#!/usr/bin/env python3
"""Camera placement referenced to the ROBOT and the TABLE (not to the room): from the current camera calibration
(logs/calib/cams_to_base.json) store, for the top camera and the D435i (left infrared),

  * where the arm must appear in the image: the outline of the arm's visual meshes, projected with the calibrated
    camera pose, at the ZERO pose (the folded arm as it sits when the program is not running: no motors needed) and
    at the first calibration pose (to check the projection against the calibration's reference image);
  * top camera only: the ArUco markers on the table as 3D points in the robot base frame (their corners seen at the
    calibration, cast onto the table plane z = 0). Later, seeing them is enough to get the top camera's full pose
    (turn AND shift) relative to the robot by PnP -- tools/cam_align.py uses this.

    python tools/cam_arm_reference.py
    -> logs/calib/cam_refs/<time>.json (+ <time>_top_check.png, <time>_d435_check.png: the outlines on the
       calibration's reference images)

Run it again after every new camera calibration (real/calibrate_cams.py): the reference follows the calibration.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "real"))
from rebot_lab import spec  # noqa: E402

CAL = ROOT / "logs" / "calib" / "cams_to_base.json"
OUT = ROOT / "logs" / "calib" / "cam_refs"
TABLE_Z = 0.0  # the markers lie on the table, the robot base stands on it


def arm_points(q_model):
    """World points of every visual mesh of the arm (+ paddle) at the model joint angles q_model, per geom."""
    import mujoco
    from mujoco_bounce_scene import build_model

    m = build_model(with_ball=False, urdf=spec.BOUNCE_URDF)
    d = mujoco.MjData(m)
    d.qpos[:6] = q_model
    mujoco.mj_kinematics(m, d)
    out = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 1:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
    return out


def outline(parts, R, t, K, D, W, H):
    """Projected silhouette of the arm: filled convex hull per part -> outer contours (pixel polylines)."""
    mask = np.zeros((H, W), np.uint8)
    rv, _ = cv2.Rodrigues(np.asarray(R, float))
    for P in parts:
        uv, _ = cv2.projectPoints(P.astype(np.float64), rv, np.asarray(t, float), K, D)
        hull = cv2.convexHull(uv.reshape(-1, 2).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(mask, hull, 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).tolist() for c in cs if cv2.contourArea(c) > 200]


def markers_3d(markers, K, D, R, t):
    """Marker corners (raw pixels of the top camera) cast onto the table plane: base-frame 3D corners."""
    R, t = np.asarray(R, float), np.asarray(t, float)
    C = -R.T @ t
    out = []
    for mk in markers:
        n = cv2.undistortPoints(np.array(mk["corners"], np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
        rays = (R.T @ np.c_[n, np.ones(len(n))].T).T
        s = (TABLE_Z - C[2]) / rays[:, 2]
        P = C + rays * s[:, None]
        side = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        out.append({"dict": mk["dict"], "id": mk["id"], "corners_3d": P.round(5).tolist(),
                    "side_mm": (1000 * side).round(1).tolist()})
    return out


def draw(img, contours, color, thick=2):
    from cam_align import dashed

    for c in contours:
        c = np.array(c, float)
        for a, b in zip(c, np.roll(c, -1, 0)):
            dashed(img, a, b, color, thick, dash=10, gap=6)
    return img


def main() -> None:
    cal = json.loads(CAL.read_text())
    d_cal = np.radians(np.array(cal["level_offset_deg"], float))  # the offset the calibration used
    lev = ROOT / "logs" / "bounce" / "camera_to_base.json"
    d_now = np.radians(np.array(json.loads(lev.read_text())["level_offset_deg"], float)) if lev.exists() else d_cal
    q0 = np.array(cal["points"][0]["q_meas"], float)
    poses = {"zero": np.zeros(6) + d_now, "calib0": q0 + d_cal}  # model angles = encoder angles + leveling offset
    parts = {k: arm_points(v) for k, v in poses.items()}
    ref = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "calibration": cal.get("when"),
           "poses_model_rad": {k: v.round(5).tolist() for k, v in poses.items()},
           "note": "outlines in pixels: top = UNDISTORTED image (cam_align shows it undistorted), d435 = left IR"}
    # ---- top camera (a calibration may have failed for it: then only the D435i)
    top = cal.get("top")
    if top is None:
        print("no top camera in this calibration: D435i only")
        top = None
    if top is not None:
        K, D = np.array(top["K"], float), np.array(top["dist"], float)
        W, H = int(top.get("width", 1280)), int(top.get("height", 720))
        R, t = top["R_cam_from_base"], top["t_cam_from_base"]
        ref["top"] = {"K": K.tolist(), "dist": D.tolist(), "R_cam_from_base": R, "t_cam_from_base": t, "W": W, "H": H,
                      "arm": {k: outline(p, R, t, K, np.zeros(5), W, H) for k, p in parts.items()},
                      "markers": markers_3d(cal.get("top_aruco_markers", []), K, D, R, t)}
    # ---- D435i left infrared
    ir = cal["d435"]["ir1"]
    Ki = np.array(ir["K"], float)
    ref["d435"] = {"K": Ki.tolist(), "R_cam_from_base": ir["R_cam_from_base"], "t_cam_from_base": ir["t_cam_from_base"],
                   "W": 848, "H": 480,
                   "arm": {k: outline(p, ir["R_cam_from_base"], ir["t_cam_from_base"], Ki, np.zeros(5), 848, 480)
                           for k, p in parts.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (OUT / f"{stamp}.json").write_text(json.dumps(ref, indent=1))
    print(f"saved {OUT / (stamp + '.json')}")
    for mk in ref.get("top", {}).get("markers", []):
        print(f"  table marker {mk['dict']} #{mk['id']}: corner-to-corner {mk['side_mm']} mm (a square: four equal sides)")
    # ---- checks on the calibration's reference images (the arm was at calib0 when they were taken)
    refs = cal.get("ref_frames") or {}
    if "top" in ref and refs.get("top") and Path(refs["top"]).exists():
        img = cv2.undistort(cv2.imread(refs["top"]), K, D)
        draw(img, ref["top"]["arm"]["calib0"], (255, 0, 255), 2)
        draw(img, ref["top"]["arm"]["zero"], (0, 200, 255), 2)
        rv, _ = cv2.Rodrigues(np.asarray(R, float))
        for mk in ref["top"]["markers"]:
            uv, _ = cv2.projectPoints(np.array(mk["corners_3d"]), rv, np.asarray(t, float), K, np.zeros(5))
            cv2.polylines(img, [uv.reshape(-1, 2).astype(np.int32)], True, (0, 255, 0), 2)
        cv2.imwrite(str(OUT / f"{stamp}_top_check.png"), img)
    if refs.get("ir") and Path(refs["ir"]).exists():
        img = cv2.cvtColor(cv2.equalizeHist(cv2.imread(refs["ir"], 0)), cv2.COLOR_GRAY2BGR)
        draw(img, ref["d435"]["arm"]["calib0"], (255, 0, 255), 2)
        draw(img, ref["d435"]["arm"]["zero"], (0, 200, 255), 2)
        cv2.imwrite(str(OUT / f"{stamp}_d435_check.png"), img)
    print(f"check images: {OUT}/{stamp}_top_check.png, {stamp}_d435_check.png (magenta = arm at the calibration pose, "
          "must lie on the arm in the image; orange = where the folded arm at zero will be; green = table markers)")


if __name__ == "__main__":
    main()
