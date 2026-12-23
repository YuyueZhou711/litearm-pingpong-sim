#!/usr/bin/env python3
"""Put the D435i at a NEW pose (default: the recommended lob-rally pose of tools/camera_placement.py) without a
reference image: the live left-infrared view with

  * pitch and roll from the D435i's own accelerometer, against the target pose's (portrait = roll +-90 deg)
  * dashed outlines of what the camera at the target pose must see: the arm at the BOUNCE pose (orange; hold it there
    with real/goto_pose.py --backend real --target bounce -- the folded arm at zero is out of this camera's view),
    the hit zone at 0.30-0.35 m above the table (blue), a few training lobs (grey) and a height ruler 0.8 m in front
    of the robot (0.5 / 1.0 / 1.5 m above the table)
  * the view turned so that up is up, and a warning when a lamp / window saturates the image

Turning and tilting come from the accelerometer, the left-right aim and the position from matching the arm outline.
The exact pose afterwards: real/calibrate_cams.py (docs/en/03_calibration.md, section 2).

    python tools/cam_place_guide.py --make   # the outlines (needs MuJoCo)
    python tools/cam_place_guide.py               # live guide (needs the D435i)
    ... --test logs/camera/latest_L.png --up 0 -1 0 --out guide.png               # offline check of one image

Keys: q quit | s save the current view + accelerometer to logs/calib/cam_place/.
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
TARGET_FILE = ROOT / "logs" / "calib" / "cam_place_target.json"
# tools/camera_placement.py. Portrait (camera turned 90 deg), tilted up ~10 deg: 84 % of the hit zone in view, lead
# 0.64 s (10 %: 0.37), sideways noise 13 mm. Landscape (portrait is hard to mount) needs more distance for the same
# view: 91 % of the hit zone, last 0.3 s 96 % in view, lead 0.66 s (10 %: 0.41), sideways noise 21 mm
POS = (0.50, -0.75, 0.55)
LOOK = (0.70, 0.05, 0.70)
POS_L = (0.45, -0.95, 0.50)
LOOK_L = (0.75, 0.05, 0.72)
# Normal shots instead of high lobs (flights 0.3-0.6 s, apex ~0.64 m, ~20 cm above the hand): the camera can stay
# ~0.75 m out in landscape, level: 90 % of the hit zone, whole flight in view, sideways noise 15 mm
POS_FLAT = (0.50, -0.75, 0.55)
LOOK_FLAT = (0.70, 0.05, 0.55)
FLIGHT_FLAT = (0.30, 0.60)
W, H = 848, 480
PITCH_TOL, ROLL_TOL = 2.0, 3.0  # deg


# ------------------------------------------------------------------------------------------------------------- make
def make(pos, look, pos_l=POS_FLAT, look_l=LOOK_FLAT, flight=FLIGHT_FLAT) -> None:
    sys.path.insert(0, str(ROOT / "source"))
    sys.path.insert(0, str(ROOT / "real"))
    import camera_placement as CP
    from cam_arm_reference import arm_points, outline

    cal = json.loads((ROOT / "logs" / "calib" / "cams_to_base.json").read_text())
    K = np.array(cal["d435"]["ir1"]["K"], float)
    from rebot_lab import spec

    lev = ROOT / "logs" / "bounce" / "camera_to_base.json"  # written by the paddle leveling; before it: no offset
    d = (np.radians(np.array(json.loads(lev.read_text())["level_offset_deg"], float)) if lev.exists()
         else np.zeros(spec.NUM_JOINTS))

    # model angles = encoder angles + leveling offset; the bounce pose is what goto_pose --target bounce holds
    parts = arm_points(np.asarray(spec.BOUNCE.DEFAULT_JOINT_POS, float) + d)
    pos, pos_l = np.asarray(pos, float), np.asarray(pos_l, float)
    Rp = CP.look_at(pos, look, portrait=True)
    Rl = CP.look_at(pos_l, look_l, portrait=False)
    flip = np.diag([-1.0, -1.0, 1.0])  # the same camera turned 180 deg about its axis
    variants = {"portrait_a": (Rp, pos, look), "portrait_b": (flip @ Rp, pos, look),
                "landscape": (Rl, pos_l, look_l), "landscape_flip": (flip @ Rl, pos_l, look_l)}
    import deploy_return as D

    rng = np.random.default_rng(7)
    flights = []
    while len(flights) < 10:  # the lobs drawn: the flight-time range the training will use
        s = D.make_shot_zone(rng, kinds=(0, 1), flight=flight)
        if not s["play"]:
            continue
        p_, v_ = s["p0"].copy(), s["v0"].copy()
        P_ = [p_.copy()]
        for _ in range(600):
            a_ = D._accel(v_, s["w"], s["k"], s["km"], s["g"])
            v1 = v_ + a_ * 0.002
            p_ = p_ + 0.5 * (v_ + v1) * 0.002
            v_ = v1
            P_.append(p_.copy())
            if p_[0] < 0.35 or p_[2] < 0.05:
                break
        flights.append((None, np.array(P_), None, s))
    ph = np.radians(np.linspace(-45, 45, 40))
    zone = np.r_[np.c_[0.40 * np.cos(ph), 0.40 * np.sin(ph)], np.c_[0.56 * np.cos(ph[::-1]), 0.56 * np.sin(ph[::-1])]]
    zone = np.c_[zone, np.full(len(zone), 0.325)]
    ruler = [(z, np.array([0.80, 0.05, z])) for z in (0.5, 1.0, 1.5)]

    def proj(R, P, pos):
        pc = (np.asarray(P, float) - pos) @ R.T
        ok = pc[:, 2] > 0.1
        uv = np.c_[K[0, 0] * pc[:, 0] / np.where(ok, pc[:, 2], 1) + K[0, 2], K[1, 1] * pc[:, 1] / np.where(ok, pc[:, 2], 1) + K[1, 2]]
        return uv, ok

    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "K": K.tolist(), "variants": {}}
    for name, (R, pos_v, look_v) in variants.items():
        up = R @ np.array([0.0, 0.0, 1.0])  # the accelerometer's "up" in this camera's frame
        t = -R @ pos_v
        trajs = []
        for T, P, t_hit, s in flights:
            uv, ok = proj(R, P[::5], pos_v)
            trajs.append(uv[ok].round(1).tolist())
        zuv, zok = proj(R, zone, pos_v)
        rul = []
        for z, P in ruler:
            uv, ok = proj(R, P[None], pos_v)
            if ok[0]:
                rul.append({"z": z, "uv": uv[0].round(1).tolist()})
        out["variants"][name] = {
            "pos": pos_v.tolist(), "look": list(look_v),
            "R_cam_from_base": R.tolist(), "pitch": float(np.degrees(np.arcsin(np.clip(up[2], -1, 1)))),
            "roll": float(np.degrees(np.arctan2(-up[0], -up[1]))),
            "arm": outline(parts, R, t, K, np.zeros(5), W, H), "zone": zuv[zok].round(1).tolist(), "trajs": trajs,
            "ruler": rul}
        print(f"{name}: pitch {out['variants'][name]['pitch']:+.1f} deg, roll {out['variants'][name]['roll']:+.1f} deg")
    TARGET_FILE.write_text(json.dumps(out))
    print("saved", TARGET_FILE)


# ------------------------------------------------------------------------------------------------------------- live
def pitch_roll(up):
    u = np.asarray(up, float) / np.linalg.norm(up)
    return float(np.degrees(np.arcsin(np.clip(u[2], -1, 1)))), float(np.degrees(np.arctan2(-u[0], -u[1])))


def draw_guide(ir, up, T, k_out=None):
    """-> the guide image (BGR), turned up-right, with the text panel."""
    from cam_align import dashed, put_text

    img = cv2.cvtColor(cv2.equalizeHist(ir), cv2.COLOR_GRAY2BGR)
    sat = float(np.mean(ir >= 250))
    pitch, roll = pitch_roll(up)
    V = T["variants"]
    name = min(V, key=lambda n: abs((V[n]["roll"] - roll + 180) % 360 - 180))  # portrait / landscape: as mounted
    if name is not None:
        v = V[name]
        for c in v["arm"]:
            c = np.array(c, float)
            for p1, p2 in zip(c, np.roll(c, -1, 0)):
                dashed(img, p1, p2, (0, 165, 255), 2, dash=10, gap=6)
        for tr in v["trajs"]:
            tr = np.array(tr, float)
            for p1, p2 in zip(tr[:-1], tr[1:]):
                cv2.line(img, tuple(int(x) for x in p1), tuple(int(x) for x in p2), (170, 170, 170), 1, cv2.LINE_AA)
        z = np.array(v["zone"], float)
        for p1, p2 in zip(z, np.roll(z, -1, 0)):
            dashed(img, p1, p2, (255, 140, 40), 2, dash=8, gap=5)
        for r in v["ruler"]:
            u, vv = int(r["uv"][0]), int(r["uv"][1])
            cv2.drawMarker(img, (u, vv), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
        tgt_pitch, tgt_roll = v["pitch"], v["roll"]
    else:
        tgt_pitch, tgt_roll = V["portrait_a"]["pitch"], 90.0 if roll >= 0 else -90.0
    # turn the view so that up is up (rotate by the nearest quarter turn of the roll)
    q = int(np.round(roll / 90.0)) % 4
    img = {0: img, 1: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 2: cv2.rotate(img, cv2.ROTATE_180),
           3: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)}[q]

    def turned(u, v):  # a pixel of the raw image in the turned view
        return {0: (u, v), 1: (H - 1 - v, u), 2: (W - 1 - u, H - 1 - v), 3: (v, W - 1 - u)}[q]

    if name is not None:  # ruler labels upright
        for r in V[name]["ruler"]:
            u, vv = turned(*r["uv"])
            cv2.putText(img, f"{r['z']:.1f} m", (int(u) + 10, int(vv) - 8), 0, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    G, Y, R_ = (80, 220, 80), (0, 200, 255), (60, 60, 255)
    dp = tgt_pitch - pitch
    dr = (tgt_roll - roll + 180) % 360 - 180
    vv = V[name]
    lines = [(f"目标（{'竖放' if 'portrait' in name else '横放'}）：镜头在底座前 {vv['pos'][0]:.2f} m、右 {-vv['pos'][1]:.2f} m、"
              f"离桌面 {vv['pos'][2]:.2f} m，看向底座前 {vv['look'][0]:.2f} m、离桌面 {vv['look'][2]:.2f} m", (255, 255, 0))]
    lines.append((("✓ " if abs(dp) < PITCH_TOL else "→ ") + f"仰角：现在 {pitch:+.1f}°，目标 {tgt_pitch:+.1f}°"
                   + ("" if abs(dp) < PITCH_TOL else f"：镜头{'往上仰' if dp > 0 else '往下压'} {abs(dp):.1f}°"),
                   G if abs(dp) < PITCH_TOL else Y))
    if name is None:
        lines.append((f"→ 横滚：现在 {roll:+.1f}°：先把相机竖起来（绕镜头的轴转 90°，往哪边转都行）", Y))
    else:
        lines.append((("✓ " if abs(dr) < ROLL_TOL else "→ ") + f"横滚：现在 {roll:+.1f}°，目标 {tgt_roll:+.1f}°"
                      + ("" if abs(dr) < ROLL_TOL else f"（还差 {abs(dr):.1f}°）"), G if abs(dr) < ROLL_TOL else Y))
        lines.append(("→ 左右朝向和位置：机械臂停在颠球姿态（另一个终端 goto_pose.py --target bounce），", Y))
        lines.append(("   移动相机，让画面里的拍子和机械臂落进橙色虚线（轮廓越大 = 越近）", Y))
        lines.append(("   蓝色虚线 = 击球区（离桌面 0.3 m），灰线 = 吊球轨迹，白色十字 = 底座前 0.8 m 处离桌面 0.5 / 1.0 / 1.5 m",
                      (200, 200, 200)))
    lines.append(((f"！画面里过亮（灯 / 窗户）的地方占 {100 * sat:.1f}%：会把下落的球照花，把灯移出画面" if sat > 0.003 else
                   f"✓ 画面里没有过亮的地方（{100 * sat:.2f}%）"), R_ if sat > 0.003 else G))
    s = min(1.0, 900 / img.shape[1], 760 / img.shape[0])
    if s != 1.0:
        img = cv2.resize(img, None, fx=s, fy=s)
    width = max(img.shape[1], 1100)
    canvas = np.zeros((img.shape[0], width, 3), np.uint8)
    canvas[:, :img.shape[1]] = img
    panel = np.zeros((30 * len(lines) + 16, width, 3), np.uint8)
    panel = put_text(panel, lines, origin=(0, 0), size=20)
    return np.vstack([canvas, panel])


class D435Live:
    def __init__(self, exposure_us=2000.0, gain=64.0):
        import pyrealsense2 as rs

        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.infrared, 1, W, H, rs.format.y8, 30)
        cfg.enable_stream(rs.stream.accel)
        self.lock = threading.Lock()
        self.ir, self.acc = None, []
        prof = self.pipe.start(cfg, self._cb)
        ds = prof.get_device().first_depth_sensor()
        ds.set_option(rs.option.emitter_enabled, 0)
        ds.set_option(rs.option.enable_auto_exposure, 0)
        ds.set_option(rs.option.exposure, exposure_us)
        ds.set_option(rs.option.gain, gain)
        p1 = prof.get_stream(rs.stream.infrared, 1)
        e = prof.get_stream(rs.stream.accel).get_extrinsics_to(p1)
        self.R_ir_acc = np.asarray(e.rotation, float).reshape(3, 3).T  # librealsense rotation is column-major

    def _cb(self, f):
        try:
            if f.is_frameset():
                i1 = f.as_frameset().get_infrared_frame(1)
                if i1:
                    with self.lock:
                        self.ir = np.asanyarray(i1.get_data()).copy()
            elif f.is_motion_frame():
                d = f.as_motion_frame().get_motion_data()
                with self.lock:
                    self.acc.append((d.x, d.y, d.z))
                    del self.acc[:-60]
        except Exception:  # noqa: BLE001
            pass

    def latest(self):
        with self.lock:
            a = np.mean(self.acc, axis=0) if self.acc else None
            ir = None if self.ir is None else self.ir.copy()
        # the accelerometer at rest measures the reaction to gravity: "up"
        up = None if a is None else self.R_ir_acc @ a
        return ir, up

    def close(self):
        self.pipe.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make", action="store_true", help="compute the target outlines (env with MuJoCo)")
    ap.add_argument("--pos", type=float, nargs=3, default=POS)
    ap.add_argument("--look", type=float, nargs=3, default=LOOK)
    ap.add_argument("--test", default=None, help="offline: an infrared image instead of the live camera")
    ap.add_argument("--up", type=float, nargs=3, default=(0.0, -1.0, 0.0), help="--test: the 'up' vector in the camera")
    ap.add_argument("--out", default="cam_place_guide_test.png")
    a = ap.parse_args()
    if a.make:
        make(a.pos, a.look)
        return
    if not TARGET_FILE.exists():
        raise SystemExit(f"{TARGET_FILE} fehlt: first run with --make (env_isaaclab3)")
    T = json.loads(TARGET_FILE.read_text())
    if a.test:
        cv2.imwrite(a.out, draw_guide(cv2.imread(a.test, 0), np.array(a.up), T))
        print("wrote", a.out, "pitch / roll", pitch_roll(a.up))
        return
    cam = D435Live()
    out_dir = ROOT / "logs" / "calib" / "cam_place"
    try:
        while True:
            ir, up = cam.latest()
            if ir is None or up is None:
                time.sleep(0.03)
                continue
            cv2.imshow("D435i placement guide", draw_guide(ir, up, T))
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("s"):
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(out_dir / f"{stamp}_ir.png"), ir)
                (out_dir / f"{stamp}.json").write_text(json.dumps({"up_in_ir": up.tolist(), "pitch_roll": pitch_roll(up)}))
                print("saved", out_dir / stamp)
    finally:
        cam.close()


if __name__ == "__main__":
    main()
