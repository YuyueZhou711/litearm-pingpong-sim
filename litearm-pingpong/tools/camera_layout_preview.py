#!/usr/bin/env python3
"""Preview a two-camera layout for bouncing: D435i on the side (portrait) + a top camera (K230) looking down.

Renders in MuJoCo (arm at the bounce home pose, ball 20 cm above the paddle, white backboard):
  overview.png   third-person view with both cameras, their view pyramids and the work box
  view_d435.png  what the D435i colour camera sees (portrait, 480 x 848)
  view_top.png   what the top camera sees
  views.png      both views side by side + the numbers
and prints whether the work box is fully inside each image, the ball size and the resolution.

All positions are relative to the paddle centre at the home pose, in the robot base frame (x forward, z up):

    python tools/camera_layout_preview.py
    ... --d435-dist 0.70 --d435-height 0.25 --top-height 1.00 --top-hfov 80
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import mujoco  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402
from mujoco_bounce_scene import build_model, set_home  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
ORANGE, TEAL, BLUE, GREEN = (0, 140, 255), (160, 160, 20), (220, 120, 40), (0, 200, 0)  # BGR


def look(eye, target, up, w, h, fovy_deg):
    """Pinhole camera: OpenCV axes (r right, d down, f forward) as columns of R."""
    eye = np.asarray(eye, float)
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return dict(eye=eye, R=np.column_stack([r, d, f]), w=int(w), h=int(h), f=(h / 2) / np.tan(np.radians(fovy_deg / 2)))


def proj(c, p):
    q = c["R"].T @ (np.asarray(p, float) - c["eye"])
    return c["w"] / 2 + c["f"] * q[0] / q[2], c["h"] / 2 + c["f"] * q[1] / q[2], q[2]


def mj_cam(name, c):
    return {"name": name, "pos": c["eye"], "xyaxes": np.r_[c["R"][:, 0], -c["R"][:, 1]],
            "fovy": float(np.degrees(2 * np.arctan(c["h"] / 2 / c["f"])))}


def put_text(img, items, size=22):
    """items: [(x, y, text, bgr)] drawn with a CJK font."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT, size)
    for x, y, text, bgr in items:
        dr.text((x, y), text, font=font, fill=tuple(int(v) for v in bgr[::-1]), stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d435-dist", type=float, default=0.65, help="horizontal distance from the paddle centre (m)")
    ap.add_argument("--d435-height", type=float, default=0.20, help="lens height above the paddle face (m)")
    ap.add_argument("--d435-side", type=float, default=1.0, help="+1: camera on the +y side of the arm, -1: -y side")
    ap.add_argument("--landscape", action="store_true", help="D435i not turned (848 x 480)")
    ap.add_argument("--top-height", type=float, default=0.95, help="top camera lens height above the paddle face (m)")
    ap.add_argument("--top-hfov", type=float, default=70.0, help="top camera horizontal field of view (deg) - measure it")
    ap.add_argument("--top-res", default="1280x720")
    ap.add_argument("--board-dist", type=float, default=0.30, help="backboard distance behind the paddle centre (m)")
    ap.add_argument("--box", default="0.15,0.15,-0.05,0.50", help="work box: half x, half y, z low, z high (m, rel. paddle)")
    ap.add_argument("--out", default="logs/camera/layout_preview")
    a = ap.parse_args()

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    B = spec.BOUNCE
    P = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK).fk(B.DEFAULT_JOINT_POS)[:3, 3]
    DX, DY, ZLO, ZHI = (float(v) for v in a.box.split(","))
    corners = np.array([[P[0] + sx * DX, P[1] + sy * DY, P[2] + z] for sx in (-1, 1) for sy in (-1, 1) for z in (ZLO, ZHI)])
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    centre = np.array([P[0], P[1], P[2] + (ZLO + ZHI) / 2])
    up = np.array([0, 0, 1.0])
    s = np.sign(a.d435_side) or 1.0

    # --- cameras ---------------------------------------------------------------------------------------------
    d435 = (look(P + [0, s * a.d435_dist, a.d435_height], centre, up, 848, 480, 43.0) if a.landscape
            else look(P + [0, s * a.d435_dist, a.d435_height], centre, up, 480, 848, 69.6))
    tw, th = (int(v) for v in a.top_res.split("x"))
    top_vfov = float(np.degrees(2 * np.arctan(np.tan(np.radians(a.top_hfov / 2)) * th / tw)))
    top = look(P + [0, 0, a.top_height], P + [0, 0, a.top_height - 1.0], np.array([1.0, 0, 0]), tw, th, top_vfov)
    ov = look(P + [1.55, s * 1.75, 1.20], P + [-0.10, s * 0.20, 0.42], up, 1280, 960, 46.0)

    # --- backboard: cover the box silhouette seen from the D435i (+5 cm) --------------------------------------
    yb = P[1] - s * a.board_dist
    hits = np.array([d435["eye"] + (yb - d435["eye"][1]) / (p[1] - d435["eye"][1]) * (p - d435["eye"]) for p in corners])
    bx0, bx1 = hits[:, 0].min() - 0.05, hits[:, 0].max() + 0.05
    bz0, bz1 = max(0.0, hits[:, 2].min() - 0.05), hits[:, 2].max() + 0.05

    m = build_model(cameras=[mj_cam("d435", d435), mj_cam("top", top), mj_cam("overview", ov)])
    data = mujoco.MjData(m)
    set_home(m, data)
    adr = m.jnt_qposadr[m.body("ball").jntadr[0]]
    data.qpos[adr:adr + 3] = [P[0], P[1], P[2] + B.BALL_RADIUS + 0.20]
    mujoco.mj_forward(m, data)

    def add_geoms(scn):
        def box(size, pos, R, rgba):
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.asarray(size, float), np.asarray(pos, float),
                                np.asarray(R, float).flatten(), np.asarray(rgba, np.float32))
            scn.ngeom += 1

        def rod(p0, p1, rgba, width=0.008):
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                                np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(p0, float), np.asarray(p1, float))
            scn.ngeom += 1

        box([(bx1 - bx0) / 2, 0.006, (bz1 - bz0) / 2], [(bx0 + bx1) / 2, yb - s * 0.006, (bz0 + bz1) / 2], np.eye(3),
            [0.97, 0.97, 0.95, 1])
        # D435i (90 x 25 x 25 mm; long side vertical when turned) on a desk tripod
        e = d435["eye"]
        box([0.045, 0.0125, 0.0125] if a.landscape else [0.0125, 0.045, 0.0125], e - 0.013 * d435["R"][:, 2], d435["R"],
            [0.15, 0.15, 0.17, 1])
        rod([e[0], e[1] + s * 0.02, 0.0], e - [0, -s * 0.02, 0.05], [0.25, 0.25, 0.25, 1])
        # top camera (K230 board ~ 60 x 60 x 25 mm) on a boom from a stand behind the D435i
        t = top["eye"]
        box([0.03, 0.03, 0.0125], t + [0, 0, 0.013], top["R"], [0.20, 0.45, 0.85, 1])
        pole = np.array([P[0] - 0.10, P[1] + s * (a.d435_dist + 0.25), 0.0])
        rod(pole, [pole[0], pole[1], t[2] + 0.12], [0.25, 0.25, 0.25, 1], 0.012)
        rod([pole[0], pole[1], t[2] + 0.12], [t[0], t[1], t[2] + 0.12], [0.25, 0.25, 0.25, 1], 0.010)
        rod([t[0], t[1], t[2] + 0.12], t + [0, 0, 0.026], [0.25, 0.25, 0.25, 1], 0.006)

    renderers = {}

    def render(name, c):
        if name not in renderers:
            renderers[name] = mujoco.Renderer(m, height=c["h"], width=c["w"])
        r = renderers[name]
        r.update_scene(data, camera=name)
        add_geoms(r.scene)
        return cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)

    def draw_box(img, c, color, thick=2):
        uv = [proj(c, p) for p in corners]
        for i, j in edges:
            cv2.line(img, (int(uv[i][0]), int(uv[i][1])), (int(uv[j][0]), int(uv[j][1])), color, thick, cv2.LINE_AA)
        return uv

    # --- camera views -----------------------------------------------------------------------------------------
    report = []
    views = {}
    for name, c, label in (("d435", d435, "D435i 彩色（竖放）"), ("top", top, f"K230 顶部（假设水平视场 {a.top_hfov:.0f}°）")):
        img = render(name, c)
        uv = draw_box(img, c, ORANGE)
        for h in np.arange(0.0, ZHI + 1e-6, 0.10):
            u, v, z = proj(c, P + [0, 0, h + B.BALL_RADIUS])
            cv2.circle(img, (int(u), int(v)), max(2, int(c["f"] * B.BALL_RADIUS / z)), GREEN, 1, cv2.LINE_AA)
            if name == "d435":
                cv2.putText(img, f"{int(round(h * 100))}", (int(u) + 26, int(v) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1)
        img = put_text(img, [(10, 8, label, (255, 255, 255))], 22 if name == "top" else 20)
        us, vs, zs = (np.array([q[k] for q in uv]) for k in range(3))
        inside = bool((us.min() >= 0) and (us.max() < c["w"]) and (vs.min() >= 0) and (vs.max() < c["h"]))
        margin = min(us.min(), c["w"] - us.max(), vs.min(), c["h"] - vs.max())
        zc = proj(c, centre)[2]
        report.append((label, inside, margin, c["f"] * B.BALL_RADIUS / zs.max(), c["f"] * B.BALL_RADIUS / zs.min(), zc / c["f"] * 1000))
        cv2.imwrite(str(out / f"view_{name}.png"), img)
        views[name] = img

    # --- overview ---------------------------------------------------------------------------------------------
    img = render("overview", ov)
    over = img.copy()
    # view pyramids: the D435i's ends on the backboard, the top camera's at the bottom of the work box
    for c, color, dist in ((d435, TEAL, a.d435_dist + a.board_dist), (top, BLUE, a.top_height - ZLO)):
        rays = [c["R"] @ np.array([(u - c["w"] / 2) / c["f"], (v - c["h"] / 2) / c["f"], 1.0])
                for u, v in ((0, 0), (c["w"], 0), (c["w"], c["h"]), (0, c["h"]))]
        far = [c["eye"] + dist * r / (r @ c["R"][:, 2]) for r in rays]  # points at depth `dist`
        e2 = proj(ov, c["eye"])[:2]
        f2 = [proj(ov, p)[:2] for p in far]
        for k in range(4):
            tri = np.array([e2, f2[k], f2[(k + 1) % 4]], np.int32)
            cv2.fillConvexPoly(over, tri, color, cv2.LINE_AA)
        for p in f2:
            cv2.line(img, (int(e2[0]), int(e2[1])), (int(p[0]), int(p[1])), color, 2, cv2.LINE_AA)
        cv2.polylines(img, [np.array(f2, np.int32)], True, color, 2, cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.18, img, 0.82, 0)
    draw_box(img, ov, ORANGE, 2)
    lab = []
    for text, p, color, dx, dy in (("D435i（竖放）", d435["eye"], TEAL, 18, -10), ("K230（朝下）", top["eye"], BLUE, 22, -18),
                                   ("背景板", [(bx0 + bx1) / 2, yb, bz1], (235, 235, 235), -40, -40),
                                   ("工作盒", corners[-1], ORANGE, 10, -34)):
        u, v, _ = proj(ov, p)
        lab.append((int(u) + dx, int(v) + dy, text, color))
    lab.append((14, 10, f"D435i：拍面侧面 {a.d435_dist:.2f} m、高于拍面 {a.d435_height:.2f} m   "
                        f"K230：拍面正上方 {a.top_height:.2f} m   背景板：拍面后 {a.board_dist:.2f} m", (255, 255, 255)))
    img = put_text(img, lab, 24)
    cv2.imwrite(str(out / "overview.png"), img)

    # --- both views + numbers ---------------------------------------------------------------------------------
    H = 848
    a_img = cv2.resize(views["d435"], (int(views["d435"].shape[1] * H / views["d435"].shape[0]), H))
    W = 760
    t_img = cv2.resize(views["top"], (W, int(views["top"].shape[0] * W / views["top"].shape[1])))
    panel = np.full((H - t_img.shape[0], W, 3), 30, np.uint8)
    lines = []
    for label, inside, margin, r0, r1, mmpx in report:
        lines.append(f"{label}")
        lines.append(f"   工作盒{'全部在画面内' if inside else '有部分出画面！'}（最小余量 {margin:.0f} px）")
        lines.append(f"   球半径 {r0:.0f}–{r1:.0f} px，盒中心约 {mmpx:.1f} mm/px")
    lines.append(f"背景板约 {bx1 - bx0:.2f} m 宽 × {bz1 - bz0:.2f} m 高（下沿离底座平面 {bz0:.2f} m）")
    panel = put_text(panel, [(16, 14 + 34 * i, t, (235, 235, 235)) for i, t in enumerate(lines)], 21)
    right = np.vstack([t_img, panel])
    cv2.imwrite(str(out / "views.png"), np.hstack([a_img, np.full((H, 6, 3), 255, np.uint8), right]))
    for r in renderers.values():
        r.close()

    print(f"paddle centre (base frame): {np.round(P, 3)}")
    print(f"D435i lens: {np.round(d435['eye'], 3)}   top camera lens: {np.round(top['eye'], 3)}")
    for line in lines:
        print(line)
    print(f"written: {out}/overview.png, view_d435.png, view_top.png, views.png")


if __name__ == "__main__":
    main()
