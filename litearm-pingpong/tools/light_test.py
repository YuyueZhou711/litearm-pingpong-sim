#!/usr/bin/env python3
"""Light test: how well do the D435i (infrared = the bouncing mode; colour = only for the one-off extrinsic
calibration) and the top camera see the ball under ONE light setup,
and how much exposure / gain they need. Run it for each setup (room LEDs only, + halogen lamp, halogen only, ...)
in one go and compare the table at the end.

Normally started by real/goto_pose.py --backend real --light-test (arm at the bounce pose, face levelled). Alone:
    python tools/light_test.py

Per setup (you give it a name, e.g. LED, LED+halogen):
  1) ball AWAY, hands out of view, Enter      -> every camera at 6 exposure / gain steps (D435i colour 2.5-10 ms,
                                                 infrared 0.5-3 ms) + the top camera (automatic exposure)
  2) ball RESTING on the paddle centre, Enter -> the same again
The difference of 1) and 2) is the ball (as in tools/two_camera_capture.py). Measured per camera and step:
  - image brightness; limits: colour <= 10 ms (60 fps), infrared <= 3 ms (90 fps) -- longer and a falling ball
    smears over several cm -- so what counts is the brightness / noise reached within those limits
  - the ball vs what is BEHIND IT WHEN IT FLIES: for the side-looking D435i the image strip above the resting ball
    (the curtain), for the top camera the paddle around it. Infrared: grey-level difference, the worst one over
    that background (10/90 % levels), and the same divided by the image noise (>= 5 needed for a steady track);
    colour: separability (colour box tuned on the ball; ball-like blobs in the empty scene must be 0)
  - colour cast of the D435i colour image (infrared light turns it purple: R/G and B/G well above 1)
Results: printed per setup + a comparison at the end; logs/camera/light_test/<time>/results.json + the images.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import two_camera_capture as tc  # noqa: E402

OUT = ROOT / "logs" / "camera" / "light_test"
# (colour exposure [0.1 ms], colour gain, infrared exposure [us], infrared gain)
STEPS = [(25, 64, 500, 64), (50, 64, 1000, 64), (100, 64, 2000, 64), (100, 64, 3000, 64), (100, 128, 3000, 128),
         (100, 128, 3000, 248)]


class LightCams:
    def __init__(self):
        import pyrealsense2 as rs

        from calib_top_intrinsics import open_top

        self.rs = rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 30)
        prof = self.pipe.start(cfg)
        dev = prof.get_device()
        self.ds, self.cs = dev.first_depth_sensor(), dev.first_color_sensor()
        self.ds.set_option(rs.option.emitter_enabled, 0)  # no laser dots
        self.ds.set_option(rs.option.enable_auto_exposure, 0)
        self.cs.set_option(rs.option.enable_auto_exposure, 0)
        self.cs.set_option(rs.option.enable_auto_white_balance, 0)
        self.cs.set_option(rs.option.white_balance, 4600)
        dev_top = tc.find_top_device()
        try:
            self.cap = open_top(dev_top) if dev_top is not None else None
        except RuntimeError as e:
            print(e)
            self.cap = None
        for _ in range(20):
            self.pipe.wait_for_frames(2000)

    def set(self, c_exp, c_gain, ir_exp, ir_gain):
        rs = self.rs
        self.cs.set_option(rs.option.exposure, c_exp)
        self.cs.set_option(rs.option.gain, c_gain)
        self.ds.set_option(rs.option.exposure, ir_exp)
        self.ds.set_option(rs.option.gain, ir_gain)
        for _ in range(5):  # let the new settings arrive
            self.pipe.wait_for_frames(2000)

    def snap(self, n=7):
        """Median of n frames of colour and infrared + one raw infrared / colour frame (for the noise)."""
        cs, irs = [], []
        for _ in range(n):
            fs = self.pipe.wait_for_frames(2000)
            cs.append(np.asanyarray(fs.get_color_frame().get_data()).copy())
            irs.append(np.asanyarray(fs.get_infrared_frame(1).get_data()).copy())
        med = lambda xs: np.median(np.array(xs), axis=0).astype(np.uint8)  # noqa: E731
        return med(cs), med(irs), cs[0], irs[0]

    def top(self, n=6):
        if self.cap is None:
            return None, None
        for _ in range(3):
            self.cap.read()
        fr = [f for ok, f in (self.cap.read() for _ in range(n)) if ok]
        if not fr:
            return None, None
        return np.median(np.array(fr), axis=0).astype(np.uint8), fr[0]

    def close(self):
        self.pipe.stop()
        if self.cap is not None:
            self.cap.release()


def quiet_reference(name, empty, img, color, r_range):
    with contextlib.redirect_stdout(io.StringIO()):
        info, _ = tc.reference(name, empty, img, color, r_range)
    return info or {"found": False}


def gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def flight_background(img_gray, u, v, r, side_view: bool):
    """Pixels behind the ball when it flies: side view -> the image strip above the resting ball (2-15 radii up);
    top view -> the paddle around it (1.5-3 radii)."""
    H, W = img_gray.shape
    if side_view:
        x0, x1 = int(max(0, u - 1.5 * r)), int(min(W, u + 1.5 * r))
        y0, y1 = int(max(0, v - 15 * r)), int(max(0, v - 2 * r))
        return img_gray[y0:y1, x0:x1].ravel()
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - u, yy - v)
    return img_gray[(d > 1.5 * r) & (d < 3.0 * r)]


def ball_level(img_gray, u, v, r):
    H, W = img_gray.shape
    yy, xx = np.mgrid[0:H, 0:W]
    return float(np.median(img_gray[np.hypot(xx - u, yy - v) < 0.6 * r]))


def analyse(name, empty, img, raw, color, side_view, is_ir, fallback=None):
    """Brightness, ball vs flight background, noise, separability (and colour cast for colour images). fallback =
    (u, v, r) of the ball found at another step of the same setup (the ball has not moved)."""
    g_e, g_b = gray(empty), gray(img)
    out = {"bright": float(g_e.mean())}
    info = quiet_reference(name, empty, img, color, (4, 45))
    out["sep"] = info
    if info.get("found"):
        u, v, r = info["u"], info["v"], info["r"]
    elif fallback is not None:
        u, v, r = fallback
        out["pos_from_other_step"] = True
    else:
        return out
    out["sat"] = float((g_b[np.hypot(*np.mgrid[0:g_b.shape[0], 0:g_b.shape[1]][::-1] - np.array([u, v])[:, None, None]) < 0.6 * r] >= 250).mean())
    bg = flight_background(g_e, u, v, r, side_view)
    lv = ball_level(g_b, u, v, r)
    out.update(ball=lv, bg_med=float(np.median(bg)) if bg.size else None)
    if bg.size:
        p10, p90 = (float(x) for x in np.percentile(bg, [10, 90]))
        out.update(bg_p10=p10, bg_p90=p90)
        worst = (p10 - lv) if lv < p10 else ((lv - p90) if lv > p90 else 0.0)  # 0 = the ball's level is INSIDE
        out["worst_diff"] = float(worst)                                          # the background's range
        out["typ_diff"] = float(lv - np.median(bg))
        # noise: one raw frame minus the median, over the background strip
        if raw is not None:
            g_r = gray(raw).astype(float)
            H, W = g_e.shape
            if side_view:
                x0, x1 = int(max(0, u - 1.5 * r)), int(min(W, u + 1.5 * r))
                y0, y1 = int(max(0, v - 15 * r)), int(max(0, v - 2 * r))
                diff = (g_r - gray(img).astype(float))[y0:y1, x0:x1]
            else:
                diff = g_r - gray(img).astype(float)
            noise = float(np.std(diff)) if diff.size else 0.0
            out["noise"] = noise
            out["cnr"] = float(abs(worst) / max(noise, 0.5))
            out["cnr_typ"] = float(abs(out["typ_diff"]) / max(noise, 0.5))
    if not is_ir and empty.ndim == 3:
        # colour cast: where the ball was, the empty image shows a neutral surface (curtain / paddle)
        yy, xx = np.mgrid[0:empty.shape[0], 0:empty.shape[1]]
        m = np.hypot(xx - u, yy - v) < 2.0 * r
        b_, g_, r_ = (float(np.mean(empty[..., k][m])) for k in range(3))
        if max(b_, g_, r_) < 225:  # clipped pixels look neutral: no cast measurable there
            out.update(cast_rg=r_ / max(g_, 1.0), cast_bg=b_ / max(g_, 1.0))
    return out


def run_setup(cams: LightCams, name: str, color: str, out_dir: Path):
    d = out_dir / name.replace("/", "_").replace(" ", "_")
    d.mkdir(parents=True, exist_ok=True)
    shots = {}
    for phase in ("empty", "ball"):
        input("  1) 球【拿开】，手和身体离开画面，然后按回车 " if phase == "empty" else
              "  2) 把球【静止】放在拍子中心，手离开画面，然后按回车 ")
        for k, (ce, cg, ie, ig) in enumerate(STEPS):
            cams.set(ce, cg, ie, ig)
            shots[(phase, k)] = cams.snap()
            cv2.imwrite(str(d / f"{phase}_s{k}_color.jpg"), shots[(phase, k)][0], [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(d / f"{phase}_s{k}_ir.png"), shots[(phase, k)][1])
        shots[(phase, "top")] = cams.top()
        if shots[(phase, "top")][0] is not None:
            cv2.imwrite(str(d / f"{phase}_top.jpg"), shots[(phase, "top")][0], [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("     拍好了" + ("" if phase == "ball" else "（各相机各档曝光）"))
    res = {"name": name, "steps": [], "top": None}
    pos = None  # ball position from any step where it was found (infrared first, then colour)
    for k in range(len(STEPS)):
        for idx in (1, 0):
            if pos is None:
                with contextlib.redirect_stdout(io.StringIO()):
                    loc = tc.locate_ball(shots[("empty", k)][idx], shots[("ball", k)][idx])
                if loc is not None:
                    pos = (loc["u"], loc["v"], loc["r"])
    for k, (ce, cg, ie, ig) in enumerate(STEPS):
        ec, ei, _, _ = shots[("empty", k)]
        bc, bi, rc, ri = shots[("ball", k)]
        col = analyse("d435c", ec, bc, rc, color, side_view=True, is_ir=False, fallback=pos)
        ir = analyse("d435ir", ei, bi, ri, color, side_view=True, is_ir=True, fallback=pos)
        res["steps"].append({"color_exp_ms": ce / 10, "color_gain": cg, "ir_exp_ms": ie / 1000, "ir_gain": ig,
                             "color": col, "ir": ir})
    te, tb = shots[("empty", "top")][0], shots[("ball", "top")]
    if te is not None and tb[0] is not None:
        res["top"] = analyse("top", te, tb[0], tb[1], color, side_view=False, is_ir=False)
    print_setup(res)
    return res


def fmt(x, f="{:.0f}"):
    return "-" if x is None else f.format(x)


def print_setup(res):
    print(f"\n=== 灯光「{res['name']}」===")
    print("D435i 彩色（颠球不用它；只有外参标定时用它找固定在拍子上的球：要颜色分得开）")
    print("   曝光   增益  画面亮度  球   球身后(飞起时)  颜色分得开  偏色 R/G  B/G")
    for s in res["steps"]:
        c = s["color"]
        sep = c.get("sep", {})
        print(f"  {s['color_exp_ms']:5.1f}ms {s['color_gain']:4d}  {c['bright']:7.0f}  {fmt(c.get('ball')):>4s}  "
              f"{fmt(c.get('bg_med')):>10s}      {('是' if sep.get('separable') else '否') if sep.get('found') else '没找到球':>6s}"
              f"   {fmt(c.get('cast_rg'), '{:.2f}'):>5s} {fmt(c.get('cast_bg'), '{:.2f}'):>5s}")
    print("D435i 红外（要求：3 ms 以内；球和身后的亮度差 ≥ 噪声的 5 倍。典型 = 对身后的中位数，最差 = 对身后最像球的 10%）")
    print("   曝光   增益  画面亮度  球(过曝%) 身后 10%/中/90%  典型差 最差差  噪声  典型/噪声 最差/噪声  只看亮度分得开")
    for s in res["steps"]:
        i = s["ir"]
        sep = i.get("sep", {})
        print(f"  {s['ir_exp_ms']:5.1f}ms {s['ir_gain']:4d}  {i['bright']:7.0f}  {fmt(i.get('ball')):>4s}({fmt(100 * i['sat'] if 'sat' in i else None):>3s}%) "
              f"{fmt(i.get('bg_p10')):>5s}/{fmt(i.get('bg_med')):>3s}/{fmt(i.get('bg_p90')):>3s}   "
              f"{fmt(i.get('typ_diff'), '{:+.0f}'):>5s} {fmt(i.get('worst_diff'), '{:+.0f}'):>5s}  {fmt(i.get('noise'), '{:.1f}'):>5s}  "
              f"{fmt(i.get('cnr_typ'), '{:.1f}'):>8s} {fmt(i.get('cnr'), '{:.1f}'):>8s}"
              f"   {('是' if sep.get('separable') else '否') if sep.get('found') else '没找到球'}")
    t = res.get("top")
    if t:
        sep = t.get("sep", {})
        print(f"顶部相机（自动曝光）：画面亮度 {t['bright']:.0f}，球 {fmt(t.get('ball'))}，球周围的拍子 {fmt(t.get('bg_med'))}，"
              f"颜色{'分得开' if sep.get('separable') else '分不开'}" if sep.get("found") else
              f"顶部相机（自动曝光）：画面亮度 {t['bright']:.0f}，没找到球")


def compare(all_res):
    print("\n================ 对比 ================")
    print(f"{'灯光':<14s} | {'彩色 10ms 亮度':>12s} {'颜色分得开':>10s} {'偏色R/G':>8s} | {'红外 3ms 亮度':>12s} "
          f"{'3ms/64 典型/最差':>16s} {'3ms/248 典型/最差':>17s} | {'顶部 颜色':>8s}")
    for res in all_res:
        s10 = res["steps"][3]  # colour 10 ms gain 64 / infrared 3 ms gain 64
        s_hi = res["steps"][5]
        c, i, ih = s10["color"], s10["ir"], s_hi["ir"]
        t = res.get("top") or {}
        print(f"{res['name']:<14s} | {c['bright']:12.0f} {('是' if c.get('sep', {}).get('separable') else '否'):>10s} "
              f"{fmt(c.get('cast_rg'), '{:.2f}'):>8s} | {i['bright']:12.0f} "
              f"{fmt(i.get('cnr_typ'), '{:.1f}') + '/' + fmt(i.get('cnr'), '{:.1f}'):>16s} "
              f"{fmt(ih.get('cnr_typ'), '{:.1f}') + '/' + fmt(ih.get('cnr'), '{:.1f}'):>17s} | "
              f"{('分得开' if t.get('sep', {}).get('separable') else '分不开') if t else '-':>8s}")
    print("看法：颠球时 D435i 用红外 90 Hz → 主要看“红外 3ms”：典型/噪声 ≥ 5，最差/噪声 > 0 更稳"
          "（= 0 表示球飞过身后某处时和背景一样亮）；顶部相机要颜色分得开。"
          "彩色那几列只关系到外参标定那一次（颜色分不开就标定时临时关掉卤素灯）。")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--color", choices=["orange", "cyan"], default="orange")
    a = ap.parse_args()
    out_dir = OUT / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print("打开相机（D435i 彩色 + 红外，激光投射器关；顶部相机）...", flush=True)
    cams = LightCams()
    all_res = []
    try:
        while True:
            name = input("\n这次的灯光叫什么？（例如 LED、LED+卤素、卤素；直接回车 = 结束）: ").strip()
            if not name:
                break
            all_res.append(run_setup(cams, name, a.color, out_dir))
            (out_dir / "results.json").write_text(json.dumps(all_res, indent=1, default=float))
    except (KeyboardInterrupt, EOFError):
        print("\n停止")
    finally:
        cams.close()
    if all_res:
        compare(all_res)
        print("保存：", out_dir)


if __name__ == "__main__":
    main()
