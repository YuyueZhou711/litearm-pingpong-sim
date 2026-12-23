#!/usr/bin/env python3
"""Where does the bounce volume (above the paddle at the bounce home pose) appear in the D435i image, and what is
behind it? Camera only (one short capture)."""
import sys, json, numpy as np, cv2, pyrealsense2 as rs
sys.path.insert(0, "source")
from rebot_lab import spec
from rebot_lab.urdf_fk import UrdfChain
out = sys.argv[1] if len(sys.argv) > 1 else "logs/camera/bounce_column_view.png"
pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 90)
prof = pipe.start(cfg)
dev = prof.get_device().first_depth_sensor()
dev.set_option(rs.option.emitter_enabled, 0.0); dev.set_option(rs.option.enable_auto_exposure, 0.0)
dev.set_option(rs.option.exposure, 1000.0); dev.set_option(rs.option.gain, 64.0)
imgs = []
for k in range(90):
    ir = pipe.wait_for_frames(2000).get_infrared_frame(1)
    if k > 40: imgs.append(np.asanyarray(ir.get_data()).copy())
K = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile().get_intrinsics()
pipe.stop()
img = np.median(np.array(imgs), axis=0).astype(np.uint8)
up = np.array([-0.001, -0.787, -0.617])  # tracker's IMU 'up' in the camera frame (camera unchanged since)
z = up / np.linalg.norm(up); x = np.array([1.0, 0, 0]) - z[0] * z; x /= np.linalg.norm(x); y = np.cross(z, x)
Rw = np.vstack([x, y, z])  # p_world = Rw @ p_cam  (tracker's world_from_cam)
cal = json.load(open("logs/bounce/camera_to_base.json"))
yaw = np.radians(cal["yaw_deg"]); Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
t = np.array(cal["t"])
def proj(pb):
    pc = Rw.T @ (Rz.T @ (np.asarray(pb) - t))
    return K.ppx + K.fx * pc[0] / pc[2], K.ppy + K.fy * pc[1] / pc[2], pc[2]
c = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK).fk(spec.BOUNCE.DEFAULT_JOINT_POS)[:3, 3]
vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
rows = []
for h in np.arange(0.0, 0.501, 0.05):
    pts = []
    for dx, dy in ((0, 0), (0.08, 0), (-0.08, 0), (0, 0.08), (0, -0.08)):
        u, v, d = proj(c + np.array([dx, dy, h + 0.02]))
        pts.append((u, v))
        if 0 <= u < 848 and 0 <= v < 480:
            cv2.circle(vis, (int(u), int(v)), 3 if (dx, dy) != (0, 0) else 5, (0, 255, 0) if (dx, dy) == (0, 0) else (0, 200, 255), -1)
    u, v = pts[0]
    r_px = K.fx * 0.02 / proj(c + np.array([0, 0, h + 0.02]))[2]
    inside = 0 <= u < 848 and 0 <= v < 480
    bgv = None
    if inside:
        yy, xx = np.mgrid[0:480, 0:848]
        m = (xx - u) ** 2 + (yy - v) ** 2 < (2.5 * r_px) ** 2
        bgv = float(np.median(img[m]))
        cv2.putText(vis, f"{int(round(100*h))}cm", (int(u) + 8, int(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    rows.append((h, u, v, r_px, bgv))
cv2.imwrite(out, vis)
for h, u, v, r, b in rows:
    print(f"{100*h:3.0f} cm above the face: image ({u:5.0f}, {v:5.0f}), ball radius {r:4.1f} px, background brightness there: {'outside the image' if b is None else f'{b:4.0f}'}")
