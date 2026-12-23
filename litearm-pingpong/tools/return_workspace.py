#!/usr/bin/env python3
"""Where can the paddle hit a lob? The arm's own kinematics, joint limits and collisions around the ready pose
(spec.RETURN), on a 2.5 cm grid of paddle-centre positions:

  * reachable  = an IK solution (from the ready pose, same branch) with the paddle facing the player like at the ready
                 pose (face normal = the ready normal), inside the HARDWARE joint limits, no collision with the table
                 or the arm itself (MuJoCo, convex hulls).  -> the arm's maximum range
  * safe       = the same with safety thresholds: every joint >= JOINT_MARGIN from its hardware limit, away from
                 singular poses (smallest singular value of the 6x6 Jacobian >= SING_FRAC of the ready pose's),
                 >= CLEARANCE from the table and from the arm itself, and the straight joint path from the ready pose
                 collision-free. The HIT version also needs the face aimable: the same holds with the normal tilted
                 +-AIM_DEG up / down / left / right (to send the ball back to the player from anywhere in the zone).
  * the safe set is a ring around the base (too close: the arm's own parts / singular; too far: stretched), only
    ~15 cm tall (lower: J3 runs out with the face tilted down; higher: J4 nears -90 deg and the arm a singular pose).
    So the zones are cylindrical sectors (radius from the base axis, azimuth from +x, height):
  * HIT zone  = where a ball may be hit: the biggest sector inside the safe-hit set shrunk by ERODE (printed list,
                the chosen one in HIT); a ball is played only if its path crosses it
  * MOTION zone = HIT grown for the backswing / follow-through: the paddle centre must never leave it
  * joint window = the joints that reach the hit zone (5 face directions) +- STROKE_DEG, at least JOINT_MARGIN from
                the hardware limits (the policy's action range)

    python tools/return_workspace.py
    -> logs/calib/return_workspace.json (zones, joint window) + .npz (grids) + docs/images/fig_return_workspace.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

R = spec.RETURN
HW = np.asarray(spec.URDF_JOINT_LIMITS, float)
READY = np.asarray(R.DEFAULT_JOINT_POS, float)

# ---- safety thresholds (the numbers to agree on)
JOINT_MARGIN = np.radians(20.0)  # from every hardware limit
SING_FRAC = 0.35  # sigma_min(J) / sigma_min(J at ready)
CLEARANCE = 0.03  # m, from the table and between arm parts (convex hulls)
TABLE_Z = 0.06  # m: lowest point of the paddle rim above the table
AIM_DEG = 15.0  # the face must also reach these tilts in the hit zone
ERODE = 0.025  # m: the hit zone stays this far inside the safe-hit set
HIT = {"r": (0.40, 0.56), "phi_deg": 45.0, "z": (0.30, 0.35)}  # chosen from the printed candidates
MOTION = {"r": (0.32, 0.64), "phi_deg": 55.0, "z": (0.20, 0.45)}  # HIT + ~8-10 cm (a stroke along the face normal)
STROKE_DEG = 15.0  # joint window = joints reaching HIT +- this
GRID = 0.025
XS = np.arange(0.15, 0.85 + 1e-9, GRID)
YS = np.arange(-0.60, 0.70 + 1e-9, GRID)
ZS = np.arange(0.0, 0.90 + 1e-9, GRID)


# --------------------------------------------------------------------------------------------- batched kinematics
class BatchFK:
    def __init__(self, urdf, tip):
        ch = UrdfChain(urdf, tip_link=tip)
        self.steps = [(j.origin, j.axis / max(np.linalg.norm(j.axis), 1e-12), j.type in ("revolute", "continuous"))
                      for j in ch.chain]
        self.chain = ch

    def __call__(self, q):
        n = q.shape[0]
        T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        k = 0
        for origin, axis, rev in self.steps:
            T = T @ origin
            if rev:
                th = q[:, k]
                K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                Rm = (np.eye(3)[None] + np.sin(th)[:, None, None] * K[None]
                      + (1 - np.cos(th))[:, None, None] * (K @ K)[None])
                T[:, :3, :3] = T[:, :3, :3] @ Rm
                k += 1
        return T


FK = BatchFK(spec.RETURN_URDF, spec.PADDLE_LINK)


def jac6(q, h=1e-5):
    """Geometric 6x6 Jacobian (linear; angular x 0.15 m) by finite differences, batched."""
    T0 = FK(q)
    J = np.zeros((q.shape[0], 6, 6))
    for j in range(6):
        dq = np.zeros(6)
        dq[j] = h
        T1 = FK(q + dq)
        J[:, :3, j] = (T1[:, :3, 3] - T0[:, :3, 3]) / h
        dR = T1[:, :3, :3] @ np.transpose(T0[:, :3, :3], (0, 2, 1))
        J[:, 3:, j] = 0.15 * np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], -1) / (2 * h)
    return J


def ik(p, n, iters=120):
    """Damped least squares on (centre, normal) from the ready pose, pulled toward it in the null space (the paddle's
    turn about its own normal): the solution on the ready pose's branch. Hardware limits only."""
    N = p.shape[0]
    q = np.broadcast_to(READY, (N, 6)).copy()
    lo, hi = HW[:, 0], HW[:, 1]
    for _ in range(iters):
        T = FK(q)
        r = np.concatenate([T[:, :3, 3] - p, 0.3 * (T[:, :3, 2] - n)], -1)
        J = np.zeros((N, 6, 6))
        for j in range(6):
            dq = np.zeros(6)
            dq[j] = 1e-5
            T1 = FK(q + dq)
            J[:, :, j] = (np.concatenate([T1[:, :3, 3] - p, 0.3 * (T1[:, :3, 2] - n)], -1) - r) / 1e-5
        JJt = J @ np.transpose(J, (0, 2, 1)) + 1e-4 * np.eye(6)[None]
        Jp = np.transpose(J, (0, 2, 1)) @ np.linalg.inv(JJt)  # (N, 6, 6)
        step = -(Jp @ r[..., None])[..., 0]
        null = np.eye(6)[None] - Jp @ J
        step += 0.1 * (null @ (READY - q)[..., None])[..., 0]
        q = np.clip(q + np.clip(step, -0.2, 0.2), lo, hi)
    T = FK(q)
    e_p = np.linalg.norm(T[:, :3, 3] - p, axis=-1)
    e_n = np.degrees(np.arccos(np.clip((T[:, :3, 2] * n).sum(-1), -1, 1)))
    return q, e_p, e_n, T


# --------------------------------------------------------------------------------------------- collisions (MuJoCo)
class Collide:
    """Distances between the collision geoms (convex hulls) with mj_geomDistance: every arm part vs the table (not the
    base / link1, which stand on it) and every pair of arm parts that are not neighbours on the chain. Pairs already
    close at the ready pose (the hulls of a joint's two sides) may come 2 cm closer than at rest (overlap <= 1 cm)."""

    def __init__(self):
        import mujoco
        from mujoco_bounce_scene import build_model

        self.mj = mujoco
        self.m = m = build_model(with_ball=False, urdf=spec.RETURN_URDF)
        self.d = mujoco.MjData(m)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        low = {bid("base_link"), bid("link1")}
        weld = m.body_weldid
        coll = [g for g in range(m.ngeom) if m.geom_group[g] == 0 and g != table]
        self.pairs = [(g, table) for g in coll if m.geom_bodyid[g] not in low]
        for i, a in enumerate(coll):
            for b in coll[i + 1:]:
                wa, wb = weld[m.geom_bodyid[a]], weld[m.geom_bodyid[b]]
                if wa == wb or m.body_parentid[wa] == wb or m.body_parentid[wb] == wa:
                    continue
                if m.geom_bodyid[a] in low and m.geom_bodyid[b] in low:
                    continue
                self.pairs.append((a, b))
        self.ft = np.zeros(6)
        self.allowed = np.zeros(len(self.pairs))
        rest = self._dists(READY)
        # min distance per pair that still counts as CLEARANCE; hull pairs close at rest (a joint's two sides) may come
        # 2 cm closer than at rest, overlapping by at most 1 cm (the hulls are bigger than the parts)
        self.allowed = np.maximum(np.minimum(CLEARANCE, rest - 0.02), np.where(rest < CLEARANCE, -0.01, CLEARANCE))
        self.names = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[a]),
                       mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[b])) for a, b in self.pairs]

    def _dists(self, q):
        self.d.qpos[:6] = q
        self.mj.mj_kinematics(self.m, self.d)
        return np.array([self.mj.mj_geomDistance(self.m, self.d, a, b, 0.10, self.ft) for a, b in self.pairs])

    def clearance(self, q):
        """Smallest effective distance (m, capped at 0.10): >= CLEARANCE = safe, < 0 = collision."""
        return float(np.min(self._dists(q) - self.allowed + CLEARANCE))


# --------------------------------------------------------------------------------------------- the zones
def rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    t = np.radians(deg)
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def in_sector(P, zone):
    r = np.hypot(P[..., 0], P[..., 1])
    phi = np.degrees(np.arctan2(P[..., 1], P[..., 0]))
    return ((r >= zone["r"][0] - 1e-9) & (r <= zone["r"][1] + 1e-9) & (np.abs(phi) <= zone["phi_deg"] + 1e-9)
            & (P[..., 2] >= zone["z"][0] - 1e-9) & (P[..., 2] <= zone["z"][1] + 1e-9))


def sector_candidates(core, G):
    """Sectors (r_in, r_out, +-phi, z band) whose grid points all lie in `core`, biggest top-view area first."""
    out = []
    for rin in np.arange(0.30, 0.47, 0.02):
        for rout in np.arange(0.50, 0.67, 0.02):
            for pm in range(20, 66, 5):
                for zl, zh in ((0.30, 0.35), (0.275, 0.35), (0.30, 0.375), (0.275, 0.375), (0.25, 0.375)):
                    zone = {"r": (rin, rout), "phi_deg": pm, "z": (zl, zh)}
                    m = in_sector(G, zone)
                    if m.any() and core[m].all():
                        out.append((0.5 * np.radians(2 * pm) * (rout ** 2 - rin ** 2), zone))
    return sorted(out, key=lambda a: -a[0])


def main() -> None:
    t0 = time.time()
    c0 = FK(READY[None])[0]
    face0, n0 = c0[:3, 3], c0[:3, 2]
    sig0 = np.linalg.svd(jac6(READY[None])[0], compute_uv=False).min()
    side = np.cross(n0, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    normals = {"ready": n0, "up": rot(side, -AIM_DEG) @ n0, "down": rot(side, AIM_DEG) @ n0,
               "left": rot([0, 0, 1], AIM_DEG) @ n0, "right": rot([0, 0, 1], -AIM_DEG) @ n0}
    G = np.stack(np.meshgrid(XS, YS, ZS, indexing="ij"), -1).reshape(-1, 3)
    print(f"ready face {face0.round(3)}, normal {n0.round(3)}, grid {len(G)} points x {len(normals)} face directions")
    col = Collide()
    cache = ROOT / "logs" / "calib" / "return_workspace_cache.npz"
    res = {}
    if "--reuse" in sys.argv and cache.exists():
        z = np.load(cache)
        res = {name: {k: z[f"{name}_{k}"] for k in ("q", "ok", "margin", "sig", "clr", "rim", "path")} for name in normals}
    for name, n in normals.items():
        if name in res:
            continue
        q, ep, en, T = ik(G, np.broadcast_to(n, G.shape))
        ok = (ep < 0.003) & (en < 2.0)
        margin = np.min(np.minimum(q - HW[:, 0], HW[:, 1] - q), -1)
        sig = np.zeros(len(G))
        sig[ok] = np.linalg.svd(jac6(q[ok]), compute_uv=False).min(-1) / sig0
        # lowest point of the paddle rim
        rim_low = T[:, 2, 3] - R.PADDLE_RADIUS * np.sqrt(np.clip(1 - T[:, 2, 2] ** 2, 0, 1))
        clr = np.full(len(G), -1.0)
        path_ok = np.zeros(len(G), bool)
        for i in np.where(ok)[0]:
            clr[i] = col.clearance(q[i])
            if name == "ready" and clr[i] >= CLEARANCE:
                path_ok[i] = all(col.clearance(READY + s * (q[i] - READY)) >= CLEARANCE * 0.5
                                 for s in (0.2, 0.4, 0.6, 0.8))
        res[name] = dict(q=q, ok=ok, margin=margin, sig=sig, clr=clr, rim=rim_low, path=path_ok)
        print(f"  {name:6s}: reachable {ok.sum()} points ({time.time() - t0:.0f} s)")
    if "--reuse" not in sys.argv or not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **{f"{name}_{k}": v for name, rr in res.items() for k, v in rr.items()})
    shape = (len(XS), len(YS), len(ZS))
    r = res["ready"]
    reach = (r["ok"] & (r["clr"] >= 0.0) & (r["rim"] >= 0.0)).reshape(shape)

    def safe_of(rr, path=None):
        s = rr["ok"] & (rr["margin"] >= JOINT_MARGIN) & (rr["sig"] >= SING_FRAC) & (rr["clr"] >= CLEARANCE) \
            & (rr["rim"] >= TABLE_Z)
        return s if path is None else s & path

    safe = safe_of(r, r["path"]).reshape(shape)
    safe_hit = safe.copy()
    for name in ("down", "left", "right"):  # "up" (face 15 deg more upright) runs J4 out right at the ready pose
        safe_hit &= safe_of(res[name]).reshape(shape)
    # erode the hit set by ERODE (box-shaped structuring element)
    e = int(round(ERODE / GRID))
    from scipy.ndimage import binary_erosion
    core = binary_erosion(safe_hit, structure=np.ones((2 * e + 1,) * 3), border_value=0) if e else safe_hit
    Gs = G.reshape(shape + (3,))
    print("hit-zone candidates (biggest top-view area inside the safe-hit set minus ERODE):")
    for area, zone in sector_candidates(core, Gs)[:8]:
        print(f"  {area:.3f} m^2  r {zone['r'][0]:.2f}-{zone['r'][1]:.2f}  phi +-{zone['phi_deg']}  z {zone['z'][0]:.3f}-{zone['z'][1]:.3f}")
    in_hit = in_sector(G, HIT)
    in_motion = in_sector(G, MOTION)
    hit_ok = bool(core.reshape(-1)[in_hit].all())
    motion_reach = float(reach.reshape(-1)[in_motion].mean())
    motion_safe_frac = float(safe.reshape(-1)[in_motion].mean())
    qs_hit = np.concatenate([res[k]["q"][in_hit & res[k]["ok"]] for k in normals if k != "up"])
    win = np.stack([np.maximum(qs_hit.min(0) - np.radians(STROKE_DEG), HW[:, 0] + JOINT_MARGIN),
                    np.minimum(qs_hit.max(0) + np.radians(STROKE_DEG), HW[:, 1] - JOINT_MARGIN)], 1)
    dq_hit = np.abs(qs_hit - READY).max(0)
    out = {
        "thresholds": {"joint_margin_deg": float(np.degrees(JOINT_MARGIN)), "sing_frac": SING_FRAC, "clearance_m": CLEARANCE,
                       "table_rim_m": TABLE_Z, "aim_deg": AIM_DEG, "erode_m": ERODE, "stroke_deg": STROKE_DEG, "grid_m": GRID},
        "ready_face": face0.round(4).tolist(), "ready_normal": n0.round(4).tolist(),
        "hit_zone": HIT, "hit_zone_inside_safe_minus_erode": hit_ok,
        "motion_zone": MOTION, "motion_zone_reachable_fraction": round(motion_reach, 3),
        "motion_zone_safe_fraction": round(motion_safe_frac, 3),
        "joint_window": np.round(win, 4).tolist(),
        "joint_window_deg": np.degrees(win).round(1).tolist(),
        "max_joint_change_to_reach_hit_zone_deg": np.degrees(dq_hit).round(1).tolist(),
        "reachable_extent": {ax: [float(v.min()), float(v.max())] for ax, v in zip("xyz", G[reach.reshape(-1)].T)},
        "safe_extent": {ax: [float(v.min()), float(v.max())] for ax, v in zip("xyz", G[safe.reshape(-1)].T)},
        "counts": {"reachable": int(reach.sum()), "safe": int(safe.sum()), "safe_hit": int(safe_hit.sum())},
    }
    (ROOT / "logs" / "calib").mkdir(parents=True, exist_ok=True)
    (ROOT / "logs" / "calib" / "return_workspace.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(ROOT / "logs" / "calib" / "return_workspace.npz", xs=XS, ys=YS, zs=ZS, reach=reach, safe=safe,
                        safe_hit=safe_hit, margin=r["margin"].reshape(shape), sig=r["sig"].reshape(shape),
                        clr=r["clr"].reshape(shape), ok=r["ok"].reshape(shape))
    print(json.dumps(out, indent=1))
    figure(reach, safe, safe_hit, face0)
    print(f"done in {time.time() - t0:.0f} s")


def figure(reach, safe, safe_hit, face0):
    """Top view at the hit band's height and the vertical section through the robot's x axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.colors import ListedColormap

    fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
    cmap = ListedColormap(["#fcfcfb", "#e1e0d9", "#b7d3f6", "#5598e7"])
    lev = reach.astype(int) + safe.astype(int) + safe_hit.astype(int)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
    k = int(np.argmin(abs(ZS - np.mean(HIT["z"]))))
    ext = [YS[0] - GRID / 2, YS[-1] + GRID / 2, XS[0] - GRID / 2, XS[-1] + GRID / 2]
    a1.imshow(lev[:, :, k], origin="lower", extent=ext, cmap=cmap, vmin=0, vmax=3, interpolation="nearest", aspect="equal")
    for zone, ls, lab in ((HIT, "-", "hit zone"), (MOTION, "--", "motion zone")):
        ph = np.radians(np.linspace(-zone["phi_deg"], zone["phi_deg"], 60))
        r0, r1 = zone["r"]
        xs = np.r_[r0 * np.cos(ph), r1 * np.cos(ph[::-1]), r0 * np.cos(ph[0])]
        ys = np.r_[r0 * np.sin(ph), r1 * np.sin(ph[::-1]), r0 * np.sin(ph[0])]
        a1.plot(ys, xs, ls, color="#184f95", lw=2)
        a1.text(0.0, r1 + 0.012 if lab == "motion zone" else r1 - 0.012, lab, color="#0d366b", fontsize=10.5, ha="center",
                va="bottom" if lab == "motion zone" else "top", fontweight="bold")
    a1.plot(face0[1], face0[0], "o", color="#e34948", ms=8)
    a1.text(face0[1] + 0.02, face0[0], "paddle ready position", color=INK, fontsize=9, ha="right", va="center")
    a1.plot(0, 0, "s", color=INK, ms=10)
    a1.text(0, -0.04, "base", ha="center", va="top", fontsize=9, color=INK2)
    a1.annotate("", xy=(0, 0.84), xytext=(0, 0.74), arrowprops=dict(arrowstyle="->", color=MUTED))
    a1.text(-0.02, 0.80, "player this way (x 1.0–1.4 m)", fontsize=9, color=INK2, ha="left")
    a1.set_xlim(0.65, -0.62)
    a1.set_ylim(-0.08, 0.86)
    a1.set_xlabel("y (m, + = arm's left)", color=INK2)
    a1.set_ylabel("x (m, toward the player)", color=INK2)
    a1.set_title(f"top view (height z = {ZS[k]:.3f} m)", fontsize=11, color=INK, loc="left")
    j = int(np.argmin(abs(YS - 0.0)))
    a2.imshow(lev[:, j, :].T, origin="lower", extent=[XS[0] - GRID / 2, XS[-1] + GRID / 2, ZS[0] - GRID / 2, ZS[-1] + GRID / 2],
              cmap=cmap, vmin=0, vmax=3, interpolation="nearest", aspect="equal")
    for zone, ls in ((HIT, "-"), (MOTION, "--")):
        r0, r1 = zone["r"]
        z0, z1 = zone["z"]
        a2.plot([r0, r1, r1, r0, r0], [z0, z0, z1, z1, z0], ls, color="#184f95", lw=2)
    a2.axhline(0, color=MUTED, lw=1)
    a2.text(0.72, 0.01, "table", fontsize=9, color=INK2, va="bottom")
    a2.set_xlabel("x (m, vertical section at y = 0, straight ahead)", color=INK2)
    a2.set_ylabel("z（m）", color=INK2)
    a2.set_title("side view (vertical section)", fontsize=11, color=INK, loc="left")
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(color="#e1e0d9", label="reachable (inside hardware limits, no collision, face toward the player)"),
                        Patch(color="#b7d3f6", label="safe (joints ≥ 20° from limits, away from singular poses, clearance ≥ 3 cm)"),
                        Patch(color="#5598e7", label="safe, and the face can turn 15° left / right / down to aim")],
               loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    for a in (a1, a2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=MUTED, labelsize=9)
    fig.suptitle("Where the paddle center can go (ready pose, face tilted back 30° toward the player)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = ROOT / "docs" / "images" / "fig_return_workspace.png"
    fig.savefig(out, dpi=130, facecolor="#fcfcfb")
    print("figure:", out)


if __name__ == "__main__":
    main()
