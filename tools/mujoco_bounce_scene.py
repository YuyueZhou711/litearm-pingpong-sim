#!/usr/bin/env python3
"""MuJoCo version of the bounce scene, built from the SAME URDF Isaac Lab uses (b601_rs_bounce.urdf).

Used for sim2sim checks of bounce policies and to look at the hardware design without Isaac Sim.

    python tools/mujoco_bounce_scene.py --render logs/bounce_scene.png     # picture of arm + paddle + ball
    python tools/mujoco_bounce_scene.py --drop-test                        # ball restitution on the paddle
    python tools/mujoco_bounce_scene.py --viewer                           # interactive

Contact model: the ball uses MuJoCo's "direct" contact parameters solref = (-stiffness, -damping); the
default (timeconst, dampratio) form cannot reach e ~ 0.85 stably. --drop-test drops the ball on the PD-held
paddle and reports the effective restitution for a few BALL_DAMPING values (independent of drop height),
so you can pick the one that matches what you measured on the real paddle.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab.ball_mjcf import BALL_DAMPING, BALL_STIFFNESS, PHYSICS_DT, add_ball  # noqa: E402,F401
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

B = spec.BOUNCE


def build_model(ball_damp: float = BALL_DAMPING, with_ball: bool = True, cameras: list[dict] | None = None,
                ball_rgba=None, ball_emission: float = 0.0, urdf=None):
    """cameras: extra fixed cameras, dicts with name, pos, xyaxes (MuJoCo convention), fovy (deg)
    ball_rgba / ball_emission: ball appearance for camera tests (e.g. a white ball under IR illumination)."""
    import mujoco

    urdf = urdf or spec.BOUNCE_URDF  # the lob-rally task: spec.RETURN_URDF (same paddle, other joint window)
    text = urdf.read_text()
    urdf_dir = urdf.parent
    tag = (
        f'<mujoco><compiler meshdir="{urdf_dir}" strippath="false" fusestatic="false" '
        'discardvisual="false" balanceinertia="true" autolimits="true"/></mujoco>'
    )
    i = text.index(">", text.index("<robot")) + 1
    s = mujoco.MjSpec.from_string(text[:i] + tag + text[i:])
    s.option.timestep = PHYSICS_DT
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960

    # arm geoms: only collide with the ball / table, never with each other
    for g in s.geoms:
        g.contype, g.conaffinity = 2, 1
    wb = s.worldbody
    wb.add_light(pos=[0.5, -0.5, 2.0], dir=[-0.2, 0.2, -1.0], diffuse=[0.8, 0.8, 0.8])
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.01], rgba=[0.35, 0.4, 0.45, 1],
                contype=1, conaffinity=3)
    if with_ball:
        home = UrdfChain(spec.BOUNCE_URDF, spec.PADDLE_LINK).fk(B.DEFAULT_JOINT_POS)[:3, 3]
        add_ball(wb, home + [0, 0, B.SPAWN_HEIGHT + B.BALL_RADIUS], ball_damp, ball_rgba)
    for n, eff in zip(spec.JOINT_NAMES, spec.EFFORT_LIMIT):
        a = s.add_actuator(name=f"{n}_motor", target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.ctrlrange = [-eff, eff]
        a.ctrllimited = 1
        a.gainprm[0] = 1.0
    wb.add_camera(name="front", pos=[1.05, -0.85, 0.75], xyaxes=[0.63, 0.78, 0, -0.33, 0.27, 0.9])
    for c in cameras or []:
        wb.add_camera(name=c["name"], pos=list(c["pos"]), xyaxes=list(c["xyaxes"]), fovy=float(c["fovy"]))
    if with_ball and ball_emission > 0.0:
        mat = s.add_material(name="ball_mat", emission=float(ball_emission), rgba=list(ball_rgba or [1, 1, 1, 1]))
        for g in s.geoms:
            if g.name == "ball":
                g.material = "ball_mat"
    m = s.compile()
    # MIT-like actuation: kd as (implicitly integrated) joint damping, armature from spec
    for n, kd, arm in zip(spec.JOINT_NAMES, spec.MIT_KD, spec.ARMATURE):
        j = m.joint(n)
        m.dof_damping[j.dofadr[0]] += kd
        m.dof_armature[j.dofadr[0]] = arm
    if with_ball:
        # same crude air drag as Isaac Lab (RigidBodyPropertiesCfg.linear_damping): a = -c * v  ->  d = c * m
        dof = m.jnt_dofadr[m.body_jntadr[m.body("ball").id]]
        m.dof_damping[dof:dof + 3] = B.BALL_LINEAR_DAMPING * B.BALL_MASS
    return m


def pd_ctrl(m, d, q_target):
    for n, kp, eff in zip(spec.JOINT_NAMES, spec.MIT_KP, spec.EFFORT_LIMIT):
        j = m.joint(n)
        d.ctrl[m.actuator(f"{n}_motor").id] = np.clip(kp * (q_target[spec.JOINT_NAMES.index(n)] - d.qpos[j.qposadr[0]]), -eff, eff)


def set_home(m, d):
    import mujoco

    for n, q in zip(spec.JOINT_NAMES, B.DEFAULT_JOINT_POS):
        d.qpos[m.joint(n).qposadr[0]] = q
    mujoco.mj_forward(m, d)


def drop_test(ball_damp: float, drop_h: float = 0.30) -> float:
    import mujoco

    m = build_model(ball_damp)
    d = mujoco.MjData(m)
    set_home(m, d)
    # settle the arm (gravity sag under PD) before dropping
    bid = m.body("ball").id
    ball_q = m.jnt_qposadr[m.body_jntadr[bid]]
    pid = m.body(spec.PADDLE_LINK).id
    for _ in range(1500):
        d.qpos[ball_q:ball_q + 3] = [0, 0, 5.0]
        d.qvel[m.jnt_dofadr[m.body_jntadr[bid]]:][:6] = 0
        pd_ctrl(m, d, B.DEFAULT_JOINT_POS)
        mujoco.mj_step(m, d)
    face = d.xpos[pid].copy()
    d.qpos[ball_q:ball_q + 3] = face + [0, 0, B.BALL_RADIUS + drop_h]
    d.qvel[m.jnt_dofadr[m.body_jntadr[bid]]:][:6] = 0
    apex, rising = None, False
    for _ in range(3000):
        pd_ctrl(m, d, B.DEFAULT_JOINT_POS)
        mujoco.mj_step(m, d)
        vz = d.qvel[m.jnt_dofadr[m.body_jntadr[bid]] + 2]
        if vz > 0.05:
            rising = True
        if rising and vz <= 0:
            apex = d.qpos[ball_q + 2] - B.BALL_RADIUS - d.xpos[pid][2]
            break
    if apex is None:
        return float("nan")
    return float(np.sqrt(max(apex, 0) / drop_h))


def render(path: Path) -> None:
    import mujoco

    m = build_model()
    d = mujoco.MjData(m)
    set_home(m, d)
    r = mujoco.Renderer(m, height=720, width=960)
    r.update_scene(d, camera="front")
    img = r.render()
    path.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    Image.fromarray(img).save(path)
    print(f"saved {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", type=Path)
    ap.add_argument("--drop-test", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()
    if a.render:
        os.environ.setdefault("MUJOCO_GL", "egl")
        render(a.render)
    if a.drop_test:
        for damp in (20.0, 40.0, 60.0, 90.0, 130.0):
            print(f"damping {damp:5.1f} -> restitution {drop_test(damp, 0.15):.3f} (0.15 m drop), "
                  f"{drop_test(damp, 0.40):.3f} (0.40 m drop)")
    if a.viewer:
        import mujoco
        import mujoco.viewer

        m = build_model()
        d = mujoco.MjData(m)
        set_home(m, d)
        with mujoco.viewer.launch_passive(m, d) as v:
            while v.is_running():
                pd_ctrl(m, d, B.DEFAULT_JOINT_POS)
                mujoco.mj_step(m, d)
                v.sync()


if __name__ == "__main__":
    main()
