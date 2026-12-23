"""Construct the shared P2/P3 simulation scene from the local SE MJCF."""

import mujoco as mj
import numpy as np

from . import ball_mjcf as scene
from . import litearm as arm
from . import spec

BALL = spec.BOUNCE


def build_spec(with_ball=True):
    """Modify an in-memory copy. Keep the source position servos and gravity compensation."""
    model = mj.MjSpec.from_file(str(arm.MJCF))
    model.option.timestep = scene.PHYSICS_DT
    model.delete(model.equality("finger_coupling"))
    model.delete(model.actuator("gripper"))
    # Align actuator PD gains and torque ceilings with measured real LiteArm SE factory firmware values.
    for name, kp, kd, tau in zip(arm.JOINT_NAMES, arm.REAL_KP, arm.REAL_KD, arm.REAL_TAU_MAX):
        act = model.actuator(name)
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -kd
        act.forcerange[:] = [-tau, tau]
    for name in ("gripper", "gripper_left"):
        slider = model.joint(name)
        if not slider.range[0] <= arm.FINGER_OPENING <= slider.range[1]:
            raise ValueError("Invalid LiteGrip opening")
        # Both slider frames in this MJCF are unrotated relative to the gripper base.
        if not np.allclose(slider.parent.quat, [1, 0, 0, 0]):
            raise ValueError("Unexpected LiteGrip slider orientation")
        slider.parent.pos[:] += slider.axis * arm.FINGER_OPENING
        model.delete(slider)

    # Physical LiteGrip is bolted +90 deg about ee_link +Z relative to robot.xml; rotate gripper_base by
    # Rz(+90 deg) so the fingers clamp the paddle handle vertically (top-bottom), and counter-rotate tcp_link
    # by Rz(-90 deg) so grasp_tcp stays aligned with URDF FK while paddle uses arm.TCP_TO_FACE_QUAT = Rx(180 deg).
    def _qmul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array([
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ])

    s = np.sqrt(0.5)
    gripper_base = model.body("gripper_base")
    gripper_base.quat[:] = _qmul([s, 0.0, 0.0, s], gripper_base.quat)
    tcp_link = model.body("tcp_link")
    tcp_link.quat[:] = _qmul([s, 0.0, 0.0, -s], tcp_link.quat)

    paddle = model.body(arm.TCP).add_body(
        name=spec.PADDLE_LINK, pos=arm.TCP_TO_FACE, quat=arm.TCP_TO_FACE_QUAT, gravcomp=1
    )
    half_height = arm.FACE_THICKNESS / 2
    # Red rubber playable face (145.2 x 148.5 mm, 10.5 mm thick), top surface at paddle z = 0.
    paddle.add_geom(name="face", type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, -half_height],
                    size=[arm.FACE_RADIUS, half_height, 0], mass=arm.FACE_MASS,
                    friction=[0.4, 0.005, 0.0001], rgba=[0.85, 0.12, 0.10, 1])
    # Penhold handle resting against gripper crossbar: spans [butt, butt + HANDLE_LENGTH] along paddle +X,
    # centered vertically on the blade midline (z = -half_height).
    face_x_in_tcp = float(arm.TCP_TO_FACE[0])
    handle_center_x = (arm.HANDLE_BUTT_X + arm.HANDLE_LENGTH / 2) - face_x_in_tcp
    paddle.add_geom(name="handle", type=mj.mjtGeom.mjGEOM_BOX,
                    pos=[handle_center_x, 0, -half_height],
                    size=[arm.HANDLE_LENGTH / 2, arm.HANDLE_WIDTH / 2, arm.HANDLE_THICKNESS / 2],
                    mass=arm.HANDLE_MASS, rgba=[0.30, 0.22, 0.15, 1])
    # Exclude rigid welded self-contacts between the clamped paddle handle and the fixed gripper bodies.
    for other in ("gripper_base", "gripper_slider_link1", "gripper_slider_link2"):
        model.add_exclude(bodyname1=spec.PADDLE_LINK, bodyname2=other)
    world = model.worldbody
    world.add_light(pos=[0.5, -0.5, 1.2], dir=[-0.25, 0.45, -1.0], diffuse=[0.85, 0.85, 0.85])
    world.add_light(pos=[0.1, 0.45, 0.9], dir=[0.05, -0.55, -1.0], diffuse=[0.5, 0.5, 0.5])
    world.add_geom(name="table", type=mj.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01],
                   rgba=[0.35, 0.4, 0.45, 1])
    if with_ball:
        scene.add_ball(world, arm.READY_CENTER + [0, 0, BALL.BALL_RADIUS + BALL.SPAWN_HEIGHT])

    return model


def build_model(with_ball=True):
    m = build_spec(with_ball).compile()
    for index, name in enumerate(arm.JOINT_NAMES):
        joint = m.joint(name)
        if (joint.qposadr[0] != index or joint.dofadr[0] != index or m.actuator(name).id != index
                or m.actuator_trnid[index, 0] != joint.id):
            raise ValueError(f"Unexpected LiteArm joint or actuator order at {name}")
    if (m.nu != len(arm.JOINT_NAMES) or m.nv != m.nu + (6 if with_ball else 0)
            or m.nq != m.nu + (7 if with_ball else 0)):
        raise ValueError("Unexpected number of actuators or free joints")
    if with_ball:
        # Same thin-shell inertia and linear drag as real/balance_ball.py's SimRig.
        m.body("ball").inertia[:] = 2 / 3 * BALL.BALL_MASS * BALL.BALL_RADIUS ** 2
        m.dof_damping[m.nu:m.nu + 3] = BALL.BALL_LINEAR_DAMPING * BALL.BALL_MASS
        mj.mj_setConst(m, mj.MjData(m))
    return m
