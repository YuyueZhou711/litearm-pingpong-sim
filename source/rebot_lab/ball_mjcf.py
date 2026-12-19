"""Shared contact and integration constants for the two arm models."""

from .spec import BOUNCE as B

PHYSICS_DT = 0.0005
# Contact duration ~ pi / sqrt(stiffness): 1e6 -> ~3 ms (a real ping-pong impact is ~1 ms).
# A soft contact (3e4 -> 18 ms) lets the rising paddle keep pushing the ball and adds energy: the same policy
# then bounced the ball 0.33 m instead of 0.20 m. Keep the contact short.
BALL_STIFFNESS = 1.0e6
BALL_DAMPING = 90.0  # --drop-test: effective e ~ 0.82 = middle of spec.BOUNCE.BALL_RESTITUTION (20 -> 0.91, 40 -> 0.88, 60 -> 0.86, 90 -> 0.82)


def add_ball(world, position, ball_damp=BALL_DAMPING, ball_rgba=None):
    """Shared free ball and contact model. The caller supplies its world-frame center."""
    import mujoco

    ball = world.add_body(name="ball", pos=position)
    ball.add_freejoint()
    ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[B.BALL_RADIUS, 0, 0], mass=B.BALL_MASS,
                  rgba=list(ball_rgba) if ball_rgba is not None else [1.0, 0.5, 0.0, 1], contype=1, conaffinity=3,
                  condim=3, friction=[0.3, 0.005, 0.0001],
                  solref=[-BALL_STIFFNESS, -ball_damp], solimp=[0.95, 0.99, 0.001, 0.5, 2],
                  solmix=1e4)  # ball contact parameters dominate the mix with the paddle
