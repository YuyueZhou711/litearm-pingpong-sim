# Joint and frame metadata

Reference: PyRUA's deployed `RoboDojo/Assets/Robots/litearm/litearm.urdf`.
All axes below are in their joint frame, after the URDF origin rotation.

| Joint | Axis | Limit (rad) |
|---|---|---|
| joint1 | 0 0 1 | -2.827 .. 2.827 |
| joint2 | 0 0 1 | -1.745 .. 1.745 |
| joint3 | 0 0 1 | -2.827 .. 2.827 |
| joint4 | 0 0 1 | -3.089 .. 0.035 |
| joint5 | 0 0 1 | -2.827 .. 2.827 |
| joint6 | 0 0 -1 | -1.571 .. 1.571 |
| joint7 | 0 0 1 | -1.571 .. 1.571 |

- Home: `[-1.204, -0.6622, 0.2572, -2.957, 2.2126, 0.437, 0.651]` rad.
- Logical `gripper` / `gripper_left`: per-finger opening, 0 .. 0.0425 m.
- Reference physical slider: `q_pyrua = 0.0425 - q_logical`.
- The left finger follows the right, with one equality and one actuator.
- Flange: `ee_link`; gripper base is +0.0641 m along flange +Z.
- `grasp_tcp` aliases PyRUA's `tcp_link`: +0.0665 m along gripper +Z,
  RPY `[-pi/2, -pi/2, 0]`. TCP +X is approach and +Y is the finger axis.
- `camera_link` is attached to `ee_link` at `[0, -0.06, 0]` m with the TCP rotation.

URDF, MJCF and GLB derive from the same source. Simulation actuator gains and
friction are numerical settings, not measured hardware dynamics.
