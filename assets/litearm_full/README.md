# LiteArm SE + LiteGrip simulation assets

These assets reproduce the deployed robot in
`RoboDojo/Assets/Robots/litearm`.
`PROVENANCE.json` records the original URDF and mesh SHA256 hashes.

- `urdf/pyrua.urdf`: unchanged reference URDF.
- `urdf/litearm_with_gripper.urdf`: identical geometry and arm FK, with the existing
  PhyAgentOS opening coordinates and a `grasp_tcp` alias for `tcp_link`.
- `meshes/`: original STL meshes plus OBJ conversions. The gripper OBJ base is
  named `gripper_base.obj` to avoid a MuJoCo basename collision with the arm base.
- `mjcf/robot.xml`: robot only; `mjcf/scene.xml`: robot, blocks and two cameras.
- `glb/litearm_litegrip.glb`: preview rebuilt from the same reference at home.

This replaces the earlier `Link1..Link7` model, which has different dimensions,
axes, limits, gripper mounting and TCP from PyRUA's LiteArm SE.

The public `gripper` coordinate remains per-finger opening in meters, 0 closed
through 0.0425 open. PyRUA's closing slider coordinate is `0.0425 - gripper`.
Nominal total commanded opening is `2 * gripper`; CAD pad clearance is not a
hardware calibration. TCP +X is approach, +Y is the finger axis.

Rebuild and validation commands are in
`../../examples/03_workflows/litearm_full_sim/README.md`.


For MuJoCo 3.3.7 contact dynamics, each finger uses separate body/pad box
colliders; the original STL visual geometry and inertial values are retained.
These collision approximations replace the single convex mesh hull, which can
bridge the finger recess and permit slipping during lift. See the workflow's
`fix_gripper_contacts.py` and `validate_grasp_dynamics.py`.
