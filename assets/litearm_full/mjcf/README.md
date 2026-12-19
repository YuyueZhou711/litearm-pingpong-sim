# MuJoCo models

`robot.xml` contains the robot only. `scene.xml` includes `litearm_gripper.xml`,
which adds three blocks, the floor, overhead and wrist cameras, and a home keyframe.
Meshes are OBJ conversions of PyRUA STL files; geometry is not simplified.
