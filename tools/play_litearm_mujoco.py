#!/usr/bin/env python3
"""Live local WebGL viewer for the native MuJoCo LiteArm bounce benchmark."""

import argparse
import time
from collections import deque
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
import viser

from sim2sim_litearm_bounce import BALL, ROOT, POLICY, arm, episode, load_inputs, spec


def add_scene(server, model):
    scene = server.scene
    scene.add_grid("/ground", width=2, height=2, cell_size=0.05, section_size=0.25)
    frames = {}
    for i in range(model.ngeom):
        geom = model.geom(i)
        if geom.group[0] != 1 and geom.name not in ("face", "handle", "ball"):
            continue
        body = int(geom.bodyid[0])
        path = f"/link_{body}"
        if body not in frames:
            frames[body] = scene.add_frame(path, show_axes=False)
        name = path + "/" + geom.name
        color = tuple((geom.rgba[:3] * 255).astype(int).tolist())
        pose = dict(position=geom.pos, wxyz=geom.quat, color=color)
        if geom.name == "ball":
            scene.add_icosphere(name, radius=BALL.BALL_RADIUS, **pose)
        elif geom.name == "handle":
            scene.add_box(name, dimensions=2 * geom.size, **pose)
        elif geom.name == "face":
            disk = trimesh.creation.cylinder(radius=geom.size[0], height=2 * geom.size[1], sections=64)
            scene.add_mesh_simple(name, disk.vertices, disk.faces, **pose)
        elif geom.type[0] == mj.mjtGeom.mjGEOM_MESH:
            mesh = int(geom.dataid[0])
            v = model.mesh_vertadr[mesh]
            f = model.mesh_faceadr[mesh]
            scene.add_mesh_simple(name, model.mesh_vert[v:v + model.mesh_vertnum[mesh]],
                                  model.mesh_face[f:f + model.mesh_facenum[mesh]], **pose)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8773)
    parser.add_argument("--trace", type=Path, default=ROOT / "examples/penhold_trace.npz")
    parser.add_argument("--actor", type=Path, default=POLICY)
    args = parser.parse_args()
    model, actor, trace = load_inputs(args.trace, args.actor)
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="LiteArm · MuJoCo")
    server.initial_camera.position = (0.78, -1.04, 0.70)
    server.initial_camera.look_at = (0.19, 0.0, 0.35)
    server.initial_camera.fov = 0.78
    frames = add_scene(server, model)
    trail = server.scene.add_line_segments("/trail", np.zeros((1, 2, 3)), colors=(239, 145, 24), line_width=3)
    server.gui.add_markdown(f"**独立 MuJoCo {mj.__version__}** · 七轴颠球  \n`{args.actor.name}`")
    status = server.gui.add_markdown("等待连接")
    paused = server.gui.add_checkbox("暂停", initial_value=False)
    speed = server.gui.add_slider("播放倍速", 0.25, 1.0, 0.25, 1.0)
    long_run = server.gui.add_checkbox("15 秒长回合（下回合生效）", initial_value=True)
    rest_start = server.gui.add_checkbox("静止起球 rest（下回合生效）", initial_value=False)
    path = deque(maxlen=12)
    deadline = time.monotonic()

    def draw(data, hits):
        nonlocal deadline
        while paused.value or not server.get_clients():
            time.sleep(0.1)
            deadline = time.monotonic()
        path.append(data.qpos[7:10].copy())
        with server.atomic():
            for body, frame in frames.items():
                frame.position = data.xpos[body].copy()
                frame.wxyz = data.xquat[body].copy()
            points = np.array(path)
            trail.visible = len(path) > 1
            if trail.visible:
                trail.points = np.stack([points[:-1], points[1:]], axis=1)
            if len(path) == 1 or round(data.time / spec.CONTROL_DT) % 5 == 0:
                height = data.qpos[9] - arm.READY_CENTER[2] - BALL.BALL_RADIUS
                status.content = (f"回合 {index + 1} · {data.time:.1f} s · **{hits} 次有效颠球**\n\n"
                                  f"球底相对准备拍面 {100 * height:.1f} cm · 顶点目标 20 cm")
        deadline = max(deadline + spec.CONTROL_DT / speed.value, time.monotonic())
        time.sleep(max(0.0, deadline - time.monotonic()))

    try:
        index = 0
        while True:
            path.clear()
            case = "rest" if rest_start.value else ("long" if long_run.value else "paired")
            row = episode(model, actor, trace, index, case, draw)
            print(index, case, row["hits"], row["stop"], flush=True)
            index = (index + 1) % len(trace["hits"])
    finally:
        server.stop()


if __name__ == "__main__":
    main()
