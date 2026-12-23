#!/usr/bin/env python3
"""Generate the training URDFs from the official SDK URDF.

    python tools/make_urdf.py                         # -> assets/b601_rs/urdf/b601_rs_reach.urdf
    python tools/make_urdf.py --task bounce           # -> assets/b601_rs/urdf/b601_rs_bounce.urdf
    python tools/make_urdf.py --task bounce --paddle-mass 0.101   # after weighing the paddle (+ its 4 M2.5 sets)

reach:
  * joint1..6 limits <- spec.REACH.JOINT_LIMITS (Isaac Lab rescales actions to the asset's joint limits and
    the deploy script uses the same numbers, so they MUST come from one place)
  * gripper fingers (prismatic) -> fixed: the arm keeps exactly 6 actuated joints, finger mass is kept
bounce (paddle on the gripper's two TCP bases, gripper locked closed, hardware/make_tools.py):
  * joint1..6 limits <- spec.BOUNCE.JOINT_LIMITS
  * gripper kept; fingers (prismatic) -> fixed at the closed position; the removed soft fingers' meshes are
    dropped (visual + collision), their inertia is kept (it is an aggregate in the SDK URDF)
  * new fixed link "paddle" under gripper_end: frame at the center of the playing face (+z = face normal,
    +x = tool axis, same axes as gripper_end), collision = flat cylinder (clean ball contacts),
    visuals = paddle + the two bases. Mass / COM / inertia: hardware/out/paddle_print_props.json (real Bambu
    Studio toolpaths + mounting hardware, hardware/print_props.py) when it exists, else CAD x PRINT_FILL.
    --paddle-mass (weighed) rescales the printed part, keeping the hardware.
Everything else (measured link masses / inertias, joint axes and signs) is untouched.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import _rpy_to_mat, mat_to_rpy  # noqa: E402

PRINT_FILL = 0.8  # fallback only: printed mass / solid mass when paddle_print_props.json is missing
BOLTS_KG = 0.004  # fallback only: 4x M2.5x12 + nuts + washers (the paddle itself is one printed piece)
PRINT_PROPS = spec.PROJECT_ROOT / "hardware" / "out" / "paddle_print_props.json"  # hardware/print_props.py


def _fmt(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def _set_limits(robot: ET.Element, limits: np.ndarray) -> None:
    lim_by_name = dict(zip(spec.JOINT_NAMES, limits))
    found = set()
    for joint in robot.findall("joint"):
        name = joint.get("name")
        if name in lim_by_name:
            lo, hi = lim_by_name[name]
            joint.find("limit").set("lower", f"{lo:.6g}")
            joint.find("limit").set("upper", f"{hi:.6g}")
            found.add(name)
    if found != set(spec.JOINT_NAMES):
        raise SystemExit(f"joints missing in source URDF: {sorted(set(spec.JOINT_NAMES) - found)}")


def _fix_fingers(robot: ET.Element) -> None:
    for joint in robot.findall("joint"):
        if joint.get("type") == "prismatic":
            joint.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics", "mimic"):
                for el in joint.findall(tag):
                    joint.remove(el)


def _remove_subtree(robot: ET.Element, root_link: str) -> None:
    children = {}
    for j in robot.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j)
    todo, links = [root_link], set()
    while todo:
        link = todo.pop()
        links.add(link)
        todo += [j.find("child").get("link") for j in children.get(link, [])]
    for j in list(robot.findall("joint")):
        if j.find("child").get("link") in links:
            robot.remove(j)
    for lk in list(robot.findall("link")):
        if lk.get("name") in links:
            robot.remove(lk)


def _drop_finger_meshes(robot: ET.Element) -> None:
    for link in robot.findall("link"):
        if link.get("name") in ("gripper_left", "gripper_right"):
            for tag in ("visual", "collision"):
                for el in list(link.findall(tag)):
                    mesh = el.find("geometry/mesh")
                    if mesh is not None and ("pla_" in mesh.get("filename") or "gripper_" in mesh.get("filename")):
                        link.remove(el)


def _combine(parts) -> tuple[float, np.ndarray, np.ndarray]:
    """(mass, com, inertia about own com) list -> combined body (parallel-axis theorem)."""
    m = sum(pm for pm, _, _ in parts)
    c = sum(pm * np.asarray(pc) for pm, pc, _ in parts) / m
    I = np.zeros((3, 3))
    for pm, pc, pI in parts:
        d = np.asarray(pc) - c
        I += np.asarray(pI) + pm * (d @ d * np.eye(3) - np.outer(d, d))
    return m, c, I


def _paddle_inertial(paddle_mass: float | None) -> tuple[float, np.ndarray, np.ndarray, str]:
    """Mass (kg), COM (gripper_end, m), inertia about the COM (kg m2) of everything rigidly on the paddle link."""
    if PRINT_PROPS.exists():
        pp = json.loads(PRINT_PROPS.read_text())
        part, hw = pp["printed_part"], pp["hardware"]
        mp = part["mass_kg"]
        src = f"slicer toolpaths ({pp['slicer']['filament']}, {pp['slicer']['overrides']})"
        if paddle_mass is not None:  # weighed: same distribution, printed part rescaled to the scale reading
            mp, src = paddle_mass - hw["mass_kg"], f"weighed {paddle_mass * 1e3:.1f} g, distribution from the slicer"
        k = mp / part["mass_kg"]
        m, c, I = _combine([(mp, part["com_gripper_end_m"], np.array(part["inertia_com_kgm2"]) * k),
                            (hw["mass_kg"], hw["com_gripper_end_m"], hw["inertia_com_kgm2"])])
        return m, c, I, src
    solid = json.loads(spec.TOOL_PROPS.read_text())["paddle_tcp"]
    m = paddle_mass if paddle_mass is not None else PRINT_FILL * solid["mass_kg_solid"] + BOLTS_KG
    I = np.array(solid["inertia_com_kgm2_solid"]) * m / solid["mass_kg_solid"]
    return m, np.array(solid["com_m"]), I, "CAD, uniform density (run hardware/print_props.py for real values)"


def _fwd_inertial(paddle_mass: float | None) -> tuple[float, np.ndarray, np.ndarray, str]:
    """Forward-facing paddle (not printed yet): CAD solid scaled by the face-up paddle's printed / solid mass ratio."""
    props = json.loads(spec.TOOL_PROPS.read_text())
    solid = props["paddle_fwd"]
    fill, src = PRINT_FILL, "CAD x fill 0.8"
    if PRINT_PROPS.exists():
        pp = json.loads(PRINT_PROPS.read_text())
        fill = pp["printed_part"]["mass_kg"] / props["paddle_tcp"]["mass_kg_solid"]
        src = f"CAD x {fill:.2f} (printed / solid of the face-up paddle)"
    m = paddle_mass if paddle_mass is not None else fill * solid["mass_kg_solid"] + BOLTS_KG
    if paddle_mass is not None:
        src = f"weighed {paddle_mass * 1e3:.1f} g, CAD distribution"
    I = np.array(solid["inertia_com_kgm2_solid"]) * m / solid["mass_kg_solid"]
    return m, np.array(solid["com_m"]), I, src


def _add_paddle(robot: ET.Element, paddle_mass: float | None, kind: str = "tcp") -> dict:
    """kind 'tcp': the face-up bounce paddle (paddle frame axes == gripper_end axes). 'fwd': the forward-facing
    paddle (hardware/make_tools.py --fwd): face normal = gripper_end +x, so the paddle frame is turned +90 deg about y
    (its +z = the face normal, as everywhere else in this project)."""
    props = json.loads(spec.TOOL_PROPS.read_text())
    fr = props["frames_gripper_end_m"]
    if kind == "fwd":
        p = np.array(fr["paddle_fwd_face_center"])
        Rj = _rpy_to_mat(0.0, np.pi / 2, 0.0)  # paddle axes in gripper_end: z -> +x
        m_paddle, com, I_ge, src = _fwd_inertial(paddle_mass)
        # collision 25 mm thick BEHIND the face (the neck and ribs are there anyway): a 4-7 m/s relative impact must
        # not push the ball through a thin plate (PhysX GPU has no CCD); the face itself is unchanged
        meshes, t, radius = ("paddle_fwd", "tcp_bases"), 0.025, fr["paddle_radius"]
    else:
        p = np.array(fr["paddle_face_center"])
        Rj = np.eye(3)
        m_paddle, com, I_ge, src = _paddle_inertial(paddle_mass)
        meshes, t, radius = ("paddle_tcp", "tcp_bases"), fr["paddle_collision_thickness"], fr["paddle_radius"]
    com_p = Rj.T @ (com - p)
    I_p = Rj.T @ I_ge @ Rj

    link = ET.SubElement(robot, "link", name=spec.PADDLE_LINK)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=_fmt(com_p), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{m_paddle:.6g}")
    ET.SubElement(
        inertial, "inertia",
        ixx=f"{I_p[0, 0]:.6g}", ixy=f"{I_p[0, 1]:.6g}", ixz=f"{I_p[0, 2]:.6g}",
        iyy=f"{I_p[1, 1]:.6g}", iyz=f"{I_p[1, 2]:.6g}", izz=f"{I_p[2, 2]:.6g}",
    )
    for mesh in meshes:  # meshes are in the gripper_end frame: visual origin = inverse of the joint transform
        vis = ET.SubElement(link, "visual")
        ET.SubElement(vis, "origin", xyz=_fmt(-Rj.T @ p), rpy=_fmt(np.array(mat_to_rpy(Rj.T))))
        geo = ET.SubElement(vis, "geometry")
        ET.SubElement(geo, "mesh", filename=f"../meshes/tools/{mesh}.stl")
    col = ET.SubElement(link, "collision")
    ET.SubElement(col, "origin", xyz=f"0 0 {-t / 2:.6g}", rpy="0 0 0")
    geo = ET.SubElement(col, "geometry")
    ET.SubElement(geo, "cylinder", radius=f"{radius:.6g}", length=f"{t:.6g}")

    joint = ET.SubElement(robot, "joint", name="j_paddle", type="fixed")
    ET.SubElement(joint, "origin", xyz=_fmt(p), rpy=_fmt(np.array(mat_to_rpy(Rj))))
    ET.SubElement(joint, "parent", link=spec.EE_LINK)
    ET.SubElement(joint, "child", link=spec.PADDLE_LINK)
    return {"paddle_mass": m_paddle, "com_paddle": com_p, "inertia": I_p, "source": src}


def _copy_meshes(robot: ET.Element, src: Path, out: Path) -> int:
    src_mesh_root = src.parent.parent / "meshes"
    dst_mesh_root = out.parent.parent / "meshes"
    n = 0
    for mesh in robot.iter("mesh"):
        rel = mesh.get("filename")
        if not rel.startswith("../meshes/"):
            raise SystemExit(f"unexpected mesh path {rel!r}, expected '../meshes/...'")
        if rel.startswith("../meshes/tools/"):
            continue  # written by hardware/make_tools.py
        s = src_mesh_root / rel[len("../meshes/"):]
        d = dst_mesh_root / rel[len("../meshes/"):]
        d.parent.mkdir(parents=True, exist_ok=True)
        if not d.exists() or d.stat().st_size != s.stat().st_size:
            shutil.copyfile(s, d)
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["reach", "bounce", "return", "return_fwd", "return_v4"], default="reach")
    parser.add_argument("--src", type=Path, default=spec.SDK_URDF)
    parser.add_argument("--paddle-mass", type=float, default=None,
                        help="weighed one-piece paddle + its 4 M2.5x12 bolts/nuts/washers (kg)")
    args = parser.parse_args()

    if args.task == "return_v4":  # return URDF (same paddle, same meshes) with the narrower joint window
        tree = ET.parse(spec.RETURN_URDF)
        robot = tree.getroot()
        robot.set("name", "b601_rs_return_v4")
        _set_limits(robot, spec.RETURN_V4.JOINT_LIMITS)
        ET.indent(tree, space="  ")
        header = ("<!-- GENERATED by tools/make_urdf.py (task=return_v4) from the return URDF: the v4 joint window\n"
                  "     (tools/return_workspace.py). Do not edit by hand. -->\n")
        spec.RETURN_V4_URDF.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + header
                                       + ET.tostring(robot, encoding="unicode") + "\n")
        print(f"wrote {spec.RETURN_V4_URDF.relative_to(spec.PROJECT_ROOT)}")
        for joint in robot.findall("joint"):
            lim = joint.find("limit")
            if lim is not None and joint.get("type") == "revolute":
                print(f"  {joint.get('name'):16s} [{lim.get('lower')}, {lim.get('upper')}]")
        return
    src: Path = args.src.resolve()
    out = {"reach": spec.REACH_URDF, "bounce": spec.BOUNCE_URDF, "return": spec.RETURN_URDF,
           "return_fwd": spec.RETURN_FWD_URDF}[args.task]
    tree = ET.parse(src)
    robot = tree.getroot()
    robot.set("name", f"b601_rs_{args.task}")
    info = {}
    if args.task == "reach":
        _set_limits(robot, spec.REACH.JOINT_LIMITS)
        _fix_fingers(robot)
    elif args.task == "bounce":
        _set_limits(robot, spec.BOUNCE.JOINT_LIMITS)
        _fix_fingers(robot)
        _drop_finger_meshes(robot)
        info = _add_paddle(robot, args.paddle_mass)
    elif args.task == "return":  # lob rally: the SAME face-up paddle, the joint window of spec.RETURN
        _set_limits(robot, spec.RETURN.JOINT_LIMITS)
        _fix_fingers(robot)
        _drop_finger_meshes(robot)
        info = _add_paddle(robot, args.paddle_mass)
    else:  # option: the forward-facing paddle (hardware/make_tools.py --fwd), full joint range
        _set_limits(robot, spec.URDF_JOINT_LIMITS)
        _fix_fingers(robot)
        _drop_finger_meshes(robot)
        info = _add_paddle(robot, args.paddle_mass, kind="fwd")

    n_copied = _copy_meshes(robot, src, out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    header = (
        f"<!-- GENERATED by tools/make_urdf.py (task={args.task}) from {src.relative_to(spec.PROJECT_ROOT)}.\n"
        "     Do not edit by hand: change source/rebot_lab/spec.py (or hardware/make_tools.py) and re-run. -->\n"
    )
    out.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + header + ET.tostring(robot, encoding="unicode") + "\n")

    print(f"wrote {out.relative_to(spec.PROJECT_ROOT)}  (meshes copied: {n_copied})")
    for joint in robot.findall("joint"):
        lim = joint.find("limit")
        rng = f"[{lim.get('lower')}, {lim.get('upper')}]" if lim is not None else ""
        print(f"  {joint.get('name'):16s} {joint.get('type'):9s} {rng}")
    if info:
        print(f"  paddle link {info['paddle_mass'] * 1000:.1f} g, COM in paddle frame "
              f"{np.round(info['com_paddle'] * 1000, 2)} mm  <- {info['source']}")
        print("  inertia about COM (kg m2):", np.array2string(info["inertia"], precision=4))


if __name__ == "__main__":
    main()
