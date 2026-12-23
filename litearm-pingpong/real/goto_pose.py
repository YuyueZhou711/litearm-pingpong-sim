#!/usr/bin/env python3
"""Move the arm SLOWLY from the folded zero (rest) pose to the catch / bounce start pose, hold it, and bring it back.

    # 1) dry run on the official MuJoCo model (default, no hardware)
    python real/goto_pose.py --viewer
    # 2) real arm (stop every other program that uses can0 first, e.g. the ROS reBotArmController)
    python real/goto_pose.py --backend real
    # 3) from ANY pose: slowly back to the zero pose, then disable the motors
    python real/goto_pose.py --backend real --target rest
    # 4) bounce pose, paddle face leveled (closed loop on the measured joints), then record the D435i (infrared
    #    90 Hz stereo by default, --record-d435 color for colour) + the top camera (tools/two_camera_capture.py +
    #    tools/two_cam_coverage.py), as many times as wanted, all in this terminal
    python real/goto_pose.py --backend real --record 25
    # 5) bounce pose, face levelled, then find the TRUE level with the ball (keys w/s/a/d raise the side it rolls
    #    to by 0.1 deg) or compare the shown tilt with a spirit level on the face
    python real/goto_pose.py --backend real --level-check

Safety:
  * the arm must START at the zero pose (all joints within --zero-tol of 0 rad, the SDK's folded rest pose);
    otherwise the script refuses to move. It never re-zeroes / calibrates a motor.
  * motor 7 (gripper) is never touched: real/config/rebotarm_rs_arm_only.yaml has no gripper group.
  * minimum-jerk moves with a peak joint speed of --max-vel rad/s (default 0.3), MIT kp/kd = SDK defaults.
  * you confirm in the terminal before every move; Ctrl+C at any time = slow move back to the zero pose, then the
    motors are disabled.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

from drivers import MujocoDriver, RealRebotDriver  # noqa: E402

from rebot_lab import spec  # noqa: E402

ARM_ONLY_YAML = ROOT / "real" / "config" / "rebotarm_rs_arm_only.yaml"
TARGETS = {"catch": spec.CATCH.DEFAULT_JOINT_POS, "bounce": spec.BOUNCE.DEFAULT_JOINT_POS, "rest": spec.REST_JOINT_POS,
           "return": spec.RETURN.DEFAULT_JOINT_POS}  # return: the lob rally's ready pose, as the deploy holds it (- d)


def hold(drv, q, seconds: float) -> None:
    t_end = time.time() + seconds
    while time.time() < t_end:
        drv.command(q)
        drv.tick()


def level_paddle(drv, q_home, max_vel: float, real: bool, iters: int = 4):
    """At the bounce home pose the paddle face hangs ~6-7 deg (the pure PD sags under gravity): a ball put on it
    rolls off. Same as real/deploy_bounce.py level_pose: IK for a level face at the same centre, then closed on the
    MEASURED joint angles. True face = FK(q_measured + d); d = the level offset found by the camera calibration
    (logs/bounce/camera_to_base.json, joint space: still valid after moving the camera; 0 in MuJoCo).
    Returns the joint command that holds the face level and the remaining tilt (deg)."""
    import json

    from deploy_bounce import CAL_FILE, Model

    from rebot_lab.carry import frame_from_normal

    model = Model()
    d = np.zeros(6)
    if real and CAL_FILE.exists():
        d = np.radians(np.array(json.loads(CAL_FILE.read_text())["level_offset_deg"], float))
    up = np.array([0.0, 0.0, 1.0])

    def tilt_deg():
        n = model.paddle(drv.state()[1] + d)[1]
        return float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))))

    print(f"leveling the paddle: tilt now {tilt_deg():.1f} deg ...", flush=True)
    p_home = model.paddle(q_home + d)[0]
    q_lev, _ = model.ik.solve(q_home + d, p_home, frame_from_normal(up, np.array([1.0, 0.0, 0.0])), iters=30)
    drv.ramp_to(q_lev - d, max_vel=max_vel)
    hold(drv, q_lev - d, 0.8)
    for _ in range(iters):
        qv = drv.state()[1] + d
        if abs(model.paddle(qv)[1][2]) < 0.99999:
            q_lev = q_lev + model.level_offset(qv, up)
        drv.ramp_to(q_lev - d, max_vel=max_vel)
        hold(drv, q_lev - d, 0.8)
    t = tilt_deg()
    print(f"paddle level: tilt {t:.2f} deg (joint command change vs home: "
          f"{np.round(np.degrees(q_lev - d - q_home), 2)} deg)", flush=True)
    return q_lev - d, t


def level_check(drv, q_hold, max_vel: float, real: bool, start=(0.0, 0.0)) -> None:
    """Find the TRUE level with the ball itself (no load on the arm), or compare with a spirit level.

    Holds the levelled pose and keeps showing the paddle face tilt the arm's kinematics compute from the MEASURED
    joints (same model + offset d as level_paddle), split into robot x / y. Keys (no Enter needed):
        w / s / a / d : the ball rolls forward (+x, away from the base) / back / left (+y) / right
                        -> that side is raised by 0.2 deg (W S A D: 1 deg; up to +-10 deg), closed loop on the
                        measured joints
        0             : back to the kinematic level
        q or Enter    : done (saved to logs/calib/level_check_<time>.json), the arm goes back to the folded pose
    When the ball stays where it is put, the shown tilt is the kinematic tilt of a truly level face.
    With tools/ball_stream.py running it also shows where the CAMERA sees the ball relative to the MODEL's paddle
    centre (paddle frame, ~ robot x / y at this pose): put the ball on the real paddle's centre mark and read how far
    the real centre is from the model's (a new TCP base, a turned paddle, a camera or joint offset all show up here)."""
    import json
    import select
    import socket
    import termios
    import tty

    from deploy_bounce import CAL_FILE, Model

    model = Model()
    d = np.zeros(6)
    if real and CAL_FILE.exists():
        d = np.radians(np.array(json.loads(CAL_FILE.read_text())["level_offset_deg"], float))
    tx, ty = float(start[0]), float(start[1])  # target tilt (deg) vs the kinematic level: + = the +x / +y side lower
    q_cmd = np.asarray(q_hold, float).copy()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # tools/ball_stream.py sends the ball here
    try:
        sock.bind(("127.0.0.1", 9870))
        sock.setblocking(False)
    except OSError:
        sock = None
    balls = []  # (time, x, y, height above the model face) in the model paddle frame, m

    def read_balls():
        while sock is not None:
            try:
                m = json.loads(sock.recv(65536))
            except (BlockingIOError, ValueError):
                break
            if "ball_base" not in m:
                continue
            T = model.chain.fk(drv.state()[1] + d)
            r = np.asarray(m["ball_base"], float) - T[:3, 3]
            balls.append((time.time(), float(r @ T[:3, 0]), float(r @ T[:3, 1]), float(r @ T[:3, 2])))
        del balls[:-400]

    def ball_now(window: float = 1.0):
        b = np.array([x[1:] for x in balls if time.time() - x[0] < window])
        return None if len(b) < 5 else b.mean(0)

    def measured():
        n = model.paddle(drv.state()[1] + d)[1]
        return float(np.degrees(np.arctan2(n[0], n[2]))), float(np.degrees(np.arctan2(n[1], n[2])))

    def words(ax, ay):
        sx = f"前边(+x)低 {ax:.2f}°" if ax >= 0 else f"后边(-x)低 {-ax:.2f}°"
        sy = f"左边(+y)低 {ay:.2f}°" if ay >= 0 else f"右边(-y)低 {-ay:.2f}°"
        return f"{sx}；{sy}"

    def go_to_target():
        nonlocal q_cmd
        n_t = np.array([np.tan(np.radians(tx)), np.tan(np.radians(ty)), 1.0])
        n_t /= np.linalg.norm(n_t)
        for _ in range(3):  # closed on the measured joints, like level_paddle
            q_cmd = q_cmd + model.level_offset(drv.state()[1] + d, n_t)
            drv.ramp_to(q_cmd, max_vel=max_vel)
            hold(drv, q_cmd, 0.5)

    print("\n>>> 找真正的水平：机械臂保持不动，下面一直显示“按关节角算出的拍面倾角”。\n"
          "    【先用鼠标点一下这个终端窗口】，按键才会进到这里（相机的图像窗口会把按键收走）。\n"
          "    状态行：已调 = 相对原来放平调了多少（+ = 前 / 左边更低）；拍面 = 关节角算出的倾斜；球偏 = 相机看到的球离模型拍子中心。\n"
          "    方向：站在机械臂底座后面、面向拍子：前 = 远离底座（+x），左 = +y。\n"
          "    （相机程序 tools/ball_stream.py 开着的话，这一行还会显示相机看到的球相对“模型里的拍子中心”偏多少）\n"
          "    办法 1（推荐，拍子不受力）：把球轻轻放在拍子中心。球往哪边滚，就按哪个键（不用回车）：\n"
          "        w = 往前滚   s = 往后滚（往底座）   a = 往左滚   d = 往右滚\n"
          "      程序把那一边抬高 0.2°；方向键 ↑ ↓ ← → 一次 1°（↑ = 往前滚，↓ = 往后滚，← / → = 往左 / 右滚；最多 ±10°）。\n"
          "      再放球试，直到球放上去不滚。0 = 回到原来的放平。\n"
          "      每按一次机械臂只动一点点（1° 在拍沿只有 1.3 mm），看这一行“已调”的数字确认它变了。\n"
          "    办法 2：水平仪 / 手机放在拍面中心，读数时把这一行的数字一起记下（手机的重量让关节下垂多少，这一行也会跟着变）。\n"
          "    按 q 或回车结束：结果存到 logs/calib/，机械臂回到折叠姿态。", flush=True)
    steps = {"w": (-0.2, 0), "s": (0.2, 0), "a": (0, -0.2), "d": (0, 0.2),
             "UP": (-1.0, 0), "DOWN": (1.0, 0), "LEFT": (0, -1.0), "RIGHT": (0, 1.0),  # arrow keys: 1 deg
             "W": (-1.0, 0), "S": (1.0, 0), "A": (0, -1.0), "D": (0, 1.0)}
    arrows = {"[A": "UP", "[B": "DOWN", "[C": "RIGHT", "[D": "LEFT", "OA": "UP", "OB": "DOWN", "OC": "RIGHT", "OD": "LEFT"}
    if tx != 0.0 or ty != 0.0:
        print(f"  → 先调到起始倾斜：{words(tx, ty)}（相对原来的放平）……", end="", flush=True)
        go_to_target()
        print(" 好了，放球试", flush=True)
    is_tty = sys.stdin.isatty()
    old = termios.tcgetattr(sys.stdin) if is_tty else None
    last = 0.0
    try:
        if is_tty:
            tty.setcbreak(sys.stdin.fileno())  # one key = one action, Ctrl+C still works
        while True:
            drv.command(q_cmd)
            drv.tick()
            read_balls()
            if time.time() - last >= 0.5:
                last = time.time()
                ax, ay = measured()
                b = ball_now()
                bs = "" if b is None else f" | 球偏 前{100 * b[0]:+.1f} 左{100 * b[1]:+.1f}cm"
                # short (wide Chinese characters wrap, and \r only rewrites the last row of a wrapped line)
                print(f"\r已调 前低{tx:+.1f}° 左低{ty:+.1f}° | 拍面 前低{ax:+.2f}° 左低{ay:+.2f}°{bs}   ", end="", flush=True)
            if not select.select([sys.stdin], [], [], 0)[0]:
                continue
            ch = os.read(sys.stdin.fileno(), 1).decode(errors="ignore")  # unbuffered: no key is held back
            if ch == "\x1b":  # an arrow key sends ESC [ A..D (or ESC O A..D)
                seq = ""
                for _ in range(2):
                    if select.select([sys.stdin], [], [], 0.05)[0]:
                        seq += os.read(sys.stdin.fileno(), 1).decode(errors="ignore")
                ch = arrows.get(seq, "")
                if not ch:  # Esc alone / another escape key: ignore
                    continue
            if ch in ("q", "Q", "\n", "\r", ""):
                break
            names = {"UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→"}
            print(f"\n  收到按键 {names.get(ch, ch)}", end="", flush=True)
            if ch == "0":
                tx = ty = 0.0
            elif ch in steps:
                tx = float(np.clip(tx + steps[ch][0], -10.0, 10.0))
                ty = float(np.clip(ty + steps[ch][1], -10.0, 10.0))
            else:
                continue
            print(f"\n  → 调到：{words(tx, ty)}（相对原来的放平）……", end="", flush=True)
            go_to_target()
            print(" 好了，放球再试", flush=True)
    finally:
        if is_tty:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
    ax, ay = measured()
    read_balls()
    b = ball_now(2.0)
    out = ROOT / "logs" / "calib" / f"level_check_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"adjust_from_kinematic_level_deg": {"x": tx, "y": ty},
                               "kinematic_tilt_now_deg": {"x": ax, "y": ay},
                               "sign": "+x: the side away from the base is lower; +y: the left side is lower",
                               "q_cmd": q_cmd.tolist(), "q_meas": drv.state()[1].tolist(), "level_offset_d": d.tolist(),
                               "ball_vs_model_centre_m": None if b is None else
                               {"x": float(b[0]), "y": float(b[1]), "above_face": float(b[2])},
                               "backend": "real" if real else "mujoco"}, indent=1))
    print(f"\n结束：相对原来的放平调了 {words(tx, ty)}；现在关节角算的拍面 {words(ax, ay)}\n保存：{out}")


def ask(prompt: str) -> bool:
    try:
        return input(f"{prompt} [type yes] ").strip().lower() == "yes"
    except EOFError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mujoco", "real"], default="mujoco")
    ap.add_argument("--target", choices=sorted(TARGETS), default="catch")
    ap.add_argument("--max-vel", type=float, default=0.3, help="peak joint speed of the move (rad/s)")
    ap.add_argument("--zero-tol", type=float, default=0.15, help="max |q| (rad) per joint to accept the start pose as zero")
    ap.add_argument("--hw-config", default=str(ARM_ONLY_YAML))
    ap.add_argument("--viewer", action="store_true", help="mujoco: show the viewer")
    ap.add_argument("--record", type=float, default=0.0,
                    help="seconds: at the pose, record the D435i colour + top camera (tools/two_camera_capture.py) "
                         "after an Enter, all in this one terminal")
    ap.add_argument("--record-color", choices=["orange", "cyan"], default="orange")
    ap.add_argument("--record-d435", choices=["ir", "color"], default="ir",
                    help="D435i stream for --record: infrared stereo 90 fps (default) or colour 60 fps")
    ap.add_argument("--light-test", action="store_true",
                    help="at the pose (face levelled): tools/light_test.py -- how well both cameras see the ball under "
                         "each light setup (D435i colour + infrared at several exposures, top camera)")
    ap.add_argument("--level", action="store_true",
                    help="at the pose, level the paddle face (closed loop on the measured joints); on with --record")
    ap.add_argument("--level-check", action="store_true",
                    help="level the face, then find the TRUE level: keys w/s/a/d raise the side the ball rolls to by "
                         "0.1 deg; also shows the face tilt (robot x / y) from the measured joints to compare with a "
                         "spirit level / phone level")
    ap.add_argument("--level-start", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"),
                    help="--level-check: start from this tilt (deg vs the kinematic level; + = the +x / +y side lower)")
    a = ap.parse_args()

    q_goal = np.asarray(TARGETS[a.target], dtype=float)
    if a.target == "return":  # like real/deploy_return.py: the model pose minus the joint leveling offset
        import json

        from deploy_bounce import CAL_FILE

        if a.backend == "real" and CAL_FILE.exists():
            q_goal = q_goal - np.radians(np.array(json.loads(CAL_FILE.read_text())["level_offset_deg"], float))
    if a.backend == "real":
        drv = RealRebotDriver(hw_yaml=a.hw_config, max_joint_speed=1.0)
    else:
        drv = MujocoDriver(realtime=True, viewer=a.viewer, max_joint_speed=1.0)
    print(f"backend: {a.backend} | target '{a.target}' = {np.round(q_goal, 4)} rad | peak speed {a.max_vel} rad/s")
    drv.start()
    try:
        _, q0, _ = drv.state()
        print(f"measured start pose: {np.round(q0, 4)} rad  (deg: {np.round(np.degrees(q0), 1)})")
        if a.backend == "real" and a.target != "rest" and np.any(np.abs(q0) > a.zero_tol):
            bad = [spec.JOINT_NAMES[i] for i in np.nonzero(np.abs(q0) > a.zero_tol)[0]]
            print(f"REFUSING: the arm is not at the zero pose ({', '.join(bad)} > {a.zero_tol} rad). "
                  "Put it back to the folded rest pose (or check the zero calibration) and run again.")
            return
        dq = q_goal - q0
        print(f"move: {np.round(dq, 3)} rad, about {max(0.5, 1.875 * np.max(np.abs(dq)) / a.max_vel):.1f} s")
        if not ask(f"Move to the '{a.target}' pose now? Keep a hand on the emergency stop."):
            print("not moving.")
            return
        drv.ramp_to(q_goal, max_vel=a.max_vel)
        if a.target == "rest":
            print("at the zero pose; disabling the motors (support the arm if it could sag).")
            return
        _, q, _ = drv.state()
        print(f"reached: {np.round(q, 4)} rad, error {np.round(np.degrees(q - q_goal), 2)} deg "
              "(a few degrees on joint3/joint4 = gravity sag of the pure PD, expected)")
        if a.level or a.record > 0 or a.light_test or a.level_check:
            q_goal, _ = level_paddle(drv, q_goal, a.max_vel, real=a.backend == "real")
        if a.level_check:
            level_check(drv, q_goal, a.max_vel, real=a.backend == "real", start=a.level_start)
            return  # finally: slow move back to the zero pose
        if a.light_test:
            import signal
            import subprocess

            py = Path(sys.executable)
            print("\n>>> 拍面已放平，机械臂保持不动。灯光测试：每种灯光拍两次（球拿开 / 球放在拍子中心），"
                  "按屏幕提示做。Ctrl+C 只会停止测试，机械臂不动。", flush=True)
            old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                subprocess.run([str(py), str(ROOT / "tools" / "light_test.py"), "--color", a.record_color], check=False,
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
            finally:
                signal.signal(signal.SIGINT, old_int)
        if a.record > 0:
            import signal
            import subprocess

            py = Path(sys.executable)  # the same environment (pyrealsense2 / OpenCV)
            tools = ROOT / "tools"
            while True:
                d_name = "D435i 红外 90 Hz" if a.record_d435 == "ir" else "D435i 彩色 60 Hz"
                print(f"\n>>> 拍面已放平，机械臂保持不动。接下来录制 {a.record:.0f} 秒（{d_name} + 顶部相机）：按屏幕上的 1) 2) 3) 做，"
                      "一共 3 次回车。录制或处理时按 Ctrl+C 只会停止录制，机械臂不动。", flush=True)
                old_int = signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C goes to the recorder only
                try:
                    restore = lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)  # noqa: E731
                    rc = subprocess.run([str(py), str(tools / "two_camera_capture.py"), "--seconds", str(a.record),
                                         "--color", a.record_color, "--d435", a.record_d435], check=False,
                                        preexec_fn=restore).returncode
                    if rc == 0:  # 1 = stopped before recording: nothing new to analyse
                        calibrated = (ROOT / "logs" / "calib" / "cams_to_base.json").exists() and a.record_d435 == "ir"
                        subprocess.run([str(py), str(tools / ("drop_analysis.py" if calibrated else "two_cam_coverage.py"))],
                                       check=False, preexec_fn=restore)
                finally:
                    signal.signal(signal.SIGINT, old_int)
                again = input("\n>>> 再录一次（比如换了灯光）？输入 y 回车；直接回车 = 机械臂回到折叠姿态: ").strip().lower()
                if again != "y":
                    return  # finally: slow move back to the zero pose
        print("holding the pose. Press Enter to go back to zero (or Ctrl+C).  / 按回车：机械臂回到折叠姿态")
        t_end = None
        try:
            input()
        except EOFError:
            t_end = time.time() + 5.0
        while t_end is not None and time.time() < t_end:
            drv.command(q_goal)
            drv.tick()
    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        drv.shutdown()  # slow move back to the zero pose, then disable


if __name__ == "__main__":
    main()
