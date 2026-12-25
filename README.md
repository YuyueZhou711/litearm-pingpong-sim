<div align="center">

# LiteArm Ping-Pong · Zero-Shot Sim2Real Robotic Table Tennis

**Continuous 10+ Minute Autonomous Ping-Pong Bouncing (1,908 Consecutive Hits) on LiteArm SE + LiteGrip**  
**GPU-Parallel RL in Isaac Lab + Newton (`MJWarp CUDA`) · Zero-Shot MuJoCo Sim2Sim · Pure-CPU 50 Hz Real-World Control**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Isaac Lab + Newton](https://img.shields.io/badge/RL-Isaac%20Lab%20%2B%20Newton-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab) [![MuJoCo](https://img.shields.io/badge/Sim2Sim-MuJoCo-00599C)](https://mujoco.org/) [![RealSense D435i](https://img.shields.io/badge/Vision-RealSense%20D435i%2090fps-0071C5)](https://www.intelrealsense.com/) [![Antigravity Robotics](https://img.shields.io/badge/Plugin-Robotics-4285F4)](https://github.com/google-deepmind/robotics-antigravity-plugin)

English | [简体中文](README.zh-CN.md)

</div>

---

<div align="center">

| Longest Single Run | Consecutive Valid Hits | 90 fps IR Tracking | Deploy Compute |
| :---: | :---: | :---: | :---: |
| **`10m 31.8s` (`631.8 s`)** | **`1,908 hits` (`1,965` rebounds)** | **`99.98%` acceptance · `9–11 ms`** | **100% Pure CPU (`NumPy` 50 Hz)** |

</div>

---

## Overview

This repository implements an end-to-end **zero-shot Sim-to-Real reinforcement learning system** for continuous robotic ping-pong bouncing on a **7-DoF LiteArm SE** arm holding a standard penhold paddle (`139.1 g`) via **LiteGrip** (`can0`) with **Intel RealSense D435i** 90 fps infrared stereo perception.

The control policy (`v3_7750`) is trained across **1,024 parallel GPU environments** in **Isaac Lab + Newton (`MJWarp CUDA`)** on **Jetson Thor** with a vectorized closed-loop GPU `BallEKF`, continuous actuator/perception latency randomization, and unclamped anti-saturation rewards. After algebraic observation-normalization fusion into a lightweight NumPy MLP (`.npz`, `< 200 KB`), the exact same policy transfers **zero-shot** to native **MuJoCo** and directly onto the physical robot with **zero GPU or cloud dependency at runtime**.

---

## Demo Showcase

### Real-World Hardware (LiteArm SE + LiteGrip + RealSense D435i)

<div align="center">
  <strong>Zero-Shot Real-Robot Continuous Ping-Pong Bouncing</strong><br />
  <sub>Policy <code>v3_7750</code> · 50 Hz Pure-CPU NumPy Inference · Single-run record: <strong>631.8 s / 1,908 consecutive hits</strong></sub><br /><br />
  <img src="litearm-pingpong/docs/videos/previews/real_bounce.gif" alt="LiteArm SE Real-World Ping-Pong Bouncing" width="540" /><br />
  <a href="litearm-pingpong/docs/videos/%E4%B9%92%E4%B9%93%E7%90%83%E9%A2%A0%E7%90%83.mp4">▶ Full Real-Robot Video (3m 24s)</a>
</div>

### Physics Simulation (`Isaac Lab + Newton` & `MuJoCo Sim2Sim`)

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Isaac Lab + Newton (MJWarp CUDA)</strong><br />
      <sub>16 Parallel GPU Envs under Full Sim2Real DR + GPU <code>BallEKF</code></sub><br /><br />
      <img src="litearm-pingpong/docs/videos/previews/isaaclab_newton_sim.gif" alt="Isaac Lab Newton GPU Parallel Simulation" width="420" /><br />
      <a href="litearm-pingpong/docs/videos/isaaclab_newton_sim.mp4">▶ Full 720p Video (14s)</a>
    </td>
    <td align="center" width="50%">
      <strong>MuJoCo Native Sim2Sim</strong><br />
      <sub>Exact <code>.npz</code> Deployment Policy · <code>apex = 20.0 ± 0.6 cm</code></sub><br /><br />
      <img src="litearm-pingpong/docs/videos/previews/mujoco_sim2sim.gif" alt="MuJoCo Sim2Sim Verification" width="420" /><br />
      <a href="litearm-pingpong/docs/videos/mujoco_sim2sim.mp4">▶ Full 720p Video (14s)</a>
    </td>
  </tr>
</table>

---

## Real-World Performance Benchmarks

All real-robot experiments run with the **identical `v3_7750.npz` checkpoint**, `0` control overruns, and `0` communication errors:

| Mode / Policy | Speed / Scale | Best Single Run | Apex Height | Centering `(bx, by)` | Paddle Tilt (Med / Peak) | Highlights |
| --- | :---: | ---: | ---: | :---: | :---: | --- |
| Legacy `rx180_400` | `1.0 / 0.85` | `22.06 s / 33 hits` | — | Drifts to `-21 cm` | `3.09° / 9.21°` | Old baseline (`58.3%` saturation) |
| **`v3_7750` (Warm-up)** | `0.75 / 0.85` | `35.0 s / 105 hits` | `15.5 ± 1.0 cm` | `41.3±1.4 / +2.2±1.1 cm` | `2.06° / 5.99°` | 2/3 hit `35 s` time cap cleanly |
| **`v3_7750` (Full-Scale)** | `1.0 / 1.00` | `239.0 s / 661 hits` | `18.3 ± 2.0 cm` | `43.1±1.1 / -1.0±2.1 cm` | `3.20° / 9.34°` | **3/3 > 2 min** (`584.7 s` total); recovers `±22 cm` throws |
| **`v3_7750` (Endurance)** | **`1.0 / 0.85`** | **`631.8 s / 1,908 hits`** | **`15.9 ± 1.8 cm`** | **`41.1±1.1 / +2.6±1.0 cm`** | **`2.05° / 5.72°`** | **10m 31.8s continuous** (`1,965` rebounds); arm coil ≤ `39–45°C` |

---

## System Architecture

```mermaid
flowchart LR
  subgraph TRAIN["1. GPU RL Training (Jetson Thor)"]
    SIM["Isaac Lab + Newton<br/>MJWarp CUDA · 1,024 Envs"]
    EKF_GPU["Vectorized GPU BallEKF<br/>Ray Noise · Delay · Dropout"]
    PPO["Asymmetric PPO (8,500 iters)<br/>Actor 27d · Critic 75d · ObsNorm"]
    SIM --> EKF_GPU --> PPO --> SIM
  end

  subgraph EXPORT["2. Fusion & Sim2Sim Gate"]
    FUSE["Algebraic ObsNorm Fusion<br/>.pt → .onnx → .npz (3.5e-14 err)"]
    MJC["MuJoCo Sim2Sim & 96-Ep Stress Suite<br/>Zero-Shot Verification (0% → 75%)"]
    FUSE --> MJC
  end

  subgraph REAL["3. Pure-CPU Real-Robot Runtime (50 / 100 Hz)"]
    CAM["RealSense D435i IR Stereo<br/>90 fps · Ellipse + 1D Epipolar NCC"]
    EKF_REAL["BallEKF + Multi-Candidate Gate<br/>9–11 ms Latency · 0 Static FPs"]
    POL["NumPy MLP Policy (50 Hz)<br/>EMA α=0.3 · Slew Limit ≤ 1.0 rad/s"]
    HW["LiteArm SE (100 Hz USB CDC)<br/>+ LiteGrip Holder (can0 · 20 N)"]
    CAM --> EKF_REAL --> POL --> HW
  end

  PPO --> FUSE
  MJC --> POL
```

### Key Technical Highlights

- **Closed-Loop GPU `BallEKF` & Anisotropic Stereo DR**: Instead of training on clean privileged ball states, the training loop runs a zero-sync vectorized 100 Hz `BallEKF` on GPU with isotropic (`4 mm`) + camera-ray depth noise (`8 → 20 mm`), `0–60 ms` visual delay, `0–45%` frame dropout, `3–6` frame occlusion bursts, and `0–80 ms` continuous actuator command lag.
- **Per-Joint Action Space & Unclamped Anti-Saturation Reward**: Expanding the symmetric `0.065 rad` cap into collision-verified per-joint bounds `BOUNCE_SPAN = [0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16] rad` expands level X reach from `4.34 cm` to **`10.5 cm`**. Penalizing **unclamped** `raw_actions` beyond `0.85` eliminates PPO's clipping-entropy exploit and slashes policy saturation from **`58.3%` → `4.9%`** (full breakdown in [Reward & Penalty Design](litearm-pingpong/docs/%E8%AE%AD%E7%BB%83%E5%A5%96%E5%8A%B1%E4%B8%8E%E6%83%A9%E7%BD%9A%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E.md)).
- **Asymmetric Actor-Critic & Zero-Overhead Normalization Fusion**: The 27-dim Actor trains alongside a 75-dim privileged Critic (true kinematics, ball spin, hidden joint biases, restitution, PD gain scales, and latencies). At export, `EmpiricalNormalization` `(mean, std)` is algebraically folded into the first linear layer (`max_action_error = 9.54e-7`, fusion error `3.55e-14`), keeping the deployed `.npz` interface completely raw and dependency-free.
- **90 fps IR Stereo Vision (`litearm-pingpong/tools/ball_stream.py`)**: Background-subtracted dual-IR candidate extraction with ellipse centroids and 1D epipolar NCC sub-pixel refinement delivers `~9–11 ms` exposure-to-UDP latency, `99.98%` measurement acceptance, and zero static false positives.
- **Hardware Safety & Thermal Margin**: Independent `systemd` CAN gripper holder (`litegrip-paddle.service`, `20.0 N`, thermal ceiling `80°C`), `0.20°` empty-paddle auto-leveling, firmware payload gravity compensation (`0.7163 kg`), smooth ramp-to-park teardown, and `≤ 45°C` arm coil temperatures after 10+ minutes of continuous play.

---

## Quick Start

All commands below run from `litearm-pingpong/` (`cd litearm-pingpong`).

### 1. Offline Verification & MuJoCo Simulation

Run on any Linux workstation with `/usr/bin/python3` (`mujoco`, `numpy`, `pyyaml`, `opencv-python`):

```bash
cd litearm-pingpong

# 22-test tracking, scoring & stereo replay regression suite
python3 -B tools/test_litearm_bounce_tracking.py

# Zero-shot MuJoCo deployment pipeline verification (default policy: v3_7750.npz)
python3 -B real/litearm_deploy_bounce.py \
  --backend mujoco --max-speed 1.0 --sim-noise --action-scale 0.85 --episodes 5 --max-s 35 --yes

# Full 4-axis Sim2Real stress suite (static bias, eccentric tosses, rest-start, 30s EKF+DR)
python3 -B tools/eval_bounce_suite.py \
  deploy/policies/litearm_bounce_penhold139g_rx180_v3_7750.npz --action-scale 1.0 --stress-episodes 48 --stress-s 30
```

### 2. Real-Robot Deployment (LiteArm SE + LiteGrip + D435i)

> **Safety Rules**: Always support the paddle by hand before starting/stopping `litegrip-paddle.service`; keep `--max-speed <= 1.0`; never kill an active deployment with `SIGKILL` (use `Ctrl+C` for smooth ramp-to-park).

```bash
cd litearm-pingpong

# 1) Engage LiteGrip paddle holder (support paddle by hand!) & verify arm health
env XDG_RUNTIME_DIR=/run/user/1000 systemd-run --user --unit=litegrip-paddle --collect \
  /usr/bin/python3 -Bu real/litegrip_hold.py --engage
python3 real/litearm_check.py --port /dev/ttyACM0

# 2) Terminal A — Start 90 fps D435i IR stereo ball stream (UDP 9870/9871)
DISPLAY=:1 python3 -Bu tools/ball_stream.py --show --box logs/calib/ir_ball_box.json

# 3) Terminal B — Shadow preflight first (arm holds level ready pose, verifies EKF)
python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode shadow --port /dev/ttyACM0 --episodes 1 --max-s 10 --yes

# 4) Terminal B — Live endurance mode (1.0 rad/s, scale=0.85, unlimited duration)
python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode live --port /dev/ttyACM0 \
  --max-speed 1.0 --action-scale 0.85 --episodes 5 --max-s 0 --yes

#    Or full-scale high-bounce / wide-recovery mode (scale=1.00)
python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode live --port /dev/ttyACM0 \
  --max-speed 1.0 --action-scale 1.0 --episodes 5 --max-s 0 --yes
```

### 3. Extrinsic Camera Calibration (After Moving D435i)

Tape an orange ball to the center of the red paddle face, keep the arm disabled with LiteGrip engaged, and run the 22-point fixed-seed calibration:

```bash
cd litearm-pingpong
DISPLAY=:1 python3 -Bu real/litearm_calibrate_cams.py \
  --port /dev/ttyACM0 --d435-only --no-imu --speed 0.25 \
  --color orange --terminal-confirm --require-grip --tilt-deg=-25,10 --yes
```

> Verify `logs/calib/ir_ball_box.json` afterward so `g_hi` stays `255` (preserving the newly measured `g_lo` and `r_ref`), then remove the taped ball before streaming.

---

## Repository Structure

| Directory / File | Description |
| --- | --- |
| [`litearm-pingpong/source/rebot_lab/tasks/litearm_newton.py`](litearm-pingpong/source/rebot_lab/tasks/litearm_newton.py) | Isaac Lab + Newton (`MJWarp`) 1,024-env GPU RL task, vectorized `BallEKF`, full Sim2Real DR, curriculum, and 14-term reward/penalty suite. |
| [`litearm-pingpong/source/rebot_lab/litearm.py`](litearm-pingpong/source/rebot_lab/litearm.py) & [`litearm_mjcf.py`](litearm-pingpong/source/rebot_lab/litearm_mjcf.py) | LiteArm SE 7-DoF kinematics, `Rx180` paddle geometry, `BOUNCE_SPAN`, factory PD gains, and shared MuJoCo/Newton `MjSpec` builder. |
| [`litearm-pingpong/source/rebot_lab/perception/ekf.py`](litearm-pingpong/source/rebot_lab/perception/ekf.py) | Shared `BallEKF` with anisotropic stereo ray covariance and paddle impact reflection. |
| [`litearm-pingpong/real/litearm_deploy_bounce.py`](litearm-pingpong/real/litearm_deploy_bounce.py) | Unified 50 Hz NumPy deployment script (`--backend real\|mujoco`, `--mode shadow\|live`, auto-leveling, static blacklist, smooth park). |
| [`litearm-pingpong/real/litearm_calibrate_cams.py`](litearm-pingpong/real/litearm_calibrate_cams.py) & [`litegrip_hold.py`](litearm-pingpong/real/litegrip_hold.py) | 22-point fixed-center D435i extrinsic calibration (`LOO max 2.83 mm`) and standalone `can0` LiteGrip paddle-holding daemon. |
| [`litearm-pingpong/tools/ball_stream.py`](litearm-pingpong/tools/ball_stream.py) | 90 fps RealSense D435i IR stereo tracker (ellipse center + 1D epipolar NCC) with topmost HUD preview window. |
| [`litearm-pingpong/tools/export_actor.py`](litearm-pingpong/tools/export_actor.py) & [`eval_bounce_suite.py`](litearm-pingpong/tools/eval_bounce_suite.py) | Algebraic `EmpiricalNormalization` fusion exporter (`.pt → .onnx → .npz`) and 4-axis MuJoCo Sim2Real stress benchmark. |
| [`litearm-pingpong/deploy/policies/`](litearm-pingpong/deploy/policies/) | Exported `v3_7750.{npz,onnx,pt}` default policy and legacy `rx180_400` rollback baseline. |
| [`Litearm-SDK/`](Litearm-SDK/) | Bundled LiteArm SE (`litearm-python`) and LiteGrip (`litegrip-python`) hardware SDKs. |
| [`litearm-pingpong/docs/`](litearm-pingpong/docs/) & [`HANDOFF.md`](litearm-pingpong/HANDOFF.md) | [Optimization Design](litearm-pingpong/docs/%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%E5%B1%82%E4%BC%98%E5%8C%96%E6%96%B9%E6%A1%88.md), [Reward & Penalty Guide](litearm-pingpong/docs/%E8%AE%AD%E7%BB%83%E5%A5%96%E5%8A%B1%E4%B8%8E%E6%83%A9%E7%BD%9A%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E.md), [Real-World Runbook](litearm-pingpong/HANDOFF.md), and demo videos in `litearm-pingpong/docs/videos/`. |
