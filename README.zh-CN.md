<div align="center">

# LiteArm Ping-Pong · 机械臂零样本 Sim2Real 乒乓球颠球系统

**基于 LiteArm SE + LiteGrip 的 10 分钟+ 连续自主颠球（单球最高 1,908 次连击）**  
**Isaac Lab + Newton（`MJWarp CUDA`）千环境并行强化学习 · MuJoCo 零样本 Sim2Sim · 纯 CPU 50 Hz 真机闭环部署**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Isaac Lab + Newton](https://img.shields.io/badge/RL-Isaac%20Lab%20%2B%20Newton-76B900?logo=nvidia&logoColor=white)](https://github.com/isaac-sim/IsaacLab) [![MuJoCo](https://img.shields.io/badge/Sim2Sim-MuJoCo-00599C)](https://mujoco.org/) [![RealSense D435i](https://img.shields.io/badge/Vision-RealSense%20D435i%2090fps-0071C5)](https://www.intelrealsense.com/) [![Antigravity Robotics](https://img.shields.io/badge/Plugin-Robotics-4285F4)](https://github.com/google-deepmind/robotics-antigravity-plugin)

[English](README.md) | 简体中文

</div>

---

<div align="center">

| 单球最长连续颠球 | 单球最高连续击球 | 90 fps 红外双目追踪 | 真机部署算力 |
| :---: | :---: | :---: | :---: |
| **`10 分 31.8 秒`（`631.8 s`）** | **`1,908 hits`（`1,965` 次反弹）** | **`99.98%` 接受率 · `9–11 ms` 延迟** | **100% 纯 CPU（`NumPy` 50 Hz）** |

</div>

---

## 项目简介

本项目实现了一套端到端的 **零样本 Sim-to-Real 强化学习乒乓球颠球系统**，基于 **LiteArm SE（7-DoF 机械臂）+ LiteGrip 夹爪（稳定夹持 139.1 g 实木直板球拍）+ Intel RealSense D435i（90 fps 红外双目视觉）**。

默认策略 `v3_7750` 在 **Jetson Thor** 上利用 **Isaac Lab + Newton（`MJWarp CUDA`）** 进行 **1,024 并行环境 × 8,500 轮**训练，内置零同步 GPU 向量化闭环 `BallEKF`、连续指令/视觉延迟随机化以及未裁剪动作防饱和奖惩体系。导出时将观测归一化代数融合进轻量级 NumPy MLP（`.npz`，`< 200 KB`），无需微调即可 **Zero-Shot** 通过原生 **MuJoCo** 验证并直接部署到真机，运行时 **0 GPU、0 云端依赖**。

---

## 演示展示

### 真机实拍（LiteArm SE + LiteGrip + RealSense D435i）

<div align="center">
  <strong>零样本真机连续乒乓球颠球实录</strong><br />
  <sub>默认策略 <code>v3_7750</code> · 50 Hz 纯 CPU NumPy 推理 · 真机单球纪录：<strong>631.8 s（10 分 31.8 秒）/ 1,908 次连续击球</strong></sub><br /><br />
  <img src="litearm-pingpong/docs/videos/previews/real_bounce.gif" alt="LiteArm SE 真机乒乓球颠球演示" width="540" /><br />
  <a href="litearm-pingpong/docs/videos/%E4%B9%92%E4%B9%93%E7%90%83%E9%A2%A0%E7%90%83.mp4">▶ 查看完整真机原视频 (3分24秒)</a>
</div>

### 物理仿真演示（`Isaac Lab + Newton` 与 `MuJoCo Sim2Sim`）

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Isaac Lab + Newton（MJWarp CUDA）</strong><br />
      <sub>16 路 GPU 并行仿真 · 全量 Sim2Real DR + GPU <code>BallEKF</code></sub><br /><br />
      <img src="litearm-pingpong/docs/videos/previews/isaaclab_newton_sim.gif" alt="Isaac Lab Newton 并行仿真演示" width="420" /><br />
      <a href="litearm-pingpong/docs/videos/isaaclab_newton_sim.mp4">▶ 查看完整 720p 仿真视频 (14s)</a>
    </td>
    <td align="center" width="50%">
      <strong>MuJoCo 原生 Sim2Sim 验证</strong><br />
      <sub>真机同款 <code>.npz</code> 权重 · <code>apex = 20.0 ± 0.6 cm</code></sub><br /><br />
      <img src="litearm-pingpong/docs/videos/previews/mujoco_sim2sim.gif" alt="MuJoCo Sim2Sim 仿真演示" width="420" /><br />
      <a href="litearm-pingpong/docs/videos/mujoco_sim2sim.mp4">▶ 查看完整 720p 仿真视频 (14s)</a>
    </td>
  </tr>
</table>

---

## 真机实测成绩对比

所有真机数据均使用**同一份 `v3_7750.npz` 权重**，全程 **`0` 控制超时（overrun）**、**`0` 通信错误**：

| 策略 / 档位 | 限速 / 缩放 | 最佳单球成绩 | 弹跳顶点高度 | 居中精度 `(bx, by)` | 拍面倾角（中位 / 峰值） | 核心表现 |
| --- | :---: | ---: | ---: | :---: | :---: | --- |
| 旧权重 `rx180_400` | `1.0 / 0.85` | `22.06 s / 33 hits` | — | 漂移至 `-21 cm` 掉球 | `3.09° / 9.21°` | 旧版基线（动作饱和率 `58.3%`） |
| **`v3_7750`（保守热身）** | `0.75 / 0.85` | `35.0 s / 105 hits` | `15.5 ± 1.0 cm` | `41.3±1.4 / +2.2±1.1 cm` | `2.06° / 5.99°` | 连续两局稳稳撞满 `35 s` 上限 |
| **`v3_7750`（满血救球）** | `1.0 / 1.00` | `239.0 s / 661 hits` | `18.3 ± 2.0 cm` | `43.1±1.1 / -1.0±2.1 cm` | `3.20° / 9.34°` | **3/3 全破 2 分钟**（合计 `584.7 s`）；`±22 cm` 大偏心拉回 |
| **`v3_7750`（稳态长颠）** | **`1.0 / 0.85`** | **`631.8 s / 1,908 hits`** | **`15.9 ± 1.8 cm`** | **`41.1±1.1 / +2.6±1.0 cm`** | **`2.05° / 5.72°`** | **单球 10 分 31.8 秒（1,965 次反弹）**；臂线圈温度 `≤ 39–45°C` |

---

## 系统架构

```mermaid
flowchart LR
  subgraph TRAIN["1. GPU 强化学习训练（Jetson Thor）"]
    SIM["Isaac Lab + Newton<br/>MJWarp CUDA · 1,024 并行环境"]
    EKF_GPU["GPU 向量化 BallEKF<br/>视线噪声 · 延迟 · 丢帧遮挡"]
    PPO["非对称 PPO（8,500 iters）<br/>Actor 27 维 · Critic 75 维 · 观测归一化"]
    SIM --> EKF_GPU --> PPO --> SIM
  end

  subgraph EXPORT["2. 权重融合与 Sim2Sim 门控"]
    FUSE["观测归一化代数融合<br/>.pt → .onnx → .npz（误差 3.5e-14）"]
    MJC["MuJoCo 闭环压测（96 局 × 30 s）<br/>零样本存活率 0% → 75.0%"]
    FUSE --> MJC
  end

  subgraph REAL["3. 纯 CPU 真机实时闭环（50 / 100 Hz）"]
    CAM["RealSense D435i 红外双目<br/>90 fps · 椭圆中心 + 极线 NCC"]
    EKF_REAL["BallEKF + 多候选消歧<br/>延迟 9–11 ms · 0 静态误检"]
    POL["NumPy MLP 策略（50 Hz）<br/>EMA α=0.3 · 限速 ≤ 1.0 rad/s"]
    HW["LiteArm SE（100 Hz USB CDC）<br/>+ LiteGrip 独立保夹（can0 · 20 N）"]
    CAM --> EKF_REAL --> POL --> HW
  end

  PPO --> FUSE
  MJC --> POL
```

### 核心技术亮点

- **闭环 GPU `BallEKF` 与各向异性双目噪声随机化**：训练阶段直接在 GPU 上并行运行 100 Hz `BallEKF`，注入 `4 mm` 各向同性 + `8→20 mm` 相机视线方向深度噪声、`0–60 ms` 视觉延迟、`0–45%` 随机丢帧、`3–6` 帧连续遮挡及 `0–80 ms` 连续控制滞后，从源头消除 Sim-to-Real 感知与相位鸿沟。
- **分关节动作空间与未裁剪防饱和奖励**：将原统一 `0.065 rad` 窗口重构为经 128 顶点零碰撞验证的分关节 `BOUNCE_SPAN = [0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16] rad`，水平 X 轴可达范围从 `4.34 cm` 扩展至 **`10.5 cm`**；对**未裁剪**的 `raw_actions` 直接施加越界平方惩罚，根治 PPO 贴墙作弊，动作饱和率从 **`58.3%` 降至 `4.9%`**（详见 [训练奖励与惩罚设计说明](litearm-pingpong/docs/%E8%AE%AD%E7%BB%83%E5%A5%96%E5%8A%B1%E4%B8%8E%E6%83%A9%E7%BD%9A%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E.md)）。
- **非对称 Actor-Critic 与零开销归一化融合**：Actor 仅观测真机可得的 27 维含噪状态，Critic 享有 75 维特权信息（真值运动学、球旋转、隐藏关节零偏、恢复系数、增益倍率与滞后参数）；导出 `.npz` 时将 `EmpiricalNormalization` 代数融合入首层线性权重（融合误差 `3.55e-14`，Newton↔NumPy 动作误差 `9.54e-7`），真机部署零额外开销。
- **90 fps 红外双目视觉管线（`litearm-pingpong/tools/ball_stream.py`）**：背景差分 + 椭圆中心拟合 + 1D 极线 NCC 亚像素精修，曝光到 UDP 输出端到端仅 **`9–11 ms`**，真机实测观测接受率 **`99.98%`**、静态误拉黑 **`0`**。
- **工程安全与热稳设计**：独立 `systemd` 用户服务独占 `can0` 维持 `20.0 N` 夹持力（上限 `80°C`），空拍自动调平至 `≤ 0.20°`，写入实测载荷前馈（`0.7163 kg`），支持平滑回停去使能；连续高强度颠球 10 分钟以上机械臂最高线圈温度仅 `39–45°C`。

---

## 快速开始

以下命令均在 `litearm-pingpong/` 目录下执行（`cd litearm-pingpong`）。

### 1. 离线回归测试与 MuJoCo 仿真

在任意安装系统 Python（`mujoco`、`numpy`、`pyyaml`、`opencv-python`）的 Linux 主机运行：

```bash
cd litearm-pingpong

# 22 项视觉追踪、计分与双目回放回归测试
python3 -B tools/test_litearm_bounce_tracking.py

# 零样本 MuJoCo 部署管线验证（默认加载 v3_7750.npz）
python3 -B real/litearm_deploy_bounce.py \
  --backend mujoco --max-speed 1.0 --sim-noise --action-scale 0.85 --episodes 5 --max-s 35 --yes

# 4 维 Sim2Real 极限闭环压测（静态偏置、偏心抛球、静球自启、30s EKF+DR）
python3 -B tools/eval_bounce_suite.py \
  deploy/policies/litearm_bounce_penhold139g_rx180_v3_7750.npz --action-scale 1.0 --stress-episodes 48 --stress-s 30
```

### 2. 真机一键启动（LiteArm SE + LiteGrip + D435i）

> **安全红线**：启停 `litegrip-paddle.service` 前务必**人工托住球拍**；真机 `--max-speed <= 1.0`；禁止强杀运行中的部署进程（按 `Ctrl+C` 平滑回停失能）。

```bash
cd litearm-pingpong

# 1) 启动 LiteGrip 独立保夹（务必先托住球拍！）并只读自检机械臂
env XDG_RUNTIME_DIR=/run/user/1000 systemd-run --user --unit=litegrip-paddle --collect \
  /usr/bin/python3 -Bu real/litegrip_hold.py --engage
python3 real/litearm_check.py --port /dev/ttyACM0

# 2) 终端 A — 启动 90 fps D435i 红外双目球追踪推流（UDP 9870/9871）
DISPLAY=:1 python3 -Bu tools/ball_stream.py --show --box logs/calib/ir_ball_box.json

# 3) 终端 B — 影子模式预检（拍子保持水平不动，验证视觉与 EKF）
python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode shadow --port /dev/ttyACM0 --episodes 1 --max-s 10 --yes

# 4) 终端 B — 启动真机稳态长颠档（1.0 rad/s, scale=0.85, 无时间上限）
python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode live --port /dev/ttyACM0 \
  --max-speed 1.0 --action-scale 0.85 --episodes 5 --max-s 0 --yes

#    或满血高弹救球档（scale=1.00，弹跳约 18 cm，大偏心救球范围更广）
python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode live --port /dev/ttyACM0 \
  --max-speed 1.0 --action-scale 1.0 --episodes 5 --max-s 0 --yes
```

### 3. 相机外参重标定（移动 D435i 后）

将橙球粘在球拍红面正中心，保持机械臂失能、LiteGrip 稳定夹持，运行 22 点固定中心种子标定：

```bash
cd litearm-pingpong
DISPLAY=:1 python3 -Bu real/litearm_calibrate_cams.py \
  --port /dev/ttyACM0 --d435-only --no-imu --speed 0.25 \
  --color orange --terminal-confirm --require-grip --tilt-deg=-25,10 --yes
```

> 标定完成后请检查 `logs/calib/ir_ball_box.json`，确保 `g_hi = 255`（保留新测的 `g_lo` 与 `r_ref`），随后撕掉拍面粘球即可开颠。

---

## 仓库目录结构

| 目录 / 文件 | 说明 |
| --- | --- |
| [`litearm-pingpong/source/rebot_lab/tasks/litearm_newton.py`](litearm-pingpong/source/rebot_lab/tasks/litearm_newton.py) | Isaac Lab + Newton（`MJWarp`）1,024 环境 GPU 并行任务、GPU 向量化 `BallEKF`、全量 Sim2Real 域随机化与 14 项奖惩定义。 |
| [`litearm-pingpong/source/rebot_lab/litearm.py`](litearm-pingpong/source/rebot_lab/litearm.py) 与 [`litearm_mjcf.py`](litearm-pingpong/source/rebot_lab/litearm_mjcf.py) | LiteArm SE 7 轴运动学、`Rx180` 拍面几何、分关节 `BOUNCE_SPAN`、实机出厂 PD 增益与共享 `MjSpec` 场景构建。 |
| [`litearm-pingpong/source/rebot_lab/perception/ekf.py`](litearm-pingpong/source/rebot_lab/perception/ekf.py) | 共享 `BallEKF`（各向异性双目视线协方差更新与拍面碰撞反射预测）。 |
| [`litearm-pingpong/real/litearm_deploy_bounce.py`](litearm-pingpong/real/litearm_deploy_bounce.py) | 统一 50 Hz NumPy 部署入口（支持 `--backend real\|mujoco`、`--mode shadow\|live`、自动调平、静态黑名单与平滑回停）。 |
| [`litearm-pingpong/real/litearm_calibrate_cams.py`](litearm-pingpong/real/litearm_calibrate_cams.py) 与 [`litegrip_hold.py`](litearm-pingpong/real/litegrip_hold.py) | 22 点固定中心种子 D435i 外参标定（`LOO max 2.83 mm`）及 `can0` 独立 LiteGrip 保夹守护进程。 |
| [`litearm-pingpong/tools/ball_stream.py`](litearm-pingpong/tools/ball_stream.py) | 90 fps RealSense D435i 红外双目球定位推流（椭圆中心 + 1D 极线 NCC + 置顶状态预览窗）。 |
| [`litearm-pingpong/tools/export_actor.py`](litearm-pingpong/tools/export_actor.py) 与 [`eval_bounce_suite.py`](litearm-pingpong/tools/eval_bounce_suite.py) | 观测归一化代数融合导出工具（`.pt → .onnx → .npz`）与 4 维 MuJoCo Sim2Real 极限压测套件。 |
| [`litearm-pingpong/deploy/policies/`](litearm-pingpong/deploy/policies/) | 默认最优策略 `v3_7750.{npz,onnx,pt}` 及旧版 `rx180_400` 对比/回滚基线。 |
| [`Litearm-SDK/`](Litearm-SDK/) | 内置 LiteArm SE（`litearm-python`）与 LiteGrip（`litegrip-python`）硬件 SDK。 |
| [`litearm-pingpong/docs/`](litearm-pingpong/docs/) 与 [`HANDOFF.md`](litearm-pingpong/HANDOFF.md) | [模型权重层优化方案](litearm-pingpong/docs/%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%E5%B1%82%E4%BC%98%E5%8C%96%E6%96%B9%E6%A1%88.md)、[训练奖励与惩罚设计说明](litearm-pingpong/docs/%E8%AE%AD%E7%BB%83%E5%A5%96%E5%8A%B1%E4%B8%8E%E6%83%A9%E7%BD%9A%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E.md)、[真机运维交接手册](litearm-pingpong/HANDOFF.md)及 `litearm-pingpong/docs/videos/` 演示视频。 |
