# LiteArm SE 真机乒乓球颠球 Handoff

> **当前最高纪录（`v3_7750`，`2026-12-25`）**：
>
> - **稳态长颠档（`1.0 rad/s, scale=0.85`）**：单球连续 **`631.8 s`（10 分 31.8 秒）/ `1,965 rebounds` / `1,908 hits`**（`apex 15.9 ± 1.8 cm`）；前次记录 **`356.5 s / 1,078 hits`**（`apex 15.4 ± 1.1 cm`，横向波动 `±1.0 cm`，中位倾角 **`2.05°`**，视觉接受率 `99.98%`，`0` overrun）。
> - **满血救球档（`1.0 rad/s, scale=1.00`）**：3 局全破 2 分钟（`130.3 / 239.0 / 215.4 s`），合计 **`584.7 s / 1,683 rebounds / 1,620 hits`**，`apex 18.0–18.3 cm`，`±15–22 cm` 大偏心球均可稳定拉回。
> - **运行主机**：Linux 纯 CPU 部署机（`/home/hzh/Code/Pingpong - litearm/litearm-pingpong`，相机与机械臂必须本机直连）；Thor（`nextform@192.168.31.180:/home/nextform/pingpong`）仅负责训练与导出。
> - **关联文档**：[模型权重层优化方案](docs/%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%E5%B1%82%E4%BC%98%E5%8C%96%E6%96%B9%E6%A1%88.md) ｜ [训练奖励与惩罚设计说明](docs/%E8%AE%AD%E7%BB%83%E5%A5%96%E5%8A%B1%E4%B8%8E%E6%83%A9%E7%BD%9A%E8%AE%BE%E8%AE%A1%E8%AF%B4%E6%98%8E.md) ｜ [历史阻塞归档](<docs/Past%20block.md>)

---

## 1. 真机一键启动步骤

工作目录：

```bash
cd "/home/hzh/Code/Pingpong - litearm/litearm-pingpong"
```

> **安全红线**：
>
> 1. 启动/重启/停止 `litegrip-paddle.service` 前**必须人工托住球拍**；
> 2. 严禁强杀正在持拍运行的部署进程（用 `Ctrl+C` 平滑停放并失能）；
> 3. 真机 `--max-speed <= 1.0`，禁止启用 `--rest-start`。

### Step 1：保夹与机械臂自检

```bash
# 1) 查看 LiteGrip 保夹状态（要求 active、stable=true、coil_c < 80）
env XDG_RUNTIME_DIR=/run/user/1000 systemctl --user status litegrip-paddle.service
cat logs/litearm/grip_status.json

# 若保夹未运行，先人工托住球拍再启动：
env XDG_RUNTIME_DIR=/run/user/1000 systemctl --user reset-failed litegrip-paddle.service 2>/dev/null || true
env XDG_RUNTIME_DIR=/run/user/1000 systemd-run --user --unit=litegrip-paddle --collect \
  /usr/bin/python3 -Bu "/home/hzh/Code/Pingpong - litearm/litearm-pingpong/real/litegrip_hold.py" --engage

# 2) 机械臂只读自检（确认 faults=[]、法兰 FK delta=0.00 mm）
/usr/bin/python3 real/litearm_check.py --port /dev/ttyACM0
```

### Step 2：启动视觉推流（终端 A）

```bash
DISPLAY=:1 /usr/bin/python3 -Bu tools/ball_stream.py \
  --show --box logs/calib/ir_ball_box.json
```

确认输出：相机与标定吻合、球半径约 `12.1 px`、亮度 `30–255`、UDP 发送至 `127.0.0.1:9870`，且置顶预览窗已弹出。

### Step 3：启动颠球部署（终端 B，默认策略 `v3_7750`）

```bash
# （推荐首次/换环境先跑）影子模式预检：拍子不动，仅验证追踪与 EKF
/usr/bin/python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode shadow --port /dev/ttyACM0 --episodes 1 --max-s 10 --yes

# 档位 1（推荐·稳态长颠）：1.0 rad/s, scale=0.85, 无时间上限（实测 356.5 s / 1,078 hits）
/usr/bin/python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode live --port /dev/ttyACM0 \
  --max-speed 1.0 --action-scale 0.85 --episodes 3 --max-s 0 --yes

# 档位 2（满血·高弹大范围救球）：1.0 rad/s, scale=1.00, 无时间上限（实测 apex 18 cm, ±22 cm 拉回）
/usr/bin/python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode live --port /dev/ttyACM0 \
  --max-speed 1.0 --action-scale 1.0 --episodes 3 --max-s 0 --yes

# 档位 3（保守热身）：0.75 rad/s, scale=0.85
/usr/bin/python3 -Bu real/litearm_deploy_bounce.py \
  --backend real --mode live --port /dev/ttyACM0 \
  --max-speed 0.75 --action-scale 0.85 --episodes 3 --max-s 35 --yes
```

### Step 4：安全收工

```bash
# 1) 终端 B 正常结束或 Ctrl+C，确认机械臂已平滑停放并打印 disabled and closed
# 2) 终端 A Ctrl+C 关闭 ball_stream.py
# 3) 【务必先用手托住球拍】再停止 LiteGrip 保夹：
env XDG_RUNTIME_DIR=/run/user/1000 systemctl --user stop litegrip-paddle.service
```

---

## 2. 真机实测对比

| 日志时间                      | 策略 / 视角                            | 速度 / 缩放              |                                   最佳单回合 | 汇总与核心指标                                                                                                              |
| ----------------------------- | -------------------------------------- | ------------------------ | -------------------------------------------: | --------------------------------------------------------------------------------------------------------------------------- |
| `20261223_114306`           | 旧权重 `rx180_400`                   | `1.0 / 0.85`           |               `22.06 s / 65 reb / 33 hits` | 旧基线（5 局合计 `58.64 s / 89 hits`）                                                                                    |
| `20261225_150009`           | **`v3_7750`** + `+Y` 新标定  | `0.75 / 0.85`          |             `35.00 s / 109 reb / 105 hits` | EP2/EP3 连撞 35 s 上限，`apex 15.5 ± 1.0 cm`，倾角中位 `2.06°`                                                        |
| **`20261225_150517`** | **`v3_7750`**（`--max-s 0`） | **`1.0 / 0.85`** | **`356.5 s / 1100 reb / 1078 hits`** | **单球纪录：`bx 41.1±1.1 / by +2.6±1.0 cm`，`apex 15.4±1.1 cm`，倾角中位 `2.05°`，臂最高 `39°C`**        |
| **`20261225_152233`** | **`v3_7750`**（`--max-s 0`） | **`1.0 / 1.00`** |   **`239.0 s / 682 reb / 661 hits`** | **3/3 全破 2 分钟，总计 `584.7 s / 1620 hits`，`apex 18.0–18.3 cm`，`±15–22 cm` 偏心拉回，臂最高 `45°C`** |
| **`20261225_155840`** | **`v3_7750`**（`--max-s 0`） | **`1.0 / 0.85`** | **`631.8 s / 1965 reb / 1908 hits`** | **新纪录 10 分 31.8 秒！EP1 `95.8 s / 284 hits`，EP2 `631.8 s / 1908 hits`，`apex 15.9 ± 1.8 cm`** |

---

## 3. 相机重标定与离线验证命令

### 相机移位后重标定（`+Y` 视角）

前提：机械臂已失能、LiteGrip 保夹正常、**橙球粘在拍面红面正中央**、相机固定不动。

```bash
DISPLAY=:1 /usr/bin/python3 -Bu real/litearm_calibrate_cams.py \
  --port /dev/ttyACM0 --d435-only --no-imu --speed 0.25 \
  --color orange --terminal-confirm --require-grip --tilt-deg=-25,10 --yes
```

> **重标后必做**：检查 `logs/calib/ir_ball_box.json`，脚本会自动根据静态 IR 帧改写 `g_hi`，务必将 `g_hi` 放宽回 **`255`**（保留新测的 `g_lo` 与 `r_ref`），防止球弹高靠近顶灯时被截断。标完后撕掉拍面粘的球。

### 离线回归与仿真验证

```bash
# 22 项跟踪/计分/双目回放回归
/usr/bin/python3 -B tools/test_litearm_bounce_tracking.py

# MuJoCo 部署管线验证
/usr/bin/python3 -B real/litearm_deploy_bounce.py \
  --backend mujoco --max-speed 1.0 --sim-noise --action-scale 0.85 --episodes 5 --max-s 35 --yes

# 4 维 Sim2Real 极限压测套件
/usr/bin/python3 -B tools/eval_bounce_suite.py \
  deploy/policies/litearm_bounce_penhold139g_rx180_v3_7750.npz --action-scale 1.0 --stress-episodes 48 --stress-s 30
```

---

## 4. 当前有效配置速查

| 模块           | 当前有效值（2026-12-25）                                                                                                                                                                                                   |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 默认策略       | `deploy/policies/litearm_bounce_penhold139g_rx180_v3_7750.npz`（融合观测归一化，内嵌 `BOUNCE_SPAN=[0.10, 0.20, 0.16, 0.15, 0.10, 0.10, 0.16]`；旧 `rx180_400.npz` 保留可 `--policy` 回滚）                         |
| 相机外参       | `logs/calib/cams_to_base.json`（`2026-12-25 14:32`，`+Y` 视角面向黑木纹背板；22/22 内点，`reproj max=1.96 px`，`LOO max=2.83 mm`，`cam_pos (+0.500, +0.717, +0.378) m`，`face_normal_grasp_tcp=[0, 0, -1]`） |
| 红外球框       | `logs/calib/ir_ball_box.json`：`{"g_lo": 30, "g_hi": 255, "r_ref": 12.08}`；IR 曝光 `1400 µs`、增益 `80`                                                                                                          |
| 机械臂与负载   | `Litearm1.14.0-7J`（`/dev/ttyACM0`），负载 `0.7163 kg / com (0, 0, 0.088) m`，`READY_CENTER=[0.44, 0.0, 0.36] m`，调平容差 `0.20°`                                                                              |
| LiteGrip 保夹  | `real/litegrip_hold.py` 独占 `can0`，夹持力 `20.0 N`，温度上限 `80°C`，`check_grip()` 要求 `age < 0.5 s` 且 `stable=true`                                                                                   |
| 控制与跟踪门控 | `MAX_MEAS_AGE=0.150 s`、`BALL_LOST_TIMEOUT=0.300 s`、`OUT_OF_REACH_M=0.25`、`BELOW_PADDLE_M=-0.05`、`--max-s 0` 不限时长                                                                                         |
| Python 环境    | 本机 `/usr/bin/python3`（`mujoco/numpy/cv2/pyrealsense2/serial`）+ `DISPLAY=:1`；Thor 训练环境 `/home/nextform/pingpong/IsaacLab/.venv/bin/python`                                                                 |

---

## 5. 关键日志与高频排查

- **最新真机日志**：
  - `scale=0.85` 新纪录（`631.8 s / 1,908 hits`）：`logs/litearm/deploy/bounce_live_20261225_155840.csv`
  - `scale=0.85` 稳态纪录（`356.5 s / 1,078 hits`）：`logs/litearm/deploy/bounce_live_20261225_150517.csv`
  - `scale=1.00` 三连（`584.7 s / 1,620 hits`）：`logs/litearm/deploy/bounce_live_20261225_152233.csv`
  - 标定数据：`logs/calib/litearm_extrinsic_20261225_142954/`
  - Thor `v3` 训练目录：`/home/nextform/pingpong/litearm-pingpong/logs/rsl_rl/litearm_newton_bounce/2026-12-25_00-52-02_penhold139g_rx180_v3_1024x8500/`
- **高频排查**：
  1. `No LiteGrip hold feedback` / `age` 超时：先托住球拍，检查 `systemctl --user status litegrip-paddle.service` 与 `logs/litearm/grip_status.json` 后重启。
  2. D435i 运行久了报 `Frame didn't arrive within 2000`：USB 偶发掉帧，重新执行 Step 2 重启 `ball_stream.py` 即可无缝续接。
  3. 放球不识别：核对 `logs/calib/ir_ball_box.json`（应为 `g_lo=30, g_hi=255, r_ref=12.08`）与黑色背板未移位。
  4. `/dev/ttyACM0` 找不到或偶发 `get_firmware 无应答`：确认串口号（可能变为 `/dev/ttyACM1`）并重跑 `litearm_check.py`。
  5. 启动核对 `span` 日志：`v3_7750` 应显示 `span=[0.1, 0.2, 0.16, 0.15, 0.1, 0.1, 0.16]`，切勿与旧权重窗口混用。
