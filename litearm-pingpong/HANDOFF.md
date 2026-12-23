# LiteArm SE 真机乒乓球颠球 Handoff

> **目标**：真机连续完成 **10 次颠球**（当前最好：Live 3 轮 `rebounds` **1 / 2 / 2**，`hits` **0 / 1 / 1**）。
> **更新**：2026-12-22 16:45　纯 CPU 部署（Linux `192.168.55.100`，目录 `/home/hzh/Code/Pingpong - litearm/litearm-pingpong`）。相机与机械臂必须同机直连，不跨 Wi-Fi。Thor（`192.168.55.1`，`nextform@/home/nextform/pingpong`）仅负责训练与导出。

---

## 1. 当前状态（16:45）

- **机械臂**：已失能、无故障（16:43:45 只读复核 `mode=INIT enabled=False faults=[] flags=[]`，停放 `q=[-0.7066, -1.7481, -0.1181, -3.1046, -1.9472, 0.1665, 0.5560] rad`）。
- **相机 / 进程**：D435i 已关闭，无 `ball_stream.py` 或部署进程。
- **LiteGrip 保夹**：`litegrip-paddle.service` active（PID 88948，15:08 启动），`20.0 N`、`22.78 mm`、`stable=true`、**线圈 `51°C` / MOS `43°C`（保护阈值 `55°C`）**。
- **策略 / 标定 / 回归**：Rx180 默认策略已就绪；Rx180 22 点外参已通过验收（14:36）；14 项离线跟踪回归测试通过（16:45）。

---

## 2. 达成 10 次颠球的卡点与下一步

### 当前卡点

1. **跟踪断链（最大瓶颈）**：16:05 Live 3 轮均因 `ball lost (camera)` 退出（末次有效曝光距退出 `73.19 / 77.96 / 62.98 ms`，超过 `60 ms` 上限）。帧号连续、非相机掉帧。
   - 第 1 轮出现拍面下方误拒；第 2/3 轮落点已偏离拍心 `75 / 60 mm`（逼近拍缘）；第 3 轮末次观测后失配。
   - 第 2/3 轮第 1 次反弹速度 `1.10 / 1.27 m/s`（低于 `1.4 m/s`），第 2 次 `1.69 / 1.90 m/s`（击球时拍面上升 `0.54 / 0.52 m/s`）。
2. **调平漂移与 `rest_gate` 未触发**：16:43 静球 Shadow #2 调平 `0.689 → 0.382 → 0.143°`（上限 `0.15°`，仅剩 `0.007°` 余量），等待期间升至 `0.155°` 触发 `RuntimeError` 回停；`drop_gate` 为 `no_track 628 / settling 83 / no_rest 62 / rolling 5`，从未达到 `rest`。
3. **静球自启代码状态**：16:44 双目末帧操作者手指仍在球上，当前程序无法检测人手；`--backend real --rest-start --remote-feed` 目前**尚未**在代码中禁用。
4. **顶部视野与温升余量紧**：`z = 0.60 m` 球顶出画（`top = -3.4 px`）；保夹线圈 `51°C` 距 `55°C` 阈值仅剩 `4°C`。

### 优先执行顺序

1. **定位跟踪断链**：对齐 16:05 Live CSV 与相机帧记录，区分漏检、拍缘出界与误拒；必要时用 `--record-stereo` 新录 Live 双目原图定位。
2. **修复静球路径（若采用拍面水平自启）**：分析 16:43 双目与日志，解决 `0.143° → 0.155°` 倾角余量与 `rest_gate` 未触发问题；决定是否禁用真机 `--rest-start` 或补齐外部放球装置方案。
3. **验证 Shadow → 推进 Live**：Shadow 3 轮触发稳定且无连续拒帧/失配后，跑 Live（维持 `--max-speed 0.75`，暂不提速不重训），分开看 `rebounds` 与 `hits`，迭代到连续 **10 次**。若高抛频繁出顶，再微调 D435i 仰角并重标。

---

## 3. 常用命令

工作目录：`"/home/hzh/Code/Pingpong - litearm/litearm-pingpong"`

### 检查与保夹

```bash
# 机械臂只读检查
python3 real/litearm_check.py --port /dev/ttyACM0

# 保夹状态（要求 active、stable=true、time.monotonic() - monotonic < 0.5 s）
env XDG_RUNTIME_DIR=/run/user/1000 systemctl --user status litegrip-paddle.service
cat logs/litearm/grip_status.json

# 停止（会释放夹爪） / 重启保夹
env XDG_RUNTIME_DIR=/run/user/1000 systemctl --user stop litegrip-paddle.service
env XDG_RUNTIME_DIR=/run/user/1000 systemd-run --user --unit=litegrip-paddle --collect \
  /usr/bin/python3 -Bu "/home/hzh/Code/Pingpong - litearm/litearm-pingpong/real/litegrip_hold.py" --engage
```

### 运行部署（双终端）

```bash
# 终端 A：视觉推流（UDP 9870 发球 / 9871 收 bounce_phase, learn_empty）
env DISPLAY=:1 python3 -Bu tools/ball_stream.py --box logs/calib/ir_ball_box.json --cue --record-stereo
# 可选：--show（红外预览）、--no-send（仅相机自检）、--test-cue（仅测提示窗）、--replay <目录>（离线回放）

# 终端 B：Stage 2 Shadow（视觉闭环，不挥拍）
python3 -Bu real/litearm_deploy_bounce.py --backend real --mode shadow \
  --port /dev/ttyACM0 --episodes 3 --max-s 15 --yes

# 终端 B：Stage 3 Live（真机颠球，保守限速 0.75 rad/s）
python3 -Bu real/litearm_deploy_bounce.py --backend real --mode live \
  --port /dev/ttyACM0 --max-speed 0.75 --episodes 3 --max-s 15 --yes
```

- 每轮流程：自动 `level_ready()` 调平（≤ `0.15°`）→ `learn_empty`（保持 Ready 0.8 s，等 `empty_ready`，2 s 超时退出）→ 置顶提示窗变绿后落一球。
- `ball_stream.py` 每 `0.1 s` 刷新提示相位，`0.35 s` 未更新自动撤销绿色。

### 离线验证与重标定

```bash
# 14 项跟踪/计分/静球/双目回放回归
/usr/bin/python3 -B tools/test_litearm_bounce_tracking.py

# MuJoCo Ready 检查 / 仿真（需 litearm-adapter 环境）
/home/hzh/miniconda3/envs/litearm-adapter/bin/python real/litearm_deploy_bounce.py --backend mujoco --max-speed 0.75

# 仅在相机移动或调仰角后重标（前提：机械臂失能、保夹新鲜、橙球贴拍面中心红面朝外、相机固定）
env DISPLAY=:1 python3 -Bu real/litearm_calibrate_cams.py \
  --port /dev/ttyACM0 --d435-only --no-imu --speed 0.25 \
  --color orange --terminal-confirm --require-grip --camera-facing
```

重标验收：`logs/calib/cams_to_base.json` 含 `face_normal_grasp_tcp == [0, 0, -1]`、无 `simulation: true`、`d435.ir1` 存在、`loo_mm_max <= 3.0`、`n_inliers == 22`，并生成新 `logs/calib/ir_ball_box.json`。

---

## 4. 关键配置与参数

| 模块          | 当前有效值                                                                                                                                                                                                                                                |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 默认策略      | `deploy/policies/litearm_bounce_penhold139g_rx180_400.npz`（Rx180；离线 0.75 rad/s 下 10 s 稳 25–26 次击球，apex 18–20 cm）。旧 `realgains_699`（Rx90）真机已禁止。                                                                                 |
| Rx180 模型    | `face_normal_grasp_tcp = [0, 0, -1]`，`TCP_TO_FACE = [0.1237, 0, -0.00525]`，`READY_CENTER = [0.44, 0.0, 0.36] m`；Ready `q = [-2.2277, -0.7476, 0.1837, -2.5089, -1.5625, 0.5347, -0.2299] rad`（两步 IK：`home → Rx(+90°) → Rx(180°)`）。 |
| 硬件 / 限速   | `Litearm1.14.0-7J`，`/dev/ttyACM0`（USB `1d50:606f`），负载 `0.7163 kg / com (0,0,0.0880) m`；`DEFAULT_RAMP_SPEED=0.35`（上限 `0.50`），`DEFAULT_DEPLOY_SPEED=0.75`（上限 `1.0`），跟踪误差保护 `0.35 rad`。                            |
| 调平门控      | `LEVEL_TOLERANCE_DEG = 0.15°`；`level_ready()` 最多 6 次迭代（首轮 `0.35` / 后续 `0.05 rad/s`，最大修正 `1.5° / 0.03 rad`）；等待期超 `0.15°` 直接取消回停。                                                                               |
| 计数 / 失跟   | `rebounds`：拍面内实测下降后回升 ≥ `15 mm`；`hits`：再要求 `ekf vz >= 1.4 m/s`。失跟超时 `60 ms` 或 track reset 即结束回合。                                                                                                                   |
| 落球判据      | `drop_gate`：连续 4 次有效观测，首点高出拍面 `8 cm`、净降 > `25 mm`、`vz < -0.5 m/s`、相邻间隔 ≤ `25 ms`、时延 ≤ `40 ms`。                                                                                                                  |
| 静球判据      | `rest_gate`（`--rest-start --remote-feed`）：连续 ≥ `0.60 s` 稳定、前后半段漂移 ≤ `4 mm`、std ≤ `8 mm`、高度 `R_BALL ± 8 mm`、横向 ≤ `25 mm`。                                                                                         |
| 相机外参      | `logs/calib/cams_to_base.json`（14:36，22/22 内点，`reproj med 0.94 / max 2.47 px`，`LOO med 0.93 / max 2.20 mm`，`cam_pos (+0.851, -0.246, +0.455) m`）；`logs/calib/ir_ball_box.json`（`g=[81, 189], r_ref=17.8`）。                        |
| 视野范围      | `848×480` 红外；`z = 0.38 m`（Ready）至 `0.58 m` 均在画内，**`z = 0.60 m` 球顶出上边（`top = -3.4 px`）**。                                                                                                                              |
| LiteGrip 保夹 | `real/litegrip_hold.py` 独占 `can0`（1 Mbit/s）；稳定条件：开度 `17–29 mm`、力 ≥ `12 N`、线圈/MOS < `55°C`、1 s 变化 ≤ `2 mm`；反馈超时 `0.2 s` 退出并释放夹爪；`check_grip()` 要求 `0 <= age < 0.5 s` 且 `stable=true`。         |
| 运行环境      | 系统 `/usr/bin/python3`（3.10.12，含 `numpy/yaml/serial/cv2/pyrealsense2`）；`DISPLAY=:1`；D435i USB 3.0 直插（IMU 无权限，标定加 `--no-imu`）；100 Hz 实时控制期间避免高负载编译/录屏。                                                          |

---

## 5. 核心代码与待查数据

- **代码**：
  - `real/litearm_driver.py`（Rx180、`level_ready`、`tilt_deg`、`load_level_offset` 校验）
  - `real/litearm_deploy_bounce.py`（部署主循环、`drop_gate`/`rest_gate`、`rebounds`/`hits`）
  - `real/litearm_goto_ready.py`、`real/litearm_calibrate_cams.py`、`real/litearm_check.py`、`real/litegrip_hold.py`
  - `source/rebot_lab/litearm.py`（与 `litearm_mjcf.py` 同步自 Thor）
  - `tools/ball_stream.py`（双目检测、视差过滤、`StereoRecorder`、`FeedBanner`）、`tools/test_litearm_bounce_tracking.py`
- **待查日志**：
  - **16:05 Live（断链分析）**：`logs/litearm/deploy/{bounce_live,measurements_bounce_live}_20261222_160352.csv`、`bounce_live_20261222_160352.png`、`logs/camera/bounce_frames_20261222_160339.csv`
  - **16:43 静球 Shadow #2（倾角漂移/`rest_gate`）**：`logs/litearm/deploy/bounce_shadow_20261222_164305.csv`、`logs/camera/bounce_frames_20261222_164254/`（2.2 GB，2765 帧对）
  - **磁盘提示**：`--record-stereo` 每次数 GB（16:37 空跑目录 `bounce_frames_20261222_163655/` 占 1.3 GB，可按需清理）。
- **目录约束**：`Litearm-SDK/`（含 `litegrip-python/src`）与 `litearm-pingpong/` 保持同级。

---

## 6. 高频排查

1. **`No LiteGrip hold feedback` / `age` 超时**：查 `systemctl --user status litegrip-paddle.service` 与 `logs/litearm/grip_status.json`，确认未超 `55°C` 后按第 3 节重启。
2. **`等待时倾角 ... 超差，取消启动`**：调平后因负载/伺服下垂漂超 `0.15°`；排查保夹稳定与调平余量，必要时降低 `level_ready` 目标倾角或重调平。
3. **`Missing or incompatible Rx180 camera calibration`**：`cams_to_base.json` 还是旧 Rx90（检查 `face_normal_grasp_tcp` 是否为 `[0,0,-1]`），按第 3 节重标。
4. **`Ready mismatch`**：删除或在新 ready 下重跑 `--level-check` 生成 `logs/litearm/real_calib.json`。
5. **IMU 权限错误 / 找不到 `/dev/ttyACM0` / `get_firmware 无应答`**：标定加 `--no-imu`；重插串口后可能变为 `/dev/ttyACM1/2`（传 `--port`）；偶发无应答重跑 `litearm_check.py`。
