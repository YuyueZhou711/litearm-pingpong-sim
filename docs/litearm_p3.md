# P3 · LiteArm SE 在 Isaac Lab 3.0 上的 Newton 训练

本阶段在 NVIDIA Thor 的 CUDA 上跑通了两个七轴任务。首次运行会编译 Warp 碰撞内核，可能需要数分钟。全程离线。使用工作区相邻的 IsaacLab release/3.0.0（0e073af84）、Python 3.12、Newton 1.6.1、MuJoCo 与 MuJoCo Warp 3.12.0、Warp 1.17.0、RSL-RL 5.5.1。无需启动完整 Isaac Sim。

## 复现

从 `litearm-pingpong` 根目录运行。这里依赖本地的 `assets/litearm_full` 和 IsaacLab 虚拟环境。上游 B601 仓库的克隆不含这些本地资产、P3 改动或训练日志。先执行下列检查，再训练。原有 B601 Gym ID 保持独立。

```bash
(cd assets/litearm_full && sha256sum --check SHA256SUMS)
export OPENBLAS_NUM_THREADS=1
PY=../IsaacLab/.venv/bin/python
"$PY" tools/check_litearm_newton.py --task bounce --output logs/litearm/p3-bounce.json
"$PY" tools/check_litearm_newton.py --task return --output logs/litearm/p3-return.json

"$PY" scripts/train.py --task LiteArm-Bounce-Newton-v0 --num_envs 128 --max_iterations 80 --seed 42
"$PY" scripts/train.py --task LiteArm-Return-Newton-v0 --num_envs 128 --max_iterations 140 --seed 42
```

[检查脚本](../tools/check_litearm_newton.py) 在 8 个世界中分别核对整臂质量、拍心、短脉冲轨迹、运动拍出球和部分重置。颠球另测三档中心落球。每项任务运行 160 个随机控制步，检查每个环境均有自动重置、状态与奖励有限且七轴控制信号在目标窗口内。一次只启动一个训练进程即可。

下面是本次训练产物。重训时将目录改为对应运行的时间戳。只加载可信的本地检查点。评估采用确定性均值动作，保留环境随机化。每次使用同一随机种子初始化，每个世界只统计第一回合。后续随机观测会受重置次数影响，GPU 浮点结果也可能有小幅波动。

```bash
B=logs/rsl_rl/litearm_newton_bounce/2026-12-16_14-20-22
R=logs/rsl_rl/litearm_newton_return/2026-12-16_14-25-35
"$PY" tools/eval_litearm_newton.py --task bounce --output logs/litearm/eval-bounce.json "$B/model_0.pt" "$B/model_79.pt"
"$PY" tools/eval_litearm_newton.py --task return --output logs/litearm/eval-return-wide.json "$R/model_0.pt" "$R/model_100.pt" "$R/model_139.pt"
"$PY" tools/eval_litearm_newton.py --task bounce --seed 2027 --num_envs 256 --output logs/litearm/eval-bounce-extra.json "$B/model_79.pt"
"$PY" tools/eval_litearm_newton.py --task return --seed 2027 --num_envs 256 --target-rate 0.75 --output logs/litearm/eval-return-slow.json "$R/model_100.pt" "$R/model_139.pt"
```

## 实时观看

[播放脚本](../tools/play_litearm_newton.py) 在单环境中加载上述本地检查点，使用 `render_mode="human"` 和 Isaac Lab 的 Viser 可视化器。Newton MJWarp 在 GPU 上计算物理，浏览器通过 WebGL 绘制实时状态。首次运行在仓库根目录分别打开两个终端，按需各启动一个任务。已经运行的任务可直接打开页面。

```bash
OPENBLAS_NUM_THREADS=1 ../IsaacLab/.venv/bin/python -Bu tools/play_litearm_newton.py --task bounce logs/rsl_rl/litearm_newton_bounce/2026-12-16_14-20-22/model_79.pt
OPENBLAS_NUM_THREADS=1 ../IsaacLab/.venv/bin/python -Bu tools/play_litearm_newton.py --task return logs/rsl_rl/litearm_newton_return/2026-12-16_14-25-35/model_100.pt
```

服务只绑定本机。远程使用时，在 VS Code 的“端口”面板转发 8771 和 8772。打开 [颠球](http://127.0.0.1:8771/) 或 [回球](http://127.0.0.1:8772/)，拖动旋转、滚轮缩放。橙线显示最近的球轨迹，绿圈标记回球目标。回球保留首帧筛选和 0.75 rad/s 目标限速，区外球放行属于正常行为。侧栏可暂停仿真、重置回合或调整播放倍速。倍速控制播放上限，实际帧率受设备与网络影响。关闭该任务全部页面后暂停推理，服务仍保留 GPU 内存。在终端用 Ctrl+C 退出。本次通过用户级临时服务启动的实例可用 `systemctl --user stop litearm-p3-bounce litearm-p3-return` 释放资源。

## 模型和控制

- [场景工厂](../source/rebot_lab/litearm_mjcf.py) 和 [球模型](../source/rebot_lab/ball_mjcf.py) 由 [P2](litearm_p2.md) 与 P3 共用。LiteGrip 固定，单指开度 10 mm。拍面相对 TCP 沿 +X 130 mm、+Z 3.2 mm。带拍质量 3.462814 kg。保留位置伺服、重力补偿和 2.7 g 球的薄壳惯量、线性阻尼。Newton 导入网格碰撞时将凸包顶点数限制为 48，跳过视觉网格与相机。工具质量和装拍变换沿用仿真假设。
- [两个任务](../source/rebot_lab/tasks/litearm_newton.py) 共用 Isaac Lab 的 DirectRLEnv。在 SimulationContext 的原生 Newton builder 中按世界添加 MJCF，通过 MJWarp 的原生位置执行器控制 joint1 到 joint7。各世界坐标原点相同、物理隔离。重置指定世界时同步重置球、关节、历史、偏置与求解器缓存。没有使用 PhysX 资产、URDF 导入器或六轴权重。
- 每 20 ms 选择一次动作。截断到 ±1 后，以准备位为中心缩放，颠球窗口为每轴 ±0.065 rad，回球为 ±0.10 rad。EMA 系数分别为 0.3 和 0.5。每回合叠加固定的关节目标偏差，标准差 0.002 rad。目标角变化率限制为 1 rad/s。CUDA 图内每 0.5 ms 插值一次，一共 40 步。实际关节速度需要另行监测。
- 颠球 actor 按顺序读取相对准备位的关节角、关节速度、相对准备拍心的球位置、球速度、上次截断后的动作，共 27 维。回球最后追加本回合是否已击球，共 28 维。回球动作还经过区外抑制。球位置和速度观测噪声标准差分别为 1 mm 和 0.02 m/s，每回合随机延迟 0 或 1 帧。critic 加入真实球位置与速度，回球再加入七轴偏置、瞄准点、角速度、区内标记和延迟位，分别为 33 和 49 维。两者输出均为 7 维。
- 颠球从拍面上方 13–37 cm 释放，水平偏移每轴 ±25 mm，水平初速度每轴 ±0.045 m/s。奖励鼓励居中和 20 cm 顶点。通过 20 ms 内球竖直速度增加超过 0.8 m/s 且邻近拍面来推断击球。颠球计分还要求出球竖直速度至少 1.4 m/s。奖励使用抛体预测，评估另统计实际观测到的上升转下降的顶点，忽略回合终止时未完成的上升段。
- 回球准备拍心为 (0.44, 0, 0.36) m，法向向 +X 倾斜 30°。按线性阻尼反解 0.58–0.66 s 的来球，约 80% 为区内球，横向 ±95 mm、高度 ±25 mm。区外球横向偏移 ±220 mm。根据第一帧带噪球速和位置，投影到 x=0.45 m 的击球平面。若来球沿 −X 的速度不足 0.1 m/s 或预测横向偏移达到 150 mm，本回合抑制策略动作。区内真值仅用于奖励、critic 与评估。击球后向 +X 越过 x=1.2 m 时，采样的 (y,z) 距 (0.05,0.55) m 小于 0.30 m 计为成功。

## 验证结果

| 指标 | 颠球 | 回球 |
| --- | ---: | ---: |
| 初始拍心偏差 | 0.0072 mm | 0.0067 mm |
| 与 P2 短脉冲目标角最大差 | 3.57 × 10⁻⁶ rad | 2.90 × 10⁻⁶ rad |
| 与 P2 实际关节角最大差 | 1.15 × 10⁻⁶ rad | 1.38 × 10⁻⁶ rad |
| 运动拍出球速度向量差 | 0.0012 m/s | 0.0366 m/s |
| 随机控制自动重置总次数 | 13 | 23 |
| 重置偶数环境后保持不变的奇数环境 | 4/4 | 4/4 |

10、30、45 cm 静止落球的有效恢复系数，独立 MuJoCo 为 0.83049、0.83431、0.83756，Newton 为 0.82997、0.83425、0.83756。Newton 以 50 Hz 采样顶点，P2 在物理步检测。P2 完整无噪声检查重跑的 JSON 与改动前逐字节一致。

[评估脚本](../tools/eval_litearm_newton.py) 使用种子 2026 和 128 个环境。颠球训练 80 轮，共 245,760 个样本。每回合最长 3 s。零动作仍包含关节偏置。两次复测的最终策略平均击球数分别为 7.59、7.64。下表取同时记录实际顶点的复测。

| 颠球 | 平均有效击球次数 | 至少 3 次 | 顶点平均绝对误差 |
| --- | ---: | ---: | ---: |
| 零动作 | 1.50 | 16/128 | 5.09 cm |
| 第 0 轮 | 1.65 | 25/128 | 5.03 cm |
| 第 79 轮 | 7.64 | 128/128 | 3.29 cm |

回球初试只覆盖横向 ±45 mm，零动作已成功 96/100。训练 100 轮后，区内成功 100/100，但 28 个区外回合均出现绝对值超过 0.5 的动作。为此将横向范围扩大到 ±95 mm，加入上述按观测投影的动作抑制，重新从头训练 140 轮，共 430,080 个样本。两次回球实验使用不同的来球分布。

扩大范围后，种子 2026 的 100 个区内回合，零动作成功 74 次，第 100 轮成功 100 次，第 139 轮成功 99 次。第 139 轮在训练目标限速 1 rad/s 时，50 Hz 采样已经观察到实际关节速度 1.135 rad/s。随后改为在每个物理步记录速度峰值，并将回球复测的目标限速降至 0.75 rad/s。没有调整机械限位。

## 独立复测与模型选择

种子 2027，两个任务各 256 个回合。颠球第 79 轮平均有效击球 7.49 次，零动作 1.61 次。256 回合均至少 3 次。1,787 个已完成顶点与 20 cm 目标的平均绝对误差为 3.03 cm。最高关节速度 0.7125 rad/s。

| 回球，目标限速 0.75 rad/s | 区内击中 | 区内到达目标 | 区外击中 | 实际关节速度峰值 |
| --- | ---: | ---: | ---: | ---: |
| 零动作 | 194/212 | 152/212 | 0/44 | 0.106 rad/s |
| 第 100 轮 | 212/212 | 211/212 | 0/44 | 0.779 rad/s |
| 第 139 轮 | 212/212 | 206/212 | 0/44 | 0.891 rad/s |

建议将第 79 轮颠球和扩大范围后第 100 轮回球作为后续离线对照。回球需要同时保留 0.75 rad/s 目标限速及首帧筛选规则。两个回球网络在全部 44 个区外回合中都输出过绝对值超过 0.5 的动作，筛选后为 0/44。不能将抑制效果归功于网络。速率降低和评估种子变更同时发生，两次结果不能直接用于估计降速的因果影响。

这些数字仅描述指定的仿真分布。区内和区外之间保留间隔，尚未验证边界来球、旋转、遮挡、固件延迟、真实摩擦及装拍误差。击球依靠速度变化推断，无法区分所有边缘擦碰。回球测试只统计单次击球后的目标平面穿越。日志和权重位于 Git 忽略的 `logs/` 下，未导入 B601 部署脚本，未执行实机操作。
