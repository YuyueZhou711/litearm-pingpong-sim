# LiteArm SE 乒乓球仿真

七轴 LiteArm SE、LiteGrip 和 139.1 g 直拍的离线仿真。提供 MuJoCo 控制验证、Isaac Lab Newton 颠球与回球训练、策略导出和跨引擎回放。未包含实机控制、相机标定、B601 模型或训练日志。

## MuJoCo 快速验证

在 Linux、Python 3.12 下从仓库根目录执行。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
(cd assets/litearm_full && sha256sum -c SHA256SUMS --quiet)
export OPENBLAS_NUM_THREADS=1
python tools/litearm_mujoco.py --output logs/litearm/p2.json
```

基础验证包括关节跟踪、调平、落球反弹和闭环平衡。详见 [MuJoCo 验证](docs/litearm_p2.md)。

## 跨引擎回放

```bash
python tools/sim2sim_litearm_bounce.py --cases paired --workers 4
```

默认加载 deploy/policies/litearm_bounce_penhold139g_500.npz 和 examples/penhold_trace.npz。样本是种子 2027 的前 8 个 Newton 回合，保留了失败案例。第 5 回合在 0.9645 秒发生球与夹爪指垫接触，运动检查会以非零状态退出。完整结果见 logs/litearm/sim2sim/mujoco.json。使用其他策略时请同时指定配套的 --actor 和 --trace。

可选可视化需要安装 viser 和 trimesh，然后运行 python tools/play_litearm_mujoco.py。

## 训练

按 [Newton 环境和训练说明](docs/litearm_p3.md) 配置相邻的 IsaacLab 环境。文档中的早期实验结果仅供参考，当前模型使用直拍参数。训练入口为 scripts/train.py，评估用 tools/eval_litearm_newton.py，策略导出用 tools/export_actor.py。加载训练检查点时仅使用可信来源。

## 来源

基于 [rebot-b601-pingpong](https://github.com/Yakamoz-27/rebot-b601-pingpong) 的 d52aa43e73bc6508ad958b45ccb4dba98395eecc 和本地 LiteArm 修改。保留上游 LICENSE 和 NOTICE。模型来源见 assets/litearm_full/PROVENANCE.json，第三方资产的再分发权限需单独确认。
