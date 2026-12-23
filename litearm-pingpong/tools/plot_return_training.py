#!/usr/bin/env python3
"""Training curves of the lob-rally task (Rebot-B601-Return-v0): every run under logs/rsl_rl/rebot_b601_return
named *lob_*, as interpretable per-ball numbers (Isaac Lab logs episode sums / episode length in s).

    python tools/plot_return_training.py   # -> logs/figures/fig_return_training.png
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from plot_training import load_scalars  # noqa: E402

LABELS = {"lob_v0": "v0：原探索", "lob_v1_lowent": "v1：探索调小，从 v0 第 300 轮接着训",
          "lob_v2_stroke": "v2：人站近 1.0-1.4 m + 收拍挥拍",
          "lob_v3_gentle": "v3：柔和 + 正面接球 + 视野随机，从 v2 接着训",
          "lob_v3_safe": "v3：不扭曲（漏球后收回、远离关节极限）+ 正面接球，从 v2 接着训",
          "lob_v4_zone": "v4：安全区（只打区内球、拍子不出动作区）+ 来球全覆盖，从 v3 接着训（只计该打的球，约占 71%）",
          "lob_v4_explore": "v4：第 3300 轮起探索噪声重设 0.2、熵系数 0.001"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
EP_S = 2.0
PANELS = [
    ("击中率（每个球）", "Episode_Reward/hit", EP_S, (0, 1)),
    ("回球得分（每个球平均，满分 1）", "Episode_Reward/returned", EP_S / 5.0, (0, 1)),
    ("漏球率（每个球）", "Episode_Reward/miss", -EP_S, (0, 1)),
    ("动作噪声标准差（探索）", "Policy/mean_std", 1.0, None),
    ("平均回报（每局）", "Train/mean_reward", 1.0, None),
    ("击中时拍子沿法线的挥速（m/s，仅 v2）", "STROKE", 1.0, (0, 1.4)),
]
SURF, TXT, TXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def main() -> None:
    f = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
    names = {x.name for x in font_manager.fontManager.ttflist}
    fam = next((n for n in ("Noto Sans CJK SC", "Noto Sans CJK JP") if n in names), None)
    plt.rcParams.update({"font.family": [fam] if fam else ["sans-serif"], "axes.unicode_minus": False})
    base = ROOT / "logs" / "rsl_rl" / "rebot_b601_return"
    runs = sorted(base.glob("*lob_*"), key=lambda p: p.name)
    if len(sys.argv) > 1:  # only runs whose name contains one of the given words
        runs = [r for r in runs if any(w in r.name for w in sys.argv[1:])]
    data = []
    for i, d in enumerate(runs):
        name = d.name.split("_", 2)[-1]
        data.append((LABELS.get(name, name), load_scalars(d), COLORS[i % len(COLORS)]))
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.8), facecolor=SURF)
    xmax = 0
    for ax, (title, tag, scale, ylim) in zip(axs.ravel(), PANELS):
        ax.set_facecolor(SURF)
        for lab, S, col in data:
            if tag == "STROKE":  # Episode_Reward/stroke = 0.5 v / 1.2 per hit, / 2 s; divided by the hit rate
                if "Episode_Reward/stroke" not in S:
                    continue
                x = np.array(S["Episode_Reward/stroke"][0])
                hit = np.array(S["Episode_Reward/hit"][1]) * EP_S
                y = np.array(S["Episode_Reward/stroke"][1]) * EP_S / 0.5 * 1.2 / np.clip(hit, 0.05, None)
            elif tag not in S:
                continue
            else:
                x, y = np.array(S[tag][0]), np.array(S[tag][1]) * scale
            x, y = x[2:], y[2:]  # the first iterations of a run have no finished episode yet (logged as 0)
            xmax = max(xmax, x[-1])
            sm = np.zeros_like(y)
            acc = y[0]
            for i, v in enumerate(y):
                acc = 0.95 * acc + 0.05 * v
                sm[i] = acc
            ax.plot(x, y, color=col, alpha=0.18, lw=1.0)
            ax.plot(x, sm, color=col, lw=2.0, label=lab)
            ax.annotate(f"{sm[-1]:.2f}", (x[-1], sm[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        color=TXT, fontsize=10.5, fontweight="bold")
        ax.set_title(title, color=TXT, fontsize=12.5, loc="left", pad=8)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TXT2, labelsize=9.5)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_xlabel("训练轮数", color=TXT2, fontsize=9.5)
    for ax in axs.ravel():
        ax.set_xlim(0, max(2400, xmax + 100))
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=len(h), frameon=False, fontsize=11, labelcolor=TXT)
    last = data[-1]
    fig.suptitle(f"回球（高吊球）训练  ·  {last[0].split('：')[0]} 进行到第 {max(last[1]['Train/mean_reward'][0])} 轮  ·  "
                 "粗线 = 平滑，细线 = 每轮原始值", x=0.01, ha="left", color=TXT, fontsize=14)
    fig.tight_layout(rect=(0, 0, 0.985, 0.93))
    out = ROOT / "logs" / "figures" / "fig_return_training.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, facecolor=SURF)
    print(out)


if __name__ == "__main__":
    main()
