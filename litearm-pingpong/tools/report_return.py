#!/usr/bin/env python3
"""Progress report of a lob-rally run: training numbers (last 30 iterations), the checkpoint in MuJoCo through the
real deploy code (2 x 10 balls in parallel), and the training-curve figure.

    python tools/report_return.py lob_v2_stroke 300
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from plot_training import load_scalars  # noqa: E402

PY = sys.executable
VMAX = {"lob_v2_stroke": 1.2}  # stroke reward cap (m/s) per run; default spec.RETURN.STROKE_V_MAX = 0.8
PLAYED = {"lob_v4_zone": 0.71, "lob_v4_explore": 0.71}  # share of the training shots whose path crosses the hit zone (the [shots] lines)


def main() -> None:
    name, it = sys.argv[1], int(sys.argv[2])
    run = sorted((ROOT / "logs" / "rsl_rl" / "rebot_b601_return").glob(f"*{name}*"))[-1]
    S = load_scalars(run)
    x = np.array(S["Episode_Reward/hit"][0])
    m = (x > it - 30) & (x <= it)

    def avg(tag, k=1.0):
        return float(np.mean(np.array(S[tag][1])[m]) * k) if tag in S else float("nan")
    pf = PLAYED.get(name, 1.0)  # hit / return / miss are counted for the played balls only
    hit = avg("Episode_Reward/hit", 2.0) / pf
    out = {"hit": hit, "score": avg("Episode_Reward/returned", 0.4) / pf, "miss": avg("Episode_Reward/miss", -2.0) / pf,
           "stroke_v": avg("Episode_Reward/stroke", 2.0 / 0.5 * VMAX.get(name, 0.8)) / max(hit, 0.05),
           "reach_out": avg("Episode_Reward/reach_out", -2.0) / max(hit, 0.05) * 0.2,
           "std": avg("Policy/mean_std")}
    print(f"training (iterations {it - 29}-{it}): hit {out['hit']:.2f}, return score {out['score']:.2f}, miss "
          f"{out['miss']:.2f}, stroke speed at the hit (capped at the reward's max) {out['stroke_v']:.2f} m/s, reach beyond ready+5 cm "
          f"{100 * out['reach_out']:.1f} cm, action noise {out['std']:.2f}")
    if name in PLAYED:
        print(f"v4 penalties (per second of episode): calm (unplayed balls, joints off ready) {avg('Episode_Reward/calm'):.3f}, "
              f"wall (dropped targets) {avg('Episode_Reward/wall'):.3f}, zone_out {avg('Episode_Reward/zone_out'):.3f}, "
              f"zone_stop {avg('Episode_Reward/zone_stop'):.3f}, tilt {avg('Episode_Reward/tilt'):.3f}, "
              f"recover {avg('Episode_Reward/recover'):.3f}, window {avg('Episode_Reward/window_margin'):.3f}")
    ck = run / f"model_{it}.pt"
    pol = ROOT / "deploy" / "policies" / f"return_{name}_it{it}"
    subprocess.run([PY, str(ROOT / "tools" / "export_actor.py"), str(ck), str(pol)], capture_output=True, check=True)
    procs = [subprocess.Popen([PY, str(ROOT / "real" / "deploy_return.py"), "--backend", "mujoco", "--policy",
                               str(pol) + ".npz", "--balls", "10", "--seed", str(s), "--yes"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=ROOT) for s in (11, 12)]
    hits = scores = n = 0
    motion, v4lines = [], []
    v4 = {"pl": [], "un": []}
    for p_ in procs:
        for line in p_.communicate()[0].splitlines():
            if line.startswith("motion:"):
                motion.append(line)
            if line.startswith("v4 motion-zone"):
                v4lines.append(line)
            if line.startswith("  ball") and ", played " in line:
                sc_ = float(line.split("score ")[1].split(",")[0])
                mv = float(line.split("paddle moved ")[1].split(" cm")[0]) if "paddle moved" in line else 0.0
                rec = {"hit": "hit True" in line, "score": sc_, "skipped": ": skipped" in line, "moved": mv,
                       "abort": ": ABORT" in line}
                v4["pl" if "played True" in line else "un"].append(rec)
            if ", hit " in line and "score" in line:
                n += 1
                hits += "hit True" in line
                sc = float(line.split("score ")[1].split(",")[0])
                scores += sc
                out.setdefault("good", 0)
                out["good"] += sc > 0.5
    print(f"MuJoCo (real deploy code, {n} balls): hit {hits / max(n, 1):.0%}, returned to the player (score > 0.5) "
          f"{out.get('good', 0) / max(n, 1):.0%}, mean score {scores / max(n, 1):.2f}")
    for line in motion:
        print("MuJoCo " + line)
    if v4["pl"] or v4["un"]:
        pl, un = v4["pl"], v4["un"]
        if pl:
            print(f"MuJoCo v4 played balls ({len(pl)}): hit {np.mean([r['hit'] for r in pl]):.0%}, returned "
                  f"{np.mean([r['score'] > 0.5 for r in pl]):.0%}, mean score {np.mean([r['score'] for r in pl]):.2f}, "
                  f"skipped {np.mean([r['skipped'] for r in pl]):.0%}")
        if un:
            mv = np.array([r["moved"] for r in un])
            print(f"MuJoCo v4 not-played balls ({len(un)}): skipped {np.mean([r['skipped'] for r in un]):.0%}, paddle moved "
                  f"median {np.median(mv):.0f} cm, worst {mv.max():.0f} cm")
        for line in v4lines:
            print("MuJoCo " + line)
    subprocess.run([PY, str(ROOT / "tools" / "plot_return_training.py"), "lob_v2", "lob_v3", name], capture_output=True)
    print("figure: logs/figures/fig_return_training.png")


if __name__ == "__main__":
    main()
