"""Episode metrics of the catch-and-balance task, shared by the Isaac Lab and the MuJoCo evaluations.

Feed one sample per policy step: time, ball height above the face (bottom of the ball, m), horizontal distance
from the face center (m), ball speed relative to the paddle (m/s), ball vertical velocity (m/s).
No isaaclab / torch imports (numpy only).
"""

from __future__ import annotations

import numpy as np

from . import spec

C = spec.CATCH


class CatchEpisode:
    def __init__(self):
        self.t, self.h, self.d, self.v, self.vz = [], [], [], [], []

    def add(self, t: float, h: float, d: float, v: float, vz: float) -> None:
        self.t.append(t)
        self.h.append(h)
        self.d.append(d)
        self.v.append(v)
        self.vz.append(vz)

    def summary(self, episode_s: float = C.EPISODE_S, kept: bool | None = None) -> dict:
        """kept: pass it when the caller knows (Isaac Lab resets on the last step, so that state is not recorded)."""
        t, h, d, v, vz = (np.asarray(x, dtype=float) for x in (self.t, self.h, self.d, self.v, self.vz))
        if kept is None:
            kept = len(t) > 0 and t[-1] >= episode_s - 1e-6
        resting = (h < C.REST_HEIGHT) & (v < C.REST_SPEED)
        # settled = resting continuously from some time on until the end of the episode
        t_settle = np.nan
        if kept:
            bad = np.nonzero(~resting)[0]
            if len(bad) == 0:
                t_settle = t[0]
            elif bad[-1] < len(t) - 1:
                t_settle = t[bad[-1] + 1]
        # apexes after the first impact: an apex higher than the previous one = the paddle pumped energy in
        apex = [h[i] for i in range(1, len(vz) - 1) if vz[i - 1] > 0 >= vz[i]]
        pumped = sum(1 for a, b in zip(apex, apex[1:]) if b > a + 0.005)
        late = t > t[-1] - 5.0 if len(t) else np.zeros(0, bool)
        return {
            "kept": float(kept),
            "survived_s": (episode_s if kept else float(t[-1])) if len(t) else 0.0,
            "t_settle": float(t_settle),
            "rest_frac_last5": float(resting[late].mean()) if late.any() else 0.0,
            "offset_cm_last5": float(d[late].mean() * 100) if late.any() else np.nan,
            "pumped_bounces": float(pumped),
            "max_rebound_cm_after3s": float(h[t > 3.0].max() * 100) if (t > 3.0).any() else np.nan,
        }


def print_table(rows: list[dict], label: str) -> None:
    keys = ["kept", "survived_s", "t_settle", "rest_frac_last5", "offset_cm_last5", "pumped_bounces",
            "max_rebound_cm_after3s"]
    arr = {k: np.array([r[k] for r in rows], dtype=float) for k in keys}
    print(f"\n{label} over {len(rows)} episodes:")
    print(f"  ball kept the whole episode : {np.nanmean(arr['kept']) * 100:.0f}%  (mean survival {np.nanmean(arr['survived_s']):.2f} s)")
    settled = arr['t_settle'][np.isfinite(arr['t_settle'])]
    print(f"  settled (resting) from      : {settled.mean() if len(settled) else float('nan'):.2f} s on average "
          f"({np.isfinite(arr['t_settle']).mean() * 100:.0f}% of episodes settle)")
    print(f"  resting in the last 5 s     : {np.nanmean(arr['rest_frac_last5']) * 100:.0f}% of the time")
    print(f"  distance from face center   : {np.nanmean(arr['offset_cm_last5']):.1f} cm (last 5 s)")
    print(f"  bounces pumped higher       : {np.nanmean(arr['pumped_bounces']):.2f} per episode (should be ~0)")
    print(f"  highest rebound after 3 s   : {np.nanmean(arr['max_rebound_cm_after3s']):.1f} cm")
