"""ICE-Q10: interval-censored equal-carbon Q10. Shared helpers for scripts 12-14 and the figure scripts.

For one temperature arm the time to lose q% of initial SOC is only known to lie in (L, R]
(L = 0 when the first measurement already exceeds q; R = inf when the incubation ended first).
For a cold/warm pair, ln Q10 = (10/dT) ln(t_cold / t_warm) lies in
    [ (10/dT)(ln L_cold - ln R_warm),  (10/dT)(ln R_cold - ln L_warm) ].
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).parent))
from surv_utils import OUT, load_events  # noqa: E402


def interval_normal_fit(lo, hi, x0=(0.7, -0.6)):
    """MLE of N(mu, s) from intervals [lo, hi]; infinite bounds allowed; (-inf, inf) rows are ignored."""
    keep = np.isfinite(lo) | np.isfinite(hi)
    lo, hi = lo[keep], hi[keep]
    if keep.sum() < 8:
        return np.nan, np.nan, int(keep.sum())

    def nll(p):
        s = np.exp(np.clip(p[1], -4, 3))
        a = stats.norm.cdf((hi - p[0]) / s)
        b = stats.norm.cdf((lo - p[0]) / s)
        return -np.sum(np.log(np.clip(a - b, 1e-300, None)))
    r = optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 4000})
    return r.x[0], float(np.exp(np.clip(r.x[1], -4, 3))), int(keep.sum())


def build_pairs():
    """All adjacent within-soil temperature pairs (dT >= 5 C) for every threshold, with design descriptors."""
    ev = load_events()
    rows = []
    for (soil, exp, q), g in ev.groupby(["soil_uid", "Exp_ID", "q"], sort=False):
        g = g.sort_values("Incu_temp")
        T = g.Incu_temp.to_numpy(float)
        L, R = g.t_lo.to_numpy(float), g.t_hi.to_numpy(float)
        e, ts = g.event.to_numpy(), g.t_star.to_numpy(float)
        first, last = g.first_day.to_numpy(float), g.last_day.to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            lL, lR, lts = np.log(L), np.log(R), np.log(ts)
        r0 = g.iloc[0]
        for i in range(len(g) - 1):
            dT = T[i + 1] - T[i]
            if dT < 5:
                continue
            c = 10.0 / dT
            both = bool(e[i] and e[i + 1])
            rows.append((soil, exp, r0.Reference_ID, q, T[i], T[i + 1], dT, c * (lL[i] - lR[i + 1]),
                         c * (lR[i] - lL[i + 1]), c * (lts[i] - lts[i + 1]) if both else np.nan, both,
                         bool(not e[i]), bool(e[i] and L[i] == 0), bool(e[i + 1] and L[i + 1] == 0),
                         min(last[i], last[i + 1]), max(first[i], first[i + 1]), r0.Eco_type, r0.MAT, r0.MAP,
                         r0.SOC, r0.pH, r0.CN, r0.depth_top, r0.topsoil, r0.Latitude, r0.Longitude))
    cols = ["soil_uid", "Exp_ID", "Reference_ID", "q", "T_cold", "T_warm", "dT", "lo", "hi", "cc", "both_events",
            "cold_censored", "cold_before_first", "warm_before_first", "dur", "first_day", "Eco_type", "MAT", "MAP",
            "SOC", "pH", "CN", "depth_top", "topsoil", "Latitude", "Longitude"]
    p = pd.DataFrame(rows, columns=cols)
    p["informative"] = np.isfinite(p.lo) | np.isfinite(p.hi)
    p["kind"] = np.where(np.isfinite(p.lo) & np.isfinite(p.hi), "two-sided",
                         np.where(np.isfinite(p.lo), "lower bound", np.where(np.isfinite(p.hi), "upper bound", "none")))
    p["T_mean"] = (p.T_cold + p.T_warm) / 2
    return p


def cluster_take(study, rng):
    st = np.unique(study)
    idx = {s: np.flatnonzero(study == s) for s in st}
    return np.concatenate([idx[s] for s in rng.choice(st, len(st))])


if __name__ == "__main__":
    p = build_pairs()
    p.to_parquet(OUT / "pairs_ice.parquet")
    print(p.shape)
    print(pd.crosstab(p.q, p.kind))
    print(p.groupby("q").both_events.sum())
