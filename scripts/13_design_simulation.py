"""Design map: how incubation length and first-measurement day bias the conventional equal-carbon Q10.

Same two-pool soils as 07_simulation.py (fast pool Q10 = 2.0, slow pool Q10 = 3.2, 15% increment noise), but the
sampling design is varied on a grid instead of copied from the literature:
  incubation length D in {7 ... 896} d, first measurement on day f, later measurements at 2f, 4f, ... and on day D.
Three temperature arms (5, 15, 25 C) give two adjacent pairs per soil. For every cell and threshold:
  truth         mean ln Q10 from noise-free, unlimited curves
  complete-case interpolated event times, pairs with both events only
  ICE-Q10       interval-censored likelihood on the sampling brackets
The numbers depend on the assumed pool parameters; the map is a scenario, not a calibration of the real data.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from ice_q10 import OUT, interval_normal_fit  # noqa: E402
from surv_utils import QS  # noqa: E402

warnings.filterwarnings("ignore")
N_SOIL, REPS, NOISE = 500, 8, 0.15
Q10_FAST, Q10_SLOW = 2.0, 3.2
TEMPS = np.array([5.0, 15.0, 25.0])
DUR = [7, 14, 28, 56, 112, 224, 448, 896]
FIRST = [1, 2, 4, 7, 14, 28]


def draw_soils(rng, n):
    f = np.minimum(np.exp(rng.normal(np.log(0.012), 0.8, n)), 0.25)
    kf = np.exp(rng.normal(np.log(0.08), 0.7, n))
    ks = np.exp(rng.normal(np.log(1.5e-4), 1.0, n))
    qf = Q10_FAST * np.exp(rng.normal(0, 0.12, n))
    qs = Q10_SLOW * np.exp(rng.normal(0, 0.12, n))
    return f, kf, ks, qf, qs


def curve(t, th):
    """t: (..., m) days -> % SOC lost, shape (n_soil, n_temp, m)."""
    f, kf, ks, qf, qs = [a[:, None, None] for a in th]
    u = ((TEMPS - 20.0) / 10.0)[None, :, None]
    return 100.0 * (f * (1 - np.exp(-kf * qf ** u * t)) + (1 - f) * (1 - np.exp(-ks * qs ** u * t)))


def true_ln_time(q, th):
    lo = np.full((len(th[0]), len(TEMPS), 1), -8.0)
    hi = np.full_like(lo, 16.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = curve(np.exp(mid), th) < q
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return (0.5 * (lo + hi))[:, :, 0]


def one(rep):
    rng = np.random.default_rng(5000 + rep)
    th = draw_soils(rng, N_SOIL)
    truth = {q: true_ln_time(q, th) for q in QS}
    rows = []
    for D in DUR:
        for f0 in FIRST:
            if f0 >= D:
                continue
            days = [f0]
            while days[-1] * 2 < D:
                days.append(days[-1] * 2)
            days = np.array(days + [D], float)
            c = curve(days[None, None, :], th)
            inc = np.diff(np.concatenate([np.zeros_like(c[:, :, :1]), c], axis=2), axis=2)
            cum = np.cumsum(inc * np.exp(rng.normal(0, NOISE, inc.shape)), axis=2)
            tt = np.r_[0.0, days]
            cc = np.concatenate([np.zeros_like(cum[:, :, :1]), cum], axis=2)
            for q in QS:
                reached = cc[:, :, -1] >= q
                j = np.argmax(cc >= q, axis=2)
                j = np.where(reached, j, 1)
                cj = np.take_along_axis(cc, j[:, :, None], 2)[:, :, 0]
                cp = np.take_along_axis(cc, (j - 1)[:, :, None], 2)[:, :, 0]
                L = np.where(reached, tt[j - 1], D)
                R = np.where(reached, tt[j], np.inf)
                ts = tt[j - 1] + (q - cp) / np.where(cj > cp, cj - cp, 1.0) * (tt[j] - tt[j - 1])
                with np.errstate(divide="ignore", invalid="ignore"):
                    lL, lR, lt = np.log(L), np.log(R), np.log(np.maximum(ts, 1e-3))
                lo = (lL[:, :-1] - lR[:, 1:]).ravel()
                hi = (lR[:, :-1] - lL[:, 1:]).ravel()
                both = (reached[:, :-1] & reached[:, 1:]).ravel()
                ccv = (lt[:, :-1] - lt[:, 1:]).ravel()[both]
                tr = (truth[q][:, :-1] - truth[q][:, 1:]).ravel()
                mu, sd, n_inf = interval_normal_fit(lo, hi)
                rows.append(dict(rep=rep, D=D, first=f0, q=q, truth=tr.mean(), cc=ccv.mean() if len(ccv) >= 15 else np.nan,
                                 ice=mu, ice_sd=sd, cc_share=both.mean(), inf_share=n_inf / len(lo),
                                 two_sided_share=np.mean(np.isfinite(lo) & np.isfinite(hi)), n_meas=len(days)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = pd.concat(Parallel(n_jobs=3)(delayed(one)(r) for r in range(REPS)), ignore_index=True)
    res.to_csv(OUT / "design_simulation_replicates.csv", index=False)
    g = res.groupby(["D", "first", "q"])
    tab = g.agg(truth=("truth", "mean"), cc=("cc", "mean"), ice=("ice", "mean"), ice_rep_sd=("ice", "std"),
                cc_rep_sd=("cc", "std"), cc_share=("cc_share", "mean"), inf_share=("inf_share", "mean"),
                two_sided_share=("two_sided_share", "mean"), n_meas=("n_meas", "mean")).reset_index()
    tab["cc_bias_pct"] = (np.exp(tab.cc - tab.truth) - 1) * 100
    tab["ice_bias_pct"] = (np.exp(tab.ice - tab.truth) - 1) * 100
    tab.to_csv(OUT / "design_simulation.csv", index=False)
    pd.set_option("display.width", 220)
    for q in [1.0]:
        s = tab[tab.q == q]
        print(f"\nq = {q}%: complete-case bias (%) by incubation length (rows) and first measurement day (columns)")
        print(s.pivot(index="D", columns="first", values="cc_bias_pct").round(1))
        print("ICE-Q10 bias (%)")
        print(s.pivot(index="D", columns="first", values="ice_bias_pct").round(1))
        print("informative share")
        print(s.pivot(index="D", columns="first", values="inf_share").round(2))
