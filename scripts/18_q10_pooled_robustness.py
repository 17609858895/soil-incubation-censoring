"""How robust is the pooled Q10 (thresholds q <= 2%) and the gap between the two estimators?

1  design      pairs restricted by first-measurement day and incubation length, including the design class in
               which the design simulation finds the interval-censored estimate within a few per cent of truth
2  weighting   every pair counts once (default) or every study counts once
3  shape       interval likelihood under a normal, a logistic and a Student-t (4 d.f.) distribution of ln Q10;
               complete cases as mean and as median
4  influence   leave one study out; leave out the ten studies with most informative pairs
5  threshold   every q separately within the reliable design class

Intervals: 95% study-cluster bootstrap (B = 300); every quantity is recomputed in each resample.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import optimize, stats

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "results"
B = 300
CDF = {"normal": stats.norm.cdf, "logistic": stats.logistic.cdf, "t4": lambda z: stats.t.cdf(z, 4)}


def interval_fit(lo, hi, w=None, dist="normal", x0=(0.7, -0.6)):
    """Location of ln Q10 from intervals [lo, hi] (weighted likelihood); uninformative rows are dropped."""
    keep = np.isfinite(lo) | np.isfinite(hi)
    lo, hi = lo[keep], hi[keep]
    if keep.sum() < 30:
        return np.nan
    w = np.ones(len(lo)) if w is None else w[keep] * len(lo) / w[keep].sum()
    cdf = CDF[dist]

    def nll(p):
        s = np.exp(np.clip(p[1], -4, 3))
        return -np.sum(w * np.log(np.clip(cdf((hi - p[0]) / s) - cdf((lo - p[0]) / s), 1e-300, None)))
    return optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 4000}).x[0]


def cluster_take(study, rng):
    """Study-cluster resample: row positions and an id per drawn copy (a study drawn twice counts as two clusters)."""
    st = np.unique(study)
    pos = {s: np.flatnonzero(study == s) for s in st}
    draw = rng.choice(st, len(st))
    return np.concatenate([pos[s] for s in draw]), np.concatenate([np.full(len(pos[s]), k) for k, s in enumerate(draw)])


def study_weights(study, use):
    """1 / (number of used rows of the cluster); zero for unused rows."""
    w = np.zeros(len(study))
    s = pd.Series(study[use])
    w[use] = 1.0 / s.map(s.value_counts()).to_numpy()
    return w


p = pd.read_parquet(OUT / "pairs_ice.parquet")
p = p[p.q <= 2.0].reset_index(drop=True)
lo, hi, cc = p.lo.to_numpy(float), p.hi.to_numpy(float), p.cc.to_numpy(float)
study, dur, first, qv = p.Reference_ID.to_numpy(), p.dur.to_numpy(float), p.first_day.to_numpy(float), p.q.to_numpy(float)
# sampling density of both arms: largest ratio between successive measurement days, and number of measurements
long = pd.read_parquet(OUT / "clean_long.parquet")
long = long[long.Cumu_SOC.notna()]


def _sched(x):
    d = np.sort(x.to_numpy(float))
    return pd.Series({"n_meas": len(d), "max_ratio": np.max(d[1:] / d[:-1]) if len(d) > 1 else np.nan})


sc = long.groupby("series_uid").day.apply(_sched).unstack()
key = pd.read_parquet(OUT / "events.parquet").drop_duplicates("series_uid")[["series_uid", "soil_uid", "Exp_ID", "Incu_temp"]]
key = key.merge(sc, left_on="series_uid", right_index=True)
for side in ["cold", "warm"]:
    k = key.rename(columns={"Incu_temp": f"T_{side}", "n_meas": f"n_{side}", "max_ratio": f"mr_{side}"})
    p = p.merge(k[["soil_uid", "Exp_ID", f"T_{side}", f"n_{side}", f"mr_{side}"]], on=["soil_uid", "Exp_ID", f"T_{side}"], how="left")
assert len(p) == len(lo) and p.n_cold.notna().all() and p.n_warm.notna().all()
step = p[["mr_cold", "mr_warm"]].max(axis=1, skipna=False).to_numpy(float)       # NaN if an arm has one measurement
SUB = {
    "All pairs": np.ones(len(p), bool),
    "First measurement < 14 d": first < 14,
    "First measurement <= 7 d": first <= 7,
    "Incubation >= 56 d": dur >= 56,
    "Incubation >= 56 d, first <= 7 d": (dur >= 56) & (first <= 7),
    "Incubation >= 90 d, first <= 1 d": (dur >= 90) & (first <= 1),
    "Incubation >= 56 d, first <= 7 d, steps <= 3x": (dur >= 56) & (first <= 7) & (step <= 3),
    "Incubation >= 56 d, first <= 7 d, steps <= 2x": (dur >= 56) & (first <= 7) & (step <= 2),
}
REL = "Incubation >= 56 d, first <= 7 d"


def estimates(take, cluster=None):
    l, h, c, q = lo[take], hi[take], cc[take], qv[take]
    st = study[take] if cluster is None else cluster
    inf, has = np.isfinite(l) | np.isfinite(h), np.isfinite(c)
    out = {}
    for name, m0 in SUB.items():
        m = m0[take]
        out[("design", name, "pairs", "normal")] = (interval_fit(l[m], h[m]), c[m & has].mean())
    for name in ["All pairs", REL]:
        m = SUB[name][take]
        wi, wc = study_weights(st, m & inf), study_weights(st, m & has)
        out[("weighting", name, "studies", "normal")] = (interval_fit(l[m], h[m], wi[m]),
                                                         np.sum(wc[m & has] * c[m & has]) / wc[m & has].sum())
        for d in ["logistic", "t4"]:
            out[("shape", name, "pairs", d)] = (interval_fit(l[m], h[m], dist=d), np.median(c[m & has]))
        for qq in [0.1, 0.2, 0.5, 1.0, 2.0]:
            mq = m & (q == qq)
            cq = c[mq & has]
            out[("threshold", f"{name} | q = {qq}", "pairs", "normal")] = (interval_fit(l[mq], h[mq]), cq.mean() if len(cq) >= 15 else np.nan)
    return out


def boot(seed):
    return estimates(*cluster_take(study, np.random.default_rng(seed)))


if __name__ == "__main__":
    point = estimates(np.arange(len(p)))
    bt = Parallel(n_jobs=4)(delayed(boot)(s) for s in range(B))
    rows = []
    inf_all, has_all = np.isfinite(lo) | np.isfinite(hi), np.isfinite(cc)
    for key, (ic, c) in point.items():
        b = np.array([x[key] for x in bt], float)
        name = key[1].split(" | ")[0]
        m = SUB[name] & ((qv == float(key[1].split("= ")[-1])) if " | " in key[1] else True)
        r = lambda a: np.exp(np.nanpercentile(a, [2.5, 97.5]))  # noqa: E731
        rows.append(dict(check=key[0], subset=key[1], weight=key[2], shape=key[3], n_pairs=int(m.sum()),
                         n_informative=int((m & inf_all).sum()), n_complete=int((m & has_all).sum()),
                         studies_informative=int(pd.Series(study[m & inf_all]).nunique()),
                         studies_complete=int(pd.Series(study[m & has_all]).nunique()),
                         ic_Q10=np.exp(ic), ic_lo=r(b[:, 0])[0], ic_hi=r(b[:, 0])[1],
                         cc_Q10=np.exp(c), cc_lo=r(b[:, 1])[0], cc_hi=r(b[:, 1])[1],
                         ratio=np.exp(ic - c), ratio_lo=r(b[:, 0] - b[:, 1])[0], ratio_hi=r(b[:, 0] - b[:, 1])[1]))
        # faster carbon loss under +4 C implied by each estimate, Q10^0.4 - 1, and the ratio of the two responses
        w4 = lambda a, d: np.expm1(0.4 * a) / np.expm1(0.4 * d)  # noqa: E731
        rows[-1].update(resp4_ic=100 * np.expm1(0.4 * ic), resp4_cc=100 * np.expm1(0.4 * c), resp4_ratio=w4(ic, c),
                        resp4_ratio_lo=np.nanpercentile(w4(b[:, 0], b[:, 1]), 2.5),
                        resp4_ratio_hi=np.nanpercentile(w4(b[:, 0], b[:, 1]), 97.5))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "q10_pooled_robustness.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(tab.round(3).to_string(index=False))

    # ---- influence of single studies -------------------------------------------------------------------------
    def loo(s):
        m = study != s
        return dict(study=s, n_informative=int((~m & inf_all).sum()), n_complete=int((~m & has_all).sum()),
                    ic=interval_fit(lo[m], hi[m]), cc=cc[m & has_all].mean())
    inf_tab = pd.DataFrame(Parallel(n_jobs=4)(delayed(loo)(s) for s in np.unique(study)))
    ic0, cc0 = point[("design", "All pairs", "pairs", "normal")]
    inf_tab["ic_Q10"], inf_tab["cc_Q10"] = np.exp(inf_tab.ic), np.exp(inf_tab.cc)
    inf_tab["ratio"] = np.exp(inf_tab.ic - inf_tab.cc)
    inf_tab["ic_change_pct"] = (np.exp(inf_tab.ic - ic0) - 1) * 100
    inf_tab.sort_values("ic_change_pct").to_csv(OUT / "q10_leave_one_study_out.csv", index=False)
    top = inf_tab.sort_values("n_informative", ascending=False).study.to_numpy()[:10]
    m = ~np.isin(study, top)
    ic10, cc10 = interval_fit(lo[m], hi[m]), cc[m & has_all].mean()
    print(f"\nleave one study out ({len(inf_tab)} studies): interval-censored Q10 {inf_tab.ic_Q10.min():.2f}-{inf_tab.ic_Q10.max():.2f}, "
          f"complete cases {inf_tab.cc_Q10.min():.2f}-{inf_tab.cc_Q10.max():.2f}, ratio {inf_tab.ratio.min():.3f}-{inf_tab.ratio.max():.3f}")
    print(inf_tab.reindex(inf_tab.ic_change_pct.abs().sort_values(ascending=False).index).head(6).round(3).to_string(index=False))
    print(f"without the ten studies with most informative pairs ({int((~m & inf_all).sum())} of {int(inf_all.sum())} informative pairs): "
          f"interval-censored {np.exp(ic10):.2f}, complete cases {np.exp(cc10):.2f}, ratio {np.exp(ic10 - cc10):.3f}")
    pd.DataFrame([dict(dropped="ten studies with most informative pairs", ic_Q10=np.exp(ic10), cc_Q10=np.exp(cc10), ratio=np.exp(ic10 - cc10),
                       informative_dropped=int((~m & inf_all).sum()), informative_total=int(inf_all.sum()))]
                 ).to_csv(OUT / "q10_leave_top10_out.csv", index=False)
