"""Time-to-loss events and censored equal-carbon temperature sensitivity (Q10-q).

Event: the day on which a soil x temperature series has mineralised q% of its initial SOC.
  observed   -> bracketed by two sampling days (interval-censored; linear interpolation for a point value)
  right-cens -> incubation ended before q% was reached
Paired Q10-q for two temperatures of the same soil and experiment:
  Q10 = (t_cold / t_warm) ** (10 / dT)
  cold arm censored, warm arm observed -> only a LOWER bound on Q10 (right-censored Q10)
  cold observed, warm censored         -> only an UPPER bound (left-censored Q10)
The complete-case estimate (both observed) is compared with a censored-likelihood estimate.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
QS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]          # % of initial SOC

long = pd.read_parquet(OUT / "clean_long.parquet")
ser = pd.read_parquet(OUT / "series.parquet")
long = long[long.Cumu_SOC.notna()].copy()

# ---- event table -----------------------------------------------------------
rows = []
for uid, g in long.groupby("series_uid", sort=False):
    g = g.sort_values("day")
    t = np.r_[0.0, g["day"].to_numpy(float)]
    c = np.r_[0.0, np.maximum.accumulate(g["frac_pct"].to_numpy(float))]
    for q in QS:
        if c[-1] < q:
            rows.append((uid, q, 0, t[-1], np.inf, t[-1]))
        else:
            j = int(np.argmax(c >= q))
            lo, hi = t[j - 1], t[j]
            tstar = lo + (q - c[j - 1]) / (c[j] - c[j - 1]) * (hi - lo) if c[j] > c[j - 1] else hi
            rows.append((uid, q, 1, lo, hi, max(tstar, 1e-3)))
ev = pd.DataFrame(rows, columns=["series_uid", "q", "event", "t_lo", "t_hi", "t_star"])
ev = ev.merge(ser, on="series_uid", how="left")
ev.to_parquet(OUT / "events.parquet", index=False)

un = ev[ev.amended == 0]
summ = un.groupby("q").agg(n=("event", "size"), events=("event", "sum"),
                           med_t_obs=("t_star", lambda s: s[un.loc[s.index, "event"] == 1].median()),
                           med_width_ratio=("t_hi", lambda s: np.nanmedian(
                               (s / un.loc[s.index, "t_lo"].replace(0, np.nan))[un.loc[s.index, "event"] == 1])))
summ["censored_share"] = 1 - summ.events / summ.n
print("Event table (unamended series)")
print(summ.round(3))

# ---- paired Q10-q with censoring -------------------------------------------
pairs = []
for (soil, exp, q), g in un.groupby(["soil_uid", "Exp_ID", "q"], sort=False):
    g = g.sort_values("Incu_temp")
    T = g.Incu_temp.to_numpy()
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            dT = T[j] - T[i]
            if dT < 5:
                continue
            a, b = g.iloc[i], g.iloc[j]          # a = cold, b = warm
            k = 10.0 / dT
            if a.event and b.event:
                lo = hi = k * np.log(a.t_star / b.t_star); st = "exact"
            elif (not a.event) and b.event:
                lo, hi, st = k * np.log(a.t_star / b.t_star), np.inf, "lower_bound"
            elif a.event and (not b.event):
                lo, hi, st = -np.inf, k * np.log(a.t_star / b.t_star), "upper_bound"
            else:
                lo, hi, st = -np.inf, np.inf, "none"
            pairs.append((soil, exp, a.Reference_ID, q, T[i], T[j], dT, j - i == 1, st, lo, hi,
                          a.last_day, b.last_day, a.Eco_type, a.MAT))
pairs = pd.DataFrame(pairs, columns=["soil_uid", "Exp_ID", "Reference_ID", "q", "T_cold", "T_warm", "dT",
                                     "adjacent", "status", "lnq10_lo", "lnq10_hi", "dur_cold", "dur_warm",
                                     "Eco_type", "MAT"])
pairs.to_parquet(OUT / "pairs_q10q.parquet", index=False)
print("\nPair status counts (all pairs with dT >= 5)")
print(pd.crosstab(pairs.q, pairs.status))


def censored_normal_fit(lo, hi):
    """MLE of a normal distribution for ln Q10 with exact / left / right censored observations."""
    exact = lo == hi
    def nll(p):
        mu, ls = p
        s = np.exp(ls)
        ll = stats.norm.logpdf(lo[exact], mu, s).sum()
        rc = (~exact) & np.isfinite(lo) & ~np.isfinite(hi)
        lc = (~exact) & ~np.isfinite(lo) & np.isfinite(hi)
        ll += stats.norm.logsf(lo[rc], mu, s).sum() + stats.norm.logcdf(hi[lc], mu, s).sum()
        return -ll
    x0 = [np.mean(lo[exact]) if exact.any() else 0.7, np.log(np.std(lo[exact]) + 0.1) if exact.any() else -0.5]
    r = optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 4000})
    return r.x[0], np.exp(r.x[1])


def summarise(d, rng, B=400):
    d = d[d.status != "none"]
    lo, hi = d.lnq10_lo.to_numpy(), d.lnq10_hi.to_numpy()
    ex = d.status.eq("exact").to_numpy()
    naive_mean, naive_med = lo[ex].mean(), np.median(lo[ex])
    mu, sd = censored_normal_fit(lo, hi)
    # study-level cluster bootstrap
    studies = d.Reference_ID.unique()
    idx = {s: np.flatnonzero(d.Reference_ID.to_numpy() == s) for s in studies}
    bn, bc = [], []
    for _ in range(B):
        take = np.concatenate([idx[s] for s in rng.choice(studies, len(studies))])
        l, h = lo[take], hi[take]
        e = l == h
        if e.sum() < 5:
            continue
        bn.append(l[e].mean())
        bc.append(censored_normal_fit(l, h)[0])
    return dict(n_exact=int(ex.sum()), n_lower=int((d.status == "lower_bound").sum()),
                n_upper=int((d.status == "upper_bound").sum()), n_studies=len(studies),
                naive_lnq10=naive_mean, naive_lo=np.percentile(bn, 2.5), naive_hi=np.percentile(bn, 97.5),
                cens_lnq10=mu, cens_lo=np.percentile(bc, 2.5), cens_hi=np.percentile(bc, 97.5), cens_sd=sd,
                naive_Q10=np.exp(naive_mean), cens_Q10=np.exp(mu), naive_median_Q10=np.exp(naive_med),
                diff_lo=np.percentile(np.array(bc) - np.array(bn), 2.5),
                diff_hi=np.percentile(np.array(bc) - np.array(bn), 97.5))


rng = np.random.default_rng(0)
res = []
for scope, sub in [("all_pairs", pairs), ("adjacent", pairs[pairs.adjacent])]:
    for q, d in sub.groupby("q"):
        r = summarise(d, rng); r.update(scope=scope, q=q); res.append(r)
res = pd.DataFrame(res).set_index(["scope", "q"])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("\nComplete-case vs censored-likelihood Q10-q (geometric mean; 95% study-cluster bootstrap)")
print(res[["n_exact", "n_lower", "n_upper", "n_studies", "naive_Q10", "cens_Q10", "naive_median_Q10",
           "naive_lo", "naive_hi", "cens_lo", "cens_hi", "diff_lo", "diff_hi", "cens_sd"]].round(3))
res.reset_index().to_csv(OUT / "q10q_censoring_bias.csv", index=False)

# by cold-arm temperature class and ecosystem (adjacent pairs)
adj = pairs[pairs.adjacent & (pairs.status != "none")]
out = []
for (q, eco), d in adj.groupby(["q", "Eco_type"]):
    if (d.status == "exact").sum() < 15:
        continue
    lo, hi = d.lnq10_lo.to_numpy(), d.lnq10_hi.to_numpy(); ex = lo == hi
    mu, sd = censored_normal_fit(lo, hi)
    out.append((q, eco, int(ex.sum()), int((~ex).sum()), np.exp(lo[ex].mean()), np.exp(mu)))
out = pd.DataFrame(out, columns=["q", "Eco_type", "n_exact", "n_cens", "naive_Q10", "cens_Q10"])
print("\nBy ecosystem (adjacent pairs)")
print(out.round(3).to_string(index=False))
out.to_csv(OUT / "q10q_censoring_bias_by_eco.csv", index=False)
