"""Design-preserving simulation: does censoring bias equal-carbon Q10, and which estimator recovers the truth?

The real sampling design is kept (same soils, temperature arms, sampling days and incubation lengths).
Each soil gets a two-pool first-order system with a temperature-sensitive slow pool (Q10_slow > Q10_fast),
so the true Q10 of the carbon lost up to q% rises with q. Truth is computed from noise-free, unlimited-length
curves on the same temperature pairs. Estimators:
  complete-case     mean ln Q10-q over pairs where both arms reached q
  censored MLE      pairwise normal likelihood with lower/upper bounds
  TT-AFT frailty    joint time-to-loss model with soil frailty (Q10 form)
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).parent))
from surv_utils import OUT, QS
from tt_aft import fit_ttaft, predict_ttaft

warnings.filterwarnings("ignore")
R_PAIR, R_TT = 30, 4
Q10_FAST, Q10_SLOW = 2.0, 3.2


def load_design():
    long = pd.read_parquet(OUT / "clean_long.parquet")
    long = long[(long.amended == 0) & long.Cumu_SOC.notna()]
    des = []
    for (soil, exp, T), g in long.groupby(["soil_uid", "Exp_ID", "Incu_temp"], sort=False):
        des.append((soil, exp, g.Reference_ID.iloc[0], float(T), np.sort(g.day.to_numpy(float))))
    return des


def curve(t, T, th):
    f, kf, ks, qf, qs = th
    u = (T - 20.0) / 10.0
    return 100.0 * (f * (1 - np.exp(-kf * qf ** u * t)) + (1 - f) * (1 - np.exp(-ks * qs ** u * t)))


def true_time(q, T, th):
    lo, hi = -8.0, 16.0                       # ln days
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if curve(np.exp(mid), T, th) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def simulate(des, rng, noise=0.15):
    soils = sorted({d[0] for d in des})
    th = {}
    for s in soils:
        th[s] = (min(np.exp(rng.normal(np.log(0.012), 0.8)), 0.25), np.exp(rng.normal(np.log(0.08), 0.7)),
                 np.exp(rng.normal(np.log(1.5e-4), 1.0)), Q10_FAST * np.exp(rng.normal(0, 0.12)),
                 Q10_SLOW * np.exp(rng.normal(0, 0.12)))
    rows = []
    for soil, exp, ref, T, days in des:
        c = curve(days, T, th[soil])
        inc = np.diff(np.r_[0.0, c]) * np.exp(rng.normal(0, noise, len(c)))
        c = np.cumsum(inc)
        tt = np.r_[0.0, days]
        cc = np.r_[0.0, c]
        for k, q in enumerate(QS):
            ltrue = true_time(q, T, th[soil])
            if cc[-1] < q:
                rows.append((soil, exp, ref, T, k, 0, days[-1], ltrue))
            else:
                j = int(np.argmax(cc >= q))
                ts = tt[j - 1] + (q - cc[j - 1]) / (cc[j] - cc[j - 1]) * (tt[j] - tt[j - 1])
                rows.append((soil, exp, ref, T, k, 1, max(ts, 1e-3), ltrue))
    return pd.DataFrame(rows, columns=["soil", "exp", "ref", "T", "k", "event", "time", "ln_true"])


def cens_fit(lo, hi):
    ex = lo == hi
    rc = (~ex) & np.isfinite(lo) & ~np.isfinite(hi)
    lc = (~ex) & ~np.isfinite(lo) & np.isfinite(hi)

    def nll(p):
        s = np.exp(p[1])
        return -(stats.norm.logpdf(lo[ex], p[0], s).sum() + stats.norm.logsf(lo[rc], p[0], s).sum()
                 + stats.norm.logcdf(hi[lc], p[0], s).sum())
    return optimize.minimize(nll, [lo[ex].mean(), np.log(lo[ex].std() + 0.1)], method="Nelder-Mead").x[0]


def pair_estimates(ev):
    out = []
    for k in range(len(QS)):
        lo, hi, tr = [], [], []
        for _, g in ev[ev.k == k].groupby(["soil", "exp"], sort=False):
            g = g.sort_values("T")
            T, e, lt, ltrue = g["T"].to_numpy(), g.event.to_numpy(), np.log(g.time.to_numpy()), g.ln_true.to_numpy()
            for i in range(len(g) - 1):
                dT = T[i + 1] - T[i]
                if dT < 5:
                    continue
                kk = 10.0 / dT
                tr.append(kk * (ltrue[i] - ltrue[i + 1]))
                v = kk * (lt[i] - lt[i + 1])
                if e[i] and e[i + 1]:
                    lo.append(v); hi.append(v)
                elif (not e[i]) and e[i + 1]:
                    lo.append(v); hi.append(np.inf)
                elif e[i] and (not e[i + 1]):
                    lo.append(-np.inf); hi.append(v)
        lo, hi = np.array(lo), np.array(hi)
        ex = lo == hi
        out.append(dict(k=k, q=QS[k], truth=np.mean(tr), n_pairs=len(tr), n_exact=int(ex.sum()),
                        cens_share=1 - ex.sum() / max(len(lo), 1), naive=lo[ex].mean(), cens_mle=cens_fit(lo, hi)))
    return pd.DataFrame(out)


def tt_estimate(ev, seed):
    codes, uniq = pd.factorize(ev.soil)
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(uniq), 2))[codes]                    # uninformative covariates
    lt = np.log(ev.time.to_numpy())
    hi = np.where(ev.event.to_numpy() == 1, lt, np.inf)
    val = np.zeros(len(ev), bool)
    arms = ev.groupby(["soil", "exp"])["T"].unique()
    for (s, x), temps in arms.items():
        if len(temps) >= 3 and rng.random() < 0.3:
            val |= ((ev.soil == s) & (ev.exp == x) & (ev["T"] == rng.choice(temps))).to_numpy()
    res = {}
    for name, mask in [("tt_frailty", np.ones(len(ev), bool)), ("tt_frailty_cc", ev.event.to_numpy() == 1)]:
        c2, u2 = pd.factorize(ev.soil[mask])
        m = fit_ttaft(X[mask], ev["T"].to_numpy(float)[mask], ev.k.to_numpy()[mask], lt[mask], hi[mask], val[mask],
                      len(QS), soil_idx=c2 + 1, n_soil=len(u2), val_conditional=True, seed=seed, t_form="q10",
                      hidden=(16,), drop=0.0, skip=False)
        a = [float(np.median(predict_ttaft(m, X[:200], np.full(200, 20.0), np.full(200, k))[2])) for k in range(len(QS))]
        res[name] = a
    return res


def one(rep, des, with_tt):
    rng = np.random.default_rng(1000 + rep)
    ev = simulate(des, rng)
    est = pair_estimates(ev)
    est["rep"] = rep
    est["event_share"] = ev.groupby("k").event.mean().to_numpy()
    if with_tt:
        r = tt_estimate(ev, rep)
        for n, a in r.items():
            est[n] = a
    return est


def main():
    des = load_design()
    print("design series:", len(des))
    t0 = time.time()
    res = Parallel(n_jobs=6, verbose=5)(delayed(one)(r, des, r < R_TT) for r in range(R_PAIR))
    res = pd.concat(res, ignore_index=True)
    res.to_csv(OUT / "simulation_replicates.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")
    cols = ["truth", "naive", "cens_mle", "tt_frailty", "tt_frailty_cc"]
    summ = res.groupby("q").agg(event_share=("event_share", "mean"), pair_cens_share=("cens_share", "mean"),
                                **{c: (c, "mean") for c in cols}, naive_sd=("naive", "std"),
                                cens_sd=("cens_mle", "std"), tt_sd=("tt_frailty", "std"))
    q10 = np.exp(summ[cols]).add_prefix("Q10_")
    pd.set_option("display.width", 250)
    print("\nMean over replicates (geometric-mean Q10 of the carbon lost up to q)")
    print(pd.concat([summ[["event_share", "pair_cens_share"]], q10], axis=1).round(3))
    print("\nRelative bias of Q10 (%)")
    print(((q10.div(q10.Q10_truth, axis=0) - 1) * 100).drop(columns="Q10_truth").round(1))
    summ.to_csv(OUT / "simulation_summary.csv")


if __name__ == "__main__":
    main()
