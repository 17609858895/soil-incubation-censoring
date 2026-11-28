"""Interval-censored equal-carbon Q10: treat coarse sampling and short incubations in one likelihood.

For one temperature arm the event time is only known to lie in (L, R]:
  L = last sampling day with cumulative loss < q (0 if the first sample already exceeds q),
  R = first sampling day with cumulative loss >= q (infinite if the incubation ended first).
For a cold/warm pair, ln Q10 = (10/dT) * ln(t_cold / t_warm) therefore lies in
  [ (10/dT) * (ln L_cold - ln R_warm),  (10/dT) * (ln R_cold - ln L_warm) ].
A normal distribution for ln Q10 is fitted to these intervals (no interpolation of event times at all).

Part 1: design-preserving simulation (same soils and seeds as 07) - does it remove the bias that remains
        after handling right-censoring only?
Part 2: the real data, adjacent pairs.
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).parent))
from surv_utils import OUT, QS

spec = importlib.util.spec_from_file_location("sim7", str(Path(__file__).parent / "07_simulation.py"))
sim7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim7)
warnings.filterwarnings("ignore")
R_SIM, B = 20, 200


def interval_normal_fit(lo, hi, x0=(0.7, -0.6)):
    """MLE of N(mu, s) from intervals [lo, hi]; infinite bounds allowed; rows with (-inf, inf) are ignored."""
    keep = np.isfinite(lo) | np.isfinite(hi)
    lo, hi = lo[keep], hi[keep]

    def nll(p):
        s = np.exp(p[1])
        a = stats.norm.cdf((hi - p[0]) / s)                 # cdf(+inf) = 1
        b = stats.norm.cdf((lo - p[0]) / s)                 # cdf(-inf) = 0
        return -np.sum(np.log(np.clip(a - b, 1e-300, None)))
    r = optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 4000})
    return r.x[0], np.exp(r.x[1]), int(keep.sum())


def pair_intervals(g, k):
    """g: one (soil, exp) at one threshold, sorted by T; needs columns T, L, R (days; L may be 0, R may be inf)."""
    T, L, R = g["T"].to_numpy(), g["L"].to_numpy(float), g["R"].to_numpy(float)
    out = []
    with np.errstate(divide="ignore"):
        lL, lR = np.log(L), np.log(R)
    for i in range(len(g) - 1):
        dT = T[i + 1] - T[i]
        if dT < 5:
            continue
        c = 10.0 / dT
        out.append((c * (lL[i] - lR[i + 1]), c * (lR[i] - lL[i + 1])))
    return out


# ------------------------------------------------------------------ part 1: simulation
def simulate_brackets(des, rng, noise=0.15):
    """Same random draws as sim7.simulate, but returns the sampling brackets instead of interpolated times."""
    soils = sorted({d[0] for d in des})
    th = {}
    for s in soils:
        th[s] = (min(np.exp(rng.normal(np.log(0.012), 0.8)), 0.25), np.exp(rng.normal(np.log(0.08), 0.7)),
                 np.exp(rng.normal(np.log(1.5e-4), 1.0)), sim7.Q10_FAST * np.exp(rng.normal(0, 0.12)),
                 sim7.Q10_SLOW * np.exp(rng.normal(0, 0.12)))
    rows = []
    for soil, exp, ref, T, days in des:
        c = sim7.curve(days, T, th[soil])
        c = np.cumsum(np.diff(np.r_[0.0, c]) * np.exp(rng.normal(0, noise, len(c))))
        tt, cc = np.r_[0.0, days], np.r_[0.0, c]
        for k, q in enumerate(QS):
            ltrue = sim7.true_time(q, T, th[soil])
            if cc[-1] < q:
                rows.append((soil, exp, T, k, days[-1], np.inf, ltrue))
            else:
                j = int(np.argmax(cc >= q))
                rows.append((soil, exp, T, k, tt[j - 1], tt[j], ltrue))
    return pd.DataFrame(rows, columns=["soil", "exp", "T", "k", "L", "R", "ln_true"])


def sim_one(rep, des):
    ev = simulate_brackets(des, np.random.default_rng(1000 + rep))
    out = []
    for k in range(len(QS)):
        iv, tr = [], []
        for _, g in ev[ev.k == k].groupby(["soil", "exp"], sort=False):
            g = g.sort_values("T")
            iv += pair_intervals(g, k)
            T, lt = g["T"].to_numpy(), g.ln_true.to_numpy()
            tr += [10.0 / (T[i + 1] - T[i]) * (lt[i] - lt[i + 1]) for i in range(len(g) - 1) if T[i + 1] - T[i] >= 5]
        iv = np.array(iv)
        mu, sd, n = interval_normal_fit(iv[:, 0], iv[:, 1])
        out.append(dict(rep=rep, q=QS[k], truth=np.mean(tr), interval_mle=mu, sd=sd, n_informative=n, n_pairs=len(iv)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ part 2: real data
def real_data():
    ev = pd.read_parquet(OUT / "events.parquet")
    ev = ev[ev.amended == 0].rename(columns={"Incu_temp": "T", "t_lo": "L", "t_hi": "R"})
    rows = []
    for (soil, exp, q), g in ev.groupby(["soil_uid", "Exp_ID", "q"], sort=False):
        g = g.sort_values("T")
        for lo, hi in pair_intervals(g, None):
            rows.append((g.Reference_ID.iloc[0], q, lo, hi))
    return pd.DataFrame(rows, columns=["ref", "q", "lo", "hi"])


def boot_real(seed, d):
    rng = np.random.default_rng(seed)
    out = {}
    for q, g in d.groupby("q"):
        st = g.ref.unique()
        idx = {s: np.flatnonzero(g.ref.to_numpy() == s) for s in st}
        take = np.concatenate([idx[s] for s in rng.choice(st, len(st))])
        out[q] = interval_normal_fit(g.lo.to_numpy()[take], g.hi.to_numpy()[take])[0]
    return out


def main():
    des = sim7.load_design()
    sim = pd.concat(Parallel(n_jobs=4, verbose=5)(delayed(sim_one)(r, des) for r in range(R_SIM)), ignore_index=True)
    sim.to_csv(OUT / "simulation_interval_replicates.csv", index=False)
    m = sim.groupby("q").mean(numeric_only=True)
    tab = pd.DataFrame({"truth_Q10": np.exp(m.truth), "interval_Q10": np.exp(m.interval_mle),
                        "rel_bias_%": (np.exp(m.interval_mle - m.truth) - 1) * 100,
                        "sd_over_reps": sim.groupby("q").interval_mle.std(),
                        "informative_share": m.n_informative / m.n_pairs})
    pd.set_option("display.width", 220)
    print("Simulation: interval-censored likelihood")
    print(tab.round(3))
    tab.to_csv(OUT / "simulation_interval_summary.csv")

    d = real_data()
    bt = pd.DataFrame(Parallel(n_jobs=4)(delayed(boot_real)(s, d) for s in range(B)))
    rows = []
    for q, g in d.groupby("q"):
        mu, sd, n = interval_normal_fit(g.lo.to_numpy(), g.hi.to_numpy())
        rows.append(dict(q=q, n_pairs=len(g), n_informative=n, Q10=np.exp(mu), lo=np.exp(np.percentile(bt[q], 2.5)),
                         hi=np.exp(np.percentile(bt[q], 97.5)), sd_lnq10=sd))
    real = pd.DataFrame(rows)
    old = pd.read_csv(OUT / "q10q_censoring_bias.csv")
    old = old[old.scope == "adjacent"].set_index("q")
    real["complete_case_Q10"] = real.q.map(old.naive_Q10)
    real["right_censored_Q10"] = real.q.map(old.cens_Q10)
    print("\nReal data, adjacent pairs: interval-censored likelihood (95% study-cluster bootstrap)")
    print(real.round(3).to_string(index=False))
    real.to_csv(OUT / "q10q_interval_censored.csv", index=False)


if __name__ == "__main__":
    main()
