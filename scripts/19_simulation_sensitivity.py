"""Sensitivity of the design simulation (13_design_simulation.py) to its assumptions.

One assumption is changed at a time: pool Q10 values, size of the fast pool, rate of the slow pool, measurement
noise, between-soil spread of Q10, placement of the measurement days, and the incubation temperatures.
Every scenario uses the same random seeds as the base run, so differences between scenarios are not sampling noise.
The base scenario with REPS = 8 reproduces design_simulation_replicates.csv exactly (checked at the end).

Outputs: sim_sensitivity_cells.csv (scenario x incubation length x first day x threshold) and
         sim_sensitivity_summary.csv (range of the bias of both estimators within three design regions).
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
QS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
N_SOIL, REPS = 500, 4
DUR = [7, 14, 28, 56, 112, 224, 448, 896]
FIRST = [1, 2, 4, 7, 14, 28]
BASE = dict(q_fast=2.0, q_slow=3.2, f_med=0.012, kf_med=0.08, ks_med=1.5e-4, noise=0.15, sd_q=0.12,
            sched="doubling", temps=(5.0, 15.0, 25.0))
SCEN = {
    "Base": {},
    "Equal pool Q10 (2.5, 2.5)": dict(q_fast=2.5, q_slow=2.5),
    "Reversed pool Q10 (3.2, 2.0)": dict(q_fast=3.2, q_slow=2.0),
    "Stronger contrast (2.0, 4.5)": dict(q_slow=4.5),
    "Fast pool 0.5% of SOC": dict(f_med=0.005),
    "Fast pool 3% of SOC": dict(f_med=0.03),
    "Slow pool 3 times slower": dict(ks_med=0.5e-4),
    "Slow pool 3 times faster": dict(ks_med=4.5e-4),
    "Noise 5%": dict(noise=0.05),
    "Noise 30%": dict(noise=0.30),
    "Q10 spread among soils 0.30": dict(sd_q=0.30),
    "Evenly spaced measurements": dict(sched="even"),
    "Temperatures 15, 25, 35": dict(temps=(15.0, 25.0, 35.0)),
    "Temperatures 10, 15, 20, 25": dict(temps=(10.0, 15.0, 20.0, 25.0)),
}


def interval_normal_fit(lo, hi, x0=(0.7, -0.6)):
    """Same estimator as ice_q10.interval_normal_fit (copied so that workers do not load the survival stack)."""
    keep = np.isfinite(lo) | np.isfinite(hi)
    lo, hi = lo[keep], hi[keep]
    if keep.sum() < 8:
        return np.nan, np.nan, int(keep.sum())

    def nll(p):
        s = np.exp(np.clip(p[1], -4, 3))
        return -np.sum(np.log(np.clip(stats.norm.cdf((hi - p[0]) / s) - stats.norm.cdf((lo - p[0]) / s), 1e-300, None)))
    r = optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 4000})
    return r.x[0], float(np.exp(np.clip(r.x[1], -4, 3))), int(keep.sum())


def draw_soils(rng, n, P):
    f = np.minimum(np.exp(rng.normal(np.log(P["f_med"]), 0.8, n)), 0.25)
    kf = np.exp(rng.normal(np.log(P["kf_med"]), 0.7, n))
    ks = np.exp(rng.normal(np.log(P["ks_med"]), 1.0, n))
    qf = P["q_fast"] * np.exp(rng.normal(0, P["sd_q"], n))
    qs = P["q_slow"] * np.exp(rng.normal(0, P["sd_q"], n))
    return f, kf, ks, qf, qs


def curve(t, th, temps):
    f, kf, ks, qf, qs = [a[:, None, None] for a in th]
    u = ((temps - 20.0) / 10.0)[None, :, None]
    return 100.0 * (f * (1 - np.exp(-kf * qf ** u * t)) + (1 - f) * (1 - np.exp(-ks * qs ** u * t)))


def true_ln_time(q, th, temps):
    lo = np.full((len(th[0]), len(temps), 1), -8.0)
    hi = np.full_like(lo, 16.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        below = curve(np.exp(mid), th, temps) < q
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return (0.5 * (lo + hi))[:, :, 0]


def schedule(f0, D, kind):
    days = [f0]
    while days[-1] * 2 < D:
        days.append(days[-1] * 2)
    days = np.array(days + [D], float)
    if kind == "even":                                   # same number of measurements, equal spacing
        days = np.unique(np.round(np.linspace(f0, D, len(days))))
    return days


def one(name, rep):
    P = {**BASE, **SCEN[name]}
    temps = np.array(P["temps"])
    c10 = (10.0 / np.diff(temps))[None, :]
    rng = np.random.default_rng(5000 + rep)
    th = draw_soils(rng, N_SOIL, P)
    truth = {q: true_ln_time(q, th, temps) for q in QS}
    rows = []
    for D in DUR:
        for f0 in FIRST:
            if f0 >= D:
                continue
            days = schedule(f0, D, P["sched"])
            c = curve(days[None, None, :], th, temps)
            inc = np.diff(np.concatenate([np.zeros_like(c[:, :, :1]), c], axis=2), axis=2)
            cum = np.cumsum(inc * np.exp(rng.normal(0, P["noise"], inc.shape)), axis=2)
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
                lo = (c10 * (lL[:, :-1] - lR[:, 1:])).ravel()
                hi = (c10 * (lR[:, :-1] - lL[:, 1:])).ravel()
                both = (reached[:, :-1] & reached[:, 1:]).ravel()
                ccv = (c10 * (lt[:, :-1] - lt[:, 1:])).ravel()[both]
                tr = (c10 * (truth[q][:, :-1] - truth[q][:, 1:])).ravel()
                mu, sd, n_inf = interval_normal_fit(lo, hi)
                rows.append(dict(scenario=name, rep=rep, D=D, first=f0, q=q, truth=tr.mean(),
                                 cc=ccv.mean() if len(ccv) >= 15 else np.nan, ice=mu, cc_share=both.mean(),
                                 inf_share=n_inf / len(lo), n_meas=len(days)))
    return pd.DataFrame(rows)


def region(D, first):
    return np.where((D >= 56) & (first <= 7), "Incubation >= 56 d, first <= 7 d",
                    np.where(first >= 14, "First measurement >= 14 d", "Incubation <= 28 d, first <= 7 d"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":      # the base scenario must reproduce script 13 replicate by replicate
        old = pd.read_csv(OUT / "design_simulation_replicates.csv")
        new = pd.concat([one("Base", r) for r in range(2)], ignore_index=True)
        m = old.merge(new, on=["rep", "D", "first", "q"], suffixes=("_old", "_new"))
        print("rows compared:", len(m), "| max |difference| truth, cc, ice:",
              [float(np.nanmax(np.abs(m[f"{k}_old"] - m[f"{k}_new"]))) for k in ["truth", "cc", "ice"]])
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "summary":   # rebuild the summary from the stored cells
        tab = pd.read_csv(OUT / "sim_sensitivity_cells.csv")
    else:
        tasks = [(n, r) for n in SCEN for r in range(REPS)]
        res = pd.concat(Parallel(n_jobs=4, verbose=5)(delayed(one)(n, r) for n, r in tasks), ignore_index=True)
        g = res.groupby(["scenario", "D", "first", "q"], sort=False)
        tab = g.agg(truth=("truth", "mean"), cc=("cc", "mean"), ice=("ice", "mean"), ice_rep_sd=("ice", "std"),
                    cc_share=("cc_share", "mean"), inf_share=("inf_share", "mean"), n_meas=("n_meas", "mean")).reset_index()
        tab["true_Q10"] = np.exp(tab.truth)
        tab["cc_bias_pct"] = (np.exp(tab.cc - tab.truth) - 1) * 100
        tab["ice_bias_pct"] = (np.exp(tab.ice - tab.truth) - 1) * 100
        tab["region"] = region(tab.D.to_numpy(), tab["first"].to_numpy())
        tab.to_csv(OUT / "sim_sensitivity_cells.csv", index=False)
    # Designs with only two measurements are summarised apart: one bracket per arm cannot locate the estimate.
    rows = []
    for two, x0 in [(False, tab[tab.n_meas >= 3]), (True, tab[tab.n_meas < 3])]:
        for (s, q, rg), x in x0.groupby(["scenario", "q", "region"], sort=False):
            r = dict(scenario=s, q=q, region=rg, two_measurements=two, cells=len(x), true_Q10=x.true_Q10.mean())
            for k, nm in [("cc_bias_pct", "cc"), ("ice_bias_pct", "ice")]:
                v = x[k].dropna()
                r.update({f"{nm}_min": v.min(), f"{nm}_median": v.median(), f"{nm}_max": v.max(),
                          f"{nm}_within5": float((v.abs() <= 5).mean()), f"{nm}_cells": len(v)})
            rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "sim_sensitivity_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    for q in [0.2, 1.0, 2.0]:
        print(f"\nq = {q}%: bias (%) of both estimators, range over the cells of each design region (three or more measurements)")
        print(summ[(summ.q == q) & ~summ.two_measurements].drop(columns=["q", "cells", "two_measurements"]).round(1).to_string(index=False))
    print("\ndesigns with two measurements, q = 1%:")
    print(summ[(summ.q == 1.0) & summ.two_measurements].drop(columns=["q", "two_measurements"]).round(1).to_string(index=False))
