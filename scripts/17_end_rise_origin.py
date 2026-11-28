"""Where does the within-trial rise of step-wise equal-carbon Q10 come from?

Every published trial (Zhang et al. 2024; treatment = Exp_ID, cold and warm temperature) is matched to the raw
cumulative curves of the ESSD dataset, and the step-wise Q10 is recomputed by linear interpolation.

1  algorithm    does the published table go beyond the data, and how close is it to linear interpolation?
2  categories   steps that both arms complete before their first measurement (interpolated from the origin),
                mixed steps, and steps bracketed by measurements in both arms: within-trial Q10 by category
3  regression   trial fixed effects: ln Q10 on carbon respired, share of the incubation elapsed, step category
4  triplets     neighbouring temperature triplets: at the same respired fraction, does the pair whose cold arm is
                about to end rise more than the pair of the two warmer arms? (raw curves, bracketed steps only)

Run with:  python -I scripts/17_end_rise_origin.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rdata_min import read_rdata  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "results"
B = 400
F = np.arange(0, 40.0001, 0.2)

d3 = read_rdata(ROOT / "external" / "pnas2024_data" / "Q10_global_initial.Rdata")["d3"]
d3["step"] = np.round(d3.RF / 0.2).astype(int)
raw = pd.read_csv(ROOT / "data.csv", encoding="latin-1", low_memory=False, usecols=["Exp_ID", "Reference_ID", "Soil_ID"])
ref = raw.groupby("Exp_ID").Reference_ID.first()
long = pd.read_parquet(OUT / "clean_long.parquet")
long = long[long.Cumu_SOC.notna()]
arm = {}
for (e, T), g in long.groupby(["Exp_ID", "Incu_temp"]):
    g = g.sort_values("day")
    t, c = np.r_[0.0, g.day.to_numpy(float)], np.r_[0.0, np.maximum.accumulate(g.frac_pct.to_numpy(float))]
    k = np.r_[True, np.diff(c) > 0]
    arm[(int(e), float(T))] = dict(reach=np.interp(F, c[k], t[k], right=np.nan), first=float(g.day.min()),
                                   dur=float(g.day.max()), final=float(c[-1]))


def boot_idx(study, rng):
    u = np.unique(study)
    pos = {s: np.flatnonzero(study == s) for s in u}
    return np.concatenate([pos[s] for s in rng.choice(u, len(u))])


def ci(a):
    return np.nanpercentile(a, 2.5, 0), np.nanpercentile(a, 97.5, 0)


# ------------------------------------------------------------------ 1: published table against linear interpolation
rows = []
for (e, Tc, Tw), g in d3.groupby(["Treatment", "Temp", "Temp2"]):
    a, b = arm[(int(e), float(Tc))], arm[(int(e), float(Tw))]
    s = g.step.to_numpy()
    tc, tw = np.diff(a["reach"]), np.diff(b["reach"])
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (tc / tw) ** (10.0 / (Tw - Tc))
    rows.append(pd.DataFrame({"Treatment": e, "Temp": Tc, "Temp2": Tw, "step": s, "Q10": g.Q10.to_numpy(), "Q10_lin": q[s - 1],
                              "end_cold": a["reach"][s], "end_warm": b["reach"][s], "start_cold": a["reach"][s - 1],
                              "start_warm": b["reach"][s - 1], "first_cold": a["first"], "first_warm": b["first"],
                              "dur_cold": a["dur"], "final_min": min(a["final"], b["final"])}))
d = pd.concat(rows, ignore_index=True)
d["trial"] = d.Treatment.astype(int).astype(str) + "_" + d.Temp.astype(str) + "_" + d.Temp2.astype(str)
d["study"] = d.Treatment.map(ref)
d["c"] = d.step * 0.2
d["u"] = (d.end_cold / d.dur_cold).clip(0, 1)
A = (d.end_cold <= d.first_cold + 1e-9) & (d.end_warm <= d.first_warm + 1e-9)
C = (d.start_cold >= d.first_cold - 1e-9) & (d.start_warm >= d.first_warm - 1e-9)
d["cat"] = np.where(A, "before first measurement", np.where(C, "between measurements", "mixed"))
tr = d.groupby("trial").agg(last=("step", "max"), final_min=("final_min", "first"))
lr = np.log(d.Q10 / d.Q10_lin)
alg = dict(trials=len(tr), beyond_data=int((tr["last"] * 0.2 > tr.final_min + 1e-6).sum()),
           within_one_step_of_end=int(((tr.final_min - tr["last"] * 0.2) < 0.2).sum()),
           first_step_identical=float(np.mean(np.abs(lr[d.step == 1]) < 1e-6)),
           all_steps_within_5pct=float(np.mean(np.abs(lr) < 0.05)), corr_ln_q10=float(np.corrcoef(np.log(d.Q10), np.log(d.Q10_lin))[0, 1]))
pd.DataFrame([alg]).to_csv(OUT / "end_rise_algorithm_check.csv", index=False)
print("1  published table against linear interpolation:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in alg.items()})

# ------------------------------------------------------------------ 2: step categories
share = (pd.crosstab(d.step, d.cat, normalize="index") * 100).reset_index()
share["c"] = share.step * 0.2
share.to_csv(OUT / "end_rise_category_share.csv", index=False)
res_cat, res_fe = [], []
for col in ["Q10", "Q10_lin"]:
    g = d.assign(y=np.log(d[col]))
    g = g[np.isfinite(g.y) & np.isfinite(g.u)]
    g = g[g.groupby("trial").y.transform("size") >= 5].reset_index(drop=True)
    st, tri = g.study.to_numpy(), g.trial.to_numpy()
    cats = ["before first measurement", "mixed", "between measurements"]

    def by_cat(idx):
        s = g.iloc[idx]
        yd = s.y - s.groupby("trial").y.transform("mean")
        return np.array([yd[s.cat == k].mean() for k in cats])

    X = np.c_[g.c, g.u, (g.cat == "mixed").astype(float), (g.cat == "between measurements").astype(float)]
    y = g.y.to_numpy()

    def fe(idx, cols=(0, 1, 2, 3)):
        Xs, ys, ts = X[idx][:, cols], y[idx], tri[idx]
        Xd = Xs - pd.DataFrame(Xs).groupby(ts).transform("mean").to_numpy()
        yd = ys - pd.Series(ys).groupby(ts).transform("mean").to_numpy()
        return np.linalg.lstsq(Xd, yd, rcond=None)[0]

    rng = np.random.default_rng(0)
    idxs = [boot_idx(st, rng) for _ in range(B)]
    all_idx = np.arange(len(g))
    pc, bc = by_cat(all_idx), np.array([by_cat(i) for i in idxs])
    lo, hi = ci(bc - bc[:, [0]])
    for k, name in enumerate(cats):
        res_cat.append(dict(q10=col, category=name, n=int((g.cat == name).sum()), trials=int(g[g.cat == name].trial.nunique()),
                            within_trial_ratio=np.exp(pc[k]), geo_mean_Q10=np.exp(g.y[g.cat == name].mean()),
                            ratio_vs_before_first=np.exp(pc[k] - pc[0]), lo=np.exp(lo[k]), hi=np.exp(hi[k])))
    for label, cols, names in [("carbon and time", (0, 1), ["per 1% carbon respired", "start to end of incubation"]),
                               ("with step category", (0, 1, 2, 3), ["per 1% carbon respired", "start to end of incubation",
                                                                      "mixed vs before first measurement",
                                                                      "between measurements vs before first measurement"])]:
        p = fe(all_idx, cols)
        bt = np.array([fe(i, cols) for i in idxs])
        lo, hi = ci(bt)
        for k, nm in enumerate(names):
            res_fe.append(dict(q10=col, model=label, term=nm, coef=p[k], lo=lo[k], hi=hi[k], trials=g.trial.nunique(), rows=len(g)))
cat_tab, fe_tab = pd.DataFrame(res_cat), pd.DataFrame(res_fe)
cat_tab.to_csv(OUT / "end_rise_category_effect.csv", index=False)
fe_tab.to_csv(OUT / "end_rise_fe_regression.csv", index=False)
pd.set_option("display.width", 250)
print("\n2  step categories (share of trial-steps by step, %):")
print(share.set_index("step").loc[[1, 2, 5, 10, 20, 40]].drop(columns="c").round(0).to_string())
print(cat_tab.round(3).to_string(index=False))
print("\n3  trial fixed-effect regressions of ln Q10")
print(fe_tab.round(3).to_string(index=False))

# ------------------------------------------------------------------ 4: three-temperature soils on the raw curves
by = {}
for (e, T) in arm:
    by.setdefault(e, []).append(T)
rows = []
for e, ts in by.items():
    ts = sorted(ts)
    for i in range(len(ts) - 2):
        if ts[i + 1] - ts[i] < 5 or ts[i + 2] - ts[i + 1] < 5:
            continue
        a1, a2, a3 = arm[(e, ts[i])], arm[(e, ts[i + 1])], arm[(e, ts[i + 2])]
        with np.errstate(divide="ignore", invalid="ignore"):
            q1 = (10 / (ts[i + 1] - ts[i])) * (np.log(np.diff(a1["reach"])) - np.log(np.diff(a2["reach"])))
            q2 = (10 / (ts[i + 2] - ts[i + 1])) * (np.log(np.diff(a2["reach"])) - np.log(np.diff(a3["reach"])))
        ok1 = np.isfinite(q1) & (a1["reach"][:-1] >= a1["first"]) & (a2["reach"][:-1] >= a2["first"])
        ok2 = np.isfinite(q2) & (a2["reach"][:-1] >= a2["first"]) & (a3["reach"][:-1] >= a3["first"])
        if ok1.sum() < 8:
            continue
        k1 = np.flatnonzero(np.isfinite(q1))[-1]
        last2 = [k for k in (k1 - 1, k1) if ok1[k] and ok2[k]]
        early = [k for k in range(0, k1 - 3) if ok1[k] and ok2[k]]
        if len(last2) < 1 or len(early) < 3:
            continue
        rows.append(dict(Exp_ID=e, study=ref.get(e), T1=ts[i], T2=ts[i + 1], T3=ts[i + 2], last_step_pct=(k1 + 1) * 0.2,
                         cold_pair=np.median(q1[last2]) - np.median(q1[early]), warm_pair=np.median(q2[last2]) - np.median(q2[early])))
tp = pd.DataFrame(rows)
tp.to_csv(OUT / "end_rise_triplets.csv", index=False)
st = tp.study.to_numpy()


def tstat(idx):
    t = tp.iloc[idx]
    return np.array([np.exp(t.cold_pair.mean()), np.exp(t.warm_pair.mean()), np.exp((t.cold_pair - t.warm_pair).mean()),
                     np.exp(t.cold_pair.median()), np.exp(t.warm_pair.median()), np.mean(t.cold_pair > t.warm_pair)])


rng = np.random.default_rng(0)
p, bt = tstat(np.arange(len(tp))), np.array([tstat(boot_idx(st, rng)) for _ in range(B)])
lo, hi = ci(bt)
names = ["cold pair, last two steps / earlier steps (mean)", "warm pair, same steps / earlier steps (mean)", "cold pair relative to warm pair",
         "cold pair (median)", "warm pair (median)", "share of triplets with cold pair > warm pair"]
triplet_soils = tp[["Exp_ID"]].merge(raw.drop_duplicates(), on="Exp_ID", validate="many_to_one")
ts_tab = pd.DataFrame({"quantity": names, "value": p, "lo": lo, "hi": hi, "n_triplets": len(tp),
                       "n_experiments": tp.Exp_ID.nunique(),
                       "n_study_soils": len(triplet_soils[["Reference_ID", "Soil_ID"]].drop_duplicates()),
                       "n_studies": len(np.unique(st))})
ts_tab.to_csv(OUT / "end_rise_triplet_summary.csv", index=False)
print(f"\n4  temperature triplets: {len(tp)} from {len(np.unique(st))} studies (raw curves, steps between measurements only)")
print(ts_tab.round(3).to_string(index=False))
