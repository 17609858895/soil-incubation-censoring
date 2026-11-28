"""Reanalysis of the published step-wise Q10 table (Zhang et al. 2024, PNAS; figshare 22817525, CC BY 4.0).

The authors' own table `d3` (Q10 of every temperature pair in consecutive 0.2% steps of respired SOC) is used as is.
Their trial number `Treatment` equals `Exp_ID` of the ESSD dataset, which gives the study (Reference_ID) of each row.

Part A  trajectory: published arithmetic mean per step, number of contributing trials, fixed cohorts,
        first-step Q10 of the trials still present, within-trial change (study-cluster bootstrap).
Part B  the published random forest for ln Q10 (18 predictors, 499 trees, mtry 10) re-implemented with
        scikit-learn and scored out-of-bag (as published), by random 10-fold CV and with trials, soils or
        studies held out.
Part C  the random forest for initial Q10 (692 trials): published random split against study-grouped CV.

Run with:  python -I scripts/16_pnas_reanalysis.py   (the R data files are read as untrusted data)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

from rdata_min import read_rdata  # noqa: E402

ROOT = HERE.parent
EXT, OUT = ROOT / "external" / "pnas2024_data", ROOT / "results"
B, NJ = 300, 4
PARTS = set(sys.argv[1:]) or {"A", "B", "C"}

d3 = read_rdata(EXT / "Q10_global_initial.Rdata")["d3"]
raw = pd.read_csv(ROOT / "data.csv", encoding="latin-1", low_memory=False, usecols=["Exp_ID", "Reference_ID", "Soil_ID"])
ref = raw.groupby("Exp_ID").Reference_ID.first()
d3["study"] = d3.Treatment.map(ref)
assert d3.study.notna().all(), "every published trial number must map to a study"
d3["trial"] = d3.Treatment.astype(int).astype(str) + "_" + d3.Temp.astype(str) + "_" + d3.Temp2.astype(str)
d3["step"] = np.round(d3.RF / 0.2).astype(int)
print(f"rows {len(d3)} | trials {d3.trial.nunique()} | soils-treatments {d3.Treatment.nunique()} | studies {d3.study.nunique()}")


def cluster_boot(study, rng):
    st = np.unique(study)
    idx = {s: np.flatnonzero(study == s) for s in st}
    return np.concatenate([idx[s] for s in rng.choice(st, len(st))])


# ------------------------------------------------------------------ part A
if "A" in PARTS:
    for label, d in [("all trials (as published)", d3), ("no carbon input", d3[d3.Input == "NO"])]:
        W = 40                                                     # steps up to 8%
        piv = d[d.step <= W].pivot_table(index="trial", columns="step", values="Q10").reindex(columns=range(1, W + 1))
        Q = piv.to_numpy()
        reach = d.groupby("trial").step.max().reindex(piv.index).to_numpy()
        st = d.groupby("trial").study.first().reindex(piv.index).to_numpy()
        f = np.arange(1, W + 1) * 0.2

        def curves(idx):
            q, r = Q[idx], reach[idx]
            out = {"all": np.nanmean(q, 0), "all_geo": np.exp(np.nanmean(np.log(q), 0))}
            for c in (22, 40):                                     # cohorts reaching 4.4% and 8%
                m = r >= c
                v = np.full(W, np.nan)
                v[:c] = np.nanmean(q[m][:, :c], 0)
                out[f"cohort{c}"] = v
            first = q[:, 0]
            out["start"] = np.array([np.nanmean(first[np.isfinite(q[:, k]) & np.isfinite(first)]) for k in range(W)])
            for a, b, name in [(0, 22, "rise"), (22, 40, "fall")]:
                ok = lambda v: np.polyfit(f[a:b][np.isfinite(v[a:b])], v[a:b][np.isfinite(v[a:b])], 1)[0]
                out[f"slope_all_{name}"] = ok(out["all"])
            out["slope_cohort22_rise"] = np.polyfit(f[:22], out["cohort22"][:22], 1)[0]
            out["slope_cohort40_rise"] = np.polyfit(f[:22], out["cohort40"][:22], 1)[0]
            out["slope_cohort40_fall"] = np.polyfit(f[22:40], out["cohort40"][22:40], 1)[0]
            both = np.isfinite(q[:, 0]) & np.isfinite(q[:, 21])
            out["within_change_0.2_to_4.4"] = np.mean(q[both, 21] - q[both, 0])
            out["peak_minus_start_all"] = out["all"][21] - out["all"][0]
            return out

        pt = curves(np.arange(len(Q)))
        rng = np.random.default_rng(0)
        bt = [curves(cluster_boot(st, rng)) for _ in range(B)]
        tab = pd.DataFrame({"f_hi": f, "n_trials": np.isfinite(Q).sum(0),
                            "n_studies": [pd.Series(st[np.isfinite(Q[:, k])]).nunique() for k in range(W)]})
        for key in ["all", "all_geo", "cohort22", "cohort40", "start"]:
            a = np.array([b[key] for b in bt])
            tab[key] = pt[key]
            tab[f"{key}_lo"], tab[f"{key}_hi"] = np.nanpercentile(a, 2.5, 0), np.nanpercentile(a, 97.5, 0)
        tab["n_cohort22"], tab["n_cohort40"] = int((reach >= 22).sum()), int((reach >= 40).sum())
        tag = "all" if label.startswith("all") else "noinput"
        tab.to_csv(OUT / f"pnas_trajectory_{tag}.csv", index=False)
        print(f"\n=== {label}: trials {len(Q)}, studies {len(np.unique(st))}; cohort reaching 4.4%: {int((reach >= 22).sum())}, 8%: {int((reach >= 40).sum())}")
        print(tab[["f_hi", "n_trials", "n_studies", "all", "all_geo", "cohort22", "cohort40", "start"]]
              .iloc[[0, 4, 9, 14, 19, 21, 24, 29, 34, 39]].round(3).to_string(index=False))
        rows = []
        for key in ["peak_minus_start_all", "within_change_0.2_to_4.4", "slope_all_rise", "slope_cohort22_rise",
                    "slope_cohort40_rise", "slope_all_fall", "slope_cohort40_fall"]:
            a = np.array([b[key] for b in bt])
            rows.append(dict(sample=tag, quantity=key, value=pt[key], lo=np.percentile(a, 2.5), hi=np.percentile(a, 97.5)))
            print(f"{key:28s} {pt[key]:+.3f}  [{np.percentile(a, 2.5):+.3f}, {np.percentile(a, 97.5):+.3f}]")
        pd.DataFrame(rows).to_csv(OUT / f"pnas_trajectory_tests_{tag}.csv", index=False)


# ------------------------------------------------------------------ part D: trials aligned on their last observed step
if "D" in PARTS or "A" in PARTS:
    last = d3.groupby("trial").step.max()
    e = d3.assign(last=d3.trial.map(last))
    e["from_end"] = e["last"] - e.step
    rows = []
    for name, a, b in [("ends at 1-3.8%", 5, 19), ("ends at 4-6.8%", 20, 34), ("observed to 7% or more", 35, 10 ** 6)]:
        g = e[(e["last"] >= a) & (e["last"] <= b) & (e.from_end <= 10)]
        st = g.drop_duplicates("trial").set_index("trial").study
        piv = g.pivot_table(index="trial", columns="from_end", values="Q10").reindex(columns=range(11))
        stv = st.reindex(piv.index).to_numpy()
        rng = np.random.default_rng(0)
        bt = np.array([np.nanmean(piv.to_numpy()[cluster_boot(stv, rng)], 0) for _ in range(B)])
        for k in range(11):
            rows.append(dict(group=name, n_trials=len(piv), n_studies=len(np.unique(stv)), from_end=k, mean_Q10=np.nanmean(piv[k]),
                             lo=np.nanpercentile(bt[:, k], 2.5), hi=np.nanpercentile(bt[:, k], 97.5)))
    al = pd.DataFrame(rows)
    al.to_csv(OUT / "pnas_end_alignment.csv", index=False)
    print("\n=== mean Q10 by steps before the trial's last observed step")
    print(al.pivot(index="group", columns="from_end", values="mean_Q10")[[8, 6, 4, 3, 2, 1, 0]].round(2).to_string())
    t = e[e["last"] >= 6]
    lastq = t[t.from_end == 0].set_index("trial").Q10
    early = t[t.from_end >= 3].groupby("trial").Q10.median()
    r = np.log(lastq / early).dropna()
    stv = t.drop_duplicates("trial").set_index("trial").study.reindex(r.index).to_numpy()
    rng = np.random.default_rng(0)
    bt = [np.exp(r.to_numpy()[cluster_boot(stv, rng)].mean()) for _ in range(500)]
    is_max = t.groupby("trial").apply(lambda g: bool(g.loc[g.Q10.idxmax(), "from_end"] == 0), include_groups=False)
    chance = float(np.mean(1 / t.groupby("trial").size()))
    tests = pd.DataFrame([dict(quantity="last step / median of earlier steps", value=np.exp(r.mean()), lo=np.percentile(bt, 2.5),
                               hi=np.percentile(bt, 97.5), n_trials=len(r)),
                          dict(quantity="share of trials with maximum Q10 at the last step", value=is_max.mean(), lo=np.nan, hi=np.nan,
                               n_trials=len(is_max)),
                          dict(quantity="share expected if the maximum fell on a random step", value=chance, lo=np.nan, hi=np.nan,
                               n_trials=len(is_max))])
    tests.to_csv(OUT / "pnas_end_alignment_tests.csv", index=False)
    print(tests.round(3).to_string(index=False))


def r2s(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), np.corrcoef(y, p)[0, 1] ** 2


def cv_scores(X, y, groups, make, schemes, res, target):
    for name, g in schemes:
        cv = KFold(10, shuffle=True, random_state=0).split(X) if g is None else GroupKFold(10).split(X, y, g)
        p = np.full(len(y), np.nan)
        for tr, te in cv:
            p[te] = make().fit(X[tr], y[tr]).predict(X[te])
        a, b = r2s(y, p)
        res.append(dict(target=target, validation=name, r2=a, r2_corr=b, n=len(y)))
        print(f"  {name:26s} R2 = {a:6.3f}   squared correlation = {b:.3f}")


res = []
# ------------------------------------------------------------------ part B
if "B" in PARTS:
    PRED = ["RF", "Temp", "ddT", "dT", "Cinput", "Soilmoisture", "Eco.type", "NPP", "AI", "elevation", "bio_1", "bio_12",
            "SOC", "BD", "pH", "claysilt", "Top", "Bottom"]
    keep = [c for c in d3.columns if c not in ("Treatment", "ece_clay", "TN", "CN", "study", "trial", "step")]
    d5 = d3.dropna(subset=keep).copy()                             # na.omit on the columns the authors kept
    y = np.log(d5.Q10.to_numpy(float))
    X = d5[PRED].copy()
    X["Eco.type"] = pd.Categorical(X["Eco.type"]).codes
    X = X.astype(float).to_numpy()
    print(f"\n=== random forest for ln Q10: rows {len(y)} (published table after na.omit), trials {d5.trial.nunique()}, "
          f"soils-treatments {d5.Treatment.nunique()}, studies {d5.study.nunique()}")
    oob = RandomForestRegressor(n_estimators=499, max_features=10, min_samples_split=6, oob_score=True, n_jobs=NJ,
                                random_state=666).fit(X, y)
    a, b = r2s(y, oob.oob_prediction_)
    res.append(dict(target="ln Q10, all steps", validation="out-of-bag (as published)", r2=a, r2_corr=b, n=len(y)))
    print(f"  out-of-bag (as published)  R2 = {a:6.3f}   squared correlation = {b:.3f}   (published: 0.941)")
    make = lambda: RandomForestRegressor(n_estimators=200, max_features=10, min_samples_split=6, n_jobs=NJ, random_state=0)
    cv_scores(X, y, None, make, [("random 10-fold", None), ("trials held out", d5.trial.to_numpy()),
                                 ("soils held out", d5.Treatment.to_numpy()), ("studies held out", d5.study.to_numpy())],
              res, "ln Q10, all steps")
    Xn = np.delete(X, 0, axis=1)                                    # same model without the respired fraction
    print("  -- without the respired fraction as predictor")
    cv_scores(Xn, y, None, make, [("studies held out, no RF", d5.study.to_numpy())], res, "ln Q10, all steps")
    step_mean = pd.Series(y).groupby(d5.step.to_numpy()).transform("mean").to_numpy()
    a, b = r2s(y, step_mean)
    res.append(dict(target="ln Q10, all steps", validation="step mean only (no model)", r2=a, r2_corr=b, n=len(y)))
    print(f"  step mean only (no model)  R2 = {a:6.3f}")

# ------------------------------------------------------------------ part C
if "C" in PARTS:
    q0 = read_rdata(EXT / "Q10_field_randomforest.Rdata")["Q10_field_randomforest"]
    key = ["Temp", "dT", "elevation", "bio_1", "bio_12", "Top", "Bottom"]
    site = d3.drop_duplicates("trial")[key + ["study", "Treatment"]].copy()
    for c in key:
        site[c] = pd.to_numeric(site[c], errors="coerce").round(3)        # 'Top' is stored as text with blanks
        q0[c] = pd.to_numeric(q0[c], errors="coerce").round(3)
    site = site.dropna(subset=key)
    lut = site.groupby(key).agg(study=("study", "first"), n_study=("study", "nunique")).reset_index()
    m = q0.merge(lut, on=key, how="left")
    print(f"\n=== random forest for initial Q10: rows {len(q0)}; matched to a study {int(m.study.notna().sum())}; "
          f"ambiguous keys {int((m.n_study > 1).sum())}")
    ok = m.study.notna() & (m.n_study == 1)
    PRED0 = ["Temp", "dT", "ddT", "Eco.type", "NPP", "AI", "elevation", "bio_1", "bio_12", "TC", "BD", "pH", "claysilt", "Top", "Bottom"]
    X0 = m[PRED0].copy()
    X0["Eco.type"] = pd.Categorical(X0["Eco.type"]).codes
    X0, y0 = X0.astype(float).to_numpy(), m.Q10.to_numpy(float)
    make0 = lambda: RandomForestRegressor(n_estimators=390, max_features=5, min_samples_split=6, n_jobs=NJ, random_state=0)
    rng = np.random.default_rng(666)
    reps = []
    for _ in range(20):                                             # the published design: 553 train / 139 test, random rows
        idx = rng.permutation(len(y0))
        tr, te = idx[:553], idx[553:]
        reps.append(r2s(y0[te], make0().fit(X0[tr], y0[tr]).predict(X0[te])))
    reps = np.array(reps)
    res.append(dict(target="initial Q10", validation="random 80/20 split (as published), 20 repeats", r2=reps[:, 0].mean(),
                    r2_corr=reps[:, 1].mean(), n=len(y0)))
    print(f"  random 80/20 split x20     R2 = {reps[:, 0].mean():6.3f}   squared correlation = {reps[:, 1].mean():.3f}   (published: 0.76)")
    cv_scores(X0, y0, None, make0, [("random 10-fold", None)], res, "initial Q10")
    cv_scores(X0[ok.to_numpy()], y0[ok.to_numpy()], None, make0, [("studies held out", m.study[ok].to_numpy())], res, "initial Q10")

if res:
    old = OUT / "pnas_rf_validation.csv"
    new = pd.DataFrame(res)
    if old.exists() and PARTS != {"A", "B", "C"}:
        prev = pd.read_csv(old)
        new = pd.concat([prev[~prev.target.isin(new.target.unique())], new], ignore_index=True)
    new.to_csv(old, index=False)
