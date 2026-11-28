"""Ground-truth test of censoring handling: artificially shorten every TRAINING incubation to H days.

Training studies are cut at H (events after H become right-censored at H). Held-out studies keep their full
records, so events that truly happened after day H provide ground truth for times the training data never
showed as events. Censoring-aware models can still learn from "not yet lost by day H"; complete-case models
cannot predict beyond H by construction.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
from surv_utils import OUT, QS, Prep, add_features, cindex, group_folds, load_events

warnings.filterwarnings("ignore")
K, HORIZONS = 5, [14, 30, 60]


def task(H, fold, ev, cols):
    import lightgbm as lgb
    from lifelines import LogNormalAFTFitter
    from sklearn.ensemble import RandomForestRegressor

    tr = ev[ev.fold != fold].copy()
    te = ev[ev.fold == fold]
    # ---- truncate the training incubations at H days
    late = (tr.event == 1) & (tr.time > H)
    longc = (tr.event == 0) & (tr.time > H)
    tr.loc[late | longc, "time"] = float(H)
    tr.loc[late, "event"] = 0
    e = tr.event.to_numpy() == 1
    t = tr.time.to_numpy(float)
    prep = Prep(cols).fit(tr)
    Xtr, Xte = prep.transform(tr), prep.transform(te)
    feat = lambda X, d: np.c_[X, d.Incu_temp.to_numpy(float), np.log10(d.q.to_numpy(float))]
    Ftr, Fte = feat(Xtr, tr), feat(Xte, te)
    out = {}

    xp = dict(eta=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=3, nthread=1,
              verbosity=0, seed=0)
    def xgb_aft(Fa, ta, ea, Fb, scale, rounds=500):
        dm = xgb.DMatrix(Fa)
        dm.set_float_info("label_lower_bound", ta)
        dm.set_float_info("label_upper_bound", np.where(ea, ta, np.inf))
        mm = xgb.train({**xp, "objective": "survival:aft", "aft_loss_distribution": "normal",
                        "aft_loss_distribution_scale": scale}, dm, rounds)
        return np.log(mm.predict(xgb.DMatrix(Fb)))

    def cens_nll(mu, sc, tb, eb):
        z = (np.log(tb) - mu) / sc
        return float(np.mean(np.where(eb, 0.5 * z ** 2 + np.log(sc), -norm.logsf(z))))

    out["XGB-AFT (scale 1.0)"] = xgb_aft(Ftr, t, e, Fte, 1.0) / np.log(10)
    # scale chosen on held-out training studies by censored log-likelihood (no test information)
    inner = group_folds(tr.Reference_ID.to_numpy(), 4, 5) == 0
    scores = {sc: cens_nll(xgb_aft(Ftr[~inner], t[~inner], e[~inner], Ftr[inner], sc, 300), sc, t[inner], e[inner])
              for sc in (0.5, 0.8, 1.2, 1.6)}
    best = min(scores, key=scores.get)
    out["XGB-AFT (tuned scale)"] = xgb_aft(Ftr, t, e, Fte, best) / np.log(10)

    c = [f"x{i}" for i in range(Ftr.shape[1])]
    try:
        a = LogNormalAFTFitter(penalizer=0.05).fit(pd.DataFrame(Ftr, columns=c).assign(T=t, E=e.astype(int)), "T", "E")
        out["LogNormal AFT (linear)"] = np.log10(np.clip(a.predict_median(pd.DataFrame(Fte, columns=c)).to_numpy(float),
                                                         1e-4, 1e9))
    except Exception:
        pass

    l10 = np.log10(t)
    out["XGB complete-case"] = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8,
                                                colsample_bytree=0.8, min_child_weight=3, n_jobs=1,
                                                random_state=0).fit(Ftr[e], l10[e]).predict(Fte)
    out["LightGBM complete-case"] = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=15,
                                                      min_child_samples=10, subsample=0.8, subsample_freq=1,
                                                      colsample_bytree=0.8, n_jobs=1, random_state=0,
                                                      verbose=-1).fit(Ftr[e], l10[e]).predict(Fte)
    out["RF complete-case"] = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5, n_jobs=1,
                                                    random_state=0).fit(Ftr[e], l10[e]).predict(Fte)
    out["XGB censored-as-event"] = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8,
                                                    colsample_bytree=0.8, min_child_weight=3, n_jobs=1,
                                                    random_state=0).fit(Ftr, l10).predict(Fte)
    df = pd.DataFrame(out)
    df.insert(0, "row", te.index.to_numpy())
    df.insert(1, "H", H)
    df["aft_scale"] = best
    df.insert(2, "train_event_share", e.mean())
    return df


def main():
    ev = load_events()
    ev, cols = add_features(ev)
    ev["time"] = np.where(ev.event == 1, ev.t_star, ev.t_lo).clip(min=1e-3)
    ev["k"] = ev.q.map({q: i for i, q in enumerate(QS)})
    first = ev[ev.q == QS[0]]
    ev["fold"] = ev.series_uid.map(dict(zip(first.series_uid, group_folds(first.Reference_ID.to_numpy(), K, 0))))
    t0 = time.time()
    res = Parallel(n_jobs=6, verbose=5)(delayed(task)(H, f, ev, cols) for H in HORIZONS for f in range(K))
    print(f"done in {time.time() - t0:.0f}s")
    pred = pd.concat(res, ignore_index=True).join(ev[["q", "event", "time", "last_day", "Reference_ID"]], on="row")
    pred.to_parquet(OUT / "truncation_predictions.parquet", index=False)
    models = [c for c in pred.columns if c not in ("row", "H", "train_event_share", "q", "event", "time", "last_day",
                                                   "Reference_ID", "aft_scale")]
    rows = []
    for H, g in pred.groupby("H"):
        lt = np.log10(g.time.to_numpy(float))
        ev_ = g.event.to_numpy() == 1
        beyond = ev_ & (g.time.to_numpy() > H)            # true events the training data could not show
        within = ev_ & (g.time.to_numpy() <= H)
        cens = ~ev_
        for m in models:
            p = g[m].to_numpy()
            eb = p[beyond] - lt[beyond]
            rows.append(dict(H=H, model=m, n_beyond=int(beyond.sum()), bias_beyond=eb.mean(),
                             mae_beyond=np.abs(eb).mean(), within2x_beyond=np.mean(np.abs(eb) < np.log10(2)),
                             under_H_share=np.mean(p[beyond] <= np.log10(H)),
                             mae_within=np.abs(p[within] - lt[within]).mean(),
                             cens_violation=np.mean(p[cens] < lt[cens]),
                             C=np.mean([cindex(g.event[g.q == q], g.time[g.q == q], -g.loc[g.q == q, m]) for q in QS])))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "truncation_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    for H, g in res.groupby("H"):
        print(f"\n=== training incubations cut at {H} d  (test events beyond {H} d: n = {g.n_beyond.iloc[0]}) ===")
        print(g.drop(columns=["H", "n_beyond"]).set_index("model").sort_values("mae_beyond").round(3))


if __name__ == "__main__":
    main()
