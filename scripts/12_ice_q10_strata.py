"""ICE-Q10 against the complete-case estimate within strata of the real data (thresholds q <= 2% pooled).

Purpose: (1) a real-data dose-response check - does the gap between the two estimators shrink where
incubations are long and first measurements early? (2) Q10 by pair temperature, ecosystem, depth and dT.
Intervals: 95% study-cluster bootstrap (B = 200); both estimators are recomputed in every resample.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from ice_q10 import OUT, build_pairs, cluster_take, interval_normal_fit  # noqa: E402

warnings.filterwarnings("ignore")
B = 200

f = OUT / "pairs_ice.parquet"
pairs = pd.read_parquet(f) if f.exists() else build_pairs()
if not f.exists():
    pairs.to_parquet(f)
p = pairs[pairs.q <= 2.0].reset_index(drop=True)

p["s_all"] = "All pairs"
p["s_temp"] = pd.cut(p.T_mean, [-20, 7.5, 12.5, 17.5, 22.5, 27.5, 80], labels=["5", "10", "15", "20", "25", "30+"]).astype(str)
p["s_eco"] = p.Eco_type.fillna("Other").astype(str)
p["s_dur"] = pd.cut(p.dur, [0, 29.9, 89.9, 364.9, 1e6], labels=["< 30", "30-89", "90-364", ">= 365"]).astype(str)
p["s_first"] = pd.cut(p.first_day, [0, 1, 3, 7, 1e6], labels=["<= 1", "2-3", "4-7", "> 7"]).astype(str)
p["s_depth"] = np.where(p.topsoil == 1, "Topsoil", "Subsoil")
p["s_dT"] = pd.cut(p.dT, [0, 5.5, 10.5, 100], labels=["5", "10", "> 10"]).astype(str)
p["s_design"] = p.s_dur + " | " + p.s_first
p["s_q"] = p.q.astype(str)
STRATA = ["s_all", "s_q", "s_temp", "s_eco", "s_dur", "s_first", "s_depth", "s_dT", "s_design"]

lo, hi, cc, study = p.lo.to_numpy(float), p.hi.to_numpy(float), p.cc.to_numpy(float), p.Reference_ID.to_numpy()
masks = {(s, lv): (p[s] == lv).to_numpy() for s in STRATA for lv in sorted(p[s].unique())}


def estimates(take):
    out = {}
    l, h, c = lo[take], hi[take], cc[take]
    for key, m in masks.items():
        mm = m[take]
        mu = interval_normal_fit(l[mm], h[mm])[0] if mm.sum() >= 30 else np.nan
        cv = c[mm]
        cv = cv[np.isfinite(cv)]
        out[key] = (mu, cv.mean() if len(cv) >= 15 else np.nan)
    return out


def boot(seed):
    return estimates(cluster_take(study, np.random.default_rng(seed)))


point = estimates(np.arange(len(p)))
bt = Parallel(n_jobs=3)(delayed(boot)(s) for s in range(B))
rows = []
for key, m in masks.items():
    ice = np.array([b[key][0] for b in bt], float)
    ccb = np.array([b[key][1] for b in bt], float)
    g = p[m]
    inf = g.informative.to_numpy()
    rows.append(dict(stratum_type=key[0][2:], stratum=key[1], n_pairs=len(g), n_informative=int(inf.sum()),
                     n_two_sided=int((g.kind == "two-sided").sum()), n_cc=int(g.both_events.sum()),
                     n_studies=g.Reference_ID.nunique(), cold_censored_share=g.cold_censored.mean(),
                     warm_before_first_share=g.warm_before_first.mean(),
                     ice_Q10=np.exp(point[key][0]), ice_lo=np.exp(np.nanpercentile(ice, 2.5)),
                     ice_hi=np.exp(np.nanpercentile(ice, 97.5)),
                     cc_Q10=np.exp(point[key][1]), cc_lo=np.exp(np.nanpercentile(ccb, 2.5)),
                     cc_hi=np.exp(np.nanpercentile(ccb, 97.5)),
                     ratio=np.exp(point[key][0] - point[key][1]),
                     ratio_lo=np.exp(np.nanpercentile(ice - ccb, 2.5)), ratio_hi=np.exp(np.nanpercentile(ice - ccb, 97.5))))
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "q10_strata.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(tab.round(3).to_string(index=False))
