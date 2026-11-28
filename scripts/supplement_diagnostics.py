"""Supplementary diagnostics on measured cumulative curves. No model is retrained."""
from pathlib import Path
import numpy as np
import pandas as pd
from ice_q10 import interval_normal_fit

ROOT = Path(__file__).resolve().parents[1]
R = ROOT/'results'

def sample_brackets(series, levels):
    t = np.r_[0., series.day.to_numpy(float)]
    c = np.r_[0., np.maximum.accumulate(series.frac_pct.to_numpy(float))]
    j = np.searchsorted(c, levels)
    reached = j < len(t)
    lo = t[np.clip(j-1, 0, len(t)-1)]
    hi = np.where(reached, t[np.minimum(j, len(t)-1)], np.inf)
    return lo, hi, reached

def segment_resolution(raw):
    levels = np.arange(41)/5
    rows = []
    for (_, _), group in raw[raw.amended.eq(0)].groupby(['soil_uid','Exp_ID']):
        arms = [(t, sample_brackets(s.sort_values('day'),levels)) for t,s in group.groupby('Incu_temp')]
        for (tc,(lc,rc,ec)),(tw,(lw,rw,ew)) in zip(arms,arms[1:]):
            if tw-tc<5: continue
            positive_c = lc[1:] > rc[:-1]
            positive_w = lw[1:] > rw[:-1]
            complete = ec[1:] & ew[1:]
            rows.extend(zip(levels[1:],complete,complete & (positive_c|positive_w),complete & positive_c & positive_w))
    df=pd.DataFrame(rows,columns=['end_pct','complete','one_or_two','two_sided'])
    return df.groupby('end_pct').sum().astype(int).reset_index()

def amended_pairs(events):
    rows=[]
    for (soil,exp,q),g in events[events.amended.eq(1)].groupby(['soil_uid','Exp_ID','q']):
        records=list(g.sort_values('Incu_temp').itertuples())
        for c,w in zip(records,records[1:]):
            dt=w.Incu_temp-c.Incu_temp
            if dt<5: continue
            with np.errstate(divide='ignore',invalid='ignore'):
                l=10/dt*(np.log(c.t_lo)-np.log(w.t_hi))
                h=10/dt*(np.log(c.t_hi)-np.log(w.t_lo))
            cc=10/dt*np.log(c.t_star/w.t_star) if c.event and w.event else np.nan
            rows.append((q,c.Reference_ID,l,h,cc))
    p=pd.DataFrame(rows,columns=['q','study','lo','hi','cc'])
    out=[]
    for q,g in p.groupby('q'):
        mu,_,n=interval_normal_fit(g.lo.to_numpy(),g.hi.to_numpy())
        out.append(dict(q=q,pairs=len(g),studies=g.study.nunique(),informative=n,complete=g.cc.count(),
                        interval_Q10=np.exp(mu),complete_Q10=np.exp(g.cc.mean())))
    return pd.DataFrame(out)

if __name__=='__main__':
    raw=pd.read_parquet(R/'clean_long.parquet').dropna(subset=['Cumu_SOC'])
    segment_resolution(raw).to_csv(R/'increment_resolution.csv',index=False)
    amended_pairs(pd.read_parquet(R/'events.parquet')).to_csv(R/'amended_thresholds.csv',index=False)
