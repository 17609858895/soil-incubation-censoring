"""Shared helpers: features, grouped folds, metrics and small torch survival nets."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw
from sksurv.util import Surv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
QS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
T_REF = 20.0

NUM = ["MAT", "MAP_log", "Elevation", "absLat", "SOC_log", "pH", "TN_log", "CN", "Clay", "Sand",
       "depth_top", "FC", "sieve_mm", "pre_incub_log", "soil_mass_log"]
CAT = {"Eco_type": ["Cropland", "Forest", "Grassland", "Wetland", "Tundra", "Desert"],
       "CO2_method": ["Alkali", "IRGA", "GC"],
       "pretreat": ["Dried", "Cold", "Frozen", "Fresh", "Intact"]}
SOIL_NUM = ["MAT", "MAP_log", "Elevation", "absLat", "SOC_log", "pH", "TN_log", "CN", "Clay", "Sand", "depth_top"]


def load_events(unamended=True):
    ev = pd.read_parquet(OUT / "events.parquet")
    if unamended:
        ev = ev[ev.amended == 0].copy()
    return ev.reset_index(drop=True)


def add_features(d):
    d = d.copy()
    d["MAP_log"] = np.log10(d["MAP"].clip(lower=1))
    d["absLat"] = d["Latitude"].abs()
    d["SOC_log"] = np.log10(d["SOC"])
    d["TN_log"] = np.log10(d["TN"])
    d["pre_incub_log"] = np.log1p(d["pre_incub_d"])
    d["soil_mass_log"] = np.log10(d["soil_mass_g"])
    cols = list(NUM)
    for c, levels in CAT.items():
        for lv in levels:
            d[f"{c}={lv}"] = (d[c] == lv).astype(float)
            cols.append(f"{c}={lv}")
    return d, cols


class Prep:
    """Median imputation with missing indicators and scaling, fitted on the training fold only."""

    def __init__(self, cols, extra=()):
        self.cols = list(cols) + list(extra)
        self.imp = SimpleImputer(strategy="median", add_indicator=True)
        self.sc = StandardScaler()

    def fit(self, d):
        self.sc.fit(self.imp.fit_transform(d[self.cols].to_numpy(float)))
        ind = [f"miss_{self.cols[i]}" for i in self.imp.indicator_.features_]
        self.names = self.cols + ind
        return self

    def transform(self, d):
        return self.sc.transform(self.imp.transform(d[self.cols].to_numpy(float)))


def group_folds(groups, k=5, seed=0):
    """Fold id per row; whole studies are kept together and folds are size-balanced."""
    rng = np.random.default_rng(seed)
    g = pd.Series(groups)
    sizes = g.value_counts()
    order = rng.permutation(sizes.index.to_numpy())
    order = sorted(order, key=lambda s: -sizes[s])          # greedy balance, random tie order
    load = np.zeros(k)
    assign = {}
    for s in order:
        f = int(np.argmin(load))
        assign[s] = f
        load[f] += sizes[s]
    return g.map(assign).to_numpy()


def surv_y(event, time):
    return Surv.from_arrays(np.asarray(event, bool), np.asarray(time, float))


def cindex(event, time, risk):
    return concordance_index_censored(np.asarray(event, bool), np.asarray(time, float), np.asarray(risk, float))[0]


def cindex_uno(ev_tr, t_tr, ev_te, t_te, risk):
    try:
        tau = np.quantile(t_tr[ev_tr.astype(bool)], 0.95)
        return concordance_index_ipcw(surv_y(ev_tr, t_tr), surv_y(ev_te, t_te), np.asarray(risk, float), tau=tau)[0]
    except Exception:
        return np.nan


def time_metrics(event, time, logt_pred):
    """Errors of predicted log10 time. Uncensored rows give bias/MAE; censored rows give a violation rate."""
    event = np.asarray(event, bool)
    lt = np.log10(time)
    e = logt_pred[event] - lt[event]
    out = dict(bias=float(np.mean(e)), mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))),
               r2=float(1 - np.sum(e ** 2) / np.sum((lt[event] - lt[event].mean()) ** 2)))
    out["cens_violation"] = float(np.mean(logt_pred[~event] < lt[~event])) if (~event).any() else np.nan
    return out


# ---------------------------------------------------------------- torch nets
class MLP(nn.Module):
    def __init__(self, d_in, d_out, hidden=(64, 64), drop=0.1):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU(), nn.Dropout(drop)]
            d = h
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def cox_ph_loss(risk, time, event):
    order = torch.argsort(time, descending=True)
    r, e = risk[order], event[order]
    return -((r - torch.logcumsumexp(r, 0)) * e).sum() / e.sum().clamp(min=1)


def _log_ndtr(z):
    return torch.special.log_ndtr(z)


def interval_nll(mu, log_sigma, lo, hi, exact_tol=0.0):
    """Negative log-likelihood of a log-normal event time given (lo, hi] bounds in natural-log time.

    lo = -inf  -> left-censored;  hi = +inf -> right-censored;  hi - lo <= exact_tol -> density.
    """
    s = torch.exp(log_sigma)
    right = torch.isinf(hi)
    left = torch.isinf(lo) & ~right
    exact = (~right) & (~left) & ((hi - lo) <= exact_tol)
    inter = ~(right | left | exact)
    # infinite bounds are replaced by finite dummies BEFORE any arithmetic so that the branches
    # not selected by torch.where cannot leak NaN gradients
    lo_f = torch.where(torch.isinf(lo), torch.zeros_like(lo), lo)
    hi_f = torch.where(torch.isinf(hi), torch.zeros_like(hi), hi)
    zl = ((lo_f - mu) / s).clamp(-12, 12)
    zh = ((hi_f - mu) / s).clamp(-12, 12)
    ll_right = _log_ndtr(-zl)
    ll_left = _log_ndtr(zh)
    ll_exact = -0.5 * zl ** 2 - log_sigma - 0.9189385
    # log(Phi(zh) - Phi(zl)) on whichever tail keeps precision
    upper = zl > 0
    big = torch.where(upper, _log_ndtr(-zl), _log_ndtr(zh))
    small = torch.where(upper, _log_ndtr(-zh), _log_ndtr(zl))
    ll_int = big + torch.log1p(-torch.exp((small - big).clamp(max=-1e-6)))
    ll = torch.where(right, ll_right, torch.where(left, ll_left, torch.where(exact, ll_exact, ll_int)))
    return -ll


def train_torch(model, loss_fn, tensors_tr, tensors_va, epochs=400, lr=2e-3, wd=1e-4, patience=40, batch=512, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = tensors_tr[0].shape[0]
    best, best_state, bad = np.inf, None, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model, [t[idx] for t in tensors_tr])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_fn(model, tensors_va))
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: w.clone() for k, w in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best
