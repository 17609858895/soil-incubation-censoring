"""Thermal-time accelerated-failure-time network (TT-AFT).

For a soil with covariates x, incubated at temperature T, the time t_q needed to mineralise q% of its
initial SOC is modelled on all loss thresholds jointly:

    ln t_q = mu_q(x) + b_s  -  A(T; a_q(x) + d_s, kappa(x))  +  sigma_q(x) * eps,     eps ~ N(0, 1)

    mu_q(x)     baseline log time at T_ref, non-decreasing in q  (mu_1 + cumulative softplus increments)
    a_q(x) >= 0 ln Q10 at T_ref for the carbon lost up to q      (softplus head)
    A           thermal-time shift: 'q10'  a*u,  u = (T - T_ref)/10
                                    'arrh' a*(1/Tref - 1/T)/(1/Tref - 1/(Tref+10))      [Kelvin]
                                    'flex' a*(1 - exp(-kappa*u))/kappa,  kappa >= 0      (Q10 declines with T)
    b_s, d_s    optional soil frailty: b_{s,q} = g_s + h_{s,q} (soil intercept + threshold deviation) and a
                random temperature slope d_s, all with Gaussian priors. With frailty the temperature effect
                is identified from within-soil contrasts only (temperature is assigned experimentally
                within a soil, but its level is confounded with climate of origin between soils).

Temperature enters ONLY through A, so warming can only shorten time-to-loss, and a_q is read out directly
as a soil- and fraction-specific Q10. Right-censored series contribute the survival term of the likelihood.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from surv_utils import T_REF, interval_nll

KREF = 273.15 + T_REF
ARR_DEN = 1.0 / KREF - 1.0 / (KREF + 10.0)


class TTAFT(nn.Module):
    def __init__(self, d_in, n_q, n_soil=0, t_form="q10", structure=True, mono_q=True, hidden=(64, 64), drop=0.1,
                 mu_init=0.0, share_a=False, skip=True):
        super().__init__()
        self.n_q, self.t_form, self.structure, self.mono_q, self.share_a = n_q, t_form, structure, mono_q, share_a
        self.skip = skip
        d0 = d_in + (0 if structure else 1)
        d, layers = d0, []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU(), nn.Dropout(drop)]
            d = h
        self.trunk = nn.Sequential(*layers)
        d = d + (d0 if skip else 0)                     # wide & deep: heads also see the raw inputs
        self.h_mu = nn.Linear(d, n_q)
        self.h_a = nn.Linear(d, 1 if share_a else n_q)
        self.h_k = nn.Linear(d, 1)
        self.h_s = nn.Linear(d, n_q)
        nn.init.constant_(self.h_mu.bias, 0.0)
        with torch.no_grad():
            self.h_mu.bias[0] = mu_init
        self.frail = nn.Embedding(n_soil + 1, n_q + 2) if n_soil > 0 else None
        if self.frail is not None:
            nn.init.zeros_(self.frail.weight)

    def heads(self, x, u=None):
        xin = x if self.structure else torch.cat([x, u[:, None]], 1)
        h = self.trunk(xin)
        if self.skip:
            h = torch.cat([h, xin], 1)
        raw = self.h_mu(h)
        if self.mono_q:
            mu = torch.cat([raw[:, :1], raw[:, :1] + torch.cumsum(F.softplus(raw[:, 1:]), 1)], 1)
        else:
            mu = raw
        a = F.softplus(self.h_a(h))
        if self.share_a:
            a = a.expand(-1, self.n_q)
        kappa = F.softplus(self.h_k(h) - 2.0).squeeze(-1) + 1e-3
        ls = self.h_s(h).clamp(-3.0, 1.5)
        return mu, a, kappa, ls

    def shift(self, a, kappa, T):
        u = (T - T_REF) / 10.0
        if self.t_form == "q10":
            return a * u
        if self.t_form == "arrh":
            return a * (1.0 / KREF - 1.0 / (T + 273.15)) / ARR_DEN
        return a * (-torch.expm1(-kappa * u)) / kappa

    def forward(self, x, T, k, soil=None):
        u = (T - T_REF) / 10.0
        mu, a, kappa, ls = self.heads(x, u)
        idx = k[:, None]
        mu_k, a_k, ls_k = mu.gather(1, idx).squeeze(1), a.gather(1, idx).squeeze(1), ls.gather(1, idx).squeeze(1)
        if not self.structure:
            return mu_k, ls_k, a_k
        if self.frail is not None and soil is not None:
            e = self.frail(soil)
            mu_k = mu_k + e[:, 0] + e[:, 2:].gather(1, idx).squeeze(1)
            a_k = F.relu(a_k + e[:, 1])
        return mu_k - self.shift(a_k, kappa, T), ls_k, a_k


def fit_ttaft(Xtr, Ttr, ktr, lo, hi, val_mask, n_q, soil_idx=None, n_soil=0, tau_b=1.0, tau_h=0.5, tau_d=0.3,
              val_conditional=False, epochs=300, lr=3e-3, wd=1e-4, patience=30, batch=1024, seed=0, **kw):
    """Train with early stopping on val_mask rows.

    val_conditional=False: validation rows come from unseen studies and are scored without frailty.
    val_conditional=True : validation rows are held-out temperature arms of training soils and are scored
                           with that soil's frailty (the within-soil transfer objective).
    """
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tt = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
    X, T, k, lo, hi = tt(Xtr), tt(Ttr), tt(ktr, torch.long), tt(lo), tt(hi)
    va = torch.as_tensor(np.asarray(val_mask, bool))
    tr = ~va
    exact0 = (lo == hi) & (k == 0)
    mu_init = float(lo[exact0 & tr].mean()) if (exact0 & tr).any() else 0.0
    model = TTAFT(X.shape[1], n_q, n_soil=n_soil, mu_init=mu_init, **kw)
    use_f = model.frail is not None
    if use_f:
        s = tt(soil_idx, torch.long)
        cnt = torch.bincount(s, minlength=n_soil + 1).float().clamp(min=1)
    opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if not n.startswith("frail")],
                              "weight_decay": wd},
                             {"params": [p for n, p in model.named_parameters() if n.startswith("frail")],
                              "weight_decay": 0.0}], lr=lr)
    itr = torch.nonzero(tr).squeeze(1)
    g = torch.Generator().manual_seed(seed)
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = itr[torch.randperm(len(itr), generator=g)]
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            mu, ls, _ = model(X[b], T[b], k[b], s[b] if use_f else None)
            loss = interval_nll(mu, ls, lo[b], hi[b]).mean()
            if use_f:
                e = model.frail(s[b])
                pen = (e[:, 0] ** 2 / (2 * tau_b ** 2) + e[:, 1] ** 2 / (2 * tau_d ** 2)
                       + (e[:, 2:] ** 2).sum(1) / (2 * tau_h ** 2))
                loss = loss + (pen / cnt[s[b]]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            cond = use_f and val_conditional
            mu, ls, _ = model(X[va], T[va], k[va], s[va] if cond else None)
            if use_f and not cond:                                 # marginal spread adds the frailty variance
                w = model.frail.weight[1:]
                ls = 0.5 * torch.log(torch.exp(2 * ls) + w[:, 0].var() + w[:, 2:].var())
            v = float(interval_nll(mu, ls, lo[va], hi[va]).mean())
        if v < best - 1e-4:
            best, bad, state = v, 0, {n: w.clone() for n, w in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_ttaft(model, X, T, k, b=None, d=None):
    """Location and scale of ln t, plus ln Q10 at T_ref. Optional per-row frailty offsets b (and d)."""
    tt = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt)
    X, T, k = tt(X), tt(T), tt(k, torch.long)
    u = (T - T_REF) / 10.0
    mu, a, kappa, ls = model.heads(X, u)
    idx = k[:, None]
    mu_k, a_k, ls_k = mu.gather(1, idx).squeeze(1), a.gather(1, idx).squeeze(1), ls.gather(1, idx).squeeze(1)
    if model.structure:
        if b is not None:
            mu_k = mu_k + tt(b)
        if d is not None:
            a_k = a_k + tt(d)
        mu_k = mu_k - model.shift(a_k, kappa, T)
    sb = 0.0
    if model.frail is not None:
        w = model.frail.weight[1:]
        sb = float(torch.sqrt(w[:, 0].var() + w[:, 2:].var()))
    return mu_k.numpy(), torch.exp(ls_k).numpy(), a_k.numpy(), kappa.numpy(), sb
