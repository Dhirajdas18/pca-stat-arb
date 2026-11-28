"""Daily Avellaneda–Lee scores: PCA on the last 252 days, eigenportfolio returns, each stock's
60-day betas, cumulative residual, OU fit and s-score; plus the next five days' residual return,
for checking."""

import numpy as np
import pandas as pd

from psa import pca
from psa.ou import fit_ou, s_score

PCA_DAYS = 252
OU_DAYS = 60
FWD = 5


def day_model(vals: np.ndarray, i: int, fno_row: np.ndarray, k,
              pca_days: int = PCA_DAYS) -> dict | None:
    """The model at day i from rows ≤ i: stocks used (`cols`, bool), eigenportfolio weights `W`
    (stocks × k), 60-day regression coefficients `coef` (intercept row first), cumulative residuals
    `cum` (60 × stocks). None when too few stocks or too little history."""
    if i < pca_days - 1:
        return None
    win = vals[i - pca_days + 1:i + 1]
    last = win[-OU_DAYS:]
    cols = fno_row & (np.isnan(win).mean(axis=0) <= 0.05) & ~np.isnan(last).any(axis=0)
    if cols.sum() < 10:
        return None
    ev, vecs, sd = pca.eigen(np.nan_to_num(win[:, cols]))  # the ≤ 5% missing returns count as 0
    kk = pca.n_noise(ev, pca_days) if k == "noise" else k
    w = pca.weights(vecs, sd, kk)
    r60 = last[:, cols]
    x = np.column_stack([np.ones(OU_DAYS), r60 @ w])
    coef, *_ = np.linalg.lstsq(x, r60, rcond=None)
    return {"cols": cols, "W": w, "coef": coef, "cum": np.cumsum(r60 - x @ coef, axis=0)}


def daily_scores(ret: pd.DataFrame, fno: pd.DataFrame, k, start, end,
                 pca_days: int = PCA_DAYS) -> pd.DataFrame:
    """One row per (date, symbol) scored: `s`, `kappa`, `fwd5` (sum of residual returns over
    t+1..t+5 with t's weights and betas; NaN if a return is missing). `k`: count or "noise"."""
    idx = ret.index
    vals = ret.to_numpy()
    f = fno.to_numpy()
    rows = []
    for t in idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]:
        i = idx.get_loc(t)
        mdl = day_model(vals, i, f[i], k, pca_days)
        if mdl is None:
            continue
        cols, cum = mdl["cols"], mdl["cum"]
        fit = fit_ou(cum)
        fwd = vals[i + 1:i + 1 + FWD][:, cols]
        if len(fwd) == FWD:
            fwd5 = (fwd - np.nan_to_num(fwd) @ mdl["W"] @ mdl["coef"][1:]).sum(axis=0)
        else:
            fwd5 = np.full(cols.sum(), np.nan)
        rows.append(pd.DataFrame({"date": t, "symbol": ret.columns[cols],
                                  "s": s_score(fit, cum[-1]), "kappa": fit["kappa"],
                                  "fwd5": fwd5}))
    return pd.concat(rows).set_index(["date", "symbol"])
