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


def daily_scores(ret: pd.DataFrame, fno: pd.DataFrame, k, start, end,
                 pca_days: int = PCA_DAYS) -> pd.DataFrame:
    """One row per (date, symbol) scored: `s`, `kappa`, `fwd5` (sum of residual returns over
    t+1..t+5 with t's weights and betas; NaN if a return is missing). `k`: count or "noise"."""
    idx = ret.index
    vals = ret.to_numpy()
    rows = []
    for t in idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]:
        i = idx.get_loc(t)
        if i < pca_days - 1:
            continue
        win = vals[i - pca_days + 1:i + 1]
        last = win[-OU_DAYS:]
        cols = fno.loc[t].to_numpy() & (np.isnan(win).mean(axis=0) <= 0.05) & ~np.isnan(last).any(0)
        if cols.sum() < 10:
            continue
        w_in = np.nan_to_num(win[:, cols])
        ev, vecs, sd = pca.eigen(w_in)
        kk = pca.n_noise(ev, pca_days) if k == "noise" else k
        w = pca.weights(vecs, sd, kk)
        r60 = last[:, cols]
        f60 = r60 @ w
        x = np.column_stack([np.ones(OU_DAYS), f60])
        coef, *_ = np.linalg.lstsq(x, r60, rcond=None)
        cum = np.cumsum(r60 - x @ coef, axis=0)
        fit = fit_ou(cum)
        s = s_score(fit, cum[-1])
        fwd = vals[i + 1:i + 1 + FWD][:, cols]
        if len(fwd) == FWD:
            res = fwd - np.nan_to_num(fwd) @ w @ coef[1:]
            fwd5 = res.sum(axis=0)  # NaN if any day is missing
        else:
            fwd5 = np.full(cols.sum(), np.nan)
        rows.append(pd.DataFrame({"date": t, "symbol": ret.columns[cols], "s": s,
                                  "kappa": fit["kappa"], "fwd5": fwd5}))
    return pd.concat(rows).set_index(["date", "symbol"])
