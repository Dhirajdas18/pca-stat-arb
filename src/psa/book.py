"""Daily long–short books from the residual model: Avellaneda–Lee's s-score rules and a simple
residual-reversal baseline. Each stock position is hedged with its factor betas, so the book's
stock weights are w = q − W·(B·q). Returns are P&L on day t+1 per rupee of gross position, before
costs."""

import numpy as np
import pandas as pd

from psa.ou import fit_ou, s_score
from psa.signals import PCA_DAYS, day_model

ENTRY, EXIT_LONG, EXIT_SHORT = 1.25, -0.5, 0.75
LOOKBACK, FRAC, HOLD = 5, 0.1, 5


def al_positions(prev: np.ndarray, s: np.ndarray, scored: np.ndarray,
                 bands: tuple[float, float, float] = (ENTRY, EXIT_LONG, EXIT_SHORT)) -> np.ndarray:
    """Unit positions after today's s-scores: open at |s| > entry, close a long above exit_long and
    a short below exit_short (A–L: 1.25, −0.5, 0.75), close anything not scored today."""
    entry, exit_long, exit_short = bands
    q = prev.copy()
    q[(prev == 0) & (s < -entry)] = 1
    q[(prev == 0) & (s > entry)] = -1
    q[(prev == 1) & (s > exit_long)] = 0
    q[(prev == -1) & (s < exit_short)] = 0
    q[~scored] = 0
    return q


def reversal_positions(resid: np.ndarray, frac: float = FRAC) -> np.ndarray:
    """Long the lowest `frac` of recent residual returns, short the highest."""
    n = max(1, int(round(frac * len(resid))))
    order = np.argsort(resid)
    q = np.zeros(len(resid))
    q[order[:n]], q[order[-n:]] = 1, -1
    return q


def run(ret: pd.DataFrame, fno: pd.DataFrame, k, start, end, pca_days: int = PCA_DAYS,
        every: int = 1, bands: tuple[float, float, float] = (ENTRY, EXIT_LONG, EXIT_SHORT)
        ) -> dict[str, pd.DataFrame]:
    """Both books day by day: per rule a frame indexed by decision day t with `ret` (P&L on t+1 /
    gross), `gross`, `n_long`, `n_short`, `mkt_exposure` (Σw); and `weights` (dict day → Series).
    `every`: re-fit the model and re-decide positions and hedges only every `every` trading days,
    holding the weights in between. `bands`: A–L's entry, long exit and short exit levels."""
    idx, names = ret.index, ret.columns
    vals, f = ret.to_numpy(), fno.to_numpy()
    q_al = np.zeros(len(names))
    q_rv = np.zeros(len(names))
    w_now = {"al": np.zeros(len(names)), "reversal": np.zeros(len(names))}
    rows = {"al": [], "reversal": []}
    weights = {"al": {}, "reversal": {}}
    days = idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]
    for n_day, t in enumerate(days):
        i = idx.get_loc(t)
        if i + 1 >= len(idx):
            break
        if n_day % every == 0:
            mdl = day_model(vals, i, f[i], k, pca_days)
            scored = np.zeros(len(names), bool)
            s = np.full(len(names), np.nan)
            if mdl is not None:
                cols = mdl["cols"]
                scored[cols] = True
                s[cols] = s_score(fit_ou(mdl["cum"]), mdl["cum"][-1])
                r5 = mdl["cum"][-1] - mdl["cum"][-1 - LOOKBACK]
            q_al = al_positions(q_al, np.nan_to_num(s), scored, bands)
            if n_day % max(HOLD, every) == 0:
                q_rv = np.zeros(len(names))
                if mdl is not None:
                    q_rv[cols] = reversal_positions(r5)
            q_rv[~scored] = 0
            for rule, q in (("al", q_al), ("reversal", q_rv)):
                w = np.zeros(len(names))
                if mdl is not None and q.any():
                    qc = q[cols]
                    w[cols] = qc - mdl["W"] @ (mdl["coef"][1:] @ qc)
                w_now[rule] = w
        nxt = np.nan_to_num(vals[i + 1])
        for rule, q in (("al", q_al), ("reversal", q_rv)):
            w = w_now[rule]
            gross = np.abs(w).sum()
            rows[rule].append({"date": t, "ret": w @ nxt / gross if gross else 0.0, "gross": gross,
                               "n_long": int((q > 0).sum()), "n_short": int((q < 0).sum()),
                               "mkt_exposure": w.sum()})
            weights[rule][t] = pd.Series(w[w != 0], names[w != 0])
    out = {r: pd.DataFrame(v).set_index("date") for r, v in rows.items()}
    out["weights"] = weights
    return out
