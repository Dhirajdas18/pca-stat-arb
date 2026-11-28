"""Avellaneda–Lee's mean-reversion model of a stock's cumulative residual X: an AR(1) fit
X[k+1] = a + b·X[k] + ζ, read as an Ornstein–Uhlenbeck process (κ = −ln b × 252 a year,
mean m = a/(1−b), equilibrium sd σ_eq = √(var ζ / (1 − b²))), and the s-score: how many σ_eq
the last X sits from m."""

import numpy as np


def fit_ou(x: np.ndarray) -> dict[str, np.ndarray]:
    """AR(1) fit of each column of `x` (days × stocks, no NaN). Columns with b outside (0, 1) get
    NaN for κ, m and σ_eq (no mean reversion)."""
    x0, x1 = x[:-1], x[1:]
    mx0, mx1 = x0.mean(axis=0), x1.mean(axis=0)
    b = ((x0 - mx0) * (x1 - mx1)).sum(axis=0) / ((x0 - mx0) ** 2).sum(axis=0)
    a = mx1 - b * mx0
    zeta = x1 - a - b * x0
    ok = (b > 0) & (b < 1)
    bb = np.where(ok, b, np.nan)
    return {"a": a, "b": b, "kappa": -np.log(bb) * 252, "m": a / (1 - bb),
            "sigma_eq": np.sqrt(zeta.var(axis=0, ddof=2) / (1 - bb**2))}


def s_score(fit: dict, x_last: np.ndarray, centre: bool = True) -> np.ndarray:
    """(x_last − m) / σ_eq; with `centre`, m minus its cross-sectional mean (A–L's modified
    score)."""
    m = fit["m"] - np.nanmean(fit["m"]) if centre else fit["m"]
    return (x_last - m) / fit["sigma_eq"]
