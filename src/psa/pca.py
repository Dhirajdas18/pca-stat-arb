"""The factor step of Avellaneda–Lee: correlation PCA on a window of daily returns, eigenportfolios
(loading / stock sd), and each stock's residual after its betas on the factor returns."""

import numpy as np


def eigen(r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eigenvalues (descending) and vectors of the correlation matrix of `r` (days × stocks, no NaN)
    and each stock's standard deviation."""
    sd = r.std(axis=0, ddof=1)
    z = (r - r.mean(axis=0)) / sd
    vals, vecs = np.linalg.eigh(z.T @ z / (len(r) - 1))
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order], sd


def n_noise(vals: np.ndarray, n_days: int) -> int:
    """Eigenvalues above the Marchenko–Pastur upper edge (1 + √(N/T))² for pure noise."""
    return int((vals > (1 + np.sqrt(len(vals) / n_days)) ** 2).sum())


def weights(vecs: np.ndarray, sd: np.ndarray, k: int) -> np.ndarray:
    """Eigenportfolio weights for the first `k` factors (stocks × k): loading / stock sd."""
    k = min(k, vecs.shape[1])
    return vecs[:, :k] / sd[:, None]


def fit_betas(r: np.ndarray, f: np.ndarray) -> np.ndarray:
    """OLS betas (k × stocks) of each stock's returns on the factor returns, with an intercept
    that is fitted and then dropped."""
    x = np.column_stack([np.ones(len(f)), f])
    coef, *_ = np.linalg.lstsq(x, r, rcond=None)
    return coef[1:]


def residuals(r: np.ndarray, f: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Returns minus their factor part: r − f · b."""
    return r - f @ b
