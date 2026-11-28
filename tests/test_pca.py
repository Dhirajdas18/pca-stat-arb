import numpy as np

from psa.pca import eigen, fit_betas, n_noise, residuals, weights


def panel(n=60, t=600, k=3, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((t, k)) * np.array([0.02, 0.012, 0.008])[:k]
    b = rng.normal(1, 0.5, (k, n))
    return f @ b + rng.standard_normal((t, n)) * 0.01, f


def test_noise_band_finds_three():
    r, _ = panel()
    vals, _, _ = eigen(r)
    assert n_noise(vals, len(r)) == 3


def test_eigenportfolios_recover_factors():
    r, f = panel()
    _, vecs, sd = eigen(r)
    fr = r @ weights(vecs, sd, 3)
    # the three portfolios span the true factors
    for j in range(3):
        coef, *_ = np.linalg.lstsq(fr, f[:, j], rcond=None)
        fit = fr @ coef
        assert np.corrcoef(fit, f[:, j])[0, 1] > 0.95


def test_residuals_uncorrelated_with_factors_in_sample():
    r, _ = panel()
    _, vecs, sd = eigen(r)
    fr = r @ weights(vecs, sd, 3)
    e = residuals(r, fr, fit_betas(r, fr))
    c = (e - e.mean(0)).T @ (fr - fr.mean(0))
    assert np.abs(c).max() < 1e-8


def test_k_capped():
    r, _ = panel(n=10, t=40)
    _, vecs, sd = eigen(r)
    assert weights(vecs, sd, 50).shape == (10, 10)


def test_residuals_sign_free():
    r, _ = panel()
    _, vecs, sd = eigen(r)
    w = weights(vecs, sd, 3)
    e1 = residuals(r, r @ w, fit_betas(r, r @ w))
    w[:, 1] *= -1
    e2 = residuals(r, r @ w, fit_betas(r, r @ w))
    assert np.allclose(e1, e2)
