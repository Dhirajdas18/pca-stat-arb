import numpy as np
import pytest

from psa.ou import fit_ou, s_score


def ou_path(kappa, m, sigma_eq, n, seed=0, cols=1):
    rng = np.random.default_rng(seed)
    b = np.exp(-kappa / 252)
    sd = sigma_eq * np.sqrt(1 - b**2)
    x = np.empty((n, cols))
    x[0] = m
    for t in range(1, n):
        x[t] = m * (1 - b) + b * x[t - 1] + sd * rng.standard_normal(cols)
    return x


def test_recovers_parameters_on_a_long_path():
    x = ou_path(252 / 10, 0.02, 0.05, 20000)
    f = fit_ou(x)
    assert f["kappa"][0] == pytest.approx(252 / 10, rel=0.1)
    assert f["m"][0] == pytest.approx(0.02, abs=0.005)
    assert f["sigma_eq"][0] == pytest.approx(0.05, rel=0.1)


def test_random_walk_fails_the_speed_filter():
    x = np.cumsum(np.random.default_rng(1).standard_normal((5000, 1)), axis=0)
    k = fit_ou(x)["kappa"][0]
    assert np.isnan(k) or k < 252 / 30


def test_explosive_path_gives_nan():
    x = (1.01 ** np.arange(300))[:, None]
    assert np.isnan(fit_ou(x)["kappa"][0])


def test_s_score_is_minus_m_over_sigma_when_last_is_zero():
    f = {"m": np.array([0.02, -0.01]), "sigma_eq": np.array([0.04, 0.05])}
    assert np.allclose(s_score(f, np.zeros(2), centre=False), [-0.5, 0.2])
    # centring removes the average m
    expect = [-(0.02 - 0.005) / 0.04, 0.015 / 0.05]
    assert np.allclose(s_score(f, np.zeros(2), centre=True), expect)
