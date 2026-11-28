import numpy as np
import pandas as pd

from psa.book import al_positions, reversal_positions, run


def test_al_state_machine():
    prev = np.array([0, 0, 1, 1, -1, -1, 0, 1])
    s = np.array([-1.3, 1.3, -0.6, -0.4, 0.8, 0.7, 0.0, np.nan])
    scored = np.array([True] * 7 + [False])
    q = al_positions(prev, s, scored)
    # enter long, enter short, hold long (s ≤ −0.5), exit long (s > −0.5), hold short (s ≥ 0.75),
    # exit short (s < 0.75), stay flat, close when no longer scored
    assert list(q) == [1, -1, 1, 0, -1, 0, 0, 0]


def test_reversal_deciles():
    x = np.arange(20, dtype=float)
    q = reversal_positions(x, 0.1)
    assert list(np.flatnonzero(q == 1)) == [0, 1] and list(np.flatnonzero(q == -1)) == [18, 19]


def test_book_is_factor_neutral_and_runs():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2013-01-01", periods=420)
    mkt = rng.normal(0, 0.012, (420, 1))
    ret = pd.DataFrame(mkt * rng.uniform(0.5, 1.5, 40) + rng.normal(0, 0.01, (420, 40)), index=idx,
                       columns=[f"S{j}" for j in range(40)])
    fno = pd.DataFrame(True, index=idx, columns=ret.columns)
    out = run(ret, fno, 1, idx[300], idx[-2])
    al = out["al"]
    assert set(al.columns) >= {"ret", "gross", "n_long", "n_short", "mkt_exposure"}
    # the hedged book's exposure to the market is small next to its gross size
    busy = al["gross"] > 0
    assert (al.loc[busy, "mkt_exposure"].abs() / al.loc[busy, "gross"]).median() < 0.1


def _panel():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2013-01-01", periods=420)
    mkt = rng.normal(0, 0.012, (420, 1))
    ret = pd.DataFrame(mkt + rng.normal(0, 0.01, (420, 30)), index=idx,
                       columns=[f"S{j}" for j in range(30)])
    return ret, pd.DataFrame(True, index=idx, columns=ret.columns)


def test_weekly_cadence_holds_weights():
    ret, fno = _panel()
    out = run(ret, fno, 1, ret.index[300], ret.index[-2], every=5)
    w = list(out["weights"]["al"].values())
    for j in range(1, 5):
        assert w[j].equals(w[0])
    assert not w[5].equals(w[0]) or not len(w[0])


def test_wider_bands_hold_fewer_positions():
    ret, fno = _panel()
    a = run(ret, fno, 1, ret.index[300], ret.index[-2])["al"]
    b = run(ret, fno, 1, ret.index[300], ret.index[-2], bands=(2.0, 0.0, 0.0))["al"]
    assert (b["n_long"] + b["n_short"]).mean() < (a["n_long"] + a["n_short"]).mean()
