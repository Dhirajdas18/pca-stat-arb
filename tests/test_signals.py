import numpy as np
import pandas as pd

from psa.signals import daily_scores


def data(n=30, t=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2013-01-01", periods=t)
    mkt = rng.normal(0, 0.01, (t, 1))
    ret = pd.DataFrame(mkt + rng.normal(0, 0.01, (t, n)), index=idx,
                       columns=[f"S{j}" for j in range(n)])
    fno = pd.DataFrame(True, index=idx, columns=ret.columns)
    return ret, fno


def test_scores_shape_and_missing():
    ret, fno = data()
    ret.iloc[-30, 0] = np.nan  # S0 misses a day inside the last 60
    d = ret.index[-10]
    s = daily_scores(ret, fno, k="noise", start=d, end=d)
    assert set(s.columns) >= {"s", "kappa", "fwd5"}
    assert "S0" not in s.loc[d].index and len(s.loc[d]) == 29


def test_forward_uses_only_the_next_five_days():
    ret, fno = data()
    d = ret.index[-10]
    a = daily_scores(ret, fno, k=1, start=d, end=d)
    ret2 = ret.copy()
    ret2.iloc[-4:] = 0.5  # beyond t+5: must not matter
    b = daily_scores(ret2, fno, k=1, start=d, end=d)
    pd.testing.assert_frame_equal(a, b)
    ret3 = ret.copy()
    ret3.iloc[-9] += 0.05  # t+1 changes fwd5 but not s
    c = daily_scores(ret3, fno, k=1, start=d, end=d)
    assert np.allclose(a["s"], c["s"]) and not np.allclose(a["fwd5"], c["fwd5"])
