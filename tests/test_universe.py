import numpy as np
import pandas as pd
import pytest

from psa.universe import RF, fno, futures_leg, futures_returns, stock_returns, wide


def panel():
    days = pd.bdate_range("2019-03-25", periods=8)  # Mon 25 Mar .. Wed 3 Apr
    exp = [pd.Timestamp("2019-03-28")] * 4 + [pd.Timestamp("2019-04-25")] * 4
    rows = []
    for i, d in enumerate(days):
        rows.append({"date": d, "symbol": "A", "adj_close": 100 + i, "close": 100 + i,
                     "factor": 1.0, "fut_near_settle": 101 + i, "fut_near_expiry": exp[i],
                     "ca_day": i == 6})
        rows.append({"date": d, "symbol": "B", "adj_close": 50 + i, "close": 50 + i, "factor": 1.0,
                     "fut_near_settle": np.nan if i in (2, 3) else 50 + i,
                     "fut_near_expiry": exp[i], "ca_day": False})
    return pd.DataFrame(rows)


def test_futures_returns_rolls_and_ca():
    f = futures_returns(wide(panel()))["A"]
    assert f.iloc[1] == pytest.approx(102 / 101 - 1)
    assert f.iloc[3] == pytest.approx(104 / 103 - 1)  # expiry day: same contract
    assert np.isnan(f.iloc[4])  # roll: expiry changed
    assert np.isnan(f.iloc[6])  # corporate action
    assert f.iloc[7] == pytest.approx(108 / 107 - 1)


def test_fno_no_forward_fill():
    u = fno(wide(panel()))["B"]
    assert list(u) == [True, True, False, False, True, True, True, True]


def test_futures_leg_subtracts_cash_by_calendar_days():
    s = stock_returns(wide(panel()))
    leg = futures_leg(s)
    # Friday 29 Mar -> Monday 1 Apr: 3 calendar days
    assert leg["A"].iloc[5] == pytest.approx(s["A"].iloc[5] - RF * 3 / 365.25)
    assert leg["A"].iloc[1] == pytest.approx(s["A"].iloc[1] - RF * 1 / 365.25)
