import pandas as pd
import pytest

from psa.costs import RF, net_returns, order_cost


def test_buy_and_sell_hand_sums():
    v = 5e4  # brokerage 0.03% = ₹15, under the ₹20 cap
    fees = (15 + 0.0000183 * v + 1e-6 * v) * 1.18
    assert order_cost(v, "buy", 0) == pytest.approx(fees + 0.00002 * v)
    assert order_cost(v, "sell", 0) == pytest.approx(fees + 0.0005 * v)


def test_brokerage_capped():
    v = 1e7
    assert order_cost(v, "buy", 0) == pytest.approx((20 + 0.0000183 * v + 1e-6 * v) * 1.18 + 200)


def test_slippage_each_side():
    assert order_cost(1e5, "sell", 0.001) - order_cost(1e5, "sell", 0) == pytest.approx(100)


def test_net_returns_toy_book():
    days = pd.bdate_range("2019-01-01", periods=3)
    book = pd.DataFrame({"ret": [0.01, 0.0, -0.01], "gross": [2.0, 2.0, 2.0]}, index=days)
    w = {days[0]: pd.Series({"A": 1.0, "B": -1.0}), days[1]: pd.Series({"A": 1.0, "B": -1.0}),
         days[2]: pd.Series({"A": 1.0, "C": -1.0})}
    out = net_returns(book, w, capital=1e6, margin=0.2, slippage=0.0,
                      roll_days={days[1]})
    g = 5e6
    # day 0: open both legs, ₹2.5m each (buy A, sell B)
    c0 = order_cost(2.5e6, "buy", 0) + order_cost(2.5e6, "sell", 0)
    assert out["ret"].iloc[0] == pytest.approx((g * 0.01 - c0) / 1e6)
    # day 1: no change, but a roll: every position closed and reopened
    c1 = 2 * (order_cost(2.5e6, "buy", 0) + order_cost(2.5e6, "sell", 0))
    assert out["costs"].iloc[1] == pytest.approx(c1)
    # day 2: cover B (buy), short C (sell); net exposure 0 so no cash leg
    c2 = order_cost(2.5e6, "buy", 0) + order_cost(2.5e6, "sell", 0)
    assert out["costs"].iloc[2] == pytest.approx(c2)
    assert out["cash"].abs().max() == 0
    assert RF == 0.065
