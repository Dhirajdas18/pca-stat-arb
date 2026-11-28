"""The point-in-time F&O universe and returns: a stock is tradable on a day only if it has a
near-month future that day. Futures legs are modelled as the stock's adjusted return minus the cash
rate (the convention of the pairs work); `futures_returns` measures real near-month futures to check
that."""

import pandas as pd

from psa.data import read_panel

RF = 0.065  # cash rate a year (91-day T-bills ran roughly 3-7% over 2009-2026)
COLS = ["adj_close", "close", "factor", "fut_near_settle", "fut_near_expiry", "ca_day"]


def load(end: str, lake_dir=None) -> pd.DataFrame:
    return read_panel(["date", "symbol", *COLS], lake_dir, end)


def wide(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    w = {c: panel.pivot(index="date", columns="symbol", values=c) for c in COLS}
    for c in ("adj_close", "close", "factor", "fut_near_settle"):
        w[c] = w[c].astype("Float64").astype(float)
    w["ca_day"] = w["ca_day"].astype("boolean").fillna(False).astype(bool)
    return w


def fno(w: dict) -> pd.DataFrame:
    """True where the stock has a near-month future that day."""
    return w["fut_near_settle"].notna()


def stock_returns(w: dict) -> pd.DataFrame:
    return w["adj_close"].pct_change(fill_method=None)


def futures_returns(w: dict) -> pd.DataFrame:
    """Near-month settle-to-settle return on the split-adjusted scale; NaN when the contract rolled
    (expiry changed since the previous day) or on a corporate-action day."""
    adj = w["fut_near_settle"] * w["factor"]
    r = adj.pct_change(fill_method=None)
    rolled = w["fut_near_expiry"].ne(w["fut_near_expiry"].shift(1))
    return r.mask(rolled | w["ca_day"])


def futures_leg(stock_ret: pd.DataFrame) -> pd.DataFrame:
    """Modelled futures return: the stock's return minus the cash rate over the days held."""
    dt = stock_ret.index.to_series().diff().dt.days / 365.25
    return stock_ret.sub(RF * dt, axis=0)
