"""Zerodha stock-futures charges (zerodha.com/charges, F&O futures, read 2026-11-28) and the books'
returns after costs, rolls and the futures cash leg, on capital posted as margin."""

import pandas as pd

from psa.universe import RF

RATES_DATE = "2026-11-28"
BROKERAGE, BROKERAGE_CAP = 0.0003, 20.0
STT_SELL = 0.0005
EXCHANGE = 0.0000183  # NSE transaction charge
SEBI = 10 / 1e7
GST = 0.18  # on brokerage, transaction and SEBI charges
STAMP_BUY = 0.00002
SLIPPAGE = 0.0005  # each side

__all__ = ["RF", "order_cost", "net_returns"]


def order_cost(value: float, side: str, slippage: float = SLIPPAGE) -> float:
    """Rupee cost of one futures order of `value` rupees, `side` "buy" or "sell"."""
    if value <= 0:
        return 0.0
    fees = (min(BROKERAGE * value, BROKERAGE_CAP) + (EXCHANGE + SEBI) * value) * (1 + GST)
    tax = STT_SELL * value if side == "sell" else STAMP_BUY * value
    return fees + tax + slippage * value


def net_returns(book: pd.DataFrame, weights: dict, capital: float, margin: float = 0.2,
                slippage: float = SLIPPAGE, roll_days: set = frozenset()) -> pd.DataFrame:
    """Daily excess return over cash on `capital` for a book with gross G = capital / margin:
    G × gross return, minus order costs on what changed (and on every open position on a roll day),
    minus the futures cash leg RF × days/365.25 × G × net exposure. Columns: ret, costs, cash."""
    g = capital / margin
    prev = pd.Series(dtype=float)
    rows = []
    dates = list(book.index)
    for n, t in enumerate(dates):
        w = weights.get(t, pd.Series(dtype=float))
        x = w / w.abs().sum() if len(w) and w.abs().sum() > 0 else pd.Series(dtype=float)
        trade = x.sub(prev, fill_value=0) * g
        cost = sum(order_cost(v, "buy", slippage) for v in trade[trade > 0]) + sum(
            order_cost(-v, "sell", slippage) for v in trade[trade < 0])
        if t in roll_days:  # close and reopen every position held into the expiry
            held = x * g
            cost += sum(order_cost(abs(v), "buy", slippage) + order_cost(abs(v), "sell", slippage)
                        for v in held[held != 0])
        dt = ((dates[n + 1] - t).days if n + 1 < len(dates) else 1) / 365.25
        cash = RF * dt * g * x.sum() if len(x) else 0.0
        pnl = g * book["ret"].iloc[n] if len(x) else 0.0
        rows.append({"date": t, "ret": (pnl - cost - cash) / capital, "costs": cost, "cash": cash})
        prev = x
    return pd.DataFrame(rows).set_index("date")


