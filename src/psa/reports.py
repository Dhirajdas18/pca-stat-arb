"""`psa report <topic>`: each topic's numbers and charts. Every README figure is printed here."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from psa import plots
from psa.data import PICK_END

DATA = Path("docs/data")
SIGNAL_START = "2014-01-01"


def _panel(end: str) -> pd.DataFrame:
    from psa.universe import load

    return load(end)


def universe_chart(count: pd.Series, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(count.index, count.to_numpy(), color=plots.SERIES[0], lw=2)
    ax.set_ylabel("Stocks with a near-month future")
    ax.set_title("The F&O list each day, 2014-2019", loc="left")
    ax.grid(axis="x", visible=False)
    plots.save(fig, out_dir, "universe")


def report_universe(out_dir: Path) -> dict:
    """The point-in-time F&O list, and how far real near-month futures returns sit from the stock's
    return (non-roll, non-corporate-action days), 2014-2019."""
    from psa.universe import RF, fno, futures_returns, stock_returns, wide

    w = wide(_panel(PICK_END))
    u = fno(w).loc[SIGNAL_START:]
    count = u.sum(axis=1)
    years = sorted(set(u.index.year))
    names = {y: set(u.columns[u.loc[str(y)].any()]) for y in years}
    joined = {y: len(names[y] - names[y - 1]) for y in years[1:]}
    left = {y: len(names[y - 1] - names[y]) for y in years[1:]}
    s, f = stock_returns(w).loc[SIGNAL_START:], futures_returns(w).loc[SIGNAL_START:]
    ok = u & s.notna() & f.notna()
    m = ok.to_numpy()
    sv, fv = s.to_numpy()[m], f.to_numpy()[m]
    d = fv - sv
    per_year = len(u) / ((u.index[-1] - u.index[0]).days / 365.25)
    rolled = (u & f.isna() & s.notna()).sum().sum() / u.sum().sum()
    res = {"count": {str(k.date()): int(v) for k, v in count.items()},
           "median": int(count.median()), "min": int(count.min()), "max": int(count.max()),
           "joined": joined, "left": left, "corr": float(np.corrcoef(sv, fv)[0, 1]),
           "diff_mean_year": float(d.mean() * per_year), "diff_sd": float(d.std()),
           "stock_sd": float(sv.std()), "days": int(len(d)), "skipped": float(rolled)}
    out = {"F&O stocks a day, 2014-2019: median (min, max)":
               f"{res['median']} ({res['min']}, {res['max']})",
           "names joining / leaving a year": ", ".join(
               f"{y}: +{joined[y]} −{left[y]}" for y in years[1:]),
           "futures vs stock daily return: stock-days, correlation":
               f"{res['days']:,}, {res['corr']:.4f}",
           "futures minus stock: mean a year, daily sd (stock daily sd)":
               f"{100 * res['diff_mean_year']:+.2f}%, {100 * res['diff_sd']:.3f}% "
               f"({100 * res['stock_sd']:.2f}%)",
           "the model's futures minus stock (cash rate), a year": f"{-100 * RF:+.2f}%",
           "stock-days skipped (roll or corporate action)": f"{100 * rolled:.1f}%"}
    universe_chart(count, out_dir)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "universe.json").write_text(json.dumps(res, indent=1))
    return out


REPORTS = {"universe": report_universe}
