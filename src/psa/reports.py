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


WINDOW = 252  # trading days of history for each PCA
HOLD = 21  # out-of-sample days after each month-end
KS = ("noise band", 15, 5, 1, 0)


def _mean_pair_corr(x: np.ndarray) -> float:
    c = pd.DataFrame(x).corr(min_periods=10).to_numpy()
    return float(np.nanmean(c[np.triu_indices_from(c, 1)]))


def pca_chart(res: dict, out_dir: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.4]})
    labels = ["0", "1", "noise band", "5", "15"]  # fewest to most shared moves removed
    a.bar(labels, [100 * res["oos"][k]["left"] for k in labels], color=plots.SERIES[0])
    a.set_xlabel("Shared moves removed (k)")
    a.set_ylabel("Variance left in each stock (%)")
    a.set_title("Out of sample, next 21 days", loc="left")
    a.grid(axis="x", visible=False)
    x = pd.to_datetime(res["months"])
    b.step(x, res["k_noise"], where="post", color=plots.SERIES[1], lw=2)
    b.set_ylabel("Shared moves above the noise band")
    b.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    b.set_title("How many shared moves, each month-end", loc="left")
    b.grid(axis="x", visible=False)
    fig.subplots_adjust(wspace=0.3)
    plots.save(fig, out_dir, "pca")


def report_pca(out_dir: Path) -> dict:
    """Each month-end 2014-2019: correlation PCA of the F&O stocks' last 252 daily returns, the
    noise band's factor count, and how much shared movement each count removes over 21 days."""
    from psa import pca
    from psa.universe import fno, stock_returns, wide

    w = wide(_panel(PICK_END))
    ret, u = stock_returns(w), fno(w)
    idx = ret.index
    ends = [d for d in ret.loc[SIGNAL_START:].groupby(ret.loc[SIGNAL_START:].index.to_period("M"))
            .apply(lambda x: x.index[-1])]
    months, kn, n_stocks, share1, mkt_corr = [], [], [], [], []
    acc = {str(k): {"corr": [], "left": []} for k in KS}
    for t in ends:
        i = idx.get_loc(t)
        if i < WINDOW or i + HOLD >= len(idx):
            continue
        win = ret.iloc[i - WINDOW + 1:i + 1]
        cols = u.columns[u.loc[t] & (win.notna().mean() >= 0.95)]
        r_in = win[cols].fillna(0).to_numpy()
        r_out = ret.iloc[i + 1:i + 1 + HOLD][cols].to_numpy()
        vals, vecs, sd = pca.eigen(r_in)
        k_noise = pca.n_noise(vals, WINDOW)
        months.append(str(t.date()))
        kn.append(k_noise)
        n_stocks.append(len(cols))
        share1.append(float(vals[0] / len(vals)))
        f1 = r_in @ pca.weights(vecs, sd, 1)[:, 0]
        mkt_corr.append(abs(float(np.corrcoef(f1, r_in.mean(axis=1))[0, 1])))
        raw_var = np.nanvar(r_out, axis=0)
        for k in KS:
            kk = k_noise if k == "noise band" else k
            if kk == 0:
                e = r_out
            else:
                wk = pca.weights(vecs, sd, kk)
                b = pca.fit_betas(r_in, r_in @ wk)
                e = pca.residuals(r_out, np.nan_to_num(r_out) @ wk, b)
            acc[str(k)]["corr"].append(_mean_pair_corr(e))
            acc[str(k)]["left"].append(float(np.nansum(np.nanvar(e, axis=0)) / np.nansum(raw_var)))
    oos = {k: {"corr": float(np.mean(v["corr"])), "left": float(np.mean(v["left"]))}
           for k, v in acc.items()}
    res = {"months": months, "k_noise": kn, "k_noise_median": float(np.median(kn)),
           "n_median": float(np.median(n_stocks)), "share1": float(np.mean(share1)),
           "mkt_corr": float(np.mean(mkt_corr)), "oos": oos}
    out = {"month-ends, stocks in each PCA (median)": f"{len(months)}, {res['n_median']:.0f}",
           "shared moves above the noise band: median (min, max)":
               f"{res['k_noise_median']:.0f} ({min(kn)}, {max(kn)})",
           "first shared move: share of all variance; correlation with the equal-weight basket":
               f"{100 * res['share1']:.1f}%; {res['mkt_corr']:.3f}"}
    for k in KS:
        o = oos[str(k)]
        out[f"next 21 days, k = {k}: average pairwise correlation left; variance left"] = (
            f"{o['corr']:.3f}; {100 * o['left']:.1f}%")
    pca_chart(res, out_dir)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "pca.json").write_text(json.dumps(res, indent=1))
    return out


REPORTS = {"universe": report_universe, "pca": report_pca}
