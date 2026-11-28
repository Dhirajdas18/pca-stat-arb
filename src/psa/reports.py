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


OU_KS = ("noise", 15)
KAPPA_MIN = 252 / 30  # A–L: mean-reversion time under half the 60-day window
BUCKETS = [-np.inf, -1.25, -0.5, 0.5, 1.25, np.inf]
BUCKET_NAMES = ["below −1.25", "−1.25 to −0.5", "−0.5 to 0.5", "0.5 to 1.25", "above 1.25"]


def _returns():
    from psa.universe import fno, stock_returns, wide

    w = wide(_panel(PICK_END))
    return stock_returns(w), fno(w)


def _ic(sc: pd.DataFrame) -> tuple[float, float, int]:
    """Daily rank correlation of −s with the next five days' residual return: mean, t-stat with the
    five-day overlap taken out (√(days/5)), days."""
    sc = sc.dropna(subset=["fwd5"])
    ics = sc.groupby(level="date").apply(
        lambda g: (-g["s"]).rank().corr(g["fwd5"].rank()) if len(g) > 10 else np.nan).dropna()
    return float(ics.mean()), float(ics.mean() / ics.std() * np.sqrt(len(ics) / 5)), len(ics)


def ou_chart(lake: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = np.arange(len(BUCKET_NAMES))
    for j, (k, d) in enumerate(lake.items()):
        ax.bar(x + (j - 0.5) * 0.38, [100 * v for v in d["bucket_fwd5"]], width=0.34,
               color=plots.SERIES[j], label=f"k = {k}")
    ax.axhline(0, color=plots.TEXT, lw=1)
    ax.set_xticks(x, BUCKET_NAMES)
    ax.set_xlabel("s-score today (stocks that pass the speed filter)")
    ax.set_ylabel("Residual return, next 5 days (%)")
    ax.set_title("Low s-scores rose and high ones fell over the next 5 days, by about 0.1% "
                 "(no costs)", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    plots.save(fig, out_dir, "ou")


def report_ou(out_dir: Path, paths: int = 500) -> dict:
    """How well 60 days pin down the speed of mean reversion (synthetic), and whether the s-score's
    snap-back shows in the lake before trading (2014-2019)."""
    from psa.ou import fit_ou
    from psa.signals import OU_DAYS, daily_scores

    rng = np.random.default_rng(31)
    synth, out = {}, {}
    for hl in (5, 10, 20, None):
        if hl is None:  # no mean reversion: a random walk
            x = np.cumsum(rng.standard_normal((OU_DAYS, paths)), axis=0)
        else:
            b = 0.5 ** (1 / hl)
            x = np.empty((OU_DAYS, paths))
            x[0] = rng.standard_normal(paths)
            for t in range(1, OU_DAYS):
                x[t] = b * x[t - 1] + np.sqrt(1 - b**2) * rng.standard_normal(paths)
        k = fit_ou(x)["kappa"]
        est = np.log(2) / k * 252
        key = "random walk" if hl is None else f"{hl} days"
        synth[key] = {"median": float(np.nanmedian(est)), "p10": float(np.nanpercentile(est, 10)),
                      "p90": float(np.nanpercentile(est, 90)),
                      "pass": float(np.mean(np.nan_to_num(k) > KAPPA_MIN))}
        out[f"synthetic, true half-life {key}: estimated half-life median (10-90%); passes the "
            "filter"] = (f"{synth[key]['median']:.1f} ({synth[key]['p10']:.1f}-"
                         f"{synth[key]['p90']:.1f}) days; {100 * synth[key]['pass']:.0f}%")
    ret, u = _returns()
    lake = {}
    end = ret.index[ret.index <= pd.Timestamp(PICK_END)][-6]  # leave t+5 inside the zone
    for kk in OU_KS:
        sc = daily_scores(ret, u, kk, SIGNAL_START, end)
        ok = sc["kappa"] > KAPPA_MIN
        p = sc[ok]
        ic_all, t_all, days = _ic(sc)
        ic_p, t_p, _ = _ic(p)
        b = pd.cut(p["s"], BUCKETS, labels=False)
        lake[str(kk)] = {"scored": len(sc), "pass": float(ok.mean()),
                         "half_life": float(np.median(np.log(2) / p["kappa"] * 252)),
                         "extreme": float((p["s"].abs() > 1.25).mean()), "ic": ic_all, "t": t_all,
                         "ic_pass": ic_p, "t_pass": t_p, "days": days,
                         "bucket_fwd5": [float(p["fwd5"][b == j].mean()) for j in range(5)]}
        d = lake[str(kk)]
        out[f"lake k = {kk}: stock-days scored; pass the filter; median half-life; |s| > 1.25"] = (
            f"{d['scored']:,}; {100 * d['pass']:.0f}%; {d['half_life']:.1f} days; "
            f"{100 * d['extreme']:.0f}%")
        out[f"lake k = {kk}: rank corr of −s with next-5-day residual (t), all / passing"] = (
            f"{d['ic']:.4f} ({d['t']:.1f}) / {d['ic_pass']:.4f} ({d['t_pass']:.1f}), {days} days")
        out[f"lake k = {kk}: next-5-day residual by s bucket (%)"] = ", ".join(
            f"{n}: {100 * v:+.2f}" for n, v in zip(BUCKET_NAMES, d["bucket_fwd5"], strict=True))
    ou_chart(lake, out_dir)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "ou.json").write_text(json.dumps({"synthetic": synth, "lake": lake}, indent=1))
    return out


RULE_NAMES = {"al": "Avellaneda–Lee", "reversal": "residual reversal"}


def annualise(x: float, index: pd.DatetimeIndex) -> float:
    """Scale a per-day Sharpe to a year: × √(days per calendar year in `index`)."""
    years = (index[-1] - index[0]).days / 365.25
    return x * np.sqrt(len(index) / years)


def sharpe_diff(r1, r2) -> dict:
    """Paired comparison of two daily return series over the same days: Sharpe gap (daily) with
    Jobson-Korkie's z, Memmel's correction (as in the backtest-engine work)."""
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    s1, s2 = r1.mean() / r1.std(ddof=1), r2.mean() / r2.std(ddof=1)
    rho = float(np.corrcoef(r1, r2)[0, 1]) if np.std(r1 - r2) > 0 else 1.0
    var = (2 - 2 * rho + 0.5 * (s1**2 + s2**2 - 2 * s1 * s2 * rho**2)) / len(r1)
    return {"sr_gap": float(s1 - s2), "z": float((s1 - s2) / np.sqrt(var)) if var > 0 else 0.0,
            "corr": rho}


def _turnover(weights: dict) -> float:
    """Average daily trading, buys plus sells, as a share of gross: Σ|x_t − x_{t−1}|, x = w/Σ|w|."""
    prev, tot, n = pd.Series(dtype=float), 0.0, 0
    for w in weights.values():
        x = w / w.abs().sum() if len(w) else w
        tot += x.sub(prev, fill_value=0).abs().sum()
        prev, n = x, n + 1
    return tot / n


def book_chart(books: dict, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.6))
    j = 0
    for k, b in books.items():
        for rule in ("al", "reversal"):
            c = pd.Series(b[rule]["cum"])
            c.index = pd.to_datetime(c.index)
            ax.plot(c.index, 100 * c.to_numpy(), color=plots.SERIES[j], lw=2)
            plots.label_line_end(ax, c.index[-1], 100 * c.iloc[-1], f"{RULE_NAMES[rule]}, k = {k}",
                                 plots.SERIES[j])
            j += 1
    ax.axhline(0, color=plots.TEXT, lw=1)
    ax.set_ylabel("Cumulative return per ₹ of gross (%)")
    ax.set_title("Factor-hedged books before costs, 2014-2019", loc="left")
    ticks = pd.to_datetime([f"{y}-01-01" for y in range(2014, 2021)])
    ax.set_xticks(ticks, [str(t.year) for t in ticks])
    ax.set_xlim(right=ax.get_xlim()[1] + 500)  # room for the line labels
    ax.grid(axis="x", visible=False)
    plots.save(fig, out_dir, "book")


def report_book(out_dir: Path) -> dict:
    """A–L's s-score rules and the residual-reversal baseline as daily factor-hedged books,
    2014-2019, before costs: return per ₹ of gross, Sharpe, drawdown, positions, turnover, market
    neutrality."""
    from psa.book import run

    ret, u = _returns()
    basket = ret.where(u).mean(axis=1).shift(-1)  # next day's F&O equal-weight return
    end = ret.index[ret.index <= pd.Timestamp(PICK_END)][-2]
    books, out = {}, {}
    for kk in OU_KS:
        o = run(ret, u, kk, SIGNAL_START, end)
        books[str(kk)] = {}
        for rule in ("al", "reversal"):
            d = o[rule]
            x = d["ret"]
            ann = annualise(1.0, x.index)
            cum = (1 + x).cumprod() - 1
            dd = float(((1 + cum) / (1 + cum).cummax() - 1).min())
            b = basket.reindex(x.index)
            beta = float(np.cov(x, b, ddof=1)[0, 1] / b.var())
            res = {"annual": float(x.mean() * ann**2), "sharpe": float(x.mean() / x.std() * ann),
                   "max_dd": dd, "n_long": float(d["n_long"].mean()),
                   "n_short": float(d["n_short"].mean()), "turnover": _turnover(o["weights"][rule]),
                   "corr": float(x.corr(b)), "beta": beta,
                   "cum": {str(k.date()): float(v) for k, v in cum.items()}}
            books[str(kk)][rule] = res
            out[f"k = {kk}, {RULE_NAMES[rule]}: a year per ₹ gross; Sharpe; worst fall; longs / "
                "shorts; daily turnover"] = (
                f"{100 * res['annual']:+.2f}%; {res['sharpe']:.2f}; {100 * dd:.1f}%; "
                f"{res['n_long']:.0f} / {res['n_short']:.0f}; {100 * res['turnover']:.0f}%")
            out[f"k = {kk}, {RULE_NAMES[rule]}: correlation, beta with the F&O basket"] = (
                f"{res['corr']:+.3f}, {beta:+.3f}")
        p = sharpe_diff(o["al"]["ret"], o["reversal"]["ret"])
        books[str(kk)]["paired"] = p
        out[f"k = {kk}: A–L minus reversal, annual Sharpe gap (z); correlation"] = (
            f"{p['sr_gap'] * annualise(1.0, o['al'].index):+.2f} ({p['z']:+.1f}); {p['corr']:.2f}")
    book_chart(books, out_dir)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "book.json").write_text(json.dumps({"books": books}, indent=1))
    return out


CAPITALS = {"₹50 lakh": 5e6, "₹1 crore": 1e7, "₹5 crore": 5e7}
MAIN_CAPITAL = "₹1 crore"
LOT = 7.5e5  # assumed rupees per lot: SEBI's 2015 ₹5-10 lakh band (confirmed for index contracts)


def round_lots(weights: dict, gross: float, lot: float = LOT) -> tuple[dict, float]:
    """Each day's book rounded to whole lots at `gross` rupees: x' = round(gross·x/lot)·lot/gross.
    Returns the rounded weights and the share of position-days that rounded to zero."""
    out, n, zero = {}, 0, 0
    for t, w in weights.items():
        if not len(w) or w.abs().sum() == 0:
            out[t] = w
            continue
        x = w / w.abs().sum()
        lots = np.round(x * gross / lot)
        n, zero = n + len(x), zero + int((lots == 0).sum())
        xr = lots * lot / gross
        out[t] = xr[xr != 0]
    return out, zero / n if n else 0.0


def _roll_days(end: str = PICK_END) -> set:
    """Expiry days: the last day each near-month contract trades (the day before the most common
    near expiry changes)."""
    from psa.universe import wide

    e = wide(_panel(end))["fut_near_expiry"].mode(axis=1)[0]
    return set(e.index[:-1][e.to_numpy()[:-1] != e.to_numpy()[1:]])


def _rounded_stats(weights: dict, ret: pd.DataFrame, basket: pd.Series) -> dict:
    nxt = ret.shift(-1)
    r = pd.Series({t: float((x * nxt.loc[t].reindex(x.index).fillna(0)).sum() / x.abs().sum())
                   if len(x) and x.abs().sum() else 0.0 for t, x in weights.items()})
    b = basket.reindex(r.index)
    return {"sharpe": float(annualise(r.mean() / r.std(), r.index)),
            "beta": float(np.cov(r, b, ddof=1)[0, 1] / b.var())}


def costs_chart(rows: list[dict], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.4))
    y = np.arange(len(rows))
    ax.barh(y + 0.19, [r["gross_sharpe"] for r in rows], height=0.36, color=plots.MUTED,
            label="before costs")
    ax.barh(y - 0.19, [r["sharpe"] for r in rows], height=0.36, color=plots.SERIES[0],
            label="after costs, ₹1 crore, 20% margin")
    ax.axvline(0, color=plots.TEXT, lw=1)
    ax.set_yticks(y, [r["name"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Sharpe ratio a year (return over cash)")
    ax.set_title("Futures costs and rolls leave every book near or below zero", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    plots.save(fig, out_dir, "costs")


def report_costs(out_dir: Path) -> dict:
    """The four books after Zerodha futures charges, slippage, monthly rolls and the cash leg, as
    excess return over cash on capital posted as margin; capital, margin and slippage grids; whole
    lots."""
    from psa.book import run
    from psa.costs import RATES_DATE, net_returns

    ret, u = _returns()
    rolls = _roll_days()
    basket = ret.where(u).mean(axis=1).shift(-1)
    end = ret.index[ret.index <= pd.Timestamp(PICK_END)][-2]
    cap = CAPITALS[MAIN_CAPITAL]
    out = {"charges": f"zerodha.com/charges, F&O futures, read {RATES_DATE}; "
                      f"expiry days {len(rolls)}"}
    rows, grids, lots = [], {}, {}

    def stats(n):
        x = n["ret"]
        ann = annualise(1.0, x.index)
        return float(x.mean() * ann**2), float(x.mean() / x.std() * ann)

    for kk in OU_KS:
        o = run(ret, u, kk, SIGNAL_START, end)
        for rule in ("al", "reversal"):
            b, wts = o[rule], o["weights"][rule]
            name = f"{RULE_NAMES[rule]}, k = {kk}"
            gx = b["ret"]
            gross_sharpe = float(annualise(gx.mean() / gx.std(), gx.index))
            base = net_returns(b, wts, cap, 0.2, roll_days=rolls)
            yr, sh = stats(base)
            years = (base.index[-1] - base.index[0]).days / 365.25
            flat = net_returns(b, wts, cap, 0.2, slippage=0.0, roll_days=set())
            no_roll = net_returns(b, wts, cap, 0.2, roll_days=set())
            split = {"charges": float(flat["costs"].sum() / cap / years),
                     "slippage": float((no_roll["costs"].sum() - flat["costs"].sum())
                                       / cap / years),
                     "rolls": float((base["costs"].sum() - no_roll["costs"].sum()) / cap / years),
                     "cash": float(base["cash"].sum() / cap / years)}
            g = {}
            for label, c in CAPITALS.items():
                g[f"capital {label}"] = stats(net_returns(b, wts, c, 0.2, roll_days=rolls))
            for m in (0.15, 0.3):
                g[f"margin {m:.0%}"] = stats(net_returns(b, wts, cap, m, roll_days=rolls))
            for sl in (0.0, 0.0002):
                g[f"slippage {100 * sl:.2f}%"] = stats(
                    net_returns(b, wts, cap, 0.2, slippage=sl, roll_days=rolls))
            grids[name] = g
            lot_res = {}
            for label, c in CAPITALS.items():
                rw, dropped = round_lots(wts, c / 0.2)
                lot_res[label] = {"dropped": dropped} | _rounded_stats(rw, ret, basket)
            lots[name] = lot_res
            rows.append({"name": name, "annual": yr, "sharpe": sh, "gross_sharpe": gross_sharpe,
                         "split": split})
            out[f"{name}: before costs Sharpe; after costs a year on capital, Sharpe"] = (
                f"{gross_sharpe:.2f}; {100 * yr:+.1f}%, {sh:.2f}")
            out[f"{name}: costs a year on capital: charges, slippage, rolls, cash leg; total"] = (
                ", ".join(f"{100 * v:.1f}%" for v in split.values())
                + f"; {100 * sum(split.values()):.1f}%")
            out[f"{name}: after-cost Sharpe by capital / margin / slippage"] = "; ".join(
                f"{k} {v[1]:.2f}" for k, v in g.items())
            out[f"{name}: ₹7.5 lakh lots: positions dropped; gross Sharpe; beta"] = "; ".join(
                f"{k} {100 * v['dropped']:.0f}%, {v['sharpe']:.2f}, {v['beta']:+.2f}"
                for k, v in lot_res.items())
    costs_chart(rows, out_dir)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "costs.json").write_text(json.dumps({"rows": rows, "grids": grids, "lots": lots,
                                                  "rates_date": RATES_DATE}, indent=1))
    return out


CHECK = Path(__file__).resolve().parents[2] / "runs" / "check.json"
# the same windows recomputed once after the final review fixed two cost bugs (owner's decision)
CHECK_CORRECTED = CHECK.with_name("check_corrected.json")
WINDOWS = {"2020-2022": ("2020-01-01", "2022-12-31"),
           "2023 - Nov 2025": ("2023-01-01", "2025-11-26")}
WIDE = (2.0, 0.0, 0.0)


def search_runs() -> list[dict]:
    """The 24 settings: one book run per (k, PCA window, cadence, bands); A–L and reversal from the
    standard-band runs, A–L only from the wide-band runs."""
    from psa.book import ENTRY, EXIT_LONG, EXIT_SHORT

    runs = []
    for bands, rules in (((ENTRY, EXIT_LONG, EXIT_SHORT), ("al", "reversal")), (WIDE, ("al",))):
        for k in ("noise", 15):
            for pca_days in (252, 504):
                for every in (1, 5):
                    runs.append({"k": k, "pca_days": pca_days, "every": every, "bands": bands,
                                 "rules": rules})
    return runs


def variant_name(rule: str, run: dict) -> str:
    wide = "wide " if run["bands"] == WIDE else ""
    return f"{wide}{RULE_NAMES[rule]}, k={run['k']}, {run['pca_days']}d, every {run['every']}"


def _net_variants(ret, u, rolls, start, end) -> dict[str, pd.Series]:
    from psa.book import run
    from psa.costs import net_returns

    out = {}
    for rr in search_runs():
        o = run(ret, u, rr["k"], start, end, rr["pca_days"], rr["every"], rr["bands"])
        for rule in rr["rules"]:
            b = o[rule]
            first = b.index[b["gross"] > 0]
            b = b.loc[first[0]:] if len(first) else b  # skip days before the model has history
            out[variant_name(rule, rr)] = net_returns(b, o["weights"][rule], CAPITALS[MAIN_CAPITAL],
                                                      0.2, roll_days=rolls)["ret"]
    return out


def gate(nets: dict[str, pd.Series]) -> dict:
    """deflated-sharpe's rule: the best Sharpe passes if above its own Sharpe standard error ×
    Φ⁻¹(0.95^(1/N)), N = every variant tried."""
    from statistics import NormalDist

    srs = {k: float(v.mean() / v.std()) for k, v in nets.items()}
    win = max(srs, key=srs.get)
    r = nets[win].to_numpy()
    sr, n = srs[win], len(r)
    d = r - r.mean()
    g3, g4 = (d**3).mean() / d.var() ** 1.5, (d**4).mean() / d.var() ** 2
    se = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr**2) / (n - 1))
    bar = se * NormalDist().inv_cdf(0.95 ** (1 / len(nets)))
    ann = annualise(1.0, nets[win].index)
    return {"winner": win, "sharpe": sr * ann, "bar": float(bar * ann), "pass": bool(sr > bar),
            "n": len(nets)}


def run_checks(path: Path | None = None) -> dict:
    """Once only: every variant after costs in both later windows, into runs/check.json
    (or `path`)."""
    from psa.universe import fno, stock_returns, wide

    path = path or CHECK
    if path.exists():
        raise FileExistsError(f"{path} exists: the later windows are read once")
    res = {}
    for label, (a, b) in WINDOWS.items():
        w = wide(_panel(b))
        ret, u = stock_returns(w), fno(w)
        end = ret.index[ret.index <= pd.Timestamp(b)][-2]
        nets = _net_variants(ret, u, _roll_days(b), a, end)
        res[label] = {k: {"mean": float(v.mean()), "sharpe": float(annualise(v.mean() / v.std(),
                                                                                 v.index)),
                          "days": len(v)} for k, v in nets.items()}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    return {k: f"{next(iter(v.values()))['days']} days" for k, v in res.items()}


def search_chart(sr: dict, bar: float, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.4))
    names = sorted(sr, key=sr.get)
    y = np.arange(len(names))
    ax.barh(y, [sr[n] for n in names], color=[plots.SERIES[0] if "every 5" in n else plots.MUTED
                                              for n in names])
    ax.axvline(0, color=plots.TEXT, lw=1)
    ax.axvline(bar, color=plots.SERIES[1], lw=2)
    ax.annotate("luck bar", (bar, len(names) - 0.5), xytext=(4, 0), textcoords="offset points",
                fontsize=9, color=plots.TEXT)
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel("Sharpe after costs, 2014-2019 (₹1 crore, 20% margin; blue: rebalanced weekly)")
    ax.set_title(f"{len(names)} settings after futures costs, 2014-2019, against the luck bar",
                 loc="left")
    ax.grid(axis="y", visible=False)
    plots.save(fig, out_dir, "search")


def report_search(out_dir: Path) -> dict:
    """The 24 settings on 2014-2019 after costs, the gate, the paired A–L vs reversal test; and,
    once run_checks has run, both later windows."""
    ret, u = _returns()
    end = ret.index[ret.index <= pd.Timestamp(PICK_END)][-2]
    nets = _net_variants(ret, u, _roll_days(), SIGNAL_START, end)
    sr = {k: float(annualise(v.mean() / v.std(), v.index)) for k, v in nets.items()}
    g = gate(nets)
    best_al = max((k for k in sr if "Avellaneda" in k), key=sr.get)
    best_rv = max((k for k in sr if "reversal" in k), key=sr.get)
    common = nets[best_al].index.intersection(nets[best_rv].index)
    p = sharpe_diff(nets[best_al].loc[common], nets[best_rv].loc[common])
    out = {"settings tried": g["n"],
           "positive after costs": f"{sum(v > 0 for v in sr.values())} of {g['n']}",
           "best weekly / best daily (Sharpe)": (
               f"{max((v for k, v in sr.items() if 'every 5' in k)):.2f} / "
               f"{max((v for k, v in sr.items() if 'every 1' in k)):.2f}"),
           "winner (annual Sharpe after costs)": f"{g['winner']}: {g['sharpe']:.2f}",
           "luck bar (annual Sharpe), gate": f"{g['bar']:.2f}, {'pass' if g['pass'] else 'fail'}",
           "best A–L vs best reversal: Sharpe gap a year (z)": (
               f"{best_al} vs {best_rv}: {p['sr_gap'] * annualise(1.0, common):+.2f} "
               f"({p['z']:+.1f})")}
    res = {"sharpe": sr, "gate": g, "paired": p | {"al": best_al, "reversal": best_rv}}
    src = CHECK_CORRECTED if CHECK_CORRECTED.exists() else CHECK
    if src.exists():
        chk = json.loads(src.read_text())
        res["checks"] = chk
        res["checks_file"] = src.name
        for label, c in chk.items():
            w = c[g["winner"]]
            out[f"check {label}: winner beats cash; its Sharpe; settings positive"] = (
                f"{'yes' if w['mean'] > 0 else 'no'}; {w['sharpe']:.2f}; "
                f"{sum(v['mean'] > 0 for v in c.values())} of {len(c)}")
    search_chart(sr, g["bar"], out_dir)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "search.json").write_text(json.dumps(res, indent=1))
    return out


def verdict_chart(steps: list[tuple[str, float]], title: str, out_dir: Path) -> None:
    """Where a year's return on capital goes: gross, then each cost, ending at the net."""
    fig, ax = plt.subplots(figsize=(12, 4.4))
    level = 0.0
    for j, (_, v) in enumerate(steps):
        last = j == len(steps) - 1
        bottom = 0.0 if j == 0 or last else level
        height = level if last else v
        color = plots.SERIES[0] if j == 0 else (plots.SERIES[1] if not last else plots.TEXT_2)
        ax.bar(j, 100 * height, bottom=100 * bottom, color=color, width=0.6)
        val = f"{100 * (height if last else v):+.1f}%".replace("-", "−")
        ax.annotate(val, (j, 100 * (bottom + height)),
                    xytext=(0, 4 if height >= 0 else -12), textcoords="offset points",
                    ha="center", fontsize=9, color=plots.TEXT)
        if not last:
            level += v
    ax.axhline(0, color=plots.TEXT, lw=1)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 4, hi + 4)  # room for the value labels
    ax.set_xticks(range(len(steps)), [n for n, _ in steps])
    ax.set_ylabel("A year, % of capital (over cash)")
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
    plots.save(fig, out_dir, "verdict")


def report_verdict(out_dir: Path) -> dict:
    """What to use: the saved results of findings 3-6 side by side (nothing recomputed), and where a
    year's return goes for the book that did best before costs."""
    costs = json.loads((DATA / "costs.json").read_text())
    search = json.loads((DATA / "search.json").read_text())
    ou = json.loads((DATA / "ou.json").read_text())
    best = max(costs["rows"], key=lambda r: r["gross_sharpe"])
    sp = best["split"]
    gross = best["annual"] + sum(sp.values())
    steps = [("before costs", gross), ("charges", -sp["charges"]), ("slippage", -sp["slippage"]),
             ("rolls", -sp["rolls"]), ("cash leg", -sp["cash"]), ("after costs", 0.0)]
    verdict_chart(steps, f"Where the best book's return goes: {best['name']}, ₹1 crore at 20% "
                  "margin", out_dir)
    g = search["gate"]
    out = {"signal (finding 3): rank corr of −s with next 5 days, noise band / 15":
               f"{ou['lake']['noise']['ic']:.4f} / {ou['lake']['15']['ic']:.4f}",
           f"waterfall, {best['name']}: before costs, charges, slippage, rolls, cash leg, after":
               ", ".join(f"{100 * v:+.1f}%" for _, v in steps[:-1])
               + f", {100 * best['annual']:+.1f}%",
           "best Sharpe before / after costs (₹1 crore)":
               f"{best['gross_sharpe']:.2f} / {best['sharpe']:.2f}",
           "after-cost Sharpe of that book at slippage 0 / 0.02% / 0.05%": (
               f"{costs['grids'][best['name']]['slippage 0.00%'][1]:.2f} / "
               f"{costs['grids'][best['name']]['slippage 0.02%'][1]:.2f} / {best['sharpe']:.2f}"),
           "search winner, luck bar, gate": f"{g['winner']}: {g['sharpe']:.2f}, {g['bar']:.2f}, "
                                            f"{'pass' if g['pass'] else 'fail'}"}
    for label, c in search.get("checks", {}).items():
        out[f"{label}: winner Sharpe; settings beating cash"] = (
            f"{c[g['winner']]['sharpe']:.2f}; {sum(v['mean'] > 0 for v in c.values())} of {len(c)}")
    return out


REPORTS = {"universe": report_universe, "pca": report_pca, "ou": report_ou, "book": report_book,
           "costs": report_costs, "search": report_search, "check": lambda _: run_checks(),
           "recheck": lambda _: run_checks(CHECK_CORRECTED),
           "verdict": report_verdict}
