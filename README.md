# PCA Statistical Arbitrage

[![CI](https://github.com/Dhirajdas18/pca-stat-arb/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhirajdas18/pca-stat-arb/actions/workflows/ci.yml)
[![Dashboard](https://github.com/Dhirajdas18/pca-stat-arb/actions/workflows/pages.yml/badge.svg)](https://dhirajdas18.github.io/pca-stat-arb/)

Statistical arbitrage on NSE F&O stocks, the Avellaneda–Lee way: strip the moves a stock shares with the
market and sectors (PCA), model what is left as a mean-reverting process, and trade it back to normal with a
market-neutral futures book, after futures costs (local bhavcopy archive, 2013 – Nov 2025; only derived
results are committed).

**Live stat-arb lab: [dhirajdas18.github.io/pca-stat-arb](https://dhirajdas18.github.io/pca-stat-arb/)**, see
what the strategy can trade and how each piece is built.

## Features

- [x] The F&O list each day and futures returns checked against the stock
- [x] Rolling PCA: how many shared moves to keep, and what is left of each stock
- [x] Mean-reversion fits and s-scores, tested on data with a known answer
- [x] The trading rules against a simple residual-reversal baseline, before costs
- [x] Futures costs, rolls, margin and the capital whole lots need
- [x] A small settings search, the deflated Sharpe check and two once-only checks on later years
- [x] What to use: PCA as a view of market exposure, not a futures stat-arb book at retail costs

## Findings

### 1. 171 stocks a day can be traded, and their futures track the stock at 0.989

<a href="docs/img/universe.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/universe.png"><img src="docs/img/universe.gif" alt="Number of stocks with a near-month future each day, 2014-2019, between 132 and 213" width="720"></picture></a>

A long–short book has to short stocks overnight, which in India means stock futures, so the strategy can only
hold stocks with a near-month future on that day. Their real futures returns (near-month settle to settle, on
the split-adjusted scale) are compared with the stock's own return on every day without a roll to the next
contract or a split or bonus, 2014-2019. From here on a futures position is modelled as the stock's return
minus a cash rate of 6.5% a year.

- **The list moves.** 171 stocks on a typical day, between 132 and 213; 41 names joined in 2017 alone and 11
  left in 2019, so the book's universe is set each day, never from today's list.
- **Futures move with the stock.** Correlation of daily returns 0.9889 over 242,307 stock-days; the daily
  gap has a standard deviation of 0.351% against the stock's own 2.35%.
- **The cash-rate shortcut overstates a single leg's carry.** Real futures earned 4.05% a year less than the
  stock, the shortcut takes 6.50% off. In a book with as much long as short, the cash term cancels.
- **4.9% of stock-days are left out of the comparison** (contract rolls, splits and bonuses).

### 2. One shared move is the market; 15 remove more than the noise band's 4, out of sample

<a href="docs/img/pca.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/pca.png"><img src="docs/img/pca.gif" alt="Variance left in each stock after removing 0, 1, the noise band's count, 5 and 15 shared moves, and the noise band's count each month-end, 3 to 5" width="720"></picture></a>

At each of 71 month-ends from Jan 2014 to Nov 2019, a correlation PCA runs on the last 252 daily returns of the
stocks on that day's F&O list (171 on a typical month-end; stocks missing more than 5% of the window left out).
Each shared move becomes a portfolio (loading ÷ the stock's volatility, as Avellaneda–Lee), and each stock's
betas on those portfolios are fitted on the same window. Over the next 21 trading days, out of sample, the
stock's return minus its fitted part is what is left. The noise band (Marchenko–Pastur) keeps only moves
stronger than random data of that size would show.

- **The first shared move is the market.** It explains 28.7% of all variance and its portfolio correlates
  0.997 with the equal-weight basket. Removing it alone cuts the average pairwise correlation from 0.260 to
  about zero and leaves 72.6% of each stock's variance.
- **The noise band keeps 3 to 5 moves** (4 on a typical month-end), leaving 67.3% of the variance.
- **More moves keep removing real shared movement.** 5 moves leave 65.9%, the 15 Avellaneda–Lee used leave
  59.1%, out of sample, so the moves below the noise band are not all noise. Which count trades better is
  left to the settings search (finding 6).

### 3. The s-score points the right way, by about 0.1% in 5 days; 60 days can't tell fast from slow reversion

<a href="docs/img/ou.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/ou.png"><img src="docs/img/ou.gif" alt="Next five days of residual return by today's s-score bucket: about +0.10 to +0.14% below −1.25 and −0.07 to −0.13% above 1.25" width="720"></picture></a>

Every trading day 2014-2019, for each stock on the F&O list: PCA on the last 252 days (re-estimated daily, as
Avellaneda–Lee), the stock's betas on the factor portfolios over the last 60 days, and the running sum of what
is left (the cumulative residual). That sum is fitted as a spring pulling back to its average (an AR(1) read as
an Ornstein–Uhlenbeck process): its speed, its average and how far it usually strays. The s-score is how far it
is stretched today, with the average centred across stocks. Avellaneda–Lee keep only stocks whose spring is
fast (half-life under about 21 days). The check: what each stock's residual did over the next 5 days. A
separate test fits the same model to 500 made-up 60-day paths whose speed is known.

- **60 days can't measure the speed.** A true half-life of 20 days is estimated at 6.8 days (10%-90%: 2.8-16.6);
  a random walk, which never comes back, is estimated at 9.3 days and passes the speed filter 72% of the time.
- **And the filter keeps almost everything.** 99% of 253,500 stock-days pass, median half-life 4.8-5.0 days.
- **The s-score still points the right way.** Rank correlation of −s with the next 5 days' residual: 0.0172
  (t 2.8) with the noise-band factors, 0.0203 (t 3.8) with 15.
- **But the move is small.** Over the next 5 days, stocks below −1.25 gained +0.10% (noise band) and +0.14% (15
  factors); those above 1.25 lost 0.07% and 0.13%. That is before any trading cost.

### 4. Before costs Avellaneda–Lee earns a Sharpe of about 1.2, no better than a one-line baseline, and trades a third of the book a day

<a href="docs/img/book.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/book.png"><img src="docs/img/book.gif" alt="Cumulative return per rupee of gross position of four factor-hedged books before costs, 2014-2019: residual reversal with the noise-band count highest, then Avellaneda-Lee with the noise band and with 15 factors, residual reversal with 15 lowest" width="720"></picture></a>

Two rules run as daily books on 2014-2019, each with the noise band's count of shared moves and with 15. Avellaneda–Lee:
open a long when the s-score falls below −1.25 and close it above −0.5; open a short above +1.25 and close it
below +0.75; close anything no longer scored. The baseline: every 5 trading days, buy the 10% of stocks whose
leftover moved down most over the last 5 days and short the 10% that moved up most. Each stock position is
hedged with its factor betas, so the book holds only the leftover. Decisions use day t's close, returns run
from day t+1, and are measured per rupee of total position (longs plus shorts), before any costs.

- **Avellaneda–Lee: Sharpe 1.16 and 1.20.** 5.12% and 4.24% a year per rupee of gross, worst fall 7.6% and
  4.4%, about 32 longs and 28 shorts on a typical day.
- **The baseline does as well.** Residual reversal with the noise band: Sharpe 1.22, 7.43% a year; with 15
  factors 0.69. Paired against it, Avellaneda–Lee's Sharpe is 0.07 lower (z −0.2) and 0.51 higher (z +1.1):
  no clear edge for the extra machinery.
- **The books are market-neutral.** Beta to the F&O basket between 0.003 and 0.031.
- **They trade a lot.** Buys plus sells come to 28% to 43% of the gross book a day; costs come next.
- **The speed filter is left out.** It keeps 99% of stock-days anyway (finding 3).

### 5. After futures costs the best book barely breaks even: costs take 31-43% of capital a year

<a href="docs/img/costs.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/costs.png"><img src="docs/img/costs.gif" alt="Sharpe ratio of four books before costs (0.69 to 1.22) and after futures costs at ₹1 crore and 20% margin (−1.34 to +0.04)" width="720"></picture></a>

The four books of finding 4 traded with stock futures: Zerodha's futures charges as listed on 28 Nov 2026
(brokerage 0.03% up to ₹20 an order, stamp duty 0.002% on buys, plus exchange, SEBI and GST charges) with
STT on sells at the rate of each date (0.01% before April 2023, then 0.0125%, 0.02% from October 2024 and 0.05%
from April 2026), 0.05% slippage each way, and every position moved to the next month's contract on each of the
86 expiry days. Capital is posted as margin at 20% (₹1 crore of capital holds ₹5 crore of positions); returns
are over the cash rate, with the futures cash leg on any net long or short. Whole lots are tried with an
assumed ₹7.5 lakh per lot (SEBI's 2015 band of ₹5-10 lakh, which could only be confirmed for index contracts).

- **Only one book stays above cash, barely.** At ₹1 crore and 20% margin: residual reversal with the noise band
  +1.2% a year (Sharpe 0.04); Avellaneda–Lee with the noise band −5.8% (−0.26); with 15 factors −19.0% (−1.08)
  and residual reversal −28.1% (−1.34).
- **Slippage is the biggest cost.** For Avellaneda–Lee with the noise band: charges 7.6%, slippage 17.3%, rolls
  6.5% of capital a year (31.4% in all; 36.0% to 42.8% for the other books).
- **More capital or less leverage changes little.** Its Sharpe runs from −0.34 (₹50 lakh) to −0.11 (₹5 crore),
  and −0.23 to −0.31 at 15% and 30% margin.
- **Lower slippage is what matters.** At 0.02% slippage a side: Sharpe 0.35 (Avellaneda–Lee) and 0.59 (residual
  reversal) with the noise band; with none, 0.76 and 0.95.
- **Whole lots can't hold the hedges.** At ₹1 crore, 65% of Avellaneda–Lee's position-days are smaller than
  half a lot and drop out; at ₹5 crore still 47%.

### 6. 24 settings, weekly rebalancing included: the best clears cash but not the luck bar, then fades

<a href="docs/img/search.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/search.png"><img src="docs/img/search.gif" alt="Sharpe after futures costs of 24 settings on 2014-2019, best 0.23, against a luck bar of 1.17" width="720"></picture></a>

Since costs sank most books, the search adds the obvious fix, trading less. 24 settings on 2014-2019:
Avellaneda–Lee and residual reversal, with the noise band's shared moves or 15, a PCA window of 252 or 504
days (the 504-day settings start about a year later, once enough history exists), rebalanced every day or only
every 5 trading days (positions and hedges held in between), plus Avellaneda–Lee with wider bands (open at |s|
above 2, close at 0). All after finding 5's costs at ₹1 crore and 20% margin. The best is then held to the gate
from the deflated-Sharpe work: its Sharpe must clear its own standard error × Φ⁻¹(0.95^(1/24)). The winner and
the pass rule were [written down and pushed](runs/preregistration.md) before the later windows were read once.

- **3 of 24 settings beat cash on 2014-2019.** The best weekly setting reached a Sharpe of 0.23, the best daily
  one 0.04 (not tested for significance).
- **The winner fails the gate.** Residual reversal, noise band, 252 days, weekly: Sharpe 0.23 against a luck bar
  of 1.17. By the rule fixed in advance the strategy fails, whatever the later windows show.
- **The later windows split.** The winner beat cash in 2020-2022 (Sharpe 0.20; 6 of 24 settings above cash)
  and lost in 2023 – Nov 2025 (−1.59; 0 of 24). These come from `runs/check_corrected.json`: the first, once-only
  run (`runs/check.json`, −0.16 and −2.04) used cost code that charged today's 0.05% STT on every date and
  counted expiry-day orders twice, so after the review fixed both, the windows were recomputed once with the
  owner's approval, winner and rule unchanged (see the [addendum](runs/preregistration.md)). 2023-2025 had also
  been viewed in earlier work for other questions.
- **Avellaneda–Lee didn't beat the baseline.** Its best setting (15 factors, weekly) against the best reversal:
  Sharpe 0.41 lower (z −0.9).

### 7. What to use: the PCA residual is real but small; at retail futures costs it does not clear the luck bar

<a href="docs/img/verdict.png"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/img/verdict.png"><img src="docs/img/verdict.gif" alt="A year on ₹1 crore at 20% margin for residual reversal with the noise band: +37.2% before costs, −7.0% charges, −22.8% slippage, −6.3% rolls, +1.2% after costs" width="720"></picture></a>

`psa report verdict` puts the saved results of findings 3-6 side by side (nothing recomputed) and splits a
year's return on capital for the book that did best before costs.

- **The signal is real but small.** −s predicts the next 5 days' residual at a rank correlation of 0.0172
  (noise band) and 0.0203 (15 factors).
- **Costs take almost all of it.** The best book makes +37.2% a year on ₹1 crore at 20% margin before costs;
  charges take 7.0%, slippage 22.8% and rolls 6.3%, leaving +1.2% over cash.
- **It lives or dies on slippage.** Its after-cost Sharpe is 0.95 with no slippage, 0.59 at 0.02% and 0.04 at
  0.05% a side.
- **It fails the pre-registered test.** The winner of 24 settings: Sharpe 0.23 against a luck bar of 1.17;
  later 0.20 in 2020-2022 and −1.59 in 2023 – Nov 2025.

| Situation | Do | Don't |
|---|---|---|
| Seeing how much of a book is just the market | Use the rolling PCA: the first shared move tracks the equal-weight basket at 0.997 (finding 2) | Count stock names as diversification |
| Choosing how many shared moves | Take the noise band (3-5) as a floor; 15 still removed more variance out of sample (finding 2) | Trust the band as the true count |
| Mean-reversion speed from 60 days | Treat it as unknown (a random walk passes the speed filter 72% of the time, finding 3) | Filter stocks on it |
| PCA stat arb with stock futures at retail costs | Don't trade it: the best of 24 settings earns a Sharpe of 0.23, far below the luck bar (findings 5-6) | Add capital or leverage hoping costs shrink (finding 5) |
| Wanting to try it anyway | Paper-trade with real fills to measure slippage; it needs well under 0.05% a side | Judge it on a before-cost Sharpe of 1.2 (finding 4) |

## Quick start

```bash
uv sync
PSA_LAKE_DIR=/path/to/lake uv run psa report universe   # topics: universe, pca, ou, book, costs, search, verdict
uv run python scripts/build_site.py                    # site/index.html from docs/data
uv run pytest
```

The findings need a local NSE bhavcopy archive with `panel.parquet` (`PSA_LAKE_DIR`); it is not committed,
and nothing after 26 Nov 2025 is read from it. Tests run on hand-made cases.

## Design

- `src/psa/data.py`: the lake reader, filtered at read time to 26 Nov 2025.
- `src/psa/universe.py`: the F&O list each day, stock returns, near-month futures returns, the modelled
  futures leg.
- `src/psa/pca.py`: correlation PCA, noise-band count, eigenportfolios, betas and residuals.
- `src/psa/ou.py`, `signals.py`: the AR(1)/OU fit, the s-score, and the daily scores with a
  five-day forward check.
- `src/psa/book.py`: the Avellaneda–Lee and residual-reversal books, factor-hedged, before costs.
- `src/psa/costs.py`: Zerodha futures charges, slippage, rolls and the cash leg on margin capital.
- `src/psa/reports.py`, `plots.py`, `site.py`: report numbers and charts, chart style, the lab page.
- Conventions: settings are chosen on 2014-2019 (2013 only as lookback) and checked once on 2020-2022 and
  2023 – Nov 2025 (`runs/check.json`; recomputed once after a cost fix into `runs/check_corrected.json`;
  `psa report check` and `recheck` refuse to run again); annual figures by calendar time.
- Data: NSE daily bhavcopy archive (stocks and stock futures), local only.
- Charts: every chart is a PNG plus an animated GIF made by `psa report`.

Research only, not investment advice. MIT licence.
