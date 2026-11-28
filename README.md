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
- [ ] Rolling PCA: how many shared moves to keep, and what is left of each stock
- [ ] Mean-reversion fits and s-scores, tested on data with a known answer
- [ ] The trading rules against a simple residual-reversal baseline, before costs
- [ ] Futures costs, rolls, margin and the capital whole lots need
- [ ] A small settings search, the deflated Sharpe check and two once-only checks on later years
- [ ] What to use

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

## Quick start

```bash
uv sync
PSA_LAKE_DIR=/path/to/lake uv run psa report universe   # topics: universe
uv run python scripts/build_site.py                    # site/index.html from docs/data
uv run pytest
```

The findings need a local NSE bhavcopy archive with `panel.parquet` (`PSA_LAKE_DIR`); it is not committed,
and nothing after 26 Nov 2025 is read from it. Tests run on hand-made cases.

## Design

- `src/psa/data.py`: the lake reader, filtered at read time to 26 Nov 2025.
- `src/psa/universe.py`: the F&O list each day, stock returns, near-month futures returns, the modelled
  futures leg.
- `src/psa/reports.py`, `plots.py`, `site.py`: report numbers and charts, chart style, the lab page.
- Conventions: settings are chosen on 2014-2019 (2013 only as lookback) and checked once on 2020-2022 and
  2023 – Nov 2025; annual figures by calendar time.
- Data: NSE daily bhavcopy archive (stocks and stock futures), local only.
- Charts: every chart is a PNG plus an animated GIF made by `psa report`.

Research only, not investment advice. MIT licence.
