# Pre-registration: settings search and later checks (finding 6)

Written 28 Nov 2026, after the 2014-2019 search and before any lake row after 31 Dec 2019 was read for it.
The two later windows are read once, by `psa report check`, into `runs/check.json`.

## The search (2014-2019, after costs)
24 settings: Avellaneda–Lee (1.25 / −0.5 / 0.75) and residual reversal × shared moves (noise band, 15) × PCA
window (252, 504 days) × rebalancing every 1 or 5 trading days; plus Avellaneda–Lee with wide bands (2.0 / 0 /
0) × the same 8. Futures costs at ₹1 crore, 20% margin, 0.05% slippage, monthly rolls (finding 5).

## Result
- Winner: **residual reversal, k=noise, 252d, every 5**, annual Sharpe after costs −0.15.
- Gate (Sharpe above its standard error × Φ⁻¹(0.95^(1/24))): luck bar 1.17, **fail**.
- 0 of 24 settings positive after costs.

## Success rule, fixed now (chosen by the owner before the search)
The winner passes the gate on 2014-2019 **and** earns more than cash after costs (mean daily excess return
above 0) in each window: 2020-01-01 – 2022-12-31 and 2023-01-01 – 2025-11-26. The gate already failed, so the
strategy fails this rule whatever the windows show. Reported anyway: the winner's Sharpe in each window and how
many of the 24 settings beat cash there. 2023-2025 was viewed in earlier work for other questions (caveat).

## Addendum, 28 Nov 2026 (after the final review)
The final review found two cost bugs in the code used for `runs/check.json`: today's 0.05% futures STT was
charged on every date (the rate was 0.01% until March 2023), and orders on expiry days were counted twice.
Both are fixed. On 2014-2019 the winner is unchanged (residual reversal, noise band, 252 days, weekly), now at
a Sharpe of 0.23 against a luck bar of 1.17, so it still fails the gate and the success rule above. With the
owner's approval the two later windows are recomputed once with the corrected cost code into
`runs/check_corrected.json`; `runs/check.json` is kept as it was. Nothing about the winner or the rule changes.
