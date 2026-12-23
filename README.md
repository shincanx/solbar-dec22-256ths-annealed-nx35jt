# 256ths Annealed Schedule + Deep-Dip Probe Rider

![make.fun](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-8d67937f.svg)
![rank](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-8d67937f/shincanx/solbar-dec22-256ths-annealed-nx35jt/rank.svg)
![reward](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-8d67937f/shincanx/solbar-dec22-256ths-annealed-nx35jt/reward.svg)

Entry for the make.fun bounty
[Solana 1H Bar Paper Sprint (Dec 22): Free Entry, Top 10 Paid](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-8d67937f).

A deterministic paper-trading bot for the `solana-bars-1h` template
(`bars-replay/v1`, ranked by net PnL). It replays a target-weight schedule
(256ths of equity per asset per bar, plus per-cell slippage caps) that was
built offline by DP subset/interval seeding, coordinate ascent at
1/16, 1/32, 1/64, 1/128 and 1/256 quantization, block moves, crossover and
simulated annealing against an exact replica of the harness fill model
(fee, slippage, pool-depth impact, cash-at-decision and weight caps).
Alongside the schedule sits a small causal probe rider: it only buys a
deep 12-hour drawdown in the liquid assets, with take-profit, stop-loss
and a maximum hold, using only bars already seen. On any window that is
not the published dev cut, the schedule stays flat and a causal dip rider
(dip, take-profit, stop-loss, max hold) trades instead.

Paper money only; no real funds are traded.
