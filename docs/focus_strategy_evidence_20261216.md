# Focus strategy keep/drop evidence

Generated 16-Dec-2026 09:58 PKT from `data/shadow/experimental_signals.db`. Closed shadow trades, 02 Dec to 16 Dec 2026. **Simulated results, not broker fills.**

## How to read this

- **P(≤0)** is the chance the true average $/trade is zero or negative, from 10,000 resamples of *whole days* (days are the unit because trades within a day are correlated).
- **Ex-best day** is net P/L with the single best day removed.
- **Verdict rules:** TOO FEW DATA if under 30 trades or 5 days. DROP if net < 0 and P(≤0) ≥ 0.75. KEEP (WATCH) if net > 0, P(≤0) ≤ 0.25, ex-best-day > 0 and at least half the days are positive, **and** the evidence holds up on independent bets: at least 20 bets, a positive average per bet and a positive one-position-at-a-time replay. Otherwise INCONCLUSIVE.
- **R** is profit as a multiple of each trade's initial risk, so a wide stop does not outweigh a narrow one the way dollars at a fixed lot size do. **R/bet** averages R inside each bet, then across bets; its range resamples whole bets. A strategy is also DROP when it has at least 20 bets, negative R/bet and P(R/bet ≤0) ≥ 0.85, and cannot be KEEP unless R/bet is non-negative with P(R/bet ≤0) ≤ 0.3.
- **Weeks to 60 bets** extrapolates each strategy's own bet rate (at least 7 days of history, at least 5 bets). Around 60 independent bets the 95% range on R per bet narrows to roughly ±0.25R, so only an edge of about +0.25R or more can be told from zero; strategies that need more than a few months are unlikely ever to be validated at their current signal rate.
- **Bets** group same-direction trades opened within 45 minutes of each other: a momentum rule re-signals on every bar of one trend, so one trend is one bet, not many trades. **$/bet** is the average P/L per trade inside a bet, averaged over bets. **1-at-a-time** replays the trades the way the demo follower takes them (skip a signal while a position is open).
- With this many strategies tested, a few will look good by luck. KEEP (WATCH) means "continue collecting data", not "trade it".

## Summary

| Strategy | Verdict | Trades | Days | Net | $/trade | 95% range $/trade | P(≤0) | Win % | Break-even % | Ex-best day | Win days | Max DD | Bets | $/bet | 1-at-a-time | R/trade | R/bet | R/bet 95% range | P(R/bet ≤0) | Weeks to 60 bets |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| M5 Opening Range Breakout | **INCONCLUSIVE** | 57 | 9 | $261 | +4.57 | -4.62 to +12.25 | 0.16 | 56 | 41 | $69 | 44% | -$154 | 15 | -0.01 | 17 / $9 | +0.41 | +0.02 | -0.55 to +0.60 | 0.49 | 6 wk |
| M15 Momentum (optional H1) | **INCONCLUSIVE** | 103 | 10 | $458 | +4.45 | -3.43 to +13.69 | 0.13 | 51 | 38 | $192 | 60% | -$253 | 20 | +1.56 | 21 / $46 | +0.15 | -0.09 | -0.48 to +0.32 | 0.67 | 4 wk |
| M30 Weighted Momentum | **INCONCLUSIVE** | 105 | 12 | $247 | +2.35 | -4.11 to +7.77 | 0.23 | 50 | 43 | $19 | 50% | -$217 | 31 | +0.89 | 25 / $73 | +0.10 | -0.04 | -0.33 to +0.25 | 0.62 | 2 wk |
| M30 Momentum (optional H1) | **INCONCLUSIVE** | 42 | 9 | $66 | +1.58 | -9.26 to +8.48 | 0.40 | 52 | 47 | -$100 | 33% | -$178 | 18 | +0.19 | 15 / -$9 | +0.07 | +0.01 | -0.37 to +0.39 | 0.48 | 5 wk |
| M5 EMA 9/21 Crossover | **INCONCLUSIVE** | 45 | 10 | $64 | +1.43 | -2.67 to +6.74 | 0.25 | 47 | 41 | $21 | 70% | -$56 | 45 | +1.43 | 25 / -$2 | +0.16 | +0.16 | -0.20 to +0.54 | 0.19 | 1 wk |
| M5 EMA/VWAP M1 Pullback (fixed $15/$15) | **INCONCLUSIVE** | 75 | 8 | $73 | +0.98 | -2.17 to +2.91 | 0.24 | 53 | 50 | $28 | 62% | -$151 | 65 | +0.21 | 75 / $73 | +0.07 | +0.01 | -0.22 to +0.26 | 0.45 | reached |
| M1 Trend Pullback (fixed $15/$15) | **INCONCLUSIVE** | 86 | 9 | $58 | +0.67 | -1.66 to +2.54 | 0.31 | 52 | 50 | -$17 | 33% | -$136 | 68 | +0.34 | 86 / $58 | +0.04 | +0.02 | -0.20 to +0.25 | 0.42 | reached |
| M15/M30 Momentum Confluence | **INCONCLUSIVE** | 35 | 6 | -$14 | -0.40 | -4.06 to +3.16 | 0.62 | 40 | 41 | -$44 | 33% | -$125 | 11 | -1.57 | 12 / $37 | -0.17 | -0.22 | -0.64 to +0.21 | 0.84 | 9 wk |
| RSI(14) reversal (M5) | **TOO FEW DATA** | 3 | 2 | $31 | +10.33 | +7.04 to +16.91 | 0.00 | 100 | n/a | $14 | 100% | $0 | 2 | +11.97 | 2 / $27 | +1.21 | +1.31 | +1.02 to +1.59 | 0.00 | n/a |
| M5 EMA 9/21 Breakout ($5 TP) | **TOO FEW DATA** | 1 | 1 | $5 | +5.00 | +5.00 to +5.00 | 0.00 | 100 | n/a | $0 | 100% | $0 | 1 | +5.00 | 1 / $5 | +0.42 | +0.42 | +0.42 to +0.42 | 0.00 | n/a |
| M5 Breakout Retest Continuation | **TOO FEW DATA** | 15 | 5 | $40 | +2.68 | -7.19 to +14.29 | 0.32 | 47 | 36 | -$35 | 20% | -$57 | 8 | +0.56 | 10 / $27 | +0.18 | +0.02 | -0.70 to +0.90 | 0.47 | 13 wk |
| ICT Liquidity Sweep / Structure Shift | **TOO FEW DATA** | 23 | 9 | $46 | +2.02 | -8.36 to +9.31 | 0.34 | 43 | 39 | -$3 | 44% | -$63 | 22 | -0.09 | 18 / -$58 | -0.07 | -0.14 | -0.58 to +0.33 | 0.72 | 3 wk |
| m30 engulfing Fibonacci | **TOO FEW DATA** | 6 | 5 | $3 | +0.54 | -1.12 to +1.69 | 0.20 | 50 | 32 | $1 | 60% | -$3 | 6 | +0.54 | 6 / $3 | -0.11 | -0.11 | -0.48 to +0.11 | 0.67 | 18 wk |
| m15 engulfing Fibonacci | **TOO FEW DATA** | 10 | 6 | -$4 | -0.38 | -3.58 to +1.13 | 0.65 | 50 | 61 | -$7 | 67% | -$10 | 10 | -0.38 | 10 / -$4 | +0.04 | +0.04 | -0.23 to +0.25 | 0.35 | 10 wk |
| M5 EMA 9/21 Retest ($5 TP) | **TOO FEW DATA** | 14 | 4 | -$12 | -0.88 | -6.87 to +3.25 | 0.73 | 50 | 57 | -$32 | 25% | -$32 | 13 | -1.33 | 14 / -$12 | -0.29 | -0.34 | -0.68 to +0.03 | 0.96 | 4 wk |
| ICT High-Volume Breakout Retest | **TOO FEW DATA** | 6 | 5 | -$23 | -3.89 | -14.68 to +22.29 | 0.74 | 17 | 23 | -$69 | 20% | -$43 | 6 | -3.89 | 6 / -$23 | -0.64 | -0.64 | -1.00 to +0.08 | 0.94 | 18 wk |
| M15 Weighted Momentum | **DROP** | 248 | 12 | $247 | +1.00 | -3.14 to +4.44 | 0.30 | 43 | 40 | $22 | 58% | -$514 | 35 | -2.74 | 40 / $27 | -0.02 | -0.27 | -0.53 to -0.01 | 0.98 | 1 wk |
| M5 Weighted Momentum | **DROP** | 691 | 12 | -$305 | -0.44 | -1.75 to +0.97 | 0.74 | 58 | 61 | -$630 | 42% | -$846 | 51 | -2.50 | 263 / -$174 | +0.01 | -0.31 | -0.46 to -0.17 | 1.00 | 0 wk |
| M1 Trend Pullback (original exits) | **DROP** | 87 | 9 | -$45 | -0.52 | -1.62 to +0.41 | 0.84 | 53 | 59 | -$57 | 33% | -$83 | 69 | -0.62 | 87 / -$45 | -0.08 | -0.10 | -0.26 to +0.07 | 0.87 | reached |
| m1 micro momentum | **DROP** | 60 | 10 | -$36 | -0.60 | -0.88 to -0.33 | 1.00 | 22 | 42 | -$37 | 10% | -$37 | 31 | -0.86 | 59 / -$37 | -0.52 | -0.67 | -0.88 to -0.43 | 1.00 | 2 wk |
| M5 EMA/VWAP M1 Pullback (original exits) | **DROP** | 76 | 8 | -$111 | -1.46 | -2.42 to -0.38 | 1.00 | 42 | 61 | -$120 | 25% | -$124 | 66 | -1.43 | 76 / -$111 | -0.23 | -0.23 | -0.38 to -0.07 | 1.00 | reached |

**No closed trades recorded:** M15 Momentum, bar-confirmed (challenger), M15 Momentum, bar-confirmed + session (challenger), M30 Momentum, 0.75R target (challenger), M30 Momentum, 1R trailing stop (challenger), M5 Opening Range Breakout, real London/NY opens (challenger), EMA 9/15 Base Breakout.

## Direction split (net P/L)

| Strategy | BUY | SELL | Best day | Worst day |
|---|---:|---:|---:|---:|
| M5 Opening Range Breakout | $320 | -$60 | $192 | -$64 |
| M15 Momentum (optional H1) | $105 | $353 | $266 | -$150 |
| M30 Weighted Momentum | $295 | -$48 | $228 | -$130 |
| M30 Momentum (optional H1) | $182 | -$115 | $167 | -$48 |
| M5 EMA 9/21 Crossover | $76 | -$11 | $44 | -$56 |
| M5 EMA/VWAP M1 Pullback (fixed $15/$15) | -$61 | $134 | $45 | -$75 |
| M1 Trend Pullback (fixed $15/$15) | -$31 | $89 | $75 | -$30 |
| M15/M30 Momentum Confluence | -$15 | $1 | $30 | -$29 |
| RSI(14) reversal (M5) | $17 | $14 | $17 | $14 |
| M5 EMA 9/21 Breakout ($5 TP) | $5 | $0 | $5 | $5 |
| M5 Breakout Retest Continuation | $84 | -$44 | $75 | -$13 |
| ICT Liquidity Sweep / Structure Shift | $64 | -$17 | $49 | -$41 |
| m30 engulfing Fibonacci | -$1 | $4 | $2 | -$3 |
| m15 engulfing Fibonacci | -$5 | $1 | $3 | -$10 |
| M5 EMA 9/21 Retest ($5 TP) | -$23 | $11 | $20 | -$15 |
| ICT High-Volume Breakout Retest | -$24 | $1 | $46 | -$30 |
| M15 Weighted Momentum | -$47 | $294 | $225 | -$212 |
| M5 Weighted Momentum | -$119 | -$185 | $325 | -$312 |
| M1 Trend Pullback (original exits) | $21 | -$66 | $12 | -$41 |
| m1 micro momentum | -$18 | -$18 | $1 | -$8 |
| M5 EMA/VWAP M1 Pullback (original exits) | -$41 | -$70 | $9 | -$37 |
