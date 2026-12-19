# Focus strategy keep/drop evidence

Generated 15-Dec-2026 23:45 PKT from `data/shadow/experimental_signals.db`. Closed shadow trades, 02 Dec to 15 Dec 2026. **Simulated results, not broker fills.**

## How to read this

- **P(≤0)** is the chance the true average $/trade is zero or negative, from 10,000 resamples of *whole days* (days are the unit because trades within a day are correlated).
- **Ex-best day** is net P/L with the single best day removed.
- **Verdict rules:** TOO FEW DATA if under 30 trades or 5 days. DROP if net < 0 and P(≤0) ≥ 0.75. KEEP (WATCH) if net > 0, P(≤0) ≤ 0.25, ex-best-day > 0 and at least half the days are positive, **and** the evidence holds up on independent bets: at least 20 bets, a positive average per bet and a positive one-position-at-a-time replay. Otherwise INCONCLUSIVE.
- **Bets** group same-direction trades opened within 45 minutes of each other: a momentum rule re-signals on every bar of one trend, so one trend is one bet, not many trades. **$/bet** is the average P/L per trade inside a bet, averaged over bets. **1-at-a-time** replays the trades the way the demo follower takes them (skip a signal while a position is open).
- With this many strategies tested, a few will look good by luck. KEEP (WATCH) means "continue collecting data", not "trade it".

## Summary

| Strategy | Verdict | Trades | Days | Net | $/trade | 95% range $/trade | P(≤0) | Win % | Break-even % | Ex-best day | Win days | Max DD | Bets | $/bet | 1-at-a-time | R/trade | R/bet | R/bet 95% range | P(R/bet ≤0) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| M15 Momentum (optional H1) | **INCONCLUSIVE** | 98 | 9 | $531 | +5.42 | -2.51 to +15.69 | 0.09 | 54 | 38 | $265 | 67% | -$253 | 19 | +2.41 | 20 / $66 | +0.20 | -0.05 | -0.45 to +0.38 | 0.61 |
| M5 Opening Range Breakout | **INCONCLUSIVE** | 57 | 9 | $261 | +4.57 | -4.93 to +12.28 | 0.17 | 56 | 41 | $69 | 44% | -$154 | 15 | -0.01 | 17 / $9 | +0.41 | +0.02 | -0.55 to +0.61 | 0.49 |
| M30 Weighted Momentum | **INCONCLUSIVE** | 102 | 11 | $290 | +2.85 | -3.55 to +8.50 | 0.19 | 52 | 43 | $62 | 55% | -$204 | 30 | +1.40 | 24 / $89 | +0.12 | -0.03 | -0.32 to +0.27 | 0.58 |
| M30 Momentum (optional H1) | **INCONCLUSIVE** | 42 | 9 | $66 | +1.58 | -9.34 to +8.56 | 0.40 | 52 | 47 | -$100 | 33% | -$178 | 18 | +0.19 | 15 / -$9 | +0.07 | +0.01 | -0.36 to +0.40 | 0.49 |
| M5 EMA 9/21 Crossover | **INCONCLUSIVE** | 45 | 10 | $64 | +1.43 | -2.48 to +6.63 | 0.24 | 47 | 41 | $21 | 70% | -$56 | 45 | +1.43 | 25 / -$2 | +0.16 | +0.16 | -0.21 to +0.54 | 0.20 |
| M1 Trend Pullback (fixed $15/$15) | **INCONCLUSIVE** | 83 | 8 | $73 | +0.88 | -1.43 to +2.82 | 0.25 | 53 | 50 | -$2 | 38% | -$136 | 65 | +0.59 | 83 / $73 | +0.06 | +0.04 | -0.19 to +0.27 | 0.37 |
| M5 EMA/VWAP M1 Pullback (fixed $15/$15) | **INCONCLUSIVE** | 72 | 7 | $58 | +0.81 | -2.53 to +2.74 | 0.28 | 53 | 50 | $14 | 57% | -$151 | 62 | -0.03 | 72 / $58 | +0.05 | -0.00 | -0.25 to +0.25 | 0.52 |
| M15/M30 Momentum Confluence | **INCONCLUSIVE** | 35 | 6 | -$14 | -0.40 | -4.06 to +3.16 | 0.62 | 40 | 41 | -$44 | 33% | -$125 | 11 | -1.57 | 12 / $37 | -0.17 | -0.22 | -0.65 to +0.20 | 0.84 |
| RSI(14) reversal (M5) | **TOO FEW DATA** | 1 | 1 | $17 | +16.91 | +16.91 to +16.91 | 0.00 | 100 | n/a | $0 | 100% | $0 | 1 | +16.91 | 1 / $17 | +1.59 | +1.59 | +1.59 to +1.59 | 0.00 |
| M5 EMA 9/21 Breakout ($5 TP) | **TOO FEW DATA** | 1 | 1 | $5 | +5.00 | +5.00 to +5.00 | 0.00 | 100 | n/a | $0 | 100% | $0 | 1 | +5.00 | 1 / $5 | +0.42 | +0.42 | +0.42 to +0.42 | 0.00 |
| M5 Breakout Retest Continuation | **TOO FEW DATA** | 15 | 5 | $40 | +2.68 | -7.19 to +14.29 | 0.32 | 47 | 36 | -$35 | 20% | -$57 | 8 | +0.56 | 10 / $27 | +0.18 | +0.02 | -0.70 to +0.90 | 0.47 |
| ICT Liquidity Sweep / Structure Shift | **TOO FEW DATA** | 23 | 9 | $46 | +2.02 | -8.50 to +9.35 | 0.34 | 43 | 39 | -$3 | 44% | -$63 | 22 | -0.09 | 18 / -$58 | -0.07 | -0.14 | -0.58 to +0.32 | 0.73 |
| m30 engulfing Fibonacci | **TOO FEW DATA** | 6 | 5 | $3 | +0.54 | -1.12 to +1.69 | 0.20 | 50 | 32 | $1 | 60% | -$3 | 6 | +0.54 | 6 / $3 | -0.11 | -0.11 | -0.48 to +0.11 | 0.66 |
| M5 EMA 9/21 Retest ($5 TP) | **TOO FEW DATA** | 13 | 3 | $3 | +0.24 | -2.00 to +5.00 | 0.30 | 54 | 52 | -$17 | 33% | -$22 | 12 | -0.16 | 13 / $3 | -0.23 | -0.29 | -0.66 to +0.10 | 0.93 |
| m15 engulfing Fibonacci | **TOO FEW DATA** | 10 | 6 | -$4 | -0.38 | -3.63 to +1.12 | 0.64 | 50 | 61 | -$7 | 67% | -$10 | 10 | -0.38 | 10 / -$4 | +0.04 | +0.04 | -0.24 to +0.24 | 0.35 |
| ICT High-Volume Breakout Retest | **TOO FEW DATA** | 6 | 5 | -$23 | -3.89 | -14.68 to +22.29 | 0.74 | 17 | 23 | -$69 | 20% | -$43 | 6 | -3.89 | 6 / -$23 | -0.64 | -0.64 | -1.00 to +0.08 | 0.94 |
| M15 Weighted Momentum | **DROP** | 242 | 11 | $322 | +1.33 | -2.87 to +4.93 | 0.24 | 44 | 40 | $96 | 64% | -$514 | 34 | -1.95 | 39 / $47 | -0.01 | -0.22 | -0.50 to +0.07 | 0.94 |
| M5 Weighted Momentum | **DROP** | 683 | 11 | -$320 | -0.47 | -1.83 to +0.95 | 0.75 | 57 | 61 | -$645 | 36% | -$846 | 51 | -2.51 | 261 / -$180 | +0.01 | -0.32 | -0.47 to -0.17 | 1.00 |
| M1 Trend Pullback (original exits) | **DROP** | 84 | 8 | -$43 | -0.51 | -1.66 to +0.46 | 0.83 | 52 | 58 | -$56 | 38% | -$83 | 66 | -0.62 | 84 / -$43 | -0.08 | -0.10 | -0.27 to +0.07 | 0.86 |
| m1 micro momentum | **DROP** | 60 | 10 | -$36 | -0.60 | -0.88 to -0.33 | 1.00 | 22 | 42 | -$37 | 10% | -$37 | 31 | -0.86 | 59 / -$37 | -0.52 | -0.67 | -0.89 to -0.43 | 1.00 |
| M5 EMA/VWAP M1 Pullback (original exits) | **DROP** | 73 | 7 | -$106 | -1.45 | -2.50 to -0.34 | 0.99 | 42 | 61 | -$115 | 29% | -$124 | 63 | -1.43 | 73 / -$106 | -0.23 | -0.23 | -0.39 to -0.06 | 1.00 |

**No closed trades recorded:** M15 Momentum, bar-confirmed (challenger), M15 Momentum, bar-confirmed + session (challenger), M30 Momentum, 0.75R target (challenger), M30 Momentum, 1R trailing stop (challenger), M5 Opening Range Breakout, real London/NY opens (challenger), EMA 9/15 Base Breakout.

## Direction split (net P/L)

| Strategy | BUY | SELL | Best day | Worst day |
|---|---:|---:|---:|---:|
| M15 Momentum (optional H1) | $178 | $353 | $266 | -$150 |
| M5 Opening Range Breakout | $320 | -$60 | $192 | -$64 |
| M30 Weighted Momentum | $339 | -$48 | $228 | -$130 |
| M30 Momentum (optional H1) | $182 | -$115 | $167 | -$48 |
| M5 EMA 9/21 Crossover | $76 | -$11 | $44 | -$56 |
| M1 Trend Pullback (fixed $15/$15) | -$1 | $74 | $75 | -$30 |
| M5 EMA/VWAP M1 Pullback (fixed $15/$15) | -$46 | $104 | $45 | -$75 |
| M15/M30 Momentum Confluence | -$15 | $1 | $30 | -$29 |
| RSI(14) reversal (M5) | $17 | $0 | $17 | $17 |
| M5 EMA 9/21 Breakout ($5 TP) | $5 | $0 | $5 | $5 |
| M5 Breakout Retest Continuation | $84 | -$44 | $75 | -$13 |
| ICT Liquidity Sweep / Structure Shift | $64 | -$17 | $49 | -$41 |
| m30 engulfing Fibonacci | -$1 | $4 | $2 | -$3 |
| M5 EMA 9/21 Retest ($5 TP) | -$8 | $11 | $20 | -$9 |
| m15 engulfing Fibonacci | -$5 | $1 | $3 | -$10 |
| ICT High-Volume Breakout Retest | -$24 | $1 | $46 | -$30 |
| M15 Weighted Momentum | $27 | $294 | $225 | -$212 |
| M5 Weighted Momentum | -$134 | -$185 | $325 | -$312 |
| M1 Trend Pullback (original exits) | $20 | -$64 | $12 | -$41 |
| m1 micro momentum | -$18 | -$18 | $1 | -$8 |
| M5 EMA/VWAP M1 Pullback (original exits) | -$41 | -$65 | $9 | -$37 |
