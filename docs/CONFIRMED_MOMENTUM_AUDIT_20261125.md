# Confirmed Momentum Audit — 25 November 2026

## Outcome

The requested symmetric strategy was added as `confirmed_momentum_v5` in
shadow-only mode. The XM demo executor remains `CONFIRMED_BUY_V2`; volume,
broker target, mandatory stop and all demo-account protections are unchanged.

No strategy is promoted by this audit. The research conclusion is
**INCONCLUSIVE**.

## Why the 5,190 cycles produced no trade

- The count represented 0.5-second monitoring evaluations, not 5,190 independent setups.
- No directional candidate passed the dedicated 10-second detector during that recorded window.
- The old v2 journal collapsed all detector failures into `NO_DIRECTIONAL_TICK_SIGNAL`.
  It therefore cannot retrospectively separate weak pressure, insufficient movement and
  insufficient distinct ticks for those 5,190 cycles.
- Live checks found acceptable spread near USD 0.55, no open position and no broker rejection.
- At inspected times the M1 regime was neutral or the live pressure was SELL, while v2 is BUY-only.

## Corrected diagnostics

`confirmed_buy_momentum_v2` now preserves the detector's exact causal reason, including:

- `INSUFFICIENT_TICK_SAMPLES`
- `INSUFFICIENT_DIRECTIONAL_TICKS`
- `TICK_PRESSURE_BELOW_THRESHOLD`
- `PRICE_MOVE_BELOW_THRESHOLD`
- `DUPLICATE_OR_OUT_OF_ORDER_TICK`

The change affects future observations only; historical generic counts were not rewritten.

## Symmetric v5 rules

BUY and SELL are evaluated independently using only the most recently closed M1 candle and
ticks available at the decision timestamp. The strategy requires:

- closed M1 candle direction matching the signal;
- EMA20 slope matching the signal;
- absolute directional pressure of at least 65%;
- absolute 10-second movement from USD 0.25 through USD 1.00;
- at least five seconds of pressure persistence;
- spread no greater than USD 0.60; and
- M1 close no more than 1.25 ATR from EMA20.

The last rule corrects the volatility inconsistency in earlier research versions that measured
EMA extension in raw dollars. Thresholds in the tick detector were not lowered.

## Recorded evidence

All values below charge USD 0.10 round-trip slippage at 0.01 lot. Bid/ask spread is already
embedded in the recorded shadow entry and exit prices.

| Strategy / period | Trades | Win rate | Net | Expectancy | PF | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| Original fast tick / development | 950 | 54.84% | -316.15 | -0.3328 | 0.8526 | 459.81 |
| Reversed / validation | 621 | 52.01% | -549.12 | -0.8843 | 0.6306 | 553.02 |
| Reversed / forward from 25 Nov | 67 | 52.24% | -25.68 | -0.3833 | 0.7949 | 47.02 |
| BUY-only v2 / development | 46 | 73.91% | +11.46 | +0.2491 | 1.1991 | 32.79 |
| Symmetric v4 / development | 11 | 54.55% | -6.91 | -0.6282 | 0.6352 | 15.97 |
| Symmetric v5 / fresh forward | 0 | — | — | — | — | — |

The v2 expectancy confidence interval was `[-0.8068, 1.7981]`, so its apparently positive
development result is not statistically established.

## Comparison limitation

XM historical tick retrieval returned `Terminal: Call failed`. Locally recorded strategies also
cover different date ranges, so they do not form an identical-period head-to-head test. No
candle-derived pseudo-ticks were substituted. V5 must accumulate genuinely fresh forward shadow
trades before it can be compared fairly or considered for XM demo execution.

## Recommendation

Keep v5 shadow-only. Require at least 30 fresh closed trades in total and meaningful BUY and SELL
samples, with positive cost-adjusted expectancy whose moving-block-bootstrap interval excludes
zero, before considering any executor change. Current evidence does not identify a reliable
unseen-data winner.

