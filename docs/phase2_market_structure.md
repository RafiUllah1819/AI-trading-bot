# Phase 2: Market Structure, Independent Strategies, and Regime Routing

## Status

Phase 2 is an experimental, disabled-by-default research layer. It does not add an order
adapter, POST endpoint, real-account mode, or live execution. The dashboard remains
`READ_ONLY_SHADOW`, `orders_available` remains `false`, and the frozen Phase 1 benchmark
artifacts are unchanged.

## Architecture audit and reuse

Phase 2 reuses:

- the Phase 1 M15/H1/H4 point-in-time table and optional M5 pipeline;
- existing EMA, ADX/DI, ATR, RSI, VWAP, spread, and volatility features;
- corrected-v2 next-bar bid/ask, slippage, adverse-gap, tick-size, and stop-distance rules;
- expanding purged walk-forward folds and moving-block bootstrap intervals;
- the SQLite shadow journal through additive schema migrations;
- the read-only MT5 gateway, demo guard, API, dashboard, and benchmark registry.

The existing M30 implementation was retained in `research/dataset.py` and
`backtest/advanced_strategy.py`; no duplicate M30 challenger was created.

## Observable market-structure definitions

These events are OHLC pattern definitions. They do not claim to observe institutional
orders, hidden liquidity, or exchange order flow.

- **Swing high / low:** a pivot must exceed/equal the highs or lows in a symmetric radius.
  A radius-two pivot becomes available only when the second right-side candle closes.
- **Bearish sweep:** price trades above a confirmed swing high and closes back below it.
- **Bullish sweep:** price trades below a confirmed swing low and closes back above it.
- **BOS:** a closed candle breaks a confirmed pivot with an ATR buffer in the current or
  previously unopposed structural direction.
- **CHOCH:** the same confirmed break occurs opposite the current structural direction.
- **Breakout:** a closed-candle pivot break recorded alongside BOS/CHOCH.
- **Retest:** after breakout, price revisits the level within an ATR tolerance and closes on
  the breakout side before expiry.

Every event records its ID, type, direction, timeframe, source pivot time/price,
confirmation time, availability time, reference price, invalidation rule/price, expiry, and
invalidation time. Point-in-time dataset snapshots remove any future invalidation timestamp.

## Regime classifier

The deterministic classifier uses only available H4/H1/M15 values and active structure:

- `TRENDING_UP`
- `TRENDING_DOWN`
- `RANGING`
- `VOLATILITY_EXPANSION`
- `UNCERTAIN`

It combines H4 EMA50/200 position, H1 ADX/DI, M15 ATR percentile, and H1 structural
direction. A new raw regime must persist for three decisions by default before becoming the
stable regime.

## Independent strategies and routing

Each strategy is stateless and returns a separate immutable candidate with eligibility,
entry conditions, invalidation, proposed entry/stop/target, expected holding period,
rejections, identifier, and version.

| Strategy | Intended regimes | Main entry definition |
|---|---|---|
| `trend_following` v1.0.0 | Trending | M15 EMA/MACD/RSI continuation |
| `trend_pullback` v1.0.0 | Trending | Closed-candle EMA20 pullback rejection without opposing CHOCH |
| `breakout_retest` v1.0.0 | Trending / expansion | Active confirmed breakout retest |
| `range_reversal` v1.0.0 | Ranging | Confirmed observable pivot sweep plus RSI rejection |

The router applies regime eligibility, spread, abnormal-volatility, and risk/reward gates.
It abstains for uncertainty, no candidate, or directional disagreement. All competing
candidates remain in diagnostics; only one deterministic selected candidate can enter the
portfolio simulator, preventing duplicate trade counting.

## Shadow journal

Additive SQLite columns store regime, strategy/version, serialized structure events,
entry/stop/target, gate rejections, decision time, data hash, and enabled flags. The Phase 1
collector remains the default. Phase 2 journaling runs only when the master, structure,
regime, router, and shadow flags are all true.

## Evaluation design

- Source: frozen snapshot `20261105T165233Z_GOLD`.
- Research rows: 11,188.
- Development rows: first 8,950; four chronological purged folds.
- Final untouched rows: 2,214 after a 24-bar gap.
- Default assumptions: 1.5R target, recorded spread, five slippage points per fill,
  next-bar entry, adverse-gap stops, one position at a time, stop-first ambiguity.
- Reward/risk sensitivity (1.25, 1.50, 2.00) was calculated only on development folds.
- No parameter was selected using the final segment.

### Untouched final strategy results

| Strategy | Trades | Win rate | Expectancy | Profit factor | Total R | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Trend following | 25 | 32.00% | -0.21001 R | 0.65101 | -5.25018 R | 7.20536 R |
| Trend pullback | 27 | 37.04% | -0.10599 R | 0.82451 | -2.86185 R | 7.96439 R |
| Breakout/retest | 48 | 41.67% | -0.02296 R | 0.95237 | -1.10198 R | 8.76163 R |
| Range reversal | 0 | — | — | — | 0 R | 0 R |
| Combined router | 55 | 40.00% | -0.10192 R | 0.80627 | -5.60561 R | 8.73166 R |

The combined expectancy moving-block 95% interval was `[-0.36616, 0.21108]`; the profit
factor interval was `[0.42590, 1.53685]`. Results are uncertain and the point estimate is
negative.

### Same-period benchmark comparison

| Version | Trades | Expectancy | Profit factor | Total R | Max drawdown |
|---|---:|---:|---:|---:|---:|
| Frozen baseline logic | 47 | -0.10815 R | 0.81026 | -5.08325 R | 7.05959 R |
| corrected_v2 | 47 | -0.10354 R | 0.81765 | -4.86653 R | 7.02955 R |
| Phase 2 router | 55 | -0.10192 R | 0.80627 | -5.60561 R | 8.73166 R |

### Development-only sensitivity

| Reward/risk | Trades | Expectancy | Profit factor | Total R | Max drawdown |
|---:|---:|---:|---:|---:|---:|
| 1.25 | 106 | -0.07181 R | 0.85631 | -7.61203 R | 15.07992 R |
| 1.50 | 100 | -0.11567 R | 0.78803 | -11.56703 R | 17.66663 R |
| 2.00 | 99 | -0.07695 R | 0.86009 | -7.61778 R | 15.07492 R |

No tested setting had positive development expectancy. The final report is
`data/reports/20261105T165233Z_GOLD_phase2_20261109T095523Z.json`.

## Feature flags

All default to `false`:

- `GOLDBOT_PHASE2_ENABLED`
- `GOLDBOT_PHASE2_STRUCTURE_ENABLED`
- `GOLDBOT_PHASE2_REGIME_ENABLED`
- `GOLDBOT_PHASE2_ROUTER_ENABLED`
- `GOLDBOT_PHASE2_SHADOW_ENABLED`
- `GOLDBOT_PHASE2_EVALUATION_ENABLED`

Parameters are `GOLDBOT_PHASE2_PIVOT_RADIUS`, `GOLDBOT_PHASE2_EVENT_EXPIRY_BARS`, and
`GOLDBOT_PHASE2_REGIME_PERSISTENCE`.

## Limitations and decision

- OHLC bars cannot establish intrabar ordering; ambiguous stop/target bars remain stop-first.
- Pattern-defined sweeps are not evidence of actual liquidity or institutional activity.
- Slippage is configured, not sampled from a historical tick execution distribution.
- The range strategy had no final trades, so it has no performance evidence.
- Regime results are concentrated in trending-down and volatility-expansion periods.
- Bootstrap intervals remain wide and include no-edge outcomes.
- Native M5 is not present in the saved benchmark snapshot.

All Phase 2 features must remain experimental and disabled. No strategy is promoted.
