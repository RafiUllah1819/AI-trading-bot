# Phase 1: Data Integrity and Evaluation Audit

## Scope and safety boundary

This phase changes data synchronization and evaluation infrastructure only. It adds no
strategy, model, execution adapter, or order API. `ReadOnlyMT5Gateway` still exposes market
and account reads only, the FastAPI response still reports `orders_available=false`, and all
new runtime paths are disabled by default.

## Repository audit

### Actual architecture and data flow

| Area | Existing implementation | Phase 1 status |
|---|---|---|
| Configuration | Pydantic settings loaded from `.env` with `GOLDBOT_` prefix | Three disabled-by-default Phase 1 flags added |
| Market data | `ReadOnlyMT5Gateway` reads account, symbol, tick, and OHLC bars | Native MT5 M5 mapping added; no trading method exists |
| Live advisory | H4/H1/M15 closed bars -> indicators/zones -> multi-timeframe assessment -> FastAPI/Next.js | Existing path preserved unchanged |
| Research snapshots | Parquet bars plus SHA-256 manifest in `data/snapshots` | Optional M5 capture added behind a flag |
| Research table | M15 anchor with closed M30/H1/H4 contexts | Separate optional M5 anchor with strict M5/M15/M30/H1/H4 availability timestamps added |
| Features | EMA, RSI, MACD, ATR, ADX/DI, VWAP, support/resistance, volume proxies | Existing formulas preserved; no new predictive feature introduced |
| Backtests | Rule baseline and advanced regime challenger, next-bar simulation, spread and stop-first ambiguity | Same engines reused on identical rolling folds with explicit slippage |
| ML | XGBoost/LightGBM stack and BUY/SELL quality challengers with chronological partitions | Partition assertions now enforce purge gaps; no model added or retrained |
| Paper research | SQLite shadow candidate/outcome journal | Unchanged |
| API/dashboard | Read-only FastAPI state consumed by Next.js | Endpoints and response behavior unchanged |
| Logging | JSONL audit events and JSON research reports | Evaluation summary and immutable benchmark events added |

### Existing evaluation procedures found

- Hashed, broker-derived historical snapshots are the research source.
- The baseline uses a one-position-at-a-time simulation with spread gating, ATR stop,
  fixed reward/risk, a 24-bar horizon, and stop-first handling for ambiguous bars.
- Triple-barrier labels use future paths only as targets, not input features.
- Model training used chronological train/meta/calibration/test partitions with embargoes.
- The advanced strategy report used a fixed final 30% chronological evaluation segment.
- The existing final challenger result contains only 11 trades and is explicitly not
  promoted. It is not sufficient evidence of profitability.

### Verified scoring and execution defects

- `MultiTimeframeAnalyzer` used the closing price belonging to each H4/H1/M15 row.
- The frozen `RuleBacktester._direction_score` instead compared both H4 and H1 EMAs with
  the raw M15 `close`. That historical behavior is preserved only in the immutable baseline.
- The legacy triple-barrier label started at the signal close and widened barriers by one
  static spread. It did not model the next-bar market entry or direction-specific bid/ask.
- Legacy RSI scoring silently contributed zero when RSI was NaN, which could make an
  uninitialized indicator look neutral instead of invalid.

`analysis/scoring.py` now provides the shared, corrected point-in-time score. The live
analyzer uses it and fails closed for invalid RSI. `CorrectedRuleBacktester` is a separate
opt-in version; the old `RuleBacktester` and its benchmark artifact were not overwritten.

The M30 challenger was already present before this audit: complete M15 pairs are resampled
in `research/dataset.py`, and `AdvancedRegimeBacktester` consumes M30 EMA/VWAP/DI context in
`backtest/advanced_strategy.py`. It was reused, not recreated.

### Frozen pre-Phase-1 benchmark facts

The write-once registry captures the latest existing baseline and advanced-strategy JSON
files by SHA-256. The source reports record:

| Report | Trades | Expectancy | Profit factor | Total R | Max drawdown |
|---|---:|---:|---:|---:|---:|
| Baseline full history | 248 | -0.08436 R | 0.84483 | -20.92048 R | 25.21161 R |
| Challenger final 30% | 11 | 0.02917 R | 1.06784 | 0.32084 R | 3.14023 R |

These are historical benchmark values, not performance claims. The challenger sample is too
small for promotion.

## Point-in-time synchronization contract

The optional Phase 1 table is anchored on the close of each M5 bar. Every joined row carries
both its bar-open time and its availability time. A context row may be joined only when:

```text
context_available_time <= M5_decision_time
```

- Native M15, H1, and H4 candles become available only at their close.
- M30 is derived exclusively from six contiguous M5 rows in the same UTC half-hour and
  becomes available at the M30 close.
- Partial M30 groups are discarded.
- Future and incomplete source candles fail closed.
- Timestamps must include an explicit timezone and are normalized to UTC.
- Duplicate or unordered timestamps and invalid OHLC data fail validation.
- Gaps are reported separately as data gaps, large/session closures, or weekend/market
  closures. Gaps are never forward-filled as prices.
- Price-zone pivots retain their existing right-side confirmation rule; the final pivot
  radius cannot be used as a confirmed pivot.

## Rolling evaluation contract

The optional evaluator uses expanding chronological folds. Train, calibration, and test
segments are separated by a 24-M15-bar purge/embargo equal to the forward outcome horizon.
Partition assertions reject overlap, non-contiguous segments, or insufficient gaps.

The frozen baseline and challenger receive the same test rows and assumptions:

- broker point value and recorded spread;
- 5 points of slippage per fill by default, charged on entry and exit;
- 1.25 ATR stop, 1.5 reward/risk by default, 24-bar horizon;
- one position at a time and stop-first ambiguous-bar handling.

Reports contain trade-level entry/exit/reason/cost/result records, per-fold metrics, M15
timeframe metrics, expectancy, profit factor, maximum drawdown, trade Sharpe, frequency,
time exposure, and 95% moving-block bootstrap intervals. Consecutive blocks rather than
independent trades are sampled to retain short-range temporal dependence.

Phase 1 never promotes either strategy. Model fitting is not performed by this evaluator;
the existing ML trainers retain their strictly earlier chronological training partitions.

An additional opt-in event-time mode obtains each label's actual `event_end_time`, removes
training observations whose outcome overlaps calibration, removes calibration observations
whose outcome overlaps test, applies a 24-row embargo, and repeats four out-of-sample folds.

## Corrected-v2 out-of-sample comparison

The immutable baseline and `corrected_v2` were evaluated on the same 4 folds / 4,472 M15
test rows with 5 points of slippage per fill, recorded spread, 1.25 ATR stops, 1.5R targets,
24-bar horizons, actual event-end purging, and moving-block bootstrap intervals.

| Version | Trades | Win rate | Expectancy | Profit factor | Total R | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Frozen baseline | 101 | 33.66% | -0.14295 R | 0.74890 | -14.43793 R | 19.16679 R |
| corrected_v2 | 98 | 34.69% | -0.11384 R | 0.79828 | -11.15641 R | 16.01833 R |

The corrected-v2 expectancy 95% moving-block interval is `[-0.30101, 0.05261]` and its
profit-factor interval is `[0.53462, 1.10517]`. Both versions have negative point estimates,
and the corrected interval crosses zero/one. The correction is therefore **not promoted and
is not evidence of profitability**. The detailed report is stored in
`data/reports/20261105T165233Z_GOLD_corrected_v2_20261109T043851Z.json`.

## Feature flags and commands

All flags default to `false`:

| Environment variable | Purpose |
|---|---|
| `GOLDBOT_PHASE1_M5_ENABLED` | Include native M5 in newly captured snapshots |
| `GOLDBOT_PHASE1_BENCHMARK_FREEZE_ENABLED` | Permit one intentional benchmark-freeze command |
| `GOLDBOT_PHASE1_EVALUATION_ENABLED` | Permit the rolling evaluator |
| `GOLDBOT_PHASE1_CORRECTED_STRATEGY_ENABLED` | Permit corrected-v2 comparison |
| `GOLDBOT_PHASE1_EXECUTION_LABELS_ENABLED` | Opt into next-bar bid/ask labels for training |
| `GOLDBOT_PHASE1_EVENT_PURGING_ENABLED` | Purge folds by actual event end time |

`GOLDBOT_PHASE1_SLIPPAGE_POINTS` configures evaluation slippage and defaults to `5.0`.

```powershell
$env:GOLDBOT_PHASE1_BENCHMARK_FREEZE_ENABLED = "true"
goldbot phase1-freeze-benchmarks

$env:GOLDBOT_PHASE1_EVALUATION_ENABLED = "true"
goldbot phase1-evaluate

$env:GOLDBOT_PHASE1_CORRECTED_STRATEGY_ENABLED = "true"
$env:GOLDBOT_PHASE1_EVENT_PURGING_ENABLED = "true"
goldbot phase1-evaluate-corrected
```

## Automated leakage checks

The Phase 1 tests verify explicit timezone/DST conversion, naive timestamp rejection,
duplicates, incomplete candles, gaps and weekend closures, every availability invariant,
complete six-bar M30 construction, invariance of earlier features after future bars are
appended, right-side pivot confirmation, minimum purge horizons, partition overlap rejection,
temporally dependent bootstrap reproducibility, and frozen-artifact tamper detection.
They also verify timeframe-specific close scoring, invalid-RSI refusal, next-bar label
slippage, adverse-gap stop fills, actual event-end purging, and exact H1 close boundaries.

## Known limitations

- Existing historical snapshots do not contain native M5. A new flag-enabled snapshot is
  required before the new M5 table can be used on broker history.
- Market-closure classification is heuristic; no exchange/broker holiday calendar is bundled.
- Spread is bar-level broker history, not tick-by-tick fill reconstruction. Slippage is an
  explicit scenario assumption, not a measured execution distribution.
- Bootstrap intervals remain unstable when few trades occur; they do not rescue the existing
  11-trade challenger result.
- Results are reported by the M15 execution timeframe. M5 is synchronization infrastructure
  in this phase, not a new entry strategy.
