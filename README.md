# XAUUSD AI Trading Bot

A conservative, multi-timeframe XAUUSD research and signal platform for MetaTrader 5.

> **Current status: research-first with an optional protected XM-demo executor.** The API and
> dashboard expose no order endpoint. A separate explicitly started monitor can submit at most
> one protected order to an exactly allowlisted MT5 demo account. It is disabled by default in
> application settings and never accepts the new ICT/SMC shadow candidates.

## Safety invariant

The project is designed for MT5 demo accounts only. The guard validates the numeric MT5
`trade_mode` value, an explicit login allowlist, and an explicit server allowlist. A server
name containing the word "demo" is never treated as sufficient proof by itself.

Real accounts are rejected by numeric MT5 trade mode plus exact login/server allowlists.
Unprotected plumbing mode is unsafe, remains opt-in, and the unattended startup script refuses
to launch it. Protective SL/TP, quote freshness, price-gap, daily-loss, open-position, lot-risk,
and duplicate-window checks remain mandatory for unattended demo monitoring.

## Analysis hierarchy

| Layer | Timeframe | Default context |
|---|---:|---:|
| Major regime/risk context | H4 | about 3–6 months |
| Trend strategy confirmation | H1 | about 6–8 weeks |
| Independent setup | M5/M15/M30 | intraday |
| Execution quality | ticks | most recent market state |

Only closed candles are analyzed. The technical score emitted by this first phase is **not
an AI probability**. Calibrated XGBoost/LightGBM probabilities arrive in a later, separately
validated phase.

## Quick start (Windows)

1. Install Python 3.11–3.13 and open an MT5 terminal connected to a demo account.
2. Create and activate a virtual environment.
3. Install the read-only MT5 development dependencies:

   ```powershell
   pip install -e ".[mt5,dev]"
   ```

4. Copy `.env.example` to `.env`, then set the exact demo login and server allowlists.
5. Inspect the connected account without placing an order:

   ```powershell
   goldbot status
   ```

6. Run a read-only multi-timeframe assessment:

   ```powershell
   goldbot analyze
   ```

7. Run tests:

   ```powershell
   pytest
   ```

8. Create a hash-verified historical snapshot and backtest the rule baseline:

   ```powershell
   goldbot snapshot
   goldbot backtest
   ```

   Re-test every baseline entry against the broker-specific $8 target at 0.01 lot:

   ```powershell
   goldbot study-fixed-target --target-usd 8 --volume-lots 0.01
   ```

   This study uses the saved MT5 tick size/value and spread. A target touch is reported
   separately from a target reached before the protective stop; neither is a guarantee.

   Compare the closed-candle H4/H1/M30/M15 advanced challenger with the baseline:

   ```powershell
   goldbot study-advanced
   ```

   The challenger uses H4 trend, H1 ADX/DI strength, closed M30 EMA/VWAP confirmation,
   and an M15 pullback or breakout trigger. It remains research-only until its chronological
   evaluation has enough trades and passes expectancy, profit-factor, and drawdown gates.

9. Train a research-only calibrated XGBoost/LightGBM challenger:

   ```powershell
   pip install -e ".[ml]"
   goldbot train
   ```

10. Train the stricter two-stage candidate-quality system:

   ```powershell
   goldbot train-quality
   ```

   Technical rules first create candidate setups. Separate BUY and SELL models then estimate
   target-before-stop quality. Unsupported directions are disabled, and calibration selects
   no threshold when the conservative expectancy bound is not positive.

11. Collect genuinely new closed-candle shadow candidates without placing orders:

   ```powershell
   goldbot shadow-once
   goldbot shadow-monitor --poll-seconds 60
   ```

   The monitor deduplicates candidates in SQLite, stores the enhanced feature snapshot, and
   waits for the full future horizon before resolving target/stop/time outcomes. Stop a
   foreground monitor with `Ctrl+C`.

## Current capabilities

- Optional MT5 connection with no trading methods
- Strict demo-account execution guard ready for future use
- Closed-bar validation for H4, H1, and M15
- EMA, RSI, MACD, ATR, structure, support, and resistance features
- Explainable advisory decisions and candidate entry/SL/TP zones
- Structured JSON audit logging
- Immutable Parquet snapshots with SHA-256 verification
- Leakage-safe multi-timeframe research tables
- Conservative one-position-at-a-time baseline backtesting
- Broker-specific fixed-dollar target studies with conservative stop-first ambiguity handling
- Triple-barrier labels and embargoed walk-forward utilities
- XGBoost/LightGBM stacking with disjoint probability calibration
- Separate regime-aware BUY/SELL candidate-quality models
- Conservative threshold rejection that can deliberately accept zero trades
- Durable read-only shadow monitoring with delayed outcome reconciliation
- Independent M5/M15/M30 strategy feed; H1/H4 disagreement is a warning unless the strategy
  explicitly requires trend alignment
- Stable first-qualified timestamps shown in Pakistan time
- MT5 chart endpoint and dashboard chart for closed M5/M15/M30/H1/H4 candles
- Explicit broker tick-clock adjustment with stale/future quote rejection
- Optional protected XM-demo execution monitor with durable status/ticket/error diagnostics
- Causal ICT/SMC research definitions for high-volume-zone breakout/retest and
  liquidity-sweep plus structure shift; both remain shadow-only and unpromoted
- Unit tests for the safety guard and analysis pipeline

## Optional Phase 1 integrity evaluation

Native M5 snapshot capture, immutable benchmark freezing, and purged rolling evaluation are
implemented as disabled-by-default research features. They do not alter the live advisory,
API, dashboard, or demo-only safety boundary.

```powershell
$env:GOLDBOT_PHASE1_M5_ENABLED = "true"
goldbot snapshot

$env:GOLDBOT_PHASE1_BENCHMARK_FREEZE_ENABLED = "true"
goldbot phase1-freeze-benchmarks

$env:GOLDBOT_PHASE1_EVALUATION_ENABLED = "true"
goldbot phase1-evaluate

$env:GOLDBOT_PHASE1_CORRECTED_STRATEGY_ENABLED = "true"
$env:GOLDBOT_PHASE1_EVENT_PURGING_ENABLED = "true"
goldbot phase1-evaluate-corrected
```

The evaluator compares the existing frozen baseline and challenger on identical purged test
folds with consistent spread and slippage assumptions. It never promotes a strategy. See
[docs/phase1_data_integrity.md](docs/phase1_data_integrity.md) for the full audit, synchronization
contract, validation procedure, and limitations.

## Experimental Phase 2

Phase 2 adds confirmed observable market-structure events, persistent market regimes, four
independent strategy candidates, abstaining regime routing, additive shadow metadata, and a
separate research evaluator. Every Phase 2 flag defaults to disabled. The untouched final
evaluation had negative combined expectancy, so no strategy is promoted or enabled.

See [docs/phase2_market_structure.md](docs/phase2_market_structure.md) for definitions,
feature flags, strategy-level results, benchmark comparisons, and limitations.

See [docs/architecture.md](docs/architecture.md) and [docs/roadmap.md](docs/roadmap.md).


## Continuous independent strategy monitoring (research only)

After configuring the exact demo login/server allowlists in your private `.env`, enable the experimental feed and desired independent pipelines:

```dotenv
GOLDBOT_EXPERIMENTAL_SIGNAL_FEED_ENABLED=true
GOLDBOT_EXPERIMENTAL_PHASE2_FEED_ENABLED=true
GOLDBOT_EXPERIMENTAL_PHASE5_FEED_ENABLED=true
GOLDBOT_EXPERIMENTAL_INTRADAY_CONFIRMATION_ENABLED=true
```

Run `goldbot signal-monitor --poll-seconds 60` in a separate terminal. The monitor reports candidate counts, rejection reasons and stale M5 data errors. A connected MT5 terminal and a running computer are required. **This does not place MT5 orders.**

## Local dashboard and protected demo monitor

Build, start the API/dashboard, and start the independent read-only signal journal:

```powershell
cd D:\xauusd-ai-bot
npm run build --prefix apps\dashboard
powershell -ExecutionPolicy Bypass -File scripts\start_dashboard.ps1
```

The protected automatic demo monitor is a separate explicit switch:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_dashboard.ps1 -StartDemoAutoMonitor
```

This command refuses startup if `GOLDBOT_DEMO_UNPROTECTED_TEST_MODE=true`. The dashboard shows
the last execution status, skip reason, entry, error, and XM ticket recorded by the separate
monitor. A qualified candidate may still be skipped for stale quotes/signals, excessive entry
movement or spread, invalid SL/TP/R:R, minimum-lot risk, an existing position, daily loss,
duplicate reservation, terminal permissions, or failed demo-account verification.

## ICT/SMC research

The project implements observable candle definitions rather than claims about institutional
orders. The strategies use confirmed pivots and closed-candle event availability, then apply
the same corrected-v2 next-bar spread/slippage/gap assumptions as the existing evaluator.

```powershell
goldbot study-ict-smc
goldbot study-h1-confirmation
```

Both studies are feature-flagged, never promote a strategy, and write immutable timestamped
reports under `data/reports`. The current studies are **INCONCLUSIVE**; see the latest reports
for measured trade counts and uncertainty intervals.

## XM demo micro-scalper research

The promoted micro-scalper retains its verified-demo restriction, one-position limit, broker
SL/TP, quote freshness, spread protection, cooldown and duplicate protection. Three additional
entry engines (fast tick momentum, M1 trend pullback and closed-M1/M5 sweep reversal) are
independent, disabled by default and shadow-only:

```dotenv
GOLDBOT_MICRO_SCALPER_SHADOW_STRATEGIES_ENABLED=false
```

Run the 36-variant, read-only chronological development/holdout study with:

```powershell
goldbot micro-scalper-sensitivity-study --hours 6
```

It compares pressure 55/58/60/62%, movement $0.10/$0.14/$0.18 and windows 10/15/20 seconds,
including bid/ask spread and adverse slippage. Reports are timestamped under `data/reports`.
Shadow strategies never submit orders and appear separately in the Scalper dashboard view.

The additional SELL-loss and entry-timing research requirements are documented in
[`docs/micro_scalper_sell_diagnostics_addendum.md`](docs/micro_scalper_sell_diagnostics_addendum.md).
They require trade-level excursion diagnostics, separate BUY/SELL investigation, and an
identical-event comparison of original momentum, direct reversal and causally confirmed reversal.
All reversed variants remain shadow-only and cannot modify the protected XM demo executor.
