# Reliability and quantitative-research upgrade

Date: 2026-11-10

## Safety status

The application remains `READ_ONLY_SHADOW` and demo-only. No order-sending method,
broker execution path, mutating trading API route, or demo-verification bypass was
added. All Phase 3 and native-tick additions remain disabled by default.

## Audit: existing versus corrected

Existing and reused:

- Read-only MT5 account, symbol, bar, and current-tick access.
- Native M5 bar support, causal M5/M15/M30/H1/H4 alignment, immutable bar snapshots,
  and leakage tests.
- Corrected-v2 execution assumptions, Phase 2 independent strategies/router, purged
  walk-forward evaluation, moving-block bootstrap, XGBoost, LightGBM, and logistic
  regression.
- Cost-aware EV, virtual risk gates, append-only paper events, and simulated dashboard.

Corrected or extended:

- Paper P&L now supports MT5 tick size, asymmetric profit/loss tick values, contract
  size fallback, explicit profit/account-currency conversion, lot size, commissions,
  executable bid/ask marks, spread/slippage attribution, gaps, and stale marks.
- Paper events are idempotent by content hash, timezone-aware, chronological per
  position, and deterministically replayable.
- Risk sizing can use loss tick value or contract/conversion fallback and rejects stale
  or disconnected market data.
- Native historical ticks can be read over explicit UTC intervals and stored in a
  separate immutable, hashed snapshot. Crossed quotes, duplicates, future intervals,
  and non-chronological ticks are rejected.
- Candidate evaluation now includes calibration tables, expected calibration error,
  drift by PSI, model disagreement, native feature attribution, strategy-level
  performance, overlap/conflict counts, and causal rejected-candidate event studies.
- Portfolio statistics now use one highest-quality non-overlapping candidate at a time;
  raw threshold passes remain classifier diagnostics only.
- EV's default uncertainty penalty is derived from calibration error, with broker-tick
  cost rounding. It returns `NO_TRADE` when calibration is missing or conservative net
  expectancy is unreliable.
- The dashboard shows simulated P&L/costs, stale positions, risk utilization,
  calibration, disagreement, drift, and candidate rejection explanations.

Still incomplete or deliberately deferred:

- Tick snapshots accumulate only when the disabled command is explicitly run; there is
  no background tick daemon.
- Historical conversion-rate series are not inferred. A non-account-currency contract
  requires an explicit point-in-time conversion rate.
- SHAP is not installed or used for selection. Native tree attribution and scale-
  dependent logistic coefficients are reported; SHAP remains optional research work.
- M15 OHLC cannot identify intrabar ordering. Conservative stop-first logic remains.
- Rejected-candidate outcomes are overlapping event studies, not portfolio returns.
- No genuinely new chronological period exists yet. The previously inspected Phase 2
  final period was not reused as a fresh Phase 4 test.

## Measured diagnostics

Recorded Phase 2 trades: 155.

- Net expectancy: -0.110791R.
- Reconstructed gross expectancy: -0.067738R.
- Mean estimated spread cost: 0.035721R.
- Mean estimated slippage cost: 0.007333R.
- Median MFE / MAE: 0.894366R / 1.002384R.
- Median holding time: 135 minutes.
- Median stop distance: 1.353535 ATR.
- Cost sensitivity: -0.132318R at 1.5x, -0.153845R at 2x, and -0.196898R at 3x.

Low-volatility entries were weak in this sample (35 trades, -0.616998R), but this is a
post-hoc association and was not converted into a new filter. New York-session and
trend-following subsets appeared positive, but their sample sizes are insufficient for
promotion.

## Development-only candidate-model evaluation

The current immutable model artifact is
`phase3-candidate-quality-5587a6257a698365`. It contains 1,994 candidates and 800
purged rolling out-of-sample development observations across four folds.

- Raw no-ML candidate-event expectancy: -0.127790R. This overlapping event panel is
  not a portfolio benchmark.
- Logistic: 56 raw threshold passes, reduced to 13 non-overlapping selections;
  expectancy 0.442977R, profit factor 2.478341, maximum drawdown 2.006620R, win rate
  0.615385. Expectancy 95% moving-block interval: [-0.10792R, 0.93263R].
- XGBoost: 12 non-overlapping selections; expectancy 0.198037R.
- LightGBM: 10 non-overlapping selections; expectancy 0.448887R.
- Uncertainty-aware ensemble: zero selections.
- Logistic Brier score: 0.234998; expected calibration error: 0.092966.
- All four evaluation folds raised feature-distribution drift alerts.
- 167 decision timestamps contained multiple strategy candidates; no opposing-direction
  conflict was present in this evaluated candidate panel.

The linear model had lower aggregate Brier and log loss than both tree models. This is
measured. Overfitting, non-stationarity, and inadequate nonlinear sample size are
hypotheses, not established causes. No automatic ensemble was selected.

The positive non-overlapping results contain only 10-13 selections per model and all
relevant expectancy intervals remain too uncertain. Status: **INCONCLUSIVE**. No model
is promoted.

## Existing benchmark context

Previously inspected final context, not reused for tuning:

- Frozen baseline: 47 trades, -0.10815R expectancy, 0.81026 profit factor, 7.05959R
  maximum drawdown.
- Corrected-v2: 47 trades, -0.10354R expectancy, 0.81765 profit factor, 7.02955R
  maximum drawdown.
- Phase 2 router: 55 trades, -0.10192R expectancy, 0.80627 profit factor, 8.73166R
  maximum drawdown.

Frozen artifacts were not modified, and benchmark-integrity tests pass.

## Feature flags

All existing Phase 3 flags remain false by default. New native-tick flags:

- `GOLDBOT_PHASE4_ENABLED=false`
- `GOLDBOT_PHASE4_TICK_COLLECTION_ENABLED=false`

The `snapshot-ticks` command refuses to run unless both are explicitly enabled and the
allowlisted MT5 demo account passes verification.

## Validation

- Ruff: passed.
- strict mypy: passed for 62 source files.
- pytest: 78 passed.
- TypeScript typecheck: passed.
- Next.js production build: passed.
- Existing generic NumPy/Pandas timedelta deprecation warnings remain and should be
  cleaned up before dependency upgrades.

## Recommended next phase

Do not tune new filters on these results. Accumulate a genuinely new, timestamped M5
and tick paper period, including rejected candidates and stale/disconnection events.
Pre-register the logistic-only decision rule and cost assumptions, then evaluate it
once on that future period. Keep the candidate filter disabled if the new period has
too few independent trades, calibration deteriorates, drift remains severe, or net
expectancy confidence intervals include zero.
