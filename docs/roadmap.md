# Delivery roadmap

## Phase 1 — read-only foundation (current)

- MT5 status and demo verification
- H4/H1/M15 data collection
- closed-bar and schema validation
- technical advisory analysis
- structured audit logging
- safety and analysis tests

## Phase 2 — reproducible datasets and backtester (implemented)

- immutable Parquet snapshots and dataset hashes
- broker-aware spread and cost model
- triple-barrier labels
- event-driven fills with conservative intrabar handling
- rolling walk-forward splits with embargo
- performance and calibration reports

## Phase 3 — calibrated hybrid ML (initial challenger implemented)

- logistic-regression baseline
- separate long/short XGBoost and LightGBM models
- out-of-fold stacking
- probability calibration and uncertainty rejection
- experiment tracking and champion/challenger promotion

Both the direct multiclass challenger and the stricter BUY/SELL candidate-quality challenger
remain explicitly unpromoted. The candidate model correctly disabled BUY evaluation where the
recent calibration/test regime contained no BUY candidates, and accepted no SELL trades when
no calibration threshold had a positive conservative expectancy bound. New shadow data and an
acceptable future holdout are required before Phase 4 paper trading can begin.

## Phase 4 — dashboard and paper trading (shadow collection started)

- FastAPI service and WebSocket stream
- Next.js dashboard
- live advisory signals and reason codes
- simulated fills and reconciliation
- drift, health, and risk monitoring

The read-only shadow collector is implemented and collecting future closed-candle candidates.
It does not open simulated or MT5 positions; paper-position accounting remains gated on a
future model that passes the holdout test.

## Phase 5 — guarded MT5 demo automation

- execution adapter introduced only here
- defense-in-depth demo checks
- broker order validation and idempotency
- minimal-risk demo soak testing
- disconnect, rejection, stale-data, and restart testing

No real-money execution phase is planned.

