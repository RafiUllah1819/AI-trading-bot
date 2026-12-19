# Phase 3: diagnostics, candidate quality, and virtual accounting

Phase 3 is experimental and disabled by default. It adds no MT5 order methods, no
mutating API routes, and no real-money execution path. The dashboard API continues to
report `orders_available=false`.

## Components

- `phase3/diagnostics.py` reconstructs cost, excursion, timing, session, regime, and
  strategy diagnostics from recorded Phase 2 trades and historical M15 bars. It marks
  unavailable counterfactual evidence explicitly instead of inferring it.
- `phase3/dataset.py` creates chronological strategy-candidate observations using the
  same next-bar, bid/ask, spread, slippage, gap, stop, target, and time-exit behavior as
  `corrected_v2`.
- `phase3/candidate_quality.py` compares logistic regression, XGBoost, and LightGBM on
  purged rolling development folds. Calibration is chronological and separate from
  training. The previously inspected Phase 2 final period is excluded.
- `phase3/expected_value.py` returns `NO_TRADE` unless conservative net expected value
  remains positive after costs and an uncertainty margin.
- `phase3/risk.py` calculates broker-step virtual size and enforces virtual loss,
  drawdown, exposure, position-count, spread, slippage, and consecutive-loss gates.
- `phase3/paper.py` is an append-only SQLite event ledger with the only valid lifecycle:
  `CANDIDATE -> ACCEPTED -> VIRTUAL_OPEN -> VIRTUAL_CLOSED`. Replay is deterministic.
- The FastAPI/Next.js additions are read-only and label all account values as simulated.

## Feature flags

All flags default to `false`:

- `GOLDBOT_PHASE3_ENABLED`
- `GOLDBOT_PHASE3_DIAGNOSTICS_ENABLED`
- `GOLDBOT_PHASE3_CANDIDATE_ML_ENABLED`
- `GOLDBOT_PHASE3_EXPECTED_VALUE_ENABLED`
- `GOLDBOT_PHASE3_VIRTUAL_RISK_ENABLED`
- `GOLDBOT_PHASE3_PAPER_TRADING_ENABLED`
- `GOLDBOT_PHASE3_DASHBOARD_ENABLED`

Research commands are `goldbot phase3-diagnose` and `goldbot phase3-evaluate`. They
refuse to run until their explicit flags are enabled. Neither command sends orders.

## Interpretation limits

M15 OHLC cannot reveal intrabar event ordering. Historical Phase 2 records did not
persist rejected-candidate counterfactual paths or candidate-level strategy overlap.
The development-only ML experiment is not an untouched validation and cannot support
promotion. A newly accumulated future paper period is required.

The subsequent accounting, drift, tick-snapshot, and non-overlapping-selection audit is
documented in `docs/phase4_reliability_audit.md`.
