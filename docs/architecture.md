# Architecture

## Phase 1 data flow

```text
MT5 terminal
   -> read-only gateway
   -> closed-bar filter and validation
   -> H4/H1/M15 feature calculation
   -> regime / confirmation / entry assessment
   -> BUY / SELL / WAIT / NO_TRADE advisory result
   -> JSON audit record and console output
```

The MT5 gateway deliberately exposes no order method. This creates a hard separation between
market analysis and the future execution boundary.

## Decision semantics

- `BUY` / `SELL`: a technically complete candidate, not an executed order.
- `WAIT`: directional context exists but entry confirmation is incomplete.
- `NO_TRADE`: the market is invalid, conflicted, stale, or insufficiently supported.

Phase 1 produces a transparent technical score. It must not be displayed as a probability.
Probability output will be enabled only after out-of-fold ensembling and disjoint calibration.

## Future ML flow

```text
Technical candidate
   -> long/short XGBoost and LightGBM quality models
   -> out-of-fold stacking model
   -> probability calibration
   -> uncertainty and drift filters
   -> expected-value policy
   -> risk and market-quality vetoes
```

## Future execution boundary

Immediately before any future demo order, the system must re-read account information and
require all of the following:

1. Numeric MT5 trade mode equals demo.
2. Login is explicitly allowlisted.
3. Server is explicitly allowlisted.
4. Terminal and expert trading permissions are enabled.
5. Kill switch, risk, spread, freshness, volatility, and news gates pass.
6. MT5 `order_check` succeeds.

Failure or missing information always means refusal.

