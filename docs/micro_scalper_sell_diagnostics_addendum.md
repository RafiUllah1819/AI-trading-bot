# Micro-Scalper SELL Diagnostics Research Addendum

Status: additional requirements for the existing micro-scalper audit and optimization plan.
Nothing in this document promotes a strategy or changes the protected XM demo executor.

## Safety boundary

- XM demo allowlisting, quote-freshness validation, spread protection, duplicate suppression,
  cooldown, maximum-position limits, broker-confirmed stop protection and 0.01-lot sizing remain
  mandatory.
- Original, directly reversed and confirmed-reversal variants remain independent shadow studies.
- No result may enable execution automatically. Promotion requires a separate, explicit review of
  fresh chronological evidence.
- Real-money execution, martingale, grid recovery and unprotected orders remain out of scope.

## Research questions

The audit must determine why SELL trades contribute a disproportionate share of losses. It must
separate and measure these competing explanations instead of assuming one is correct:

1. **Regime exposure:** SELL entries may occur in bullish, ranging or volatility-expansion regimes.
2. **Entry timing:** the momentum detector may enter after the downward move is already exhausted.
3. **Trade frequency:** repeated correlated SELL entries may overexpose a single market move.
4. **Implementation asymmetry:** bid/ask handling, direction mapping, stop/target conversion,
   slippage, M1 confirmation or duplicate logic may behave differently for SELL and BUY.
5. **Exit geometry:** losses may result from the target/stop relationship even when direction is
   useful.

The final report must classify every conclusion as a measured finding, an unresolved hypothesis or
an implementation defect.

## Broker-confirmed trade diagnostics

For every reconciled micro-scalper trade, retain the broker-confirmed entry and exit and calculate:

- signed and absolute price movement before entry over the detector window;
- MFE and MAE using executable quotes (BUY marked to bid, SELL marked to ask);
- timestamp and seconds-from-entry for both MFE and MAE;
- holding time and time to stop, target or other exit;
- the entry's percentile location inside the preceding short-term executable-price range;
- `near_short_term_high` and `near_short_term_low`, using a documented causal lookback and
  tolerance fixed before validation;
- whether pressure first reversed within fixed 2-, 5- and 10-second post-entry windows;
- time to first confirmed pressure reversal and pressure magnitude at reversal;
- spread at signal, spread at broker entry and spread at exit when available;
- requested versus broker-confirmed entry, stop, target and exit;
- entry and exit slippage, commission, swap, fees and net P&L;
- closed-M1 context, session, volatility bucket and deterministic market regime;
- count and spacing of same-direction entries in the preceding 5, 15 and 60 minutes.

All lookbacks must end at or before the decision timestamp. Post-entry fields are outcome
diagnostics only and may never become entry features for that same trade.

## Identical-event entry comparison

Create one immutable set of timestamped source momentum events. Evaluate all three approaches from
the same source events, quotes, costs, expiry rules and chronological splits:

### A. Original tick momentum

Trade in the detected pressure direction after the existing causal entry and safety gates.

### B. Direct reversal

Trade opposite the source direction at the same eligible decision time. This is a diagnostic
counterfactual, not evidence that the opposite side is profitable. A losing SELL must never be
counted automatically as a winning BUY; the reversed trade must be replayed with its own executable
ask/bid entry, spread, stop, target and subsequent path.

### C. Confirmed reversal

Stand aside at the original event. Enter the opposite direction only after a separately timestamped,
causal confirmation becomes available. Qualifying confirmations may be:

- momentum exhaustion followed by a persistent pressure reversal;
- a closed-price liquidity sweep and reclaim of a previously confirmed swing; or
- a non-repainting market-structure shift confirmed after its required candles close.

The report must identify which confirmation type triggered the candidate, its source pivot or
reference level, confirmation timestamp, availability timestamp, expiry and invalidation rule.
No future-confirmed pivot or incomplete candle may be used.

## Execution model

Replay and forward-shadow accounting must use:

- XM bid/ask quotes rather than midpoint fills;
- symbol tick size, tick value, volume step and broker stop constraints;
- configurable adverse entry and stop slippage;
- configurable latency with the fill taken from the first executable quote after latency;
- limit-style target behavior with no unearned favorable overshoot;
- adverse gap behavior at stops;
- commissions, swap and fees when supplied by the broker;
- the same 0.01-lot size, cooldown, position limit and duplicate rules for all approaches.

Missing tick history, commission data or quote synchronization must be reported as a limitation,
not silently replaced by optimistic assumptions.

## Chronological evaluation

1. Freeze event definitions, cost assumptions and diagnostic lookbacks on development data.
2. Use an earlier development segment for implementation and parameter selection.
3. Use a later validation segment for controlled comparison and sensitivity checks.
4. Use a final untouched chronological holdout exactly once after the analysis is frozen.
5. Report BUY and SELL independently and combined for every approach.
6. Report performance by session, market regime, volatility bucket and confirmation type.
7. Use block-bootstrap confidence intervals or another method that preserves temporal dependence.
8. Report sample sizes for every slice; mark small or unstable results `INCONCLUSIVE`.

Minimum outputs are trade count, win rate, average win, average loss, profit factor, expectancy,
net profit, maximum drawdown, maximum consecutive losses, exposure, MFE, MAE, time to MFE/MAE,
spread, slippage, costs and trade frequency.

## Diagnosis and decision rules

The final diagnosis must explicitly test whether losses are explained by:

- late entry (poor pre-entry move, entry near an extreme, rapid post-entry pressure reversal);
- directional bias (BUY/SELL asymmetry after identical costs and regimes);
- unfavorable exit geometry (useful MFE but negative realized expectancy);
- excessive correlated frequency; or
- a combination of these factors.

An experimental variant remains shadow-only unless fresh out-of-sample results show positive net
expectancy, acceptable drawdown, stable BUY/SELL and regime behavior, adequate sample size and an
uncertainty interval that supports the decision. More trades or a higher raw win rate alone are not
promotion evidence.

## Required artifacts

- Immutable source-event manifest with data and configuration hashes.
- Trade-level diagnostics in a versioned SQLite table or timestamped Parquet/JSON artifact.
- Separate development, validation and untouched-holdout reports.
- Gate-by-gate rejection counts and input-quality diagnostics.
- Original versus direct-reversal versus confirmed-reversal comparison on identical event IDs.
- Exact code version, feature flags, XM symbol specification and cost assumptions.
- Test output and a limitations section documenting unavailable broker or tick fields.

