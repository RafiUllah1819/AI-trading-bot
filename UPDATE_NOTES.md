# GoldBot reviewed update — 2026-11-11

This is a clean source-code package built from `New folder (9).zip` plus the latest reviewed independent-strategy feed patch. It does **not** contain the original ZIP's bulky caches, dependencies, snapshots, reports, or any private `.env` values. Preserve your existing `.env` and historical data when updating.

## Verified issues

1. The existing `phase3/auto_paper.py` automatically trades **virtual** positions using the conservative Phase 1 analyzer, not the independent experimental feed. No MT5 broker order placement exists in the project.
2. The previous feed filtered out many incomplete/no-direction strategy evaluations before journaling. All evaluated strategies now remain visible as `DEVELOPING`/`REJECTED` observations, not executable setups.
3. An experimental-feed exception previously caused the entire `/api/overview` live-state to show offline, hiding a working conservative analyzer. The feed error is now reported separately in the dashboard.
4. The reviewed independent-strategy confirmation fix is preserved. Two observations of the same strategy do not count as separate confirmation.

## New continuous signal monitoring

Install Python dependencies from pyproject.toml, enable experimental strategy flags in your existing `.env`, and run:

```bash
python -m pip install -e '.[mt5,dashboard,dev]'
goldbot signal-monitor --poll-seconds 60
```

The monitor reads MT5 **demo** candles, evaluates independent strategies, stores all candidates and prints qualification and rejection counts. It does not place MT5 orders. Start the API and dashboard separately as before. Keep the monitor running in a dedicated terminal; stop with Ctrl+C.

## Verification performed

- `pytest -q --ignore=tests/test_tick_snapshots.py`: **99 passed** in this environment.
- Full suite without exclusion is blocked by missing `pyarrow` in the test environment. `pyarrow` is already declared as a dependency in pyproject.toml.
- `compileall` passed.
- Next.js TypeScript/build was not executed because node_modules were not installed.
- Live MT5 execution and live market signals were not tested here.

## Safety and scope

The user's account type was not confirmed. This update does not send real or demo broker orders. The historical dashboard results (profit factor < 1, negative expectancy) do not support promotion to unattended real-money execution. A separate demo-only broker execution adapter with order lifecycle tests, risk controls and explicit account verification is needed before broker auto-trading can be considered safe.

## Second review: monitoring reliability

- The monitor now takes one UTC evaluation timestamp and uses it consistently when selecting closed candles.
- It rejects stale M5 data (last closed M5 bar older than 20 minutes) instead of presenting an old market observation as current. During market closures this is expected and no new signal is generated.
- The monitoring result includes the last M5 close timestamp and its age in seconds.
- `.env.example` now documents the independent feed switches. They remain disabled by default. To enable independent research monitoring, set `GOLDBOT_EXPERIMENTAL_SIGNAL_FEED_ENABLED=true`, `GOLDBOT_EXPERIMENTAL_PHASE5_FEED_ENABLED=true`, `GOLDBOT_EXPERIMENTAL_PHASE2_FEED_ENABLED=true`, and `GOLDBOT_EXPERIMENTAL_INTRADAY_CONFIRMATION_ENABLED=true` in your own `.env`.
- New stale-data regression test added. Focused test suite: **100 passed** (`pytest -q --ignore=tests/test_tick_snapshots.py`).
- No automatic MT5 broker orders were added. Do not use this as a live auto-trading implementation.

## Micro-scalper entry-quality correction — 2026-11-23

Three broker-confirmed BUY stop-outs (tickets `1093281909`, `1093293257` and
`1093365468`) were reconstructed from XM ticks. Two entries occurred at or above the 95th
percentile of their causal 15-second range; the remaining entry passed with only `0.636` pressure,
just above the original `0.62` detector threshold. Their maximum favorable moves were approximately
`$0.46`, `-$0.07` and `$0.58`, so none approached the configured `$4` target. Broker SL attachment
and fills were verified; entry slippage was negligible and stop slippage was `$0.03-$0.17`.

An opt-in demo entry-quality filter now records and rejects:

- `ENTRY_QUALITY_PRESSURE_BELOW_MINIMUM` below absolute pressure `0.70`;
- `ENTRY_QUALITY_NEAR_SHORT_TERM_EXTREME` for BUY at/above 95% or SELL at/below 5% of the
  causal detector range; and
- `POST_STOP_COOLDOWN_ACTIVE` for five minutes after a broker-confirmed stop.

Winning-trade comparison found that two of four `$4` winners also entered above the 95th
percentile of the same causal range. Consequently, the extreme-location condition is warning-only
in the active local demo configuration and is recorded as
`ENTRY_NEAR_SHORT_TERM_EXTREME_WARNING`. Pressure `0.70` and the five-minute post-stop gate remain
mandatory. A pullback/retest rule must be evaluated in shadow before it can replace this warning.

## Reverse-only XM demo experiment — 2026-11-23

At the user's explicit request, the local demo execution strategy is now configurable as
`ORIGINAL` or `REVERSED`, with source defaults remaining `ORIGINAL`. The local `.env` selects
`REVERSED`: an otherwise qualified BUY pressure event submits a protected SELL candidate, and an
otherwise qualified SELL pressure event submits a protected BUY candidate. The original signal
direction, final broker direction and strategy identifier are stored separately in the audit
journal. Duplicate reverse-shadow collection is disabled while reverse broker execution is active.

This change does not promote the strategy or claim profitability. Today's reverse-shadow evidence
was negative. XM demo verification, fresh quotes, spread checks, direction controls, one-position
limit, duplicate prevention, 0.01 lot, `$4` TP, `$6` broker SL, pressure `0.70` and five-minute
post-stop cooldown remain mandatory.

The switches default to disabled in source and are explicitly enabled in the local demo `.env`.
They do not change demo allowlisting, 0.01-lot sizing, `$4` TP, `$6` broker SL, quote freshness,
spread, duplicate or position-limit protections. This correction is based on three observed losses
and remains experimental; it is not evidence of profitability.
