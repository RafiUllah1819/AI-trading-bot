# Weighted indicator research patch

Replace only the matching paths in your existing project:
- `src/goldbot/experimental/strategies.py`
- `src/goldbot/experimental/feed.py`
- `tests/test_experimental_strategies.py`

This is based on `goldbot_reviewed_monitor_update_v2.zip`; do not apply over an older incompatible project without reviewing the diff.

## Behavior
- Adds an independent `WEIGHTED_RESEARCH` feed for M5, M15 and M30, alongside existing strict momentum, confluence, Phase 2 and Phase 5 strategies.
- EMA alignment weight 0.35; MACD sign 0.30; RSI zone 0.20; ADX >=18 weight 0.15. A score >=0.70 can form a research candidate, with a directional EMA or MACD trigger.
- Scores are NOT win probabilities and 0.70 is an unvalidated research threshold.
- Original execution gates for spread, broker stop distance, entry/SL/TP geometry, and minimum R:R remain.
- Higher timeframe disagreement is reported as a warning, not a veto for this strategy.
- Requires `experimental_signal_feed_enabled` and `experimental_intraday_confirmation_enabled` in settings.
- Feed is research-only and never sends broker orders.
- No guarantee of more qualified signals or profitability.

## Validation
- `PYTHONPATH=src python -m pytest -q --ignore=tests/test_tick_snapshots.py` passed (103 tests).
- Tick snapshot tests excluded because pyarrow is unavailable in this environment.
- Live MT5, real-time candles, dashboard production build, and profitability NOT verified.

## Start
Restart the FastAPI backend and `goldbot signal-monitor --poll-seconds 60` after replacing files. Back up the project and preserve .env and databases.
