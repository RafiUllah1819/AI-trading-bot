# XM/MT5 timestamp correction for the observed +7200s tick discrepancy

This is a **targeted quote-clock patch**, NOT a complete trading bot. Apply it to the latest project already containing the demo-execution and diagnostics patches. Back up your current files first.

Update matching paths from this ZIP, retaining `.env`, trade history, and databases.

The screenshot comparison on 12 November 2026 showed `time_msc` approximately 7200 seconds ahead of UTC. Only if that remains true on a fresh sample, add to `.env`:

```dotenv
GOLDBOT_MT5_TICK_TIMESTAMP_OFFSET_SECONDS=7200
```

Default remains 0 (fail closed). If your broker clock changes, remeasure and update; don't leave a stale offset in place. This patch adjusts **tick freshness checks only**, not broker orders, candle timestamps, or strategy indicator calculations.

Run `python -m pytest -q tests/test_quote_clock.py` and `python -m goldbot demo-diagnose` first. Close manual positions before testing execution so margin/position limits do not interfere. **Always require server-side SL/TP.**

This is not a verified live broker integration and does not guarantee orders or profits. If quote freshness now passes but orders remain blocked, use the diagnostic to inspect next reason.
