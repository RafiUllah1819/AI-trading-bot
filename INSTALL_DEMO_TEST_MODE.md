# GoldBot opt-in unprotected demo test mode

**For brief broker order-routing checks on an explicitly allowlisted XM DEMO account only.** This mode does not validate profitability or remove strategy qualification rules. An unprotected trade can lose the entire demo account and may remain open after you stop the monitor.

## Install

Backup `src/goldbot/config.py` and `src/goldbot/execution/demo.py`. Copy the two updated files into their respective project paths. Keep your own `.env`, database, and strategy files.

This patch includes the prior configurable quote timestamp correction. If your previous test confirms the XM tick timestamp is 7200 seconds ahead of UTC, retain:

```dotenv
GOLDBOT_MT5_TICK_TIMESTAMP_OFFSET_SECONDS=7200
```

## Enable (demo only)

Add to `.env`:

```dotenv
GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED=true
GOLDBOT_DEMO_UNPROTECTED_TEST_MODE=true
GOLDBOT_DEMO_MAX_LOT=0.01
GOLDBOT_DEMO_MAX_OPEN_POSITIONS=1
```

Keep your `GOLDBOT_ALLOWED_DEMO_LOGINS` and `GOLDBOT_ALLOWED_DEMO_SERVERS` allowlists properly configured. Your `GOLDBOT_SYMBOL` must match the actual broker symbol (for example GOLD).

## Behavior

- Still requires a qualified, fresh signal, acceptable spread and entry proximity, valid signal-side stop/target geometry and reward/risk, broker authorization, demo account and account allowlists, no existing position, and duplicate prevention.
- Uses the broker minimum volume, capped by 0.01 lot (or a smaller configured maximum if allowed by broker).
- Bypasses the bot daily equity-loss veto and per-trade risk-budget sizing for this test mode.
- Sends `sl=0` (NO broker-side stop loss), keeps research candidate's TP. Trades remain open unless TP is reached or you close them manually. The existing strategy candidate still needs a valid hypothetical stop for calculating its eligibility.
- Does not bypass quote timestamp validation; it will still reject invalid data.
- **Never use on a real-money account.** Demo-only account enforcement is retained even in this test mode.

## Commands in Git Bash

```bash
cd /d/xauusd-ai-bot
./.venv/Scripts/python.exe -m goldbot demo-diagnose
./.venv/Scripts/python.exe -m goldbot demo-auto-monitor --poll-seconds 60 --confirm-demo-only
```

Stop the monitor with Ctrl+C. That does NOT close positions already opened. To restore protections set `GOLDBOT_DEMO_UNPROTECTED_TEST_MODE=false` and restart the monitor. Also manually inspect or close existing demo positions because restoring the switch does not retroactively attach a stop-loss.

## Tests

```bash
python -m pytest -q tests/test_demo_execution.py tests/test_quote_clock.py
```

This patch is verified by mocked MT5 tests, not an actual XM demo order fill. If MT5 rejects any orders, inspect the broker retcode and diagnostic output before retrying.
