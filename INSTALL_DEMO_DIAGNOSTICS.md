# GoldBot: demo-trading diagnostics and BUY/SELL verification

## Scope

This patch is for your existing XM **DEMO** execution module. It adds precise non-execution diagnostics, a safe `demo-diagnose` CLI command, and tests confirming that both BUY and SELL order branches work. It **does not change or promote trading strategies**, does not guarantee more trades or profits, and does not override safety rules. It requires the previous `GoldBot_DEMO_Auto_Execution_Patch.zip` to be installed already (the CLI and execution modules must exist).

## Install

Back up `D:\xauusd-ai-bot`. Copy these files over the same relative paths:

- `src/goldbot/execution/demo.py`
- `src/goldbot/cli.py`
- `tests/test_demo_execution.py`

Do not overwrite `.env`, historic data, the MT5 account configuration or your dashboard.

In Git Bash, from the project root:

```bash
cd /d/xauusd-ai-bot
./.venv/Scripts/python.exe -m pip install -e '.[mt5,dashboard,dev]'
./.venv/Scripts/python.exe -m pytest -q tests/test_demo_execution.py
```

## Check without placing ANY orders

With MT5 running on the exact allowlisted XM demo login/server, run:

```bash
./.venv/Scripts/python.exe -m goldbot demo-diagnose
```

This calls the read-only independent-strategy signal cycle, checks live entry feasibility, and **does not call `order_send`**. It prints `qualified_by_direction` (BUY/SELL), `qualified_by_strategy` and `demo_execution` with a detailed skip reason. To inspect the symbol and guard conditions:

```bash
./.venv/Scripts/python.exe -m goldbot status
```

Review the exact symbol from MT5 Market Watch (`GOLD` for the screenshots, not necessarily `XAUUSD`) and verify your existing `.env` has `GOLDBOT_SYMBOL=GOLD` when your broker's symbol is `GOLD`. Never paste account passwords into support chats. The account allowlist must match the demo account exactly.

To allow actual **demo** auto-orders, **after** verifying the diagnostics and safety setup, use the previous command:

```bash
./.venv/Scripts/python.exe -m goldbot demo-auto-monitor --poll-seconds 60 --confirm-demo-only
```

The above command is separate from the UI. It places a demo market order *only if* a qualified setup is fresh and still meets stop/target, current quote, risk-budget, broker min-lot, account permission, duplicate and daily loss gates. This code cannot be considered tested with real XM fills until verified on your own Windows demo terminal.

## Important market interpretation

A multi-hour bearish trend can coexist with a sharp M5/M15 upward correction. This is NOT sufficient proof of a BUY entry. This patch does not force BUY signals or make a reversal claim from chart appearance alone. Strategy improvements require chronological, out-of-sample testing with realistic XM commissions/spread and slippage. The baseline backtest in your dashboard was unprofitable, so keep all execution restricted to the demo account.
