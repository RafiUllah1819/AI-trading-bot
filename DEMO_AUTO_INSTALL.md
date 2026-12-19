# GoldBot — XM/MT5 DEMO-ONLY automatic execution (opt-in)

## Scope

This patch adds a separate `goldbot demo-auto-monitor` command. It is **not** activated
by your existing `start_dashboard.ps1` script and does **not** modify the original
read-only signal monitor, FastAPI pages, strategies, model-promotion rules, or
backtest results. Live/real accounts are rejected, even if a user accidentally
sets the feature flag.

Your prior historical strategy performance was negative. Automated demo execution
is for **research and verification**, not evidence of a profitable strategy.

## Installation (Windows / Git Bash)

Back up `D:\xauusd-ai-bot` and extract this ZIP into that project, keeping
its folder hierarchy. Your existing `.env`, databases, and research files must
be preserved. Open MT5 logged in to a **DEMO** account and enable Algo Trading.

In the project's existing `.env`, append ONLY the entries below (replace
login and server with their actual values):

```dotenv
GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED=true
GOLDBOT_ALLOWED_DEMO_LOGINS=[12345678]
GOLDBOT_ALLOWED_DEMO_SERVERS=["YourDemoServerName"]
# Optional: defaults are intentionally conservative
GOLDBOT_DEMO_RISK_FRACTION=0.0025
GOLDBOT_DEMO_MAX_OPEN_POSITIONS=1
GOLDBOT_DEMO_MAX_LOT=0.01
GOLDBOT_DEMO_DAILY_EQUITY_LOSS_FRACTION=0.01
```

**Do not copy the example login/server**. Keep the allowlists exactly aligned
with the account displayed by `goldbot status`. If your account is not USD,
execution will refuse it.

One-time environment setup:

```bash
cd /d/xauusd-ai-bot
./.venv/Scripts/python.exe -m pip install -e '.[mt5,dashboard,dev]'
```

You may continue to start the UI using your `start_dashboard.ps1` script.
In a **separate Git Bash terminal**, run the demo order monitor:

```bash
cd /d/xauusd-ai-bot
./.venv/Scripts/python.exe -m goldbot demo-auto-monitor --poll-seconds 60 --confirm-demo-only
```

Stop with Ctrl+C. To disable new orders immediately, stop this process AND set
`GOLDBOT_DEMO_AUTO_EXECUTION_ENABLED=false`; existing demo orders retain their
broker-side SL and TP and should be managed in MT5.

**Only run one instance** of demo-auto-monitor. The normal `signal-monitor` can
remain read-only, but running multiple monitor processes is unnecessary.

## Safety checks before sending any order

- DEMO trade mode=0, account/terminal Algo Trading enabled and exact demo login
  and server both on allowlists.
- Existing qualified signal, fresh closed-candle timestamp and unexpired setup.
- Live quote age <=15 seconds; acceptable current spread.
- Live BUY ask/SELL bid close to original signal entry (default <=$1.00 and <=0.2R).
- Valid stop/target geometry, broker stop minimum and >= configured reward/risk
  computed at **current executable price**.
- USD-account tick-value position sizing, max 0.25% equity risk by default,
  maximum 0.01 lots; never round UP to broker minimum if it breaches risk budget.
- No more than one open position on this symbol, and 1% maximum daily observed
  equity decline from the first recorded daily execution check.
- SQLite submission reservation before `order_send` blocks duplicate submissions
  across restarts and across different strategies in the same 15-minute candle.
- Broker `order_check` must pass before `order_send`; all submissions are audited.

When broker minimum 0.01-lot risk exceeds the fixed risk allowance, **the bot
will skip the opportunity**. On a ~$1,000 USD account this may happen frequently
for XAUUSD. The system does not weaken risk controls to force trades.

This engine submits only market entries with broker-side SL and TP. It does not
implement trailing stops, dynamic closing, or recovery after outages. It does
not consider research-only signal quality scores to be win probabilities.

## Test

```bash
cd /d/xauusd-ai-bot
./.venv/Scripts/python.exe -m pytest -q tests/test_demo_execution.py
```

Account/order semantics were unit-tested using MT5 fakes; **live XM terminal
execution has not been verified here**, and there is no guaranteed profitability.
