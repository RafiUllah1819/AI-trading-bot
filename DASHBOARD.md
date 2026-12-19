# Local Gold Bot Dashboard

The dashboard is a local, read-only operating view for the XAUUSD demo system. It displays the current gold quote, multi-timeframe analysis, BUY/SELL/NO TRADE decision, conditional trade plan, backtest metrics, model validation state, shadow results, and audit events.

It deliberately has no order buttons and exposes no order API. Automated execution remains disabled until the separate demo-only execution phase is implemented and validated.

## Start everything

From PowerShell in the project directory:

```powershell
.\scripts\start_dashboard.ps1
```

Then open <http://127.0.0.1:3000>.

The script starts only missing services, so it can be run again safely. It also verifies the API, demo-account flag, order lock, and web response before reporting success.

## Manual start

API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn goldbot.api.main:app --host 127.0.0.1 --port 8000
```

Dashboard, in a second PowerShell window:

```powershell
cd .\apps\dashboard
npm run dev -- --hostname 127.0.0.1 --port 3000
```

Shadow monitor, in a third PowerShell window:

```powershell
.\.venv\Scripts\goldbot.exe shadow-monitor --poll-seconds 60
```

## Safety contract

- MT5 account must pass the strict DEMO verification guard.
- The current dashboard API is read-only.
- `orders_available` must remain `false` in `/api/health`.
- A model that fails walk-forward edge requirements stays unpromoted.
- `NO_TRADE` is a normal and preferred result when quality gates are not satisfied.
