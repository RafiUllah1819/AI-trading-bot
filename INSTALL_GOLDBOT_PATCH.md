# GoldBot: chart, entry diagnostics and virtual observations

This patch is based on `New folder (9)(1).zip` and contains **only changed/new files**. It does not include credentials, `.env`, data or databases.

## Install on Windows
1. Back up your existing project.
2. Extract this ZIP **into the project root**, preserving the `src/`, `apps/`, and `tests/` paths. Replace the matching files.
3. Keep your existing `.env`, account settings and databases.
4. From the project root, run `python -m pip install -e ".[mt5,dashboard,dev]"` if dependencies aren't already installed.
5. Start the API: `uvicorn goldbot.api.main:app --reload`.
6. In a second terminal: `cd apps/dashboard` then `npm run dev`.
7. In a third terminal **from the project root**: `goldbot signal-monitor --poll-seconds 60`.
8. Open http://127.0.0.1:3000. The chart is directly under the header, above **DEMO SAFETY ENFORCED**. Check http://127.0.0.1:8000/api/chart?timeframe=M15&limit=100 if it is blank.

## New behavior
- Read-only MT5 candlestick chart: M5/M15/M30/H1/H4, 15-second refresh, qualified research overlays.
- Each qualified experimental candidate gets an independent **market entry check**: `MISSED_ENTRY`, `AWAY_FROM_ENTRY`, `SPREAD_TOO_WIDE`, `RECHECK_TRIGGER`, etc. This does **not** change historical research qualification or permit orders.
- `Unique current setups` groups qualified candidates by their existing `setup_group_id`, rather than counting every strategy as a separate trade.
- The continuous signal monitor writes **independent strategy virtual observations** to `data/experimental_virtual_observations.sqlite`. One observation at a time; avoids duplicate group entries; closes observations on later bid/ask snapshots; halts new observations after -2R closed on the UTC day. Dashboard shows separate totals. These are **indicative observations, not actual fills or broker P&L**. The existing Phase 3 portfolio is unchanged and may still say Disabled.
- Stale MT5 M5 bars or quotes halt the monitoring cycle. No real broker order sending is added.

## Important limitations
- Virtual observation fills are simplified snapshots; they can miss stop/target crossings between polls, gaps, commission and slippage. **Do not treat the virtual R results as validated profitability**.
- `RECHECK_TRIGGER` only means current quote remains near a research entry and its instantaneous R:R is sufficient; it is **not** an executable trade approval.
- This environment cannot connect to your Windows MT5 or validate your Next.js build without npm packages. Check the API and chart on your machine.
- Keep broker trading disabled. Historical baseline expectancy was negative.

## Tests
`python -m pytest -q --ignore=tests/test_tick_snapshots.py`

The tick snapshot suite requires `pyarrow` in this environment. Install it to run the entire suite.
