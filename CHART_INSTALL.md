# GoldBot XM/MT5 chart patch

Copy the seven files in this ZIP into the corresponding paths in your latest project. Do not replace your `.env`, databases, strategy files, or historical records.

Updated:
- `src/goldbot/domain.py` — M30 timeframe enum
- `src/goldbot/data/mt5_gateway.py` — MT5 M30 timeframe mapping
- `src/goldbot/data/validation.py` — M30 candle-close duration
- `src/goldbot/api/main.py` — read-only `/api/chart` endpoint with 30–500 closed candles
- `apps/dashboard/app/LiveChart.tsx` — interactive broker candlestick chart
- `apps/dashboard/app/page.tsx` — chart section integration
- `apps/dashboard/app/globals.css` — chart styling

Start MT5 demo terminal and existing Python API (`uvicorn goldbot.api.main:app --reload`), then dashboard (`cd apps/dashboard && npm run dev`).

Check `http://127.0.0.1:8000/api/chart?timeframe=M15&limit=100` for JSON OHLC. Open dashboard at `http://127.0.0.1:3000`.

Chart uses SVG React, **not TradingView's Lightweight Charts library**. No new npm dependencies. Prices are from MT5 and all bars are closed; updates poll every 15 seconds. Qualified signals are overlaid only when their timestamps are in the visible candle window. The chart cannot send trades.

Validation: Python syntax compiled and FastAPI chart route imported. Live MT5 terminal and Next.js build cannot be tested in this environment. Before deploying, run your existing test suite and `npm run typecheck`.
