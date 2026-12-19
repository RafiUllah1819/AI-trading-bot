from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.validation import only_closed_bars
from goldbot.domain import Timeframe
from goldbot.experimental.fibonacci_engulfing import backtest_engulfing_fibonacci
from goldbot.safety.demo_guard import DemoAccountGuard

COUNTS = {
    Timeframe.M15: 4_000,
    Timeframe.M30: 2_000,
    Timeframe.H1: 1_000,
    Timeframe.H4: 300,
}
SCENARIOS: dict[str, tuple[float, float | None]] = {
    "target_1_dollar_no_protection": (1.0, None),
    "target_1_dollar_breakeven_at_0_5": (1.0, 0.5),
}


def _metrics(trades: pd.DataFrame, *, dollars_per_price_unit: float) -> dict[str, object]:
    if trades.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "profit_factor": None,
            "expectancy_r": 0.0,
            "total_r": 0.0,
            "maximum_drawdown_r": 0.0,
            "net_profit_usd": 0.0,
            "exit_counts": {},
        }
    values = trades["net_r"].to_numpy(dtype=float)
    gains = float(values[values > 0].sum())
    losses = abs(float(values[values < 0].sum()))
    equity = np.concatenate(([0.0], values.cumsum()))
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(trades)),
        "win_rate": round(float((values > 0).mean()), 4),
        "profit_factor": round(gains / losses, 4) if losses else None,
        "expectancy_r": round(float(values.mean()), 4),
        "total_r": round(float(values.sum()), 4),
        "maximum_drawdown_r": round(float(drawdown.max()), 4),
        "net_profit_usd": round(
            float(trades["net_price_move"].sum()) * dollars_per_price_unit, 2
        ),
        "exit_counts": dict(Counter(str(value) for value in trades["exit_reason"])),
    }


def main() -> None:
    settings = Settings()
    now = datetime.now(UTC)
    start = now - timedelta(days=28)
    report: dict[str, object] = {
        "generated_at": now.isoformat(),
        "period": {"start": start.isoformat(), "end": now.isoformat()},
        "mode": "READ_ONLY_RESEARCH",
        "strategy": "body_engulfing_fibonacci_midpoint_wick_stop",
        "target_price_distance": 1.0,
        "breakeven_trigger_price_distance": 0.5,
        "volume_lots": 0.01,
        "orders_available": False,
        "timeframes": {},
    }
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
    ) as gateway:
        guard = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers
        ).inspect_for_execution(gateway.account())
        if not guard.allowed:
            raise RuntimeError("demo verification failed: " + "; ".join(guard.reasons))
        spec = gateway.symbol_spec(settings.symbol)
        point = spec.point
        dollars_per_price_unit = spec.contract_size * 0.01
        results: dict[str, object] = {}
        for timeframe, count in COUNTS.items():
            bars = only_closed_bars(
                gateway.bars(settings.symbol, timeframe, count), timeframe, now=now
            )
            bars = bars.loc[pd.to_datetime(bars["time"], utc=True) >= pd.Timestamp(start)].copy()
            scenarios: dict[str, object] = {}
            for name, (target_distance, trigger_distance) in SCENARIOS.items():
                trades = backtest_engulfing_fibonacci(
                    bars,
                    timeframe,
                    expiry_bars=settings.fibonacci_engulfing_expiry_bars,
                    holding_bars=12,
                    point=point,
                    slippage_points=settings.phase1_slippage_points,
                    target_distance=target_distance,
                    breakeven_trigger_distance=trigger_distance,
                )
                trades["week"] = (
                    pd.to_datetime(trades["entry_time"], utc=True)
                    .dt.tz_localize(None)
                    .dt.to_period("W")
                    .astype(str)
                    if not trades.empty
                    else pd.Series(dtype=str)
                )
                scenarios[name] = {
                    "overall": _metrics(
                        trades, dollars_per_price_unit=dollars_per_price_unit
                    ),
                    "by_week": {
                        week: _metrics(
                            group, dollars_per_price_unit=dollars_per_price_unit
                        )
                        for week, group in trades.groupby("week", sort=True)
                    },
                }
            results[timeframe.value] = {"bars": int(len(bars)), "scenarios": scenarios}
        report["timeframes"] = results
    output_dir = Path("data/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"fibonacci_engulfing_protected_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"report": str(output), **report}, indent=2))


if __name__ == "__main__":
    main()
