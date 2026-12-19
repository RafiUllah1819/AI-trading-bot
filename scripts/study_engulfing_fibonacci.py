from __future__ import annotations

import json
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

TIMEFRAME_COUNTS = {
    Timeframe.M15: 10_000,
    Timeframe.M30: 5_000,
    Timeframe.H1: 3_000,
    Timeframe.H4: 700,
}


def _confidence_interval(values: np.ndarray) -> list[float] | None:
    if len(values) < 10:
        return None
    rng = np.random.default_rng(20261119)
    block = min(5, len(values))
    estimates: list[float] = []
    for _ in range(1_000):
        sample: list[float] = []
        while len(sample) < len(values):
            start = int(rng.integers(0, max(1, len(values) - block + 1)))
            sample.extend(values[start : start + block].tolist())
        estimates.append(float(np.mean(sample[: len(values)])))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return [round(float(low), 4), round(float(high), 4)]


def _metrics(trades: pd.DataFrame) -> dict[str, object]:
    if trades.empty:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "profit_factor": None,
            "expectancy_r": 0.0,
            "total_r": 0.0,
            "maximum_drawdown_r": 0.0,
            "expectancy_95pct_block_bootstrap": None,
        }
    values = trades["net_r"].to_numpy(dtype=float)
    gains = float(values[values > 0].sum())
    losses = abs(float(values[values < 0].sum()))
    equity = np.concatenate(([0.0], values.cumsum()))
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(values)),
        "wins": int((values > 0).sum()),
        "losses": int((values < 0).sum()),
        "win_rate": round(float((values > 0).mean()), 4),
        "profit_factor": round(gains / losses, 4) if losses else None,
        "expectancy_r": round(float(values.mean()), 4),
        "total_r": round(float(values.sum()), 4),
        "maximum_drawdown_r": round(float(drawdown.max()), 4),
        "expectancy_95pct_block_bootstrap": _confidence_interval(values),
    }


def main() -> None:
    settings = Settings()
    now = datetime.now(UTC)
    start = now - timedelta(days=90)
    development_end = start + timedelta(days=60)
    report: dict[str, object] = {
        "generated_at": now.isoformat(),
        "mode": "READ_ONLY_RESEARCH",
        "strategy": "closed_body_engulfing_fibonacci_0.50_retracement",
        "version": "0.1.0-research",
        "period": {
            "start": start.isoformat(),
            "development_end": development_end.isoformat(),
            "end": now.isoformat(),
        },
        "assumptions": {
            "reward_risk": settings.fibonacci_engulfing_reward_risk,
            "setup_expiry_bars": settings.fibonacci_engulfing_expiry_bars,
            "maximum_holding_bars": 12,
            "slippage_points_each_side": settings.phase1_slippage_points,
            "same_bar_stop_and_target": "STOP_FIRST_CONSERVATIVE",
            "one_position_per_timeframe": True,
        },
        "timeframes": {},
        "orders_available": False,
    }
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        guard = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers
        ).inspect_for_execution(account)
        if not guard.allowed:
            raise RuntimeError("demo account verification failed: " + "; ".join(guard.reasons))
        spec = gateway.symbol_spec(settings.symbol)
        results: dict[str, object] = {}
        for timeframe, count in TIMEFRAME_COUNTS.items():
            bars = only_closed_bars(
                gateway.bars(settings.symbol, timeframe, count), timeframe, now=now
            )
            bars = bars.loc[pd.to_datetime(bars["time"], utc=True) >= pd.Timestamp(start)].copy()
            trades = backtest_engulfing_fibonacci(
                bars,
                timeframe,
                reward_risk=settings.fibonacci_engulfing_reward_risk,
                expiry_bars=settings.fibonacci_engulfing_expiry_bars,
                holding_bars=12,
                point=spec.point,
                slippage_points=settings.phase1_slippage_points,
            )
            if trades.empty:
                development = trades
                out_of_sample = trades
            else:
                entry_times = pd.to_datetime(trades["entry_time"], utc=True)
                development = trades.loc[entry_times < pd.Timestamp(development_end)]
                out_of_sample = trades.loc[entry_times >= pd.Timestamp(development_end)]
            oos_metrics = _metrics(out_of_sample)
            interval = oos_metrics["expectancy_95pct_block_bootstrap"]
            credible = (
                int(oos_metrics["trades"]) >= 30
                and isinstance(interval, list)
                and float(interval[0]) > 0
                and float(oos_metrics["profit_factor"] or 0) > 1
            )
            results[timeframe.value] = {
                "bars": int(len(bars)),
                "development": _metrics(development),
                "out_of_sample": oos_metrics,
                "by_direction_out_of_sample": {
                    direction: _metrics(out_of_sample.loc[out_of_sample["direction"] == direction])
                    for direction in ("BUY", "SELL")
                },
                "status": "SUPPORTED" if credible else "INCONCLUSIVE",
            }
        report["timeframes"] = results
    supported = [name for name, value in results.items() if value["status"] == "SUPPORTED"]
    report["recommendation"] = (
        {"status": "SUPPORTED_FOR_CONTINUED_SHADOW_TESTING", "timeframes": supported}
        if supported
        else {
            "status": "INCONCLUSIVE",
            "timeframes": [],
            "reason": "No timeframe has sufficiently precise positive out-of-sample evidence.",
        }
    )
    output_dir = Path("data/reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"fibonacci_engulfing_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"report": str(output), **report}, indent=2, default=str))


if __name__ == "__main__":
    main()
