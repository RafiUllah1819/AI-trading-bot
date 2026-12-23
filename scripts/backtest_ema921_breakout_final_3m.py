"""Read-only 90-day replay of EMA 9/21 Breakout Final.

The installed shadow strategy is not modified.  This replay compares its $0.50
structure buffer with an exact pullback-swing stop, both at 1R.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.validation import only_closed_bars
from goldbot.domain import Timeframe
from goldbot.experimental.ema921_breakout_final import (
    MAX_RISK,
    STOP_BUFFER,
    _pending_breakout_arrays,
)
from goldbot.features.indicators import ema
from goldbot.safety.demo_guard import DemoAccountGuard

LOOKBACK_DAYS = 90
WARMUP_DAYS = 14
REQUEST_BARS = 35_000
LOT = 0.01
SLIPPAGE = 0.05


def _metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    pnl = np.asarray([float(trade["pnl_usd"]) for trade in trades], dtype=float)
    if not len(pnl):
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": None,
            "net_pnl_usd": 0.0, "profit_factor": None, "expectancy_usd": None,
            "max_drawdown_usd": 0.0,
        }
    gains = float(pnl[pnl > 0].sum())
    losses = float(-pnl[pnl < 0].sum())
    equity = np.r_[0.0, pnl.cumsum()]
    drawdown = np.maximum.accumulate(equity) - equity
    rng = np.random.default_rng(921)
    bootstrap = rng.choice(pnl, size=(10_000, len(pnl)), replace=True).mean(axis=1)
    return {
        "trades": int(len(pnl)),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
        "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
        "net_pnl_usd": round(float(pnl.sum()), 2),
        "profit_factor": round(gains / losses, 3) if losses else None,
        "expectancy_usd": round(float(pnl.mean()), 3),
        "expectancy_95pct_bootstrap": [
            round(float(np.quantile(bootstrap, 0.025)), 3),
            round(float(np.quantile(bootstrap, 0.975)), 3),
        ],
        "average_win_usd": round(float(pnl[pnl > 0].mean()), 2) if (pnl > 0).any() else None,
        "average_loss_usd": round(float(pnl[pnl < 0].mean()), 2) if (pnl < 0).any() else None,
        "max_drawdown_usd": round(float(drawdown.max()), 2),
    }


def _replay(
    frame: pd.DataFrame,
    *,
    start: datetime,
    point: float,
    tick_size: float,
    tick_value_profit: float,
    tick_value_loss: float,
    stops_level: int,
    max_spread_points: float,
    buffered: bool,
) -> dict[str, Any]:
    fast = ema(frame["close"].astype(float), 9).to_numpy()
    slow = ema(frame["close"].astype(float), 21).to_numpy()
    high_values = frame["high"].astype(float).to_numpy()
    low_values = frame["low"].astype(float).to_numpy()
    close = frame["close"].astype(float).to_numpy()
    opened = frame["open"].astype(float).to_numpy()
    times = pd.to_datetime(frame["time"], utc=True)
    handled: datetime | None = None
    busy_until = -1
    trades: list[dict[str, Any]] = []
    rejected = {"spread": 0, "stop_invalid": 0, "structure_risk_over_20": 0}

    for index in range(30, len(frame)):
        if index <= busy_until or frame.iloc[index]["time"] < start:
            continue
        setup = _pending_breakout_arrays(
            fast, slow, high_values, low_values, close, opened, times, index,
        )
        if setup is None or (handled is not None and handled >= setup.formed_at):
            continue
        buy = setup.side == "BUY"
        sign = 1 if buy else -1
        bar = frame.iloc[index]
        broken = float(bar["high"]) > setup.level if buy else float(bar["low"]) < setup.level
        if not broken:
            continue
        handled = setup.formed_at
        spread_points = float(bar["spread"])
        if spread_points > max_spread_points:
            rejected["spread"] += 1
            continue
        spread = spread_points * point
        trigger_bid = max(setup.level, float(bar["open"])) if buy else min(
            setup.level, float(bar["open"]),
        )
        entry = trigger_bid + (spread if buy else 0.0) + sign * SLIPPAGE
        stop = setup.stop if buffered else setup.stop + sign * STOP_BUFFER
        risk = sign * (entry - stop)
        if not np.isfinite(risk) or risk <= stops_level * point:
            rejected["stop_invalid"] += 1
            continue
        if risk > MAX_RISK:
            rejected["structure_risk_over_20"] += 1
            continue
        target = entry + sign * risk
        exit_index = index
        exit_price = entry
        reason = "OPEN"
        for j in range(index, len(frame)):
            observed = frame.iloc[j]
            observed_spread = float(observed["spread"]) * point
            executable_low = float(observed["low"]) + (
                observed_spread if not buy else 0.0
            )
            executable_high = float(observed["high"]) + (
                observed_spread if not buy else 0.0
            )
            # M5 cannot reveal whether the breakout or reversal happened first. Stop-first is
            # intentionally conservative when both levels appear in the same candle.
            if (executable_low <= stop) if buy else (executable_high >= stop):
                exit_price = stop - sign * SLIPPAGE
                exit_index = j
                reason = "SL"
                break
            if (executable_high >= target) if buy else (executable_low <= target):
                exit_price = target - sign * SLIPPAGE
                exit_index = j
                reason = "TP"
                break
        if reason == "OPEN":
            busy_until = len(frame)
            continue
        move = sign * (exit_price - entry)
        tick_value = tick_value_profit if move >= 0 else tick_value_loss
        pnl = move / tick_size * tick_value * LOT
        trades.append({
            "opened_at": pd.Timestamp(bar["time"]).isoformat(),
            "closed_at": pd.Timestamp(frame.iloc[exit_index]["time"]).isoformat(),
            "side": setup.side,
            "entry": round(entry, 3),
            "stop": round(stop, 3),
            "target": round(target, 3),
            "status": reason,
            "pnl_usd": round(pnl, 2),
        })
        busy_until = exit_index

    months: dict[str, list[dict[str, Any]]] = {}
    for trade in trades:
        months.setdefault(trade["opened_at"][:7], []).append(trade)
    return {
        "stop_rule": "$0.50 beyond pullback swing" if buffered else "exact pullback swing",
        "reward_risk": 1.0,
        "rejected": rejected,
        "overall": _metrics(trades),
        "buy": _metrics([trade for trade in trades if trade["side"] == "BUY"]),
        "sell": _metrics([trade for trade in trades if trade["side"] == "SELL"]),
        "monthly": {month: _metrics(rows) for month, rows in sorted(months.items())},
        "trades": trades,
    }


def main() -> None:
    settings = Settings()
    end = datetime.now(UTC)
    start = end - timedelta(days=LOOKBACK_DAYS)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        check = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers,
        ).inspect_for_execution(account)
        if account is None or not check.allowed:
            raise ValueError("Verified XM demo account is required for this read-only replay")
        spec = gateway.symbol_spec(settings.symbol)
        bars = only_closed_bars(
            gateway.bars(settings.symbol, Timeframe.M5, REQUEST_BARS),
            Timeframe.M5,
            now=end,
        )
    frame = bars.loc[bars["time"] >= start - timedelta(days=WARMUP_DAYS)].reset_index(drop=True)
    common = {
        "start": start,
        "point": spec.point,
        "tick_size": spec.tick_size,
        "tick_value_profit": spec.tick_value_profit or spec.tick_value,
        "tick_value_loss": spec.tick_value_loss or spec.tick_value,
        "stops_level": spec.stops_level,
        "max_spread_points": settings.max_spread_points,
    }
    report = {
        "strategy": "EMA 9/21 Breakout Final",
        "period": [start.isoformat(), end.isoformat()],
        "server": account.server,
        "runtime_changed": False,
        "assumptions": {
            "timeframe": "M5",
            "signal": "EMA alignment, completed pullback, break of pre-pullback extreme",
            "ema_touch": "optional",
            "entry": "first M5 breakout price plus recorded spread and $0.05 slippage",
            "target": "1R",
            "same_bar_ambiguity": "stop first",
            "position_limit": "one at a time",
            "lot": LOT,
            "commission_swap": "zero; recorded XM spread and explicit slippage included",
        },
        "buffered_structure_stop": _replay(frame, buffered=True, **common),
        "exact_structure_stop": _replay(frame, buffered=False, **common),
    }
    output = Path("data/reports") / f"ema921_breakout_final_3m_{end:%Y%m%dT%H%M%SZ}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(output.resolve()),
        "period": report["period"],
        "buffered_structure_stop": {
            key: report["buffered_structure_stop"][key]
            for key in ("overall", "buy", "sell", "monthly", "rejected")
        },
        "exact_structure_stop": {
            key: report["exact_structure_stop"][key]
            for key in ("overall", "buy", "sell", "monthly", "rejected")
        },
    }, indent=2))


if __name__ == "__main__":
    main()
