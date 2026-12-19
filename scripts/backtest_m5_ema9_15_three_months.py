"""Read-only three-month M5 EMA 9/15 crossover replay.

This is deliberately separate from the installed EMA 9/21 strategy.  It reads
broker bars, writes one JSON report, and has no order or runtime integration.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.validation import only_closed_bars
from goldbot.domain import Timeframe
from goldbot.experimental.ema915_trend import ema915_trend_frame
from goldbot.features.indicators import atr, ema, ema_crossovers
from goldbot.safety.demo_guard import DemoAccountGuard

LOT = 0.01
SLIPPAGE = 0.05
HOLD_BARS = 48
WARMUP = 250
LOOKBACK_DAYS = 90
REQUEST_BARS = 30_000


def observations(bars: pd.DataFrame, slow_span: int) -> pd.DataFrame:
    frame = bars.sort_values("time").drop_duplicates("time").copy().reset_index(drop=True)
    frame["fast"] = ema(frame["close"], 9)
    frame["slow"] = ema(frame["close"], slow_span)
    up, down = ema_crossovers(frame["fast"], frame["slow"])
    frame["direction"] = pd.Series(None, index=frame.index, dtype=object)
    frame.loc[up, "direction"] = "BUY"
    frame.loc[down, "direction"] = "SELL"
    frame["closed_at"] = frame["time"] + pd.Timedelta(minutes=5)
    frame["atr"] = atr(frame, 14)
    atr_distance = 1.25 * frame["atr"]
    buy_distance = frame["close"] - frame["low"].rolling(5).min()
    sell_distance = frame["high"].rolling(5).max() - frame["close"]
    swing = buy_distance.where(up, sell_distance)
    frame["stop_distance"] = pd.concat([atr_distance, swing], axis=1).max(
        axis=1, skipna=False,
    )
    if slow_span == 15:
        qualified = ema915_trend_frame(bars).set_index("time")["trend_qualified"]
        frame["trend_qualified"] = frame["time"].map(qualified).fillna(False)
    else:
        frame["trend_qualified"] = False
    frame["buy_swing"] = frame["low"].rolling(5).min()
    frame["sell_swing"] = frame["high"].rolling(5).max()
    return frame


def metrics(trades: list[dict[str, Any]]) -> dict[str, float | int | None]:
    pnl = [float(item["pnl_usd"]) for item in trades]
    wins = [value for value in pnl if value > 0]
    losing = [value for value in pnl if value < 0]
    gains = sum(value for value in pnl if value > 0)
    losses = -sum(value for value in pnl if value < 0)
    balance = peak = drawdown = 0.0
    for value in pnl:
        balance += value
        peak = max(peak, balance)
        drawdown = max(drawdown, peak - balance)
    return {
        "trades": len(pnl),
        "wins": sum(value > 0 for value in pnl),
        "losses": sum(value < 0 for value in pnl),
        "win_rate_pct": round(100 * sum(value > 0 for value in pnl) / len(pnl), 2)
        if pnl else None,
        "net_pnl_usd": round(sum(pnl), 2),
        "profit_factor": round(gains / losses, 3) if losses else None,
        "expectancy_usd": round(sum(pnl) / len(pnl), 3) if pnl else None,
        "average_win_usd": round(sum(wins) / len(wins), 3) if wins else None,
        "average_loss_usd": round(sum(losing) / len(losing), 3) if losing else None,
        "largest_win_usd": round(max(wins), 2) if wins else None,
        "largest_loss_usd": round(min(losing), 2) if losing else None,
        "max_drawdown_usd": round(drawdown, 2),
    }


def replay(
    bars: pd.DataFrame,
    *,
    slow_span: int,
    start: datetime,
    end: datetime,
    point: float,
    tick_size: float,
    tick_value_profit: float,
    tick_value_loss: float,
    stops_level: int,
    reward_risk: float,
    max_spread_points: float,
    trend_only: bool = False,
) -> dict[str, Any]:
    frame = observations(bars, slow_span)
    frame["spread_price"] = frame["spread"].astype(float) * point
    raw_candidates = frame.loc[
        frame["direction"].notna()
        & (frame["closed_at"] >= start)
        & (frame["closed_at"] <= end - timedelta(minutes=5 * HOLD_BARS))
    ]
    candidates = raw_candidates.loc[raw_candidates["trend_qualified"]] if trend_only else (
        raw_candidates
    )
    trades: list[dict[str, Any]] = []
    rejected = {
        "sideways_or_weak_trend": len(raw_candidates) - len(candidates),
        "open_position": 0,
        "spread": 0,
        "stop": 0,
        "missing_next_bar": 0,
    }
    busy_until = -1
    for signal in candidates.itertuples():
        i = int(signal.Index) + 1
        if i <= busy_until:
            rejected["open_position"] += 1
            continue
        if i >= len(frame) or frame.iloc[i]["time"] != signal.closed_at:
            rejected["missing_next_bar"] += 1
            continue
        next_bar = frame.iloc[i]
        spread = float(next_bar["spread_price"])
        if float(next_bar["spread"]) > max_spread_points:
            rejected["spread"] += 1
            continue
        buy = signal.direction == "BUY"
        sign = 1 if buy else -1
        entry = float(next_bar["open"]) + (spread if buy else 0.0) + sign * SLIPPAGE
        if trend_only:
            swing_stop = (
                float(signal.buy_swing) - point
                if buy
                else float(signal.sell_swing) + point
            )
            risk = sign * (entry - swing_stop)
        else:
            risk = float(signal.stop_distance)
        if not pd.notna(risk) or risk <= stops_level * point:
            rejected["stop"] += 1
            continue
        stop = entry - sign * risk
        target = entry + sign * risk * reward_risk
        reason = "TIME"
        exit_price = entry
        exit_index = min(i + HOLD_BARS - 1, len(frame) - 1)
        maximum_favorable_move = 0.0
        maximum_adverse_move = 0.0
        for j in range(i, min(i + HOLD_BARS, len(frame))):
            bar = frame.iloc[j]
            ask_spread = float(bar["spread_price"]) if not buy else 0.0
            low = float(bar["low"]) + ask_spread
            high = float(bar["high"]) + ask_spread
            if (low <= stop if buy else high >= stop):
                # Intrabar ordering is unknown in M5 OHLC. In accordance with the replay's
                # stop-first rule, do not credit a favorable excursion from the stop bar.
                maximum_adverse_move = max(maximum_adverse_move, risk)
                exit_price = min(stop, float(bar["open"])) if buy else max(
                    stop, float(bar["open"]) + ask_spread,
                )
                reason = "SL"
                exit_index = j
                break
            maximum_favorable_move = max(
                maximum_favorable_move,
                high - entry if buy else entry - low,
            )
            maximum_adverse_move = max(
                maximum_adverse_move,
                entry - low if buy else high - entry,
            )
            if (high >= target if buy else low <= target):
                exit_price = target
                reason = "TP"
                exit_index = j
                break
            exit_price = float(bar["close"]) + ask_spread
            exit_index = j
        move = sign * (exit_price - entry) - SLIPPAGE
        tick_value = tick_value_profit if move >= 0 else tick_value_loss
        pnl = move / tick_size * tick_value * LOT
        mfe_usd = maximum_favorable_move / tick_size * tick_value_profit * LOT
        mae_usd = maximum_adverse_move / tick_size * tick_value_loss * LOT
        trades.append({
            "signal_at": signal.closed_at.isoformat(),
            "side": signal.direction,
            "entry": round(entry, 2),
            "stop": round(stop, 2),
            "target": round(target, 2),
            "exit_at": (frame.iloc[exit_index]["time"] + pd.Timedelta(minutes=5)).isoformat(),
            "reason": reason,
            "pnl_usd": round(pnl, 2),
            "mfe_usd": round(mfe_usd, 2),
            "mae_usd": round(mae_usd, 2),
            "mfe_r": round(maximum_favorable_move / risk, 4),
        })
        busy_until = exit_index
    return {
        "slow_ema": slow_span,
        "crossovers": len(raw_candidates),
        "trend_qualified_crossovers": len(candidates),
        "rejected": rejected,
        "overall": metrics(trades),
        "buy": metrics([item for item in trades if item["side"] == "BUY"]),
        "sell": metrics([item for item in trades if item["side"] == "SELL"]),
        "monthly": {
            month: metrics(items)
            for month, items in _group_months(trades).items()
        },
        "trades": trades,
    }


def _group_months(trades: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for trade in trades:
        grouped.setdefault(trade["signal_at"][:7], []).append(trade)
    return grouped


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
        guard = DemoAccountGuard(settings.allowed_demo_logins, settings.allowed_demo_servers)
        if account is None or not guard.inspect_for_execution(account).allowed:
            raise ValueError("Verified XM demo account is required for this read-only replay")
        spec = gateway.symbol_spec(settings.symbol)
        bars = only_closed_bars(
            gateway.bars(settings.symbol, Timeframe.M5, REQUEST_BARS), Timeframe.M5, now=end,
        )
    bars = bars.loc[bars["time"] >= start - timedelta(days=7)].reset_index(drop=True)
    common = {
        "start": start,
        "end": end,
        "point": spec.point,
        "tick_size": spec.tick_size,
        "tick_value_profit": spec.tick_value_profit or spec.tick_value,
        "tick_value_loss": spec.tick_value_loss or spec.tick_value,
        "stops_level": spec.stops_level,
        "reward_risk": settings.min_reward_risk,
        "max_spread_points": settings.max_spread_points,
    }
    report = {
        "strategy": "Separate M5 EMA 9/15 crossover research",
        "symbol": settings.symbol,
        "server": account.server,
        "start_utc": start.isoformat(),
        "end_utc": end.isoformat(),
        "separation": {
            "runtime_connected": False,
            "shadow_connected": False,
            "portfolio_connected": False,
            "xm_execution_connected": False,
            "existing_ema_9_21_changed": False,
        },
        "assumptions": {
            "signal": "True EMA9/slow-EMA crossover on a fully closed M5 candle",
            "entry": "Next M5 open",
            "stop": "Greater of 1.25 ATR14 and five-candle swing distance",
            "target_r": settings.min_reward_risk,
            "maximum_hold_bars": HOLD_BARS,
            "lot": LOT,
            "spread": "Recorded XM M5 spread",
            "slippage_each_side_usd_price": SLIPPAGE,
            "same_bar_stop_and_target": "Stop first",
            "commission_and_swap": "Not present in bar data; assumed zero",
            "one_position_at_a_time": True,
        },
        "ema_9_15": replay(bars, slow_span=15, **common),
        "ema_9_15_trend_only_1r": replay(
            bars, slow_span=15, trend_only=True, **{**common, "reward_risk": 1.0},
        ),
        "unchanged_ema_9_21_control": replay(bars, slow_span=21, **common),
    }
    output = Path("data/reports") / f"m5_ema9_15_separate_3m_{end:%Y%m%dT%H%M%SZ}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output.resolve())
    print(json.dumps({
        "period": [report["start_utc"], report["end_utc"]],
        "ema_9_15": {key: report["ema_9_15"][key] for key in ("overall", "buy", "sell", "monthly")},
        "ema_9_15_trend_only_1r": {
            key: report["ema_9_15_trend_only_1r"][key]
            for key in (
                "crossovers", "trend_qualified_crossovers", "rejected", "overall", "buy",
                "sell", "monthly",
            )
        },
        "ema_9_21_control": report["unchanged_ema_9_21_control"]["overall"],
    }, indent=2))


if __name__ == "__main__":
    main()
