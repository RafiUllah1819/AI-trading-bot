from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.validation import only_closed_bars
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.risk.profit import price_distance_for_profit


@dataclass(frozen=True)
class VideoSignal:
    direction: str
    step1_time: str
    pullback_time: str
    trigger_time: str
    trigger_index: int
    trigger_price: float


@dataclass(frozen=True)
class VideoTrade:
    direction: str
    signal_time: str
    entry_time: str
    exit_time: str
    entry: float
    stop: float
    target: float
    exit: float
    result_r: float
    pnl_usd: float
    reason: str
    bars_held: int


def find_video_signals(frame: pd.DataFrame, *, trigger_expiry_bars: int = 3) -> list[VideoSignal]:
    signals: list[VideoSignal] = []
    for index in range(20, len(frame) - trigger_expiry_bars - 1):
        cross = frame.iloc[index]
        pullback = frame.iloc[index + 1]
        buy = (
            cross["close"] > cross["open"]
            and cross["open"] <= cross["ema20"]
            and cross["close"] > cross["ema20"]
            and pullback["close"] < pullback["open"]
            and pullback["close"] > pullback["ema20"]
        )
        sell = (
            cross["close"] < cross["open"]
            and cross["open"] >= cross["ema20"]
            and cross["close"] < cross["ema20"]
            and pullback["close"] > pullback["open"]
            and pullback["close"] < pullback["ema20"]
        )
        if not buy and not sell:
            continue
        direction = "BUY" if buy else "SELL"
        trigger = float(pullback["high"] if buy else pullback["low"])
        for offset in range(2, trigger_expiry_bars + 2):
            candidate = frame.iloc[index + offset]
            # A close through EMA invalidates the tutorial's continuation premise.
            if (buy and candidate["close"] <= candidate["ema20"]) or (
                sell and candidate["close"] >= candidate["ema20"]
            ):
                break
            reached = candidate["high"] >= trigger if buy else candidate["low"] <= trigger
            if reached:
                signals.append(
                    VideoSignal(
                        direction=direction,
                        step1_time=cross["time"].isoformat(),
                        pullback_time=pullback["time"].isoformat(),
                        trigger_time=candidate["time"].isoformat(),
                        trigger_index=index + offset,
                        trigger_price=trigger,
                    )
                )
                break
    return signals


def _pnl(direction: str, entry: float, exit_price: float, spec: SymbolSpec) -> float:
    move = exit_price - entry if direction == "BUY" else entry - exit_price
    tick_value = spec.tick_value_profit if move >= 0 else spec.tick_value_loss
    return move / spec.tick_size * (tick_value or spec.tick_value) * 0.01


def simulate(
    frame: pd.DataFrame,
    signals: list[VideoSignal],
    spec: SymbolSpec,
    *,
    slippage_points: float,
    reward_risk: float = 3.0,
    maximum_holding_bars: int = 24,
) -> tuple[list[VideoTrade], dict[str, int]]:
    slippage = slippage_points * spec.point
    trades: list[VideoTrade] = []
    rejected = {"position_open": 0, "invalid_ema_stop": 0}
    unavailable_until = -1
    for signal in signals:
        if signal.trigger_index <= unavailable_until:
            rejected["position_open"] += 1
            continue
        row = frame.iloc[signal.trigger_index]
        spread = float(row["spread"]) * spec.point
        if signal.direction == "BUY":
            entry = max(float(row["open"]) + spread, signal.trigger_price + spread) + slippage
        else:
            entry = min(float(row["open"]), signal.trigger_price) - slippage
        # The active bar's EMA is not known until it closes. Use the last fully closed EMA.
        stop = float(frame.iloc[signal.trigger_index - 1]["ema20"])
        risk = entry - stop if signal.direction == "BUY" else stop - entry
        if not math.isfinite(risk) or risk <= max(spec.tick_size, spec.stops_level * spec.point):
            rejected["invalid_ema_stop"] += 1
            continue
        target = (
            entry + reward_risk * risk
            if signal.direction == "BUY"
            else entry - reward_risk * risk
        )
        last_index = min(signal.trigger_index + maximum_holding_bars - 1, len(frame) - 1)
        exit_index = last_index
        exit_price = math.nan
        reason = "TIME"
        for bar_index in range(signal.trigger_index, last_index + 1):
            bar = frame.iloc[bar_index]
            bar_spread = float(bar["spread"]) * spec.point
            bid_open = float(bar["open"])
            bid_high = float(bar["high"])
            bid_low = float(bar["low"])
            if signal.direction == "BUY":
                if bid_open <= stop:
                    exit_price, reason = min(stop, bid_open - slippage), "STOP_GAP"
                elif bid_open >= target:
                    exit_price, reason = target, "TARGET_GAP"
                elif bid_low <= stop:
                    exit_price, reason = stop - slippage, "STOP"
                elif bid_high >= target:
                    exit_price, reason = target, "TARGET"
            else:
                ask_open = bid_open + bar_spread
                ask_high = bid_high + bar_spread
                ask_low = bid_low + bar_spread
                if ask_open >= stop:
                    exit_price, reason = max(stop, ask_open + slippage), "STOP_GAP"
                elif ask_open <= target:
                    exit_price, reason = target, "TARGET_GAP"
                elif ask_high >= stop:
                    exit_price, reason = stop + slippage, "STOP"
                elif ask_low <= target:
                    exit_price, reason = target, "TARGET"
            if math.isfinite(exit_price):
                exit_index = bar_index
                break
        if not math.isfinite(exit_price):
            last = frame.iloc[last_index]
            last_spread = float(last["spread"]) * spec.point
            exit_price = (
                float(last["close"]) - slippage
                if signal.direction == "BUY"
                else float(last["close"]) + last_spread + slippage
            )
        unavailable_until = exit_index
        signed_result = (
            (exit_price - entry) / risk
            if signal.direction == "BUY"
            else (entry - exit_price) / risk
        )
        trades.append(
            VideoTrade(
                direction=signal.direction,
                signal_time=signal.trigger_time,
                entry_time=row["time"].isoformat(),
                exit_time=frame.iloc[exit_index]["time"].isoformat(),
                entry=round(entry, spec.digits),
                stop=round(stop, spec.digits),
                target=round(target, spec.digits),
                exit=round(exit_price, spec.digits),
                result_r=round(signed_result, 4),
                pnl_usd=round(_pnl(signal.direction, entry, exit_price, spec), 4),
                reason=reason,
                bars_held=exit_index - signal.trigger_index + 1,
            )
        )
    return trades, rejected


def simulate_with_m1_resolution(
    m5: pd.DataFrame,
    m1: pd.DataFrame,
    signals: list[VideoSignal],
    spec: SymbolSpec,
    *,
    slippage_points: float,
    reward_risk: float = 3.0,
    maximum_holding_minutes: int = 120,
    fixed_target_usd: float | None = None,
    fixed_stop_usd: float | None = None,
) -> tuple[list[VideoTrade], dict[str, int]]:
    """Resolve the M5 stop-entry and exits on closed M1 bars."""
    slippage = slippage_points * spec.point
    trades: list[VideoTrade] = []
    rejected = {"position_open": 0, "invalid_ema_stop": 0, "missing_m1_trigger": 0}
    unavailable_until: pd.Timestamp | None = None
    for signal in signals:
        m5_trigger_time = pd.Timestamp(signal.trigger_time)
        if unavailable_until is not None and m5_trigger_time <= unavailable_until:
            rejected["position_open"] += 1
            continue
        trigger_minutes = m1.loc[
            (m1["time"] >= m5_trigger_time)
            & (m1["time"] < m5_trigger_time + timedelta(minutes=5))
        ]
        if signal.direction == "BUY":
            reached = trigger_minutes.loc[trigger_minutes["high"] >= signal.trigger_price]
        else:
            reached = trigger_minutes.loc[trigger_minutes["low"] <= signal.trigger_price]
        if reached.empty:
            rejected["missing_m1_trigger"] += 1
            continue
        entry_index = int(reached.index[0])
        entry_bar = m1.loc[entry_index]
        spread = float(entry_bar["spread"]) * spec.point
        if signal.direction == "BUY":
            entry = max(
                float(entry_bar["open"]) + spread, signal.trigger_price + spread
            ) + slippage
        else:
            entry = min(float(entry_bar["open"]), signal.trigger_price) - slippage
        if fixed_target_usd is not None and fixed_stop_usd is not None:
            target_move = price_distance_for_profit(
                target_profit=fixed_target_usd,
                volume_lots=0.01,
                tick_size=spec.tick_size,
                tick_value=spec.tick_value_profit or spec.tick_value,
            )
            stop_move = price_distance_for_profit(
                target_profit=fixed_stop_usd,
                volume_lots=0.01,
                tick_size=spec.tick_size,
                tick_value=spec.tick_value_loss or spec.tick_value,
            )
            stop = entry - stop_move if signal.direction == "BUY" else entry + stop_move
        else:
            stop = float(m5.iloc[signal.trigger_index - 1]["ema20"])
        risk = entry - stop if signal.direction == "BUY" else stop - entry
        if not math.isfinite(risk) or risk <= max(spec.tick_size, spec.stops_level * spec.point):
            rejected["invalid_ema_stop"] += 1
            continue
        if fixed_target_usd is not None and fixed_stop_usd is not None:
            target = (
                entry + target_move if signal.direction == "BUY" else entry - target_move
            )
        else:
            target = (
                entry + reward_risk * risk
                if signal.direction == "BUY"
                else entry - reward_risk * risk
            )
        end_time = pd.Timestamp(entry_bar["time"]) + timedelta(minutes=maximum_holding_minutes)
        path = m1.loc[(m1.index >= entry_index) & (m1["time"] < end_time)]
        if path.empty:
            rejected["missing_m1_trigger"] += 1
            continue
        exit_index = int(path.index[-1])
        exit_price = math.nan
        reason = "TIME"
        for bar_index, bar in path.iterrows():
            bar_spread = float(bar["spread"]) * spec.point
            bid_open = float(bar["open"])
            bid_high = float(bar["high"])
            bid_low = float(bar["low"])
            if signal.direction == "BUY":
                if bid_open <= stop:
                    exit_price, reason = min(stop, bid_open - slippage), "STOP_GAP"
                elif bid_open >= target:
                    exit_price, reason = target, "TARGET_GAP"
                elif bid_low <= stop:
                    exit_price, reason = stop - slippage, "STOP"
                elif bid_high >= target:
                    exit_price, reason = target, "TARGET"
            else:
                ask_open = bid_open + bar_spread
                ask_high = bid_high + bar_spread
                ask_low = bid_low + bar_spread
                if ask_open >= stop:
                    exit_price, reason = max(stop, ask_open + slippage), "STOP_GAP"
                elif ask_open <= target:
                    exit_price, reason = target, "TARGET_GAP"
                elif ask_high >= stop:
                    exit_price, reason = stop + slippage, "STOP"
                elif ask_low <= target:
                    exit_price, reason = target, "TARGET"
            if math.isfinite(exit_price):
                exit_index = int(bar_index)
                break
        if not math.isfinite(exit_price):
            last = m1.loc[exit_index]
            last_spread = float(last["spread"]) * spec.point
            exit_price = (
                float(last["close"]) - slippage
                if signal.direction == "BUY"
                else float(last["close"]) + last_spread + slippage
            )
        unavailable_until = pd.Timestamp(m1.loc[exit_index]["time"])
        signed_result = (
            (exit_price - entry) / risk
            if signal.direction == "BUY"
            else (entry - exit_price) / risk
        )
        trades.append(
            VideoTrade(
                direction=signal.direction,
                signal_time=signal.trigger_time,
                entry_time=entry_bar["time"].isoformat(),
                exit_time=m1.loc[exit_index]["time"].isoformat(),
                entry=round(entry, spec.digits),
                stop=round(stop, spec.digits),
                target=round(target, spec.digits),
                exit=round(exit_price, spec.digits),
                result_r=round(signed_result, 4),
                pnl_usd=round(_pnl(signal.direction, entry, exit_price, spec), 4),
                reason=reason,
                bars_held=exit_index - entry_index + 1,
            )
        )
    return trades, rejected


def metrics(trades: list[VideoTrade]) -> dict[str, Any]:
    results = [trade.result_r for trade in trades]
    wins = [value for value in results if value > 0]
    losses = [value for value in results if value <= 0]
    equity = np.cumsum(results) if results else np.array([], dtype=float)
    peak = np.maximum.accumulate(np.insert(equity, 0, 0.0))[1:] if results else equity
    drawdown = equity - peak if results else equity
    return {
        "trades": len(results),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(results), 4) if results else None,
        "net_r": round(sum(results), 4),
        "expectancy_r": round(mean(results), 4) if results else None,
        "profit_factor": (
            round(sum(wins) / abs(sum(losses)), 4) if losses and abs(sum(losses)) > 0 else None
        ),
        "maximum_drawdown_r": round(abs(float(drawdown.min())), 4) if results else 0.0,
        "net_usd_at_0_01_lot": round(sum(trade.pnl_usd for trade in trades), 4),
    }


def bootstrap(trades: list[VideoTrade], samples: int = 2_000) -> dict[str, Any]:
    values = np.array([trade.result_r for trade in trades], dtype=float)
    if len(values) < 10:
        return {"expectancy_r_95_ci": None, "net_r_95_ci": None}
    rng = np.random.default_rng(20)
    block = max(2, round(math.sqrt(len(values))))
    expectations: list[float] = []
    totals: list[float] = []
    for _ in range(samples):
        sample: list[float] = []
        while len(sample) < len(values):
            start = int(rng.integers(0, len(values)))
            sample.extend(values[(start + offset) % len(values)] for offset in range(block))
        selected = np.array(sample[: len(values)])
        expectations.append(float(selected.mean()))
        totals.append(float(selected.sum()))
    return {
        "expectancy_r_95_ci": [round(x, 4) for x in np.quantile(expectations, [0.025, 0.975])],
        "net_r_95_ci": [round(x, 4) for x in np.quantile(totals, [0.025, 0.975])],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EMA20 video-strategy XM GOLD study")
    parser.add_argument("--fixed-target-usd", type=float)
    parser.add_argument("--fixed-stop-usd", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.fixed_target_usd is None) != (args.fixed_stop_usd is None):
        parser.error("fixed target and fixed stop must be supplied together")
    if args.fixed_target_usd is not None and min(
        args.fixed_target_usd, args.fixed_stop_usd
    ) <= 0:
        parser.error("fixed target and stop must be positive")
    return args


def main() -> None:
    args = parse_args()
    settings = Settings()
    gateway = ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    )
    with gateway:
        raw = gateway.bars(settings.symbol, Timeframe.M5, 15_000)
        raw_m1 = gateway.bars(settings.symbol, Timeframe.M1, 50_000)
        spec = gateway.symbol_spec(settings.symbol)
    closed = only_closed_bars(raw, Timeframe.M5)
    frame = closed.loc[closed["time"] >= datetime.now(UTC) - timedelta(days=30)].copy()
    frame = frame.reset_index(drop=True)
    frame["ema20"] = frame["close"].ewm(span=20, adjust=False).mean()
    m1 = only_closed_bars(raw_m1, Timeframe.M1)
    m1 = m1.loc[m1["time"] >= datetime.now(UTC) - timedelta(days=30)].reset_index(drop=True)
    signals = find_video_signals(frame)
    m5_conservative_trades, m5_rejected = simulate(
        frame,
        signals,
        spec,
        slippage_points=settings.phase1_slippage_points,
    )
    trades, rejected = simulate_with_m1_resolution(
        frame,
        m1,
        signals,
        spec,
        slippage_points=settings.phase1_slippage_points,
        fixed_target_usd=args.fixed_target_usd,
        fixed_stop_usd=args.fixed_stop_usd,
    )
    fixed_exit = args.fixed_target_usd is not None
    report = {
        "study": "tanisha_garg_ema20_m5_video_rules_v2",
        "source": "https://www.youtube.com/watch?v=KjPH6Fv1T6M",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "period": {
            "first_bar": frame.iloc[0]["time"].isoformat(),
            "last_bar": frame.iloc[-1]["time"].isoformat(),
            "closed_m5_bars": len(frame),
            "closed_m1_bars": len(m1),
        },
        "causal_interpretation": {
            "buy": (
                "bullish candle crosses EMA20; next bearish candle closes above EMA20; "
                "buy when that bearish candle's high breaks"
            ),
            "sell": "exact inverse of buy",
            "stop": (
                f"fixed ${args.fixed_stop_usd:.2f} at 0.01 lot"
                if fixed_exit
                else "last fully closed EMA20 value at trigger time"
            ),
            "target": (
                f"fixed ${args.fixed_target_usd:.2f} at 0.01 lot" if fixed_exit else "3R"
            ),
            "trigger_expiry": "three M5 bars after pullback candle",
            "time_exit": "24 M5 bars",
            "execution": "M1-resolved broker spread, 5-point slippage, stop-first M1 ambiguity",
        },
        "candidates": len(signals),
        "rejected": rejected,
        "overall": metrics(trades),
        "m5_stop_first_lower_resolution_check": (
            None
            if fixed_exit
            else {
                "rejected": m5_rejected,
                "metrics": metrics(m5_conservative_trades),
            }
        ),
        "by_direction": {
            direction: metrics([trade for trade in trades if trade.direction == direction])
            for direction in ("BUY", "SELL")
        },
        "uncertainty": bootstrap(trades),
        "trades": [asdict(trade) for trade in trades],
        "limitations": [
            "The video teaches Indian-market examples; this study applies the rule to XM GOLD.",
            (
                "The video does not state a precise trigger expiry or maximum holding time; "
                "these are predeclared interpretations."
            ),
            (
                "The live EMA inside an unclosed trigger candle would repaint, so the test "
                "uses the last closed EMA."
            ),
            "M1 OHLC cannot establish intraminute event order; ambiguous bars are stop-first.",
            "One recent month is descriptive and is not independent proof of profitability.",
        ],
    }
    output = args.output or Path("data/reports") / "ema20_video_rules_m5_one_month.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "trades"}, indent=2))
    print(f"report={output.resolve()}")


if __name__ == "__main__":
    main()
