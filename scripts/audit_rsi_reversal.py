from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.validation import only_closed_bars
from goldbot.domain import Decision, SymbolSpec, Timeframe
from goldbot.features.indicators import add_features
from goldbot.phase2.domain import StructureEvent, StructureEventType
from goldbot.phase2.structure import active_events_at, detect_structure_events
from goldbot.research.evaluation import moving_block_bootstrap_intervals


@dataclass(frozen=True)
class Signal:
    timeframe: str
    direction: str
    signal_index: int
    decision_time: str
    signal_close: float
    stop: float
    stop_source: str
    strong_opposing_trend: bool
    structure_confirmed: bool
    sweep_mss_confirmed: bool


@dataclass(frozen=True)
class Trade:
    timeframe: str
    variant: str
    direction: str
    signal_time: str
    entry_time: str
    exit_time: str
    entry: float
    stop: float
    target: float
    exit_price: float
    result_r: float
    pnl_usd: float
    volume: float
    exit_reason: str
    bars_held: int
    spread_points: float
    strong_opposing_trend: bool
    stop_source: str
    partition: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Causal RSI_REVERSAL M5/M15 audit")
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--m5-bars", type=int, default=35_000)
    parser.add_argument("--m15-bars", type=int, default=15_000)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def prepare(frame: pd.DataFrame, timeframe: Timeframe, now: datetime) -> pd.DataFrame:
    closed = only_closed_bars(frame, timeframe, now=now).reset_index(drop=True)
    return add_features(closed)


def signals(
    frame: pd.DataFrame,
    timeframe: str,
    structure_events: tuple[StructureEvent, ...],
) -> list[Signal]:
    minutes = 5 if timeframe == "M5" else 15
    found: list[Signal] = []
    for index in range(200, len(frame) - 1):
        previous = frame.iloc[index - 1]
        current = frame.iloc[index]
        previous_rsi = float(previous["rsi_14"])
        current_rsi = float(current["rsi_14"])
        if not all(
            math.isfinite(value) and 0 <= value <= 100
            for value in (previous_rsi, current_rsi)
        ):
            continue
        direction = (
            "BUY"
            if previous_rsi <= 30 < current_rsi
            else "SELL"
            if previous_rsi >= 70 > current_rsi
            else None
        )
        if direction is None:
            continue
        close = float(current["close"])
        atr_value = float(current["atr_14"])
        if not math.isfinite(atr_value) or atr_value <= 0:
            continue
        atr_stop = close - 1.25 * atr_value if direction == "BUY" else close + 1.25 * atr_value
        swing = float(current["swing_low_5"] if direction == "BUY" else current["swing_high_5"])
        stop = min(atr_stop, swing) if direction == "BUY" else max(atr_stop, swing)
        stop_source = "SWING" if stop == swing and stop != atr_stop else "ATR"
        strong_up = (
            float(current["adx_14"]) >= 25
            and close > float(current["ema_50"])
            and float(current["ema_20_slope"]) > 0
            and float(current["plus_di_14"]) > float(current["minus_di_14"])
        )
        strong_down = (
            float(current["adx_14"]) >= 25
            and close < float(current["ema_50"])
            and float(current["ema_20_slope"]) < 0
            and float(current["minus_di_14"]) > float(current["plus_di_14"])
        )
        structure = (
            direction == "BUY"
            and close > float(previous["high"])
            and close > float(current["open"])
        ) or (
            direction == "SELL"
            and close < float(previous["low"])
            and close < float(current["open"])
        )
        decision_time = pd.Timestamp(current["time"]) + pd.Timedelta(minutes=minutes)
        expected_direction = Decision.BUY if direction == "BUY" else Decision.SELL
        active_structure = active_events_at(structure_events, decision_time)
        sweep_mss_confirmed = any(
            event.direction == expected_direction
            and event.event_type
            in {StructureEventType.LIQUIDITY_SWEEP, StructureEventType.CHOCH}
            for event in active_structure
        )
        found.append(
            Signal(
                timeframe=timeframe,
                direction=direction,
                signal_index=index,
                decision_time=decision_time.isoformat(),
                signal_close=close,
                stop=stop,
                stop_source=stop_source,
                strong_opposing_trend=(direction == "BUY" and strong_down)
                or (direction == "SELL" and strong_up),
                structure_confirmed=structure,
                sweep_mss_confirmed=sweep_mss_confirmed,
            )
        )
    return found


def partition(index: int, size: int) -> str:
    fraction = index / max(1, size)
    if fraction < 0.60:
        return "DEVELOPMENT"
    if fraction < 0.80:
        return "VALIDATION_OOS"
    return "UNTOUCHED_HOLDOUT"


def pnl_usd(
    direction: str, entry: float, exit_price: float, volume: float, spec: SymbolSpec
) -> float:
    movement = exit_price - entry if direction == "BUY" else entry - exit_price
    tick_value = spec.tick_value_profit if movement >= 0 else spec.tick_value_loss
    return movement / spec.tick_size * (tick_value or spec.tick_value) * volume


def simulate(
    frame: pd.DataFrame,
    source: list[Signal],
    spec: SymbolSpec,
    settings: Settings,
    *,
    variant: str,
    structure_required: bool,
    sweep_mss_required: bool,
    direction: str,
    starting_equity: float,
) -> tuple[list[Trade], Counter[str]]:
    results: list[Trade] = []
    rejected: Counter[str] = Counter()
    equity = starting_equity
    occupied_until = -1
    slippage = settings.phase1_slippage_points * spec.point
    horizon = 24 if source and source[0].timeframe == "M5" else 16
    for signal in source:
        if signal.direction != direction:
            continue
        if structure_required and not signal.structure_confirmed:
            rejected["PRICE_ACTION_STRUCTURE_NOT_CONFIRMED"] += 1
            continue
        if sweep_mss_required and not signal.sweep_mss_confirmed:
            rejected["LIQUIDITY_SWEEP_OR_MSS_NOT_CONFIRMED"] += 1
            continue
        entry_index = signal.signal_index + 1
        if entry_index >= len(frame):
            rejected["NO_NEXT_BAR"] += 1
            continue
        if entry_index <= occupied_until:
            rejected["POSITION_ALREADY_OPEN"] += 1
            continue
        entry_bar = frame.iloc[entry_index]
        spread_points = float(entry_bar["spread"])
        if not math.isfinite(spread_points) or spread_points > settings.max_spread_points:
            rejected["SPREAD_LIMIT"] += 1
            continue
        spread = max(0.0, spread_points) * spec.point
        bid_open = float(entry_bar["open"])
        entry = bid_open + spread + slippage if direction == "BUY" else bid_open - slippage
        original_risk = abs(signal.signal_close - signal.stop)
        max_gap = min(
            settings.demo_max_entry_gap_usd,
            settings.demo_max_entry_gap_r * original_risk,
        )
        if abs(entry - signal.signal_close) > max_gap:
            rejected["ENTRY_GAP"] += 1
            continue
        risk = entry - signal.stop if direction == "BUY" else signal.stop - entry
        if risk <= 0:
            rejected["STOP_GEOMETRY"] += 1
            continue
        if risk <= (spec.stops_level + 2) * spec.point:
            rejected["BROKER_STOP_DISTANCE"] += 1
            continue
        target = entry + 1.5 * risk if direction == "BUY" else entry - 1.5 * risk
        risk_per_lot = risk / spec.tick_size * (spec.tick_value_loss or spec.tick_value)
        raw_volume = equity * settings.demo_risk_fraction / risk_per_lot
        cap = min(raw_volume, settings.demo_max_lot, spec.volume_max)
        volume = math.floor(cap / spec.volume_step + 1e-9) * spec.volume_step
        volume = round(volume, 8)
        if volume < spec.volume_min:
            rejected["MINIMUM_LOT_EXCEEDS_1PCT_RISK"] += 1
            continue
        last_index = min(entry_index + horizon - 1, len(frame) - 1)
        exit_index = last_index
        exit_price = math.nan
        reason = "TIME"
        for current_index in range(entry_index, last_index + 1):
            bar = frame.iloc[current_index]
            bar_spread = max(0.0, float(bar["spread"])) * spec.point
            open_bid = float(bar["open"])
            if direction == "BUY":
                if open_bid <= signal.stop:
                    exit_price, reason = min(signal.stop, open_bid) - slippage, "STOP_GAP"
                elif float(bar["low"]) <= signal.stop:
                    exit_price, reason = signal.stop - slippage, "STOP"
                elif open_bid >= target or float(bar["high"]) >= target:
                    exit_price, reason = target - slippage, "TARGET"
            else:
                open_ask = open_bid + bar_spread
                high_ask = float(bar["high"]) + bar_spread
                low_ask = float(bar["low"]) + bar_spread
                if open_ask >= signal.stop:
                    exit_price, reason = max(signal.stop, open_ask) + slippage, "STOP_GAP"
                elif high_ask >= signal.stop:
                    exit_price, reason = signal.stop + slippage, "STOP"
                elif open_ask <= target or low_ask <= target:
                    exit_price, reason = target + slippage, "TARGET"
            if math.isfinite(exit_price):
                exit_index = current_index
                break
        if not math.isfinite(exit_price):
            last = frame.iloc[last_index]
            exit_spread = max(0.0, float(last["spread"])) * spec.point
            exit_price = (
                float(last["close"]) - slippage
                if direction == "BUY"
                else float(last["close"]) + exit_spread + slippage
            )
        signed = exit_price - entry if direction == "BUY" else entry - exit_price
        result_r = signed / risk
        cash = pnl_usd(direction, entry, exit_price, volume, spec)
        equity += cash
        occupied_until = exit_index
        results.append(
            Trade(
                timeframe=signal.timeframe,
                variant=variant,
                direction=direction,
                signal_time=signal.decision_time,
                entry_time=pd.Timestamp(entry_bar["time"]).isoformat(),
                exit_time=pd.Timestamp(frame.iloc[exit_index]["time"]).isoformat(),
                entry=round(entry, spec.digits),
                stop=round(signal.stop, spec.digits),
                target=round(target, spec.digits),
                exit_price=round(exit_price, spec.digits),
                result_r=round(result_r, 6),
                pnl_usd=round(cash, 4),
                volume=volume,
                exit_reason=reason,
                bars_held=exit_index - entry_index + 1,
                spread_points=spread_points,
                strong_opposing_trend=signal.strong_opposing_trend,
                stop_source=signal.stop_source,
                partition=partition(signal.signal_index, len(frame)),
            )
        )
    return results, rejected


def metrics(trades: list[Trade]) -> dict[str, Any]:
    values = np.asarray([trade.result_r for trade in trades], dtype=float)
    wins = values[values > 0]
    losses = values[values < 0]
    equity = np.concatenate(([0.0], values.cumsum()))
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": len(trades),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate": round(float(len(wins) / len(values)), 4) if len(values) else None,
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 4) if len(losses) else None,
        "expectancy_r": round(float(values.mean()), 5) if len(values) else None,
        "total_r": round(float(values.sum()), 4) if len(values) else 0.0,
        "net_usd": round(sum(trade.pnl_usd for trade in trades), 2),
        "maximum_drawdown_r": round(float(drawdown.max()), 4),
        "average_spread_points": round(float(np.mean([t.spread_points for t in trades])), 2)
        if trades
        else None,
        "atr_stop_trades": sum(t.stop_source == "ATR" for t in trades),
        "swing_stop_trades": sum(t.stop_source == "SWING" for t in trades),
        "confidence_intervals": moving_block_bootstrap_intervals(values, samples=1_000),
    }


def breakdown(trades: list[Trade]) -> dict[str, Any]:
    return {
        "all": metrics(trades),
        "strong_opposing_trend": metrics([t for t in trades if t.strong_opposing_trend]),
        "not_strong_opposing_trend": metrics([t for t in trades if not t.strong_opposing_trend]),
        "partitions": {
            name: metrics([t for t in trades if t.partition == name])
            for name in ("DEVELOPMENT", "VALIDATION_OOS", "UNTOUCHED_HOLDOUT")
        },
    }


def conflict_count(all_signals: dict[str, list[Signal]]) -> int:
    grouped: dict[pd.Timestamp, set[str]] = {}
    for items in all_signals.values():
        for signal in items:
            bucket = pd.Timestamp(signal.decision_time).ceil("15min")
            grouped.setdefault(bucket, set()).add(signal.direction)
    return sum(directions == {"BUY", "SELL"} for directions in grouped.values())


def main() -> None:
    args = parse_args()
    settings = Settings()
    now = datetime.now(UTC)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
    ) as gateway:
        account = gateway.account()
        spec = gateway.symbol_spec(settings.symbol)
        raw = {
            "M5": gateway.bars(settings.symbol, Timeframe.M5, args.m5_bars),
            "M15": gateway.bars(settings.symbol, Timeframe.M15, args.m15_bars),
        }
    cutoff = now - timedelta(days=args.days)
    frames = {
        "M5": prepare(raw["M5"], Timeframe.M5, now),
        "M15": prepare(raw["M15"], Timeframe.M15, now),
    }
    frames = {
        name: frame.loc[frame["time"] >= cutoff].reset_index(drop=True)
        for name, frame in frames.items()
    }
    timeframe_values = {"M5": Timeframe.M5, "M15": Timeframe.M15}
    structure_map = {
        name: detect_structure_events(frame, timeframe_values[name])
        for name, frame in frames.items()
    }
    signal_map = {
        name: signals(frame, name, structure_map[name])
        for name, frame in frames.items()
    }
    starting_equity = float(account.equity if account is not None else 1_000.0)
    report_results: dict[str, Any] = {}
    all_trades: list[Trade] = []
    for timeframe, frame in frames.items():
        timeframe_results: dict[str, Any] = {}
        variants = (
            ("BASELINE", False, False),
            ("STRUCTURE_SHADOW", True, False),
            ("SWEEP_MSS_SHADOW", False, True),
        )
        for variant, structure_required, sweep_mss_required in variants:
            direction_results: dict[str, Any] = {}
            for direction in ("BUY", "SELL"):
                trades, rejected = simulate(
                    frame,
                    signal_map[timeframe],
                    spec,
                    settings,
                    variant=variant,
                    structure_required=structure_required,
                    sweep_mss_required=sweep_mss_required,
                    direction=direction,
                    starting_equity=starting_equity,
                )
                all_trades.extend(trades)
                direction_results[direction] = {
                    "candidate_crosses": sum(
                        signal.direction == direction for signal in signal_map[timeframe]
                    ),
                    "rejected": dict(rejected),
                    "performance": breakdown(trades),
                }
            timeframe_results[variant] = direction_results
        report_results[timeframe] = timeframe_results
    report = {
        "study": "rsi_reversal_execution_audit_v1",
        "generated_at_utc": now.isoformat(),
        "active_execution_changed": False,
        "period": {
            name: {
                "first_bar": frame.iloc[0]["time"].isoformat(),
                "last_bar": frame.iloc[-1]["time"].isoformat(),
                "closed_bars": len(frame),
            }
            for name, frame in frames.items()
        },
        "rules": {
            "baseline": "closed RSI14 recovery above 30 or below 70",
            "structure_shadow": (
                "BUY confirmation closes bullish above previous high; SELL closes bearish below "
                "previous low"
            ),
            "sweep_mss_shadow": (
                "an active same-direction causal LIQUIDITY_SWEEP or CHOCH event from the "
                "existing non-repainting structure engine"
            ),
            "strong_opposing_trend": (
                "ADX>=25 plus EMA50 side, EMA20 slope and directional indicator alignment"
            ),
            "entry": "next-bar executable bid/ask open plus 5-point adverse slippage",
            "stop": "farther of 1.25 ATR14 and closed five-bar swing",
            "target": "1.5R recalculated from actual executable entry",
            "same_bar": "stop first",
        },
        "execution_assumptions": {
            "symbol": settings.symbol,
            "starting_equity_usd": round(starting_equity, 2),
            "risk_fraction": settings.demo_risk_fraction,
            "maximum_lot": settings.demo_max_lot,
            "maximum_spread_points": settings.max_spread_points,
            "slippage_points_per_fill": settings.phase1_slippage_points,
            "commission_swap": "excluded because OHLC history does not provide them",
        },
        "conflicting_m5_m15_signal_windows": conflict_count(signal_map),
        "results": report_results,
        "trades": [asdict(trade) for trade in all_trades],
        "limitations": [
            "OHLC bars cannot reconstruct tick sequence; same-bar ambiguity is stop-first.",
            (
                "Spread is historical XM bar spread; five-point slippage is modeled, "
                "not an RSI fill measurement."
            ),
            (
                "The price-action filters are shadow-only and were not promoted or used to alter "
                "active execution."
            ),
            (
                "Chronological partitions are descriptive because no parameters are fitted "
                "in this rule strategy."
            ),
        ],
    }
    output = args.output or Path("data/reports") / (
        f"rsi_reversal_audit_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    concise = {key: value for key, value in report.items() if key not in {"trades"}}
    print(json.dumps(concise, indent=2))
    print(f"report={output.resolve()}")


if __name__ == "__main__":
    main()
