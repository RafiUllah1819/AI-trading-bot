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
class Signal:
    direction: str
    step1_time: str
    step2_time: str
    confirmation_time: str
    entry_index: int


@dataclass(frozen=True)
class Trade:
    direction: str
    signal_time: str
    entry_time: str
    exit_time: str
    entry: float
    exit: float
    pnl_usd: float
    reason: str
    bars_held: int
    session_pkt: str


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only EMA20 three-step M5 study")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--bars", type=int, default=15_000)
    parser.add_argument("--target-usd", type=float, default=2.0)
    parser.add_argument("--stop-usd", type=float, default=6.0)
    parser.add_argument("--volume", type=float, default=0.01)
    parser.add_argument("--confirmation-bars", type=int, default=3)
    parser.add_argument("--max-hold-bars", type=int, default=12)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _find_signals(frame: pd.DataFrame, confirmation_bars: int) -> list[Signal]:
    signals: list[Signal] = []
    for index in range(20, len(frame) - confirmation_bars - 1):
        first = frame.iloc[index]
        previous = frame.iloc[index - 1]
        second = frame.iloc[index + 1]
        bullish_reclaim = (
            first["close"] > first["open"]
            and previous["close"] <= previous["ema20"]
            and first["close"] > first["ema20"]
            and second["close"] < second["open"]
            and min(second["open"], second["close"]) > second["ema20"]
        )
        bearish_reclaim = (
            first["close"] < first["open"]
            and previous["close"] >= previous["ema20"]
            and first["close"] < first["ema20"]
            and second["close"] > second["open"]
            and max(second["open"], second["close"]) < second["ema20"]
        )
        if not bullish_reclaim and not bearish_reclaim:
            continue
        direction = "BUY" if bullish_reclaim else "SELL"
        reference = float(second["high"] if direction == "BUY" else second["low"])
        for offset in range(2, confirmation_bars + 2):
            candidate = frame.iloc[index + offset]
            remains_valid = (
                candidate["close"] > candidate["ema20"]
                if direction == "BUY"
                else candidate["close"] < candidate["ema20"]
            )
            if not remains_valid:
                break
            confirms = (
                candidate["close"] > candidate["open"] and candidate["close"] > reference
                if direction == "BUY"
                else candidate["close"] < candidate["open"] and candidate["close"] < reference
            )
            if confirms:
                signals.append(
                    Signal(
                        direction=direction,
                        step1_time=first["time"].isoformat(),
                        step2_time=second["time"].isoformat(),
                        confirmation_time=candidate["time"].isoformat(),
                        entry_index=index + offset + 1,
                    )
                )
                break
    return signals


def _cash_move(cash: float, volume: float, spec: SymbolSpec, *, loss: bool) -> float:
    tick_value = spec.tick_value_loss if loss else spec.tick_value_profit
    return price_distance_for_profit(
        target_profit=cash,
        volume_lots=volume,
        tick_size=spec.tick_size,
        tick_value=tick_value or spec.tick_value,
    )


def _pnl(direction: str, entry: float, exit_price: float, volume: float, spec: SymbolSpec) -> float:
    signed_move = exit_price - entry if direction == "BUY" else entry - exit_price
    tick_value = spec.tick_value_profit if signed_move >= 0 else spec.tick_value_loss
    return signed_move / spec.tick_size * (tick_value or spec.tick_value) * volume


def _session(timestamp: pd.Timestamp) -> str:
    hour = timestamp.tz_convert("Asia/Karachi").hour
    if 5 <= hour < 12:
        return "ASIA"
    if 12 <= hour < 17:
        return "LONDON"
    if 17 <= hour < 21:
        return "OVERLAP"
    return "NEW_YORK_OR_OFF_HOURS"


def _simulate(
    frame: pd.DataFrame,
    signals: list[Signal],
    spec: SymbolSpec,
    *,
    target_usd: float,
    stop_usd: float,
    volume: float,
    slippage_points: float,
    max_hold_bars: int,
) -> tuple[list[Trade], int]:
    target_move = _cash_move(target_usd, volume, spec, loss=False)
    stop_move = _cash_move(stop_usd, volume, spec, loss=True)
    slippage = slippage_points * spec.point
    trades: list[Trade] = []
    unavailable_until = -1
    blocked = 0
    for signal in signals:
        if signal.entry_index <= unavailable_until or signal.entry_index >= len(frame):
            blocked += 1
            continue
        entry_bar = frame.iloc[signal.entry_index]
        spread = float(entry_bar["spread"]) * spec.point
        entry = (
            float(entry_bar["open"]) + spread + slippage
            if signal.direction == "BUY"
            else float(entry_bar["open"]) - slippage
        )
        target = entry + target_move if signal.direction == "BUY" else entry - target_move
        stop = entry - stop_move if signal.direction == "BUY" else entry + stop_move
        last_index = min(signal.entry_index + max_hold_bars - 1, len(frame) - 1)
        exit_price = math.nan
        reason = "TIME"
        exit_index = last_index
        for current_index in range(signal.entry_index, last_index + 1):
            row = frame.iloc[current_index]
            row_spread = float(row["spread"]) * spec.point
            bid_open = float(row["open"])
            bid_high = float(row["high"])
            bid_low = float(row["low"])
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
                ask_open = bid_open + row_spread
                ask_high = bid_high + row_spread
                ask_low = bid_low + row_spread
                if ask_open >= stop:
                    exit_price, reason = max(stop, ask_open + slippage), "STOP_GAP"
                elif ask_open <= target:
                    exit_price, reason = target, "TARGET_GAP"
                elif ask_high >= stop:
                    exit_price, reason = stop + slippage, "STOP"
                elif ask_low <= target:
                    exit_price, reason = target, "TARGET"
            if math.isfinite(exit_price):
                exit_index = current_index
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
        trades.append(
            Trade(
                direction=signal.direction,
                signal_time=signal.confirmation_time,
                entry_time=entry_bar["time"].isoformat(),
                exit_time=frame.iloc[exit_index]["time"].isoformat(),
                entry=round(entry, spec.digits),
                exit=round(exit_price, spec.digits),
                pnl_usd=round(_pnl(signal.direction, entry, exit_price, volume, spec), 4),
                reason=reason,
                bars_held=exit_index - signal.entry_index + 1,
                session_pkt=_session(entry_bar["time"]),
            )
        )
    return trades, blocked


def _metrics(trades: list[Trade]) -> dict[str, Any]:
    values = [trade.pnl_usd for trade in trades]
    wins = [value for value in values if value > 0]
    losses = [value for value in values if value <= 0]
    equity = np.cumsum(values) if values else np.array([], dtype=float)
    running_peak = np.maximum.accumulate(np.insert(equity, 0, 0.0))[1:] if values else equity
    drawdowns = equity - running_peak if values else equity
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    return {
        "trades": len(values),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(values), 4) if values else None,
        "net_usd": round(sum(values), 4),
        "average_trade_usd": round(mean(values), 4) if values else None,
        "average_win_usd": round(mean(wins), 4) if wins else None,
        "average_loss_usd": round(mean(losses), 4) if losses else None,
        "profit_factor": round(gross_profit / gross_loss, 4) if gross_loss else None,
        "maximum_drawdown_usd": round(abs(float(drawdowns.min())), 4) if values else 0.0,
    }


def _block_bootstrap(trades: list[Trade], samples: int = 2_000) -> dict[str, list[float] | None]:
    values = np.array([trade.pnl_usd for trade in trades], dtype=float)
    if len(values) < 10:
        return {"mean_trade_usd_95_ci": None, "net_usd_95_ci": None}
    rng = np.random.default_rng(20)
    block = max(2, round(math.sqrt(len(values))))
    means: list[float] = []
    totals: list[float] = []
    for _ in range(samples):
        sampled: list[float] = []
        while len(sampled) < len(values):
            start = int(rng.integers(0, len(values)))
            sampled.extend(values[(start + offset) % len(values)] for offset in range(block))
        array = np.array(sampled[: len(values)])
        means.append(float(array.mean()))
        totals.append(float(array.sum()))
    return {
        "mean_trade_usd_95_ci": [round(x, 4) for x in np.quantile(means, [0.025, 0.975])],
        "net_usd_95_ci": [round(x, 4) for x in np.quantile(totals, [0.025, 0.975])],
    }


def main() -> None:
    args = _parse_args()
    settings = Settings()
    gateway = ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    )
    with gateway:
        raw = gateway.bars(settings.symbol, Timeframe.M5, args.bars)
        spec = gateway.symbol_spec(settings.symbol)
    closed = only_closed_bars(raw, Timeframe.M5)
    cutoff = datetime.now(UTC) - timedelta(days=args.days)
    frame = closed.loc[closed["time"] >= cutoff].copy().reset_index(drop=True)
    frame["ema20"] = frame["close"].ewm(span=20, adjust=False).mean()
    signals = _find_signals(frame, args.confirmation_bars)
    trades, blocked = _simulate(
        frame,
        signals,
        spec,
        target_usd=args.target_usd,
        stop_usd=args.stop_usd,
        volume=args.volume,
        slippage_points=settings.phase1_slippage_points,
        max_hold_bars=args.max_hold_bars,
    )
    report: dict[str, Any] = {
        "study": "ema20_three_step_m5_preliminary_v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "period": {
            "first_closed_bar": frame.iloc[0]["time"].isoformat(),
            "last_closed_bar": frame.iloc[-1]["time"].isoformat(),
            "closed_m5_bars": len(frame),
        },
        "rules": {
            "step_1": "directional candle reclaims EMA20 after prior close on other side",
            "step_2": "opposite-colour candle body remains beyond EMA20; wick may cross",
            "step_3": (
                f"within {args.confirmation_bars} candles, closes remain beyond EMA20 and a "
                "directional candle closes beyond the pullback candle extreme"
            ),
            "entry": "next closed-bar open using bid/ask spread and configured slippage",
            "same_bar_policy": "stop first",
            "maximum_holding_period": f"{args.max_hold_bars} M5 bars",
        },
        "assumptions": {
            "symbol": settings.symbol,
            "volume_lots": args.volume,
            "target_usd": args.target_usd,
            "stop_usd": args.stop_usd,
            "slippage_points_per_fill": settings.phase1_slippage_points,
            "commission_and_swap": "not included; verify broker history",
        },
        "candidates": len(signals),
        "blocked_while_position_open": blocked,
        "overall": _metrics(trades),
        "uncertainty": _block_bootstrap(trades),
        "by_direction": {
            direction: _metrics([trade for trade in trades if trade.direction == direction])
            for direction in ("BUY", "SELL")
        },
        "by_session_pkt": {
            session: _metrics([trade for trade in trades if trade.session_pkt == session])
            for session in sorted({trade.session_pkt for trade in trades})
        },
        "trades": [asdict(trade) for trade in trades],
        "limitations": [
            "Rule interpretation is preliminary until the full tutorial is reviewed.",
            "M5 OHLC cannot reveal tick-level path; ambiguous bars are handled stop-first.",
            "This is one in-sample descriptive month, not independent proof of profitability.",
            "Commission and swap are unavailable from OHLC and are excluded.",
        ],
    }
    output = args.output or Path("data/reports") / (
        f"ema20_three_step_m5_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "trades"}, indent=2))
    print(f"report={output.resolve()}")


if __name__ == "__main__":
    main()
