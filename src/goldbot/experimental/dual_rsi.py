"""Closed-candle Dual RSI signals and fixed-time simulated outcomes."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from goldbot.data.validation import TIMEFRAME_DURATION
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.features.indicators import rsi

DUAL_RSI_TIMEFRAMES = (Timeframe.M5, Timeframe.M15, Timeframe.M30, Timeframe.H1)
DUAL_RSI_SHADOW_LOT = 0.01


def dual_rsi_signal(
    slow: float, previous_fast: float, fast: float,
) -> Literal["BUY", "SELL"] | None:
    if not all(math.isfinite(value) and 0 <= value <= 100 for value in (slow, previous_fast, fast)):
        return None
    if slow > 50 and previous_fast <= 60 < fast:
        return "BUY"
    if slow < 50 and previous_fast >= 40 > fast:
        return "SELL"
    return None


def _entry_price(
    bars: pd.DataFrame, index: int, timeframe: Timeframe, direction: str,
    spec: SymbolSpec, slippage_points: float,
) -> float | None:
    if index + 1 >= len(bars):
        return None
    entry = bars.iloc[index + 1]
    if entry["time"] != bars["time"].iloc[index] + TIMEFRAME_DURATION[timeframe]:
        return None
    bid, spread = float(entry["open"]), float(entry["spread"]) * spec.point
    if not (math.isfinite(bid) and bid > 0 and math.isfinite(spread) and spread >= 0):
        return None
    slip = slippage_points * spec.point
    return round(bid + spread + slip if direction == "BUY" else bid - slip, 8)


def dual_rsi_markout(
    bars: pd.DataFrame, index: int, timeframe: Timeframe, direction: str,
    spec: SymbolSpec, slippage_points: float, horizon_hours: int,
) -> float | None:
    duration = TIMEFRAME_DURATION[timeframe]
    count = horizon_hours * 3600 // int(duration.total_seconds())
    window = bars.iloc[index + 1:index + 1 + count]
    opened = bars["time"].iloc[index]
    if len(window) != count:
        return None
    expected_times = pd.date_range(opened + duration, periods=count, freq=duration)
    if any(
        actual != expected for actual, expected in zip(window["time"], expected_times, strict=True)
    ):
        return None
    last = window.iloc[-1]
    entry = _entry_price(bars, index, timeframe, direction, spec, slippage_points)
    slip = slippage_points * spec.point
    bid_exit, exit_spread = float(last["close"]), float(last["spread"]) * spec.point
    if entry is None or not (
        math.isfinite(bid_exit) and bid_exit > 0 and math.isfinite(exit_spread) and exit_spread >= 0
    ):
        return None
    move = (
        bid_exit - slip - entry if direction == "BUY" else entry - (bid_exit + exit_spread + slip)
    )
    value = spec.tick_value_profit if move >= 0 else spec.tick_value_loss
    if not all(math.isfinite(v) and v > 0 for v in (spec.tick_size, value or spec.tick_value)):
        return None
    return round(move / spec.tick_size * (value or spec.tick_value) * DUAL_RSI_SHADOW_LOT, 2)


def record_dual_rsi_history(
    path: Path, symbol: str, history: dict[Timeframe, pd.DataFrame], spec: SymbolSpec,
    slippage_points: float, *, since: datetime,
) -> None:
    snapshots = []
    signals = []
    for timeframe in DUAL_RSI_TIMEFRAMES:
        if timeframe not in history:
            continue
        bars = history[timeframe]
        close_times = bars["time"] + TIMEFRAME_DURATION[timeframe]
        slow = rsi(bars["close"], 50)
        fast = rsi(bars["close"], 10)
        for index in range(50, len(bars)):
            stamp = pd.Timestamp(close_times.iloc[index])
            latest = index == len(bars) - 1
            if not latest and stamp < since:
                continue
            values = float(slow.iloc[index]), float(fast.iloc[index - 1]), float(fast.iloc[index])
            if not all(math.isfinite(v) for v in values):
                continue
            direction = dual_rsi_signal(*values)
            closed_at = stamp.to_pydatetime().astimezone(UTC).isoformat()
            if latest:
                snapshots.append((symbol, timeframe.value, closed_at, json.dumps({
                    "candle_close": closed_at, "close": float(bars["close"].iloc[index]),
                    "rsi50": values[0], "previous_rsi10": values[1], "rsi10": values[2],
                    "direction": direction,
                }, allow_nan=False)))
            if direction is not None and stamp >= since:
                try_entry = _entry_price(bars, index, timeframe, direction, spec, slippage_points)
                signals.append((symbol, timeframe.value, closed_at, direction, *(
                    dual_rsi_markout(bars, index, timeframe, direction, spec, slippage_points, hour)
                    for hour in (1, 2)
                ), float(bars["close"].iloc[index]), *values, try_entry))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS dual_rsi_latest (
            symbol TEXT NOT NULL, timeframe TEXT NOT NULL, candle_close TEXT NOT NULL,
            payload TEXT NOT NULL, PRIMARY KEY(symbol, timeframe))""")
        db.execute("""CREATE TABLE IF NOT EXISTS dual_rsi_signals (
            symbol TEXT NOT NULL, timeframe TEXT NOT NULL, candle_close TEXT NOT NULL,
            direction TEXT NOT NULL, pnl_1h REAL, pnl_2h REAL,
            signal_price REAL, rsi50 REAL, previous_rsi10 REAL, rsi10 REAL, entry_price REAL,
            PRIMARY KEY(symbol, timeframe, candle_close))""")
        columns = {row[1] for row in db.execute("PRAGMA table_info(dual_rsi_signals)")}
        for column in ("signal_price", "rsi50", "previous_rsi10", "rsi10", "entry_price"):
            if column not in columns:
                db.execute(f"ALTER TABLE dual_rsi_signals ADD COLUMN {column} REAL")
        db.executemany("""INSERT INTO dual_rsi_latest VALUES (?, ?, ?, ?)
            ON CONFLICT(symbol, timeframe) DO UPDATE SET
                candle_close=excluded.candle_close, payload=excluded.payload
            WHERE excluded.candle_close >= dual_rsi_latest.candle_close""", snapshots)
        db.executemany("""INSERT INTO dual_rsi_signals (
                symbol, timeframe, candle_close, direction, pnl_1h, pnl_2h,
                signal_price, rsi50, previous_rsi10, rsi10, entry_price
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, timeframe, candle_close) DO UPDATE SET
                pnl_1h=COALESCE(dual_rsi_signals.pnl_1h, excluded.pnl_1h),
                pnl_2h=COALESCE(dual_rsi_signals.pnl_2h, excluded.pnl_2h),
                signal_price=COALESCE(dual_rsi_signals.signal_price, excluded.signal_price),
                rsi50=COALESCE(dual_rsi_signals.rsi50, excluded.rsi50),
                previous_rsi10=COALESCE(dual_rsi_signals.previous_rsi10, excluded.previous_rsi10),
                rsi10=COALESCE(dual_rsi_signals.rsi10, excluded.rsi10),
                entry_price=COALESCE(dual_rsi_signals.entry_price, excluded.entry_price)
            WHERE dual_rsi_signals.direction=excluded.direction AND (
                (dual_rsi_signals.pnl_1h IS NULL AND excluded.pnl_1h IS NOT NULL)
                OR (dual_rsi_signals.pnl_2h IS NULL AND excluded.pnl_2h IS NOT NULL)
                OR dual_rsi_signals.signal_price IS NULL
                OR (dual_rsi_signals.entry_price IS NULL AND excluded.entry_price IS NOT NULL)
            )""", signals)


def _performance(trades: list[dict[str, Any]]) -> dict[str, Any]:
    results = {}
    for key in ("pnl_1h", "pnl_2h"):
        settled = [trade[key] for trade in trades if trade[key] is not None]
        wins = [value for value in settled if value > 0]
        losses = [value for value in settled if value < 0]
        gross_profit, gross_loss = sum(wins), sum(losses)
        net = sum(settled)
        results[key] = {
            "settled": len(settled), "wins": len(wins), "losses": len(losses),
            "flat": len(settled) - len(wins) - len(losses),
            "gross_profit": round(gross_profit, 2), "gross_loss": round(gross_loss, 2),
            "net_pnl": round(net, 2) if settled else None,
            "average_pnl": round(net / len(settled), 2) if settled else None,
            "win_rate": round(100 * len(wins) / len(settled), 2) if settled else None,
            "profit_factor": round(gross_profit / -gross_loss, 2) if gross_loss else None,
        }
    return {"signals": len(trades), **results}


def read_dual_rsi(
    path: Path, symbol: str, *, since: datetime, today_since: datetime | None = None,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as db:
        table = db.execute("SELECT 1 FROM sqlite_master WHERE name='dual_rsi_latest'")
        if table.fetchone() is None:
            return []
        db.row_factory = sqlite3.Row
        results = []
        today_cutoff = (today_since or since).astimezone(UTC).isoformat()
        for timeframe in DUAL_RSI_TIMEFRAMES:
            row = db.execute("SELECT payload FROM dual_rsi_latest WHERE symbol=? AND timeframe=?", (
                symbol, timeframe.value,
            )).fetchone()
            trades = [dict(row) for row in db.execute("""SELECT candle_close, direction,
                signal_price, rsi50, previous_rsi10, rsi10, entry_price, pnl_1h, pnl_2h
                FROM dual_rsi_signals WHERE symbol=? AND timeframe=?
                AND candle_close>=? ORDER BY candle_close DESC""", (
                symbol, timeframe.value, since.astimezone(UTC).isoformat(),
            ))]
            today_trades = [trade for trade in trades if trade["candle_close"] >= today_cutoff]
            results.append({
                "timeframe": timeframe.value, "latest": json.loads(row[0]) if row else None,
                "summary": _performance(trades),
                "today": _performance(today_trades),
                "recent": trades[:20],
            })
    return results
