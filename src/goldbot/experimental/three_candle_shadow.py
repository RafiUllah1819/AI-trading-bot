"""Forward-only shadow tracking for the GOLD three-candle wick sweep."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from typing import Any, Literal, NamedTuple

import pandas as pd

from goldbot.config import Settings
from goldbot.data.validation import TIMEFRAME_DURATION
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.experimental.forward_exits import settle_shadow_bar

PLANS = {
    Timeframe.M3: ((8, 15), (6, 15)),
    Timeframe.M5: ((6, 10),),
    Timeframe.M15: ((15, 15),),
}
BUY_PLANS = {
    Timeframe.M3: ((6, 15),),
    Timeframe.M5: ((5, 15),),
    Timeframe.M15: ((5, 15),),
}
CLOSE_INSIDE_SELL_PLANS = {Timeframe.M5: ((7, 15),), Timeframe.M15: ((15, 15), (8, 15))}
EXIT_GRID = ((15, 15), *((tp, sl) for tp in range(4, 9) for sl in (10, 15)))
Side = Literal["BUY", "SELL"]
CLOSE_INSIDE = {(Timeframe.M3, "SELL"), (Timeframe.M5, "BUY")}
BREAKOUT_CANDLE = {
    (Timeframe.M3, "SELL"): 1,
    (Timeframe.M5, "SELL"): 3,
    (Timeframe.M15, "SELL"): 1,
    (Timeframe.M3, "BUY"): 3,
    (Timeframe.M5, "BUY"): 2,
    (Timeframe.M15, "BUY"): 3,
}


class Bar(NamedTuple):
    time: datetime
    open: float
    high: float
    low: float
    close: float
    spread: float


def _inside_formation(parent: Bar, inside: Bar, test: Bar, close_only: bool) -> bool:
    return (
        inside.high < parent.high
        and inside.low > parent.low
        and inside.low <= test.close <= inside.high
        and (close_only or inside.low <= test.open <= inside.high)
    )


def sell_pattern(parent: Bar, inside: Bar, test: Bar, *, close_only: bool = True) -> bool:
    return (
        _inside_formation(parent, inside, test, close_only)
        and inside.high < test.high <= parent.high
        and (close_only or test.low >= inside.low)
    )


def buy_pattern(parent: Bar, inside: Bar, test: Bar, *, close_only: bool = False) -> bool:
    return (
        _inside_formation(parent, inside, test, close_only)
        and parent.low <= test.low < inside.low
        and (close_only or test.high <= inside.high)
    )


def _track_key(timeframe: Timeframe, side: Side, close_inside_variant: bool = False) -> str:
    base = timeframe.value if side == "SELL" else f"{timeframe.value}_BUY"
    return f"{base}_CLOSE_INSIDE" if close_inside_variant else base


def _breakouts(
    bars: list[Bar], timeframe: Timeframe, side: Side, active: datetime,
    close_inside_variant: bool = False,
) -> Iterator[tuple[int, datetime, float]]:
    duration = TIMEFRAME_DURATION[timeframe]
    buy = side == "BUY"
    pattern = buy_pattern if buy else sell_pattern
    close_only = close_inside_variant or (timeframe, side) in CLOSE_INSIDE
    reference = BREAKOUT_CANDLE[timeframe, side] - 1
    for i in range(2, len(bars)):
        parent, inside, test = bars[i - 2:i + 1]
        pattern_at = test.time + duration
        if (
            pattern_at < active or parent.time + duration != inside.time
            or inside.time + duration != test.time
            or not pattern(parent, inside, test, close_only=close_only)
        ):
            continue
        anchor = (parent, inside, test)[reference]
        level = anchor.high if buy else anchor.low
        for j in range(i + 1, min(i + 7, len(bars))):
            signal = bars[j]
            if signal.time != bars[j - 1].time + duration:
                break
            confirmed = (
                signal.close > max(signal.open, level) if buy
                else signal.close < min(signal.open, level)
            )
            if confirmed:
                yield j, pattern_at, level
                break


def _entries(
    bars: list[Bar], timeframe: Timeframe, active: datetime, slip: float, max_spread: float,
    side: Side, point: float, close_inside_variant: bool = False,
) -> dict[int, tuple[float, datetime, float]]:
    duration = TIMEFRAME_DURATION[timeframe]
    buy = side == "BUY"
    entries: dict[int, tuple[float, datetime, float]] = {}
    for j, pattern_at, level in _breakouts(bars, timeframe, side, active, close_inside_variant):
        if j + 1 >= len(bars):
            continue
        signal, entry_bar = bars[j:j + 2]
        price = entry_bar.open + entry_bar.spread * point + slip if buy else entry_bar.open - slip
        if (
            entry_bar.time == signal.time + duration
            and 0 <= entry_bar.spread <= max_spread
            and (buy or timeframe != Timeframe.M5 or 0 <= level - price <= 2)
        ):
            entries.setdefault(j + 1, (price, pattern_at, level))
    return entries


def _closed_bars(frame: pd.DataFrame, timeframe: Timeframe, now: datetime) -> list[Bar]:
    duration = TIMEFRAME_DURATION[timeframe]
    return [
        Bar(stamp.to_pydatetime(), float(opening), float(high), float(low),
            float(close), float(spread))
        for stamp, opening, high, low, close, spread in zip(
            pd.to_datetime(frame["time"], utc=True), frame["open"], frame["high"],
            frame["low"], frame["close"], frame["spread"], strict=True,
        )
        if stamp.to_pydatetime() + duration <= now
    ]


def advance_three_candle_shadow(
    settings: Settings, frame: pd.DataFrame, timeframe: Timeframe,
    spec: SymbolSpec, now: datetime, *, side: Side = "SELL",
    close_inside_variant: bool = False,
) -> None:
    duration = TIMEFRAME_DURATION[timeframe]
    now = now.astimezone(UTC)
    bars = _closed_bars(frame, timeframe, now)
    if len(bars) < 10:
        return
    gain, loss = spec.tick_value_profit or spec.tick_value, spec.tick_value_loss or spec.tick_value
    if not all(isfinite(v) and v > 0 for v in (gain, loss, spec.tick_size, spec.point)):
        raise ValueError("Invalid GOLD tick values for three-candle shadow")
    gain, loss = 0.01 * gain / spec.tick_size, 0.01 * loss / spec.tick_size
    slip = settings.phase1_slippage_points * spec.point
    if close_inside_variant and (side != "SELL" or timeframe not in CLOSE_INSIDE_SELL_PLANS):
        raise ValueError("The additional close-inside journal is available for M5/M15 SELL")
    key = (settings.symbol, _track_key(timeframe, side, close_inside_variant))
    plans = BUY_PLANS[timeframe] if side == "BUY" else PLANS[timeframe]
    if close_inside_variant:
        plans = CLOSE_INSIDE_SELL_PLANS[timeframe]
    grid = EXIT_GRID if side == "SELL" else ()
    sign = 1 if side == "BUY" else -1
    path = settings.experimental_signal_db
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS three_candle_cursor (
                symbol TEXT, timeframe TEXT, started TEXT NOT NULL, last_bar TEXT NOT NULL,
                PRIMARY KEY(symbol,timeframe));
            CREATE TABLE IF NOT EXISTS three_candle_trades (
                symbol TEXT, timeframe TEXT, opened TEXT, tp_cash INTEGER,
                pattern_at TEXT NOT NULL, level REAL NOT NULL, entry REAL NOT NULL,
                side TEXT NOT NULL DEFAULT 'SELL', target REAL NOT NULL, stop REAL NOT NULL,
                deadline TEXT, gain REAL NOT NULL, loss REAL NOT NULL,
                closed TEXT, reason TEXT, pnl REAL,
                PRIMARY KEY(symbol,timeframe,opened,tp_cash));
            CREATE INDEX IF NOT EXISTS three_candle_pending
                ON three_candle_trades(symbol,timeframe) WHERE closed IS NULL;
            CREATE TABLE IF NOT EXISTS three_candle_exit_grid (
                symbol TEXT, timeframe TEXT, opened TEXT, tp_cash INTEGER, sl_cash INTEGER,
                pattern_at TEXT NOT NULL, level REAL NOT NULL, entry REAL NOT NULL,
                side TEXT NOT NULL DEFAULT 'SELL', target REAL NOT NULL, stop REAL NOT NULL,
                deadline TEXT, gain REAL NOT NULL, loss REAL NOT NULL,
                closed TEXT, reason TEXT, pnl REAL,
                PRIMARY KEY(symbol,timeframe,opened,tp_cash,sl_cash));
            CREATE INDEX IF NOT EXISTS three_candle_grid_pending
                ON three_candle_exit_grid(symbol,timeframe) WHERE closed IS NULL;
        """)
        db.execute("BEGIN IMMEDIATE")
        cursor = db.execute(
            "SELECT started,last_bar FROM three_candle_cursor WHERE symbol=? AND timeframe=?", key,
        ).fetchone()
        latest = bars[-1].time.isoformat()
        if cursor is None:
            db.execute("INSERT INTO three_candle_cursor VALUES (?,?,?,?)",
                       (*key, now.isoformat(), latest))
            return
        last = datetime.fromisoformat(cursor["last_bar"])
        if last >= bars[-1].time:
            return
        if last < bars[0].time or not any(bar.time == last for bar in bars):
            raise ValueError(f"{timeframe.value} history is too short to resume shadow tracking")
        active = datetime.fromisoformat(cursor["started"])
        signals = _entries(
            bars, timeframe, active, slip, settings.max_spread_points, side, spec.point,
            close_inside_variant,
        )
        for index, bar in enumerate(bars):
            if bar.time <= last:
                continue
            pending_sql = """SELECT *, 0 AS research FROM three_candle_trades
                             WHERE symbol=? AND timeframe=? AND closed IS NULL"""
            pending = db.execute(pending_sql, key).fetchall()
            grid_sql = """SELECT *, 1 AS research FROM three_candle_exit_grid
                          WHERE symbol=? AND timeframe=? AND closed IS NULL"""
            grid_pending = db.execute(grid_sql, key).fetchall()
            if bar.time >= active and index in signals:
                entry, pattern_at, level = signals[index]
                if not pending:
                    db.executemany(
                        """INSERT INTO three_candle_trades
                         (symbol,timeframe,opened,tp_cash,pattern_at,level,entry,side,
                          target,stop,gain,loss) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        [
                            (*key, bar.time.isoformat(), tp, pattern_at.isoformat(), level, entry,
                             side, round(entry + sign * tp / gain, spec.digits),
                             round(entry - sign * sl / loss, spec.digits), gain, loss)
                            for tp, sl in plans
                        ],
                    )
                    pending = db.execute(pending_sql, key).fetchall()
                busy = {(leg["tp_cash"], leg["sl_cash"]) for leg in grid_pending}
                db.executemany(
                    """INSERT INTO three_candle_exit_grid
                       (symbol,timeframe,opened,tp_cash,sl_cash,pattern_at,level,entry,target,stop,
                        gain,loss) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [
                        (*key, bar.time.isoformat(), tp, sl, pattern_at.isoformat(), level, entry,
                         round(entry - tp / gain, spec.digits),
                         round(entry + sl / loss, spec.digits), gain, loss)
                        for tp, sl in grid
                        if (tp, sl) not in plans and (tp, sl) not in busy
                    ],
                )
                grid_pending = db.execute(grid_sql, key).fetchall()
            for leg in [*pending, *grid_pending]:
                outcome = settle_shadow_bar(
                    leg, bar.time, (bar.open, bar.high, bar.low, bar.close),
                    max(0, bar.spread) * spec.point, slip, duration,
                )
                if outcome is not None:
                    values = ((bar.time + duration).isoformat(), *outcome, *key,
                              leg["opened"], leg["tp_cash"])
                    if leg["research"]:
                        db.execute(
                            """UPDATE three_candle_exit_grid SET closed=?,reason=?,pnl=?
                               WHERE symbol=? AND timeframe=? AND opened=?
                                 AND tp_cash=? AND sl_cash=?""",
                            (*values, leg["sl_cash"]),
                        )
                    else:
                        db.execute(
                            """UPDATE three_candle_trades SET closed=?,reason=?,pnl=?
                               WHERE symbol=? AND timeframe=? AND opened=? AND tp_cash=?""",
                            values,
                        )
        db.execute(
            "UPDATE three_candle_cursor SET last_bar=? WHERE symbol=? AND timeframe=?",
            (latest, *key),
        )


def _plan_results(values: list[float | None]) -> dict[str, Any]:
    settled = [value for value in values if value is not None]
    equity = peak = drawdown = 0.0
    for pnl in settled:
        equity += pnl
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return {
        "wins": sum(value > 0 for value in settled),
        "losses": sum(value < 0 for value in settled),
        "open": len(values) - len(settled),
        "net": round(equity, 2) if settled else None,
        "drawdown": round(drawdown, 2) if settled else None,
    }


def read_three_candle_shadow(path: Path, symbol: str) -> list[dict[str, Any]]:
    tracks: list[tuple[Timeframe, Side, bool, tuple[tuple[int, int], ...]]] = []
    for tf, plans in PLANS.items():
        tracks.append((tf, "SELL", False, plans))
        if tf in CLOSE_INSIDE_SELL_PLANS:
            tracks.append((tf, "SELL", True, CLOSE_INSIDE_SELL_PLANS[tf]))
    tracks.extend((tf, "BUY", False, plans) for tf, plans in BUY_PLANS.items())
    result: list[dict[str, Any]] = [
        {"timeframe": tf.value, "side": side, "last_candle": None,
         "formation": "Close inside" if alternate or (tf, side) in CLOSE_INSIDE
         else "Strict wick sweep",
         "breakout_candle": BREAKOUT_CANDLE[tf, side], "close_inside_variant": alternate, "plans": [
            {"tp": tp, "sl": sl, **_plan_results([])}
            for tp, sl in plans
        ], "research": [
            {"tp": tp, "sl": sl, **_plan_results([])}
            for tp, sl in EXIT_GRID if side == "SELL" and (tp, sl) not in plans
        ], "recent": []}
        for tf, side, alternate, plans in tracks
    ]
    if not path.exists():
        return result
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='three_candle_cursor'",
        ).fetchone():
            return result
        grid_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='three_candle_exit_grid'",
        ).fetchone() is not None
        for item in result:
            timeframe = Timeframe(item["timeframe"])
            key = (symbol, _track_key(timeframe, item["side"], item["close_inside_variant"]))
            cursor = db.execute(
                "SELECT last_bar FROM three_candle_cursor WHERE symbol=? AND timeframe=?", key,
            ).fetchone()
            if cursor is None:
                continue
            duration = TIMEFRAME_DURATION[timeframe]
            last_bar = datetime.fromisoformat(cursor["last_bar"])
            item["last_candle"] = (last_bar + duration).isoformat()
            for plan in item["plans"]:
                values = [row[0] for row in db.execute(
                    """SELECT pnl FROM three_candle_trades
                       WHERE symbol=? AND timeframe=? AND tp_cash=?
                         AND (closed IS NULL OR NOT EXISTS (
                           SELECT 1 FROM three_candle_trades pending
                           WHERE pending.symbol=three_candle_trades.symbol
                             AND pending.timeframe=three_candle_trades.timeframe
                             AND pending.opened=three_candle_trades.opened
                             AND pending.closed IS NULL
                         )) ORDER BY opened""",
                    (*key, plan["tp"]),
                )]
                plan.update(_plan_results(values))
            if grid_exists:
                for plan in item["research"]:
                    values = [row[0] for row in db.execute(
                        """SELECT pnl FROM three_candle_exit_grid
                           WHERE symbol=? AND timeframe=? AND tp_cash=? AND sl_cash=?
                           ORDER BY opened""",
                        (*key, plan["tp"], plan["sl"]),
                    )]
                    plan.update(_plan_results(values))
            item["recent"] = [dict(row) for row in db.execute(
                """SELECT opened,pattern_at,level,entry,stop,target,tp_cash,closed,reason,pnl
                   FROM three_candle_trades WHERE symbol=? AND timeframe=?
                   ORDER BY opened DESC,tp_cash DESC LIMIT 20""", key,
            )]
    return result
