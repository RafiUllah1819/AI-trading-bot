"""Shadow-only M5 VWAP + EMA 9/21 crossover from the user's video, with the 2-hour rule.

Rules, fixed on 2026-12-17 and not to be tuned on the forward results:

1. EMA 9 crosses EMA 21 on a closed M5 candle, with the close on the same side of the day's VWAP.
2. No other cross in the 24 candles (2 hours) before it, and VWAP is not flat.
3. The next candle also closes on that side of VWAP, with the EMAs still crossed.
4. Enter at the live quote. SL is $0.50 beyond those two candles. TP is twice the SL distance.
5. One trade at a time. No breakeven, no trailing stop, no time limit.

Trades are kept in their own table. No demo or portfolio code reads it, so they cannot reach XM.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.tick_coverage import Coverage, read_complete_ticks
from goldbot.domain import SymbolSpec
from goldbot.experimental.shadow_setups import CLOSURE_RETRIES, TICK_RETRIES
from goldbot.features.indicators import atr, ema, ema_crossovers

VIDEO_CROSS = "m5_vwap_ema_cross_2h"
VIDEO_CROSS_BALANCED = "m5_vwap_ema_cross_balanced"
VIDEO_CROSS_HOUR_RESEARCH = "m5_vwap_ema_cross_positive_hours_shadow"
CANDLE = timedelta(minutes=5)
QUIET_CANDLES = 24
SLOPE_CANDLES = 12
MIN_SLOPE_ATR = 0.25
# A forward-only challenger. It deliberately changes only the two filters that made the
# original exceptionally rare; confirmation, quote freshness, costs and exits stay identical.
BALANCED_QUIET_CANDLES = 12
BALANCED_MIN_SLOPE_ATR = 0.10
# Selected only for forward observation after the Sep-Oct 2026 replay. These hours were positive
# in that same sample but failed an independent month split, so they are not execution evidence.
POSITIVE_HOURS_PKT = (1, 3, 13, 15, 16, 18)
PKT = ZoneInfo("Asia/Karachi")
STOP_BUFFER = 0.50
REWARD_RISK = 2.0
LOTS = 0.01
# A signal the monitor sees later than this was not really tradable, so it is not recorded.
MAX_ENTRY_DELAY = timedelta(minutes=2)

Quote = tuple[datetime, float, float]


@dataclass(frozen=True)
class CrossSignal:
    side: Literal["BUY", "SELL"]
    cross_at: datetime  # close of the candle that crossed
    confirmed_at: datetime  # close of the next candle
    stop: float


def cross_signals(
    m5: pd.DataFrame, *, quiet_candles: int = QUIET_CANDLES,
    min_slope_atr: float = MIN_SLOPE_ATR,
) -> list[CrossSignal]:
    """Every confirmed signal in closed M5 candles, oldest first."""
    if len(m5) < 2:
        return []
    frame = m5.reset_index(drop=True)
    times = pd.to_datetime(frame["time"], utc=True)
    high, low, close = (frame[key].astype(float) for key in ("high", "low", "close"))
    volume = frame["tick_volume"].astype(float)
    day = times.dt.floor("D")
    total = volume.groupby(day).cumsum().replace(0, np.nan)
    vwap = (((high + low + close) / 3 * volume).groupby(day).cumsum() / total).to_numpy()
    day_start = pd.Series(frame.index).groupby(day).transform("min").to_numpy()
    fast, slow = ema(close, 9), ema(close, 21)
    up, down = (value.fillna(False).to_numpy(bool) for value in ema_crossovers(fast, slow))
    gap = (fast - slow).to_numpy()
    side = np.where(up, 1, np.where(down, -1, 0))
    move = atr(frame, 14).to_numpy()
    prices = close.to_numpy()
    signals: list[CrossSignal] = []
    crosses = np.flatnonzero(side)
    for previous, cross in zip(crosses, crosses[1:], strict=False):
        index, sign = int(cross) + 1, int(side[cross])
        if index >= len(frame) or cross - previous < quiet_candles:
            continue
        if times[index] - times[cross] != CANDLE:
            continue
        slope = sign * (vwap[index] - vwap[max(index - SLOPE_CANDLES, day_start[index])])
        if not (
            sign * (prices[cross] - vwap[cross]) > 0
            and sign * (prices[index] - vwap[index]) > 0
            and sign * gap[index] > 0
            and slope >= min_slope_atr * move[index] > 0
        ):
            continue
        stop = (
            min(low[cross], low[index]) - STOP_BUFFER if sign == 1
            else max(high[cross], high[index]) + STOP_BUFFER
        )
        signals.append(CrossSignal(
            "BUY" if sign == 1 else "SELL",
            (times[cross] + CANDLE).to_pydatetime(), (times[index] + CANDLE).to_pydatetime(),
            float(stop),
        ))
    return signals


def _stamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _tables(
    db: sqlite3.Connection, symbol: str, now: datetime, *, balanced: bool = False,
    hour_filtered: bool = False,
) -> tuple[str, str]:
    suffix = "_positive_hours" if hour_filtered else "_balanced" if balanced else ""
    state = f"video_cross{suffix}_state"
    trades = f"video_cross{suffix}_trades"
    index = f"video_cross{suffix}_one_open"
    db.execute(f"""CREATE TABLE IF NOT EXISTS {state} (
        symbol TEXT PRIMARY KEY, started TEXT NOT NULL, last_candle TEXT,
        missed INTEGER NOT NULL DEFAULT 0)""")
    db.execute(f"""CREATE TABLE IF NOT EXISTS {trades} (
        symbol TEXT NOT NULL, opened TEXT NOT NULL, side TEXT NOT NULL,
        cross_at TEXT NOT NULL, confirmed_at TEXT NOT NULL,
        entry REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL,
        cursor TEXT NOT NULL, retries INTEGER NOT NULL DEFAULT 0, best REAL NOT NULL DEFAULT 0,
        closed TEXT, exit REAL, status TEXT NOT NULL DEFAULT 'OPEN', pnl REAL,
        PRIMARY KEY (symbol, opened))""")
    db.execute(f"""CREATE UNIQUE INDEX IF NOT EXISTS {index}
        ON {trades}(symbol) WHERE closed IS NULL""")
    db.execute(f"INSERT OR IGNORE INTO {state} (symbol,started) VALUES (?,?)",
               (symbol, _stamp(now)))
    return state, trades


def _settle(
    db: sqlite3.Connection, row: sqlite3.Row, gateway: ReadOnlyMT5Gateway, spec: SymbolSpec,
    now: datetime, slippage: float, *, trades: str = "video_cross_trades",
) -> bool:
    """Replay new ticks for the open trade. True once it has ended."""
    start = datetime.fromisoformat(row["cursor"])
    if start >= now:
        return False
    window = read_complete_ticks(
        gateway, row["symbol"], start, min(now, start + timedelta(hours=1)), now,
        accept_unusual_gap=row["retries"] >= CLOSURE_RETRIES,
    )
    if window.coverage is Coverage.WAITING:
        return False
    best, retries, cursor = row["best"], 0, window.through
    closed = exit_price = pnl = None
    status = "OPEN"
    if window.coverage is not Coverage.READY:
        retries, cursor = row["retries"] + 1, start
        if window.coverage is Coverage.TICKS_MISSING and retries >= TICK_RETRIES:
            closed, status = start, "DATA_GAP"
    sign = 1 if row["side"] == "BUY" else -1
    for at, bid, ask in window.ticks:
        mark = bid if sign == 1 else ask
        best = max(best, sign * (mark - row["entry"]))
        if sign * (mark - row["stop"]) <= 0:
            closed, status, exit_price = at, "SL", mark - sign * slippage
        elif sign * (mark - row["target"]) >= 0:
            closed, status, exit_price = at, "TP", row["target"]
        if closed is not None:
            break
    if exit_price is not None:
        change = sign * (exit_price - row["entry"])
        value = (spec.tick_value_profit if change >= 0 else spec.tick_value_loss) or spec.tick_value
        pnl = round(change / spec.tick_size * value * LOTS, 2)
    db.execute(f"""UPDATE {trades}
        SET cursor=?,retries=?,best=?,closed=?,exit=?,status=?,pnl=?
        WHERE symbol=? AND opened=? AND closed IS NULL""",
               (_stamp(cursor), retries, round(best, 2), _stamp(closed) if closed else None,
                exit_price, status, pnl, row["symbol"], row["opened"]))
    return closed is not None


def advance_video_cross(
    path: Path, gateway: ReadOnlyMT5Gateway, symbol: str, m5: pd.DataFrame, spec: SymbolSpec,
    now: datetime, quote: Quote | None, *, max_spread_points: float, slippage_points: float,
    balanced: bool = False, hour_filtered: bool = False,
) -> None:
    """Settle the open trade, then open a new one if the newest closed candle confirms a signal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        with db:
            state_table, trades_table = _tables(
                db, symbol, now, balanced=balanced, hour_filtered=hour_filtered,
            )
        pending = db.execute(
            f"SELECT * FROM {trades_table} WHERE symbol=? AND closed IS NULL", (symbol,),
        ).fetchone()
        if pending is not None:
            with db:
                if not _settle(
                    db, pending, gateway, spec, now, slippage_points * spec.point,
                    trades=trades_table,
                ):
                    return
        signals = cross_signals(
            m5,
            quiet_candles=BALANCED_QUIET_CANDLES
            if balanced or hour_filtered else QUIET_CANDLES,
            min_slope_atr=BALANCED_MIN_SLOPE_ATR
            if balanced or hour_filtered else MIN_SLOPE_ATR,
        )
        candle = pd.Timestamp(m5["time"].iloc[-1]).to_pydatetime() + CANDLE
        state = db.execute(
            f"SELECT last_candle FROM {state_table} WHERE symbol=?", (symbol,),
        ).fetchone()
        if not signals or signals[-1].confirmed_at != candle or (
            state["last_candle"] is not None
            and datetime.fromisoformat(state["last_candle"]) >= candle
        ):
            return
        if hour_filtered and candle.astimezone(PKT).hour not in POSITIVE_HOURS_PKT:
            return
        signal, sign = signals[-1], 1 if signals[-1].side == "BUY" else -1
        ended = db.execute(
            f"SELECT MAX(closed) FROM {trades_table} WHERE symbol=?", (symbol,),
        ).fetchone()[0]
        if ended is not None and datetime.fromisoformat(ended) >= candle:
            return  # the previous trade was still open when this one was confirmed
        in_time = now - candle <= MAX_ENTRY_DELAY
        if in_time and (quote is None or quote[0] < candle):
            return  # no usable price yet; the next cycle tries again
        opened = False
        with db:
            if in_time and quote is not None:
                at, bid, ask = quote
                entry = ask if sign == 1 else bid
                stop = round(signal.stop, spec.digits)
                risk = sign * (entry - stop)
                if (
                    ask - bid <= max_spread_points * spec.point + 1e-9
                    and risk > max(spec.stops_level * spec.point, 1e-8)
                ):
                    db.execute(f"""INSERT INTO {trades_table}
                        (symbol,opened,side,cross_at,confirmed_at,entry,stop,target,cursor)
                        VALUES (?,?,?,?,?,?,?,?,?)""",
                               (symbol, _stamp(at), signal.side, _stamp(signal.cross_at),
                                _stamp(candle), entry, stop,
                                round(entry + sign * REWARD_RISK * risk, spec.digits), _stamp(at)))
                    opened = True
            db.execute(f"UPDATE {state_table} SET last_candle=?,missed=missed+? WHERE symbol=?",
                       (_stamp(candle), 0 if opened else 1, symbol))
