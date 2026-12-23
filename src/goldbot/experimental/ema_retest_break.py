"""The user's two shadow-only M5 retest rules, agreed on 2026-12-18. SELL is the mirror of BUY.

1. CROSS: EMA 9 closes above the other line. No entry.
2. PULLBACK: price makes a high clear of EMA 9, then comes back and touches a line. No entry.
3. BREAK: a candle closes above the highest high since the cross.
4. RETEST: EMA 9/21 requires a directional close back past EMA9 on the touch candle.
   VWAP uses the first touch tick. One entry per cross.
5. SL $0.50 past the last 20 candles' low, $4 to $20 away. TP the same distance. Once the trade has
   been $7 up, the SL follows $1 behind its best profit and never below +$4. No time limit.

The other line is EMA 21 in ``EMA_RULE``, which replaced ``m5_ema_retest_5``, and the session VWAP
in ``VWAP_RULE``, which replaced the video strategy ``m5_vwap_ema_cross_2h``. VWAP starts again when
the market reopens after its daily break. That jump is not a cross, and it ends any setup.

Each rule keeps its trades in its own table. The practice portfolio may take them. The XM route
never reads these tables, so they cannot become orders.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.tick_coverage import Coverage, read_complete_ticks
from goldbot.domain import SymbolSpec
from goldbot.experimental.shadow_setups import CLOSURE_RETRIES, TICK_RETRIES
from goldbot.features.indicators import ema

CANDLE = timedelta(minutes=5)
STRUCTURE_CANDLES = 20
STOP_BUFFER = 0.50
MIN_RISK, MAX_RISK = 4.0, 20.0
LOCK_FROM, LOCK_FLOOR, FOLLOW_GAP = 7.0, 4.0, 1.0
# The best profit is read this often, like the XM bot does, so a spike between looks is not kept.
LOOK_EVERY = timedelta(seconds=5)
LOTS = 0.01
# The monitor's full cycle can take most of a minute, so a touch is found from the ticks and booked
# at the tick where it happened. One found later than this was not being watched: it is missed.
MAX_ENTRY_DELAY = timedelta(minutes=2)


@dataclass(frozen=True)
class Rule:
    name: str  # the strategy's name everywhere else
    table: str  # its tables are called this, plus _trades and _state
    source: str  # marks its trades in the practice portfolio
    line: Literal["EMA21", "EMA15", "VWAP"]

    @property
    def trades(self) -> str:
        return f"{self.table}_trades"

    @property
    def state(self) -> str:
        return f"{self.table}_state"


EMA_RULE = Rule("m5_ema_retest_break", "ema_retest_break", "retest", "EMA21")
VWAP_RULE = Rule("m5_vwap_retest_break", "vwap_retest_break", "vwap_retest", "VWAP")
RULES = (EMA_RULE, VWAP_RULE)


@dataclass(frozen=True)
class Waiting:
    """A break that has happened and is waiting for price to come back to a line."""

    side: Literal["BUY", "SELL"]
    level: float  # the nearer line: a touch is price reaching it
    structure: float  # the last 20 candles' low for a BUY, high for a SELL


def sessions(times: pd.Series) -> pd.Series:
    """The trading day of each candle. Gold reopens at 6 pm New York, in summer and winter."""
    local = pd.to_datetime(times, utc=True).dt.tz_convert("America/New_York")
    return (local.dt.tz_localize(None) + pd.Timedelta(hours=6)).dt.floor("D")


def _vwap(closed: pd.DataFrame, day: pd.Series) -> pd.Series:
    volume = closed["tick_volume"].astype(float)
    typical = (closed["high"] + closed["low"] + closed["close"]).astype(float) / 3
    total = volume.groupby(day).cumsum().replace(0, np.nan)
    return (typical * volume).groupby(day).cumsum() / total


def waiting_retest(closed: pd.DataFrame, rule: Rule = EMA_RULE) -> Waiting | None:
    """The setup that the candle after these closed M5 candles can complete, if there is one.

    An average moves with the running candle, but price meets a running average exactly when it
    reaches that average's last closed value, so the closed value is the level to touch.
    """
    high, low, close = (closed[key].astype(float).to_numpy() for key in ("high", "low", "close"))
    fast = ema(closed["close"].astype(float), 9).to_numpy()
    if rule.line == "VWAP":
        day = sessions(closed["time"])
        slow, reopened = _vwap(closed, day).to_numpy(), (day != day.shift()).to_numpy()
    else:
        slow = ema(closed["close"].astype(float), 21).to_numpy()
        reopened = np.zeros(len(closed), dtype=bool)
    sign, stage, top, clear = 0, "DONE", 0.0, False
    for i in range(1, len(closed)):
        if reopened[i]:
            sign, stage = 0, "DONE"
            continue
        before, gap = fast[i - 1] - slow[i - 1], fast[i] - slow[i]
        crossed = 1 if before <= 0 < gap else -1 if before >= 0 > gap else 0
        sign = crossed or sign
        if not sign:
            continue
        # Flip SELL prices so that "high", "low" and "above" read the same for both sides.
        near, far = (low[i], high[i]) if sign == 1 else (-high[i], -low[i])
        ema9 = sign * fast[i]
        if crossed:
            stage, top, clear = "PULLBACK", far, near > ema9
            continue
        if stage == "PULLBACK":
            if near > ema9:
                clear = True
            elif clear:
                stage = "BREAK"
        elif stage == "BREAK":
            if sign * close[i] > top:
                stage = "RETEST"
        elif stage == "RETEST" and near <= max(sign * fast[i - 1], sign * slow[i - 1]):
            stage = "DONE"  # this candle touched it: the entry was taken or missed
        top = max(top, far)
    if stage != "RETEST":
        return None
    recent = slice(-STRUCTURE_CANDLES, None)
    return Waiting(
        "BUY" if sign == 1 else "SELL", float(sign * max(sign * fast[-1], sign * slow[-1])),
        float(low[recent].min() if sign == 1 else high[recent].max()),
    )


def locked_profit(peak: float, reward: float) -> float | None:
    """The profit the moved SL holds, or None while the SL is still where it started."""
    if not peak >= LOCK_FROM < reward:
        return None
    return max(LOCK_FLOOR, peak - FOLLOW_GAP)


def stop_now(trade: sqlite3.Row) -> float:
    """Where the SL of a saved trade stands after following the profit."""
    sign = 1 if trade["side"] == "BUY" else -1
    locked = locked_profit(trade["peak"], abs(trade["target"] - trade["entry"]))
    return float(trade["stop"] if locked is None else round(trade["entry"] + sign * locked, 2))


def _stamp(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _tables(
    db: sqlite3.Connection, symbol: str, now: datetime, rule: Rule = EMA_RULE,
) -> None:
    db.execute(f"""CREATE TABLE IF NOT EXISTS {rule.state} (
        symbol TEXT PRIMARY KEY, started TEXT NOT NULL, last_candle TEXT,
        missed INTEGER NOT NULL DEFAULT 0)""")
    db.execute(f"""CREATE TABLE IF NOT EXISTS {rule.trades} (
        symbol TEXT NOT NULL, opened TEXT NOT NULL, side TEXT NOT NULL,
        confirmed_at TEXT NOT NULL, entry REAL NOT NULL, stop REAL NOT NULL,
        target REAL NOT NULL, cursor TEXT NOT NULL, retries INTEGER NOT NULL DEFAULT 0,
        looked_at TEXT NOT NULL, mark REAL, peak REAL NOT NULL DEFAULT 0,
        closed TEXT, exit REAL, status TEXT NOT NULL DEFAULT 'OPEN', pnl REAL,
        PRIMARY KEY (symbol, opened))""")
    db.execute(f"""CREATE UNIQUE INDEX IF NOT EXISTS {rule.table}_one_open
        ON {rule.trades}(symbol) WHERE closed IS NULL""")
    db.execute(f"INSERT OR IGNORE INTO {rule.state} (symbol,started) VALUES (?,?)",
               (symbol, _stamp(now)))


def _settle(
    db: sqlite3.Connection, row: sqlite3.Row, gateway: ReadOnlyMT5Gateway, spec: SymbolSpec,
    now: datetime, slippage: float, rule: Rule = EMA_RULE, *, trail: bool = True,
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
    retries, cursor = 0, window.through
    closed = exit_price = pnl = None
    status = "OPEN"
    if window.coverage is not Coverage.READY:
        retries, cursor = row["retries"] + 1, start
        if window.coverage is Coverage.TICKS_MISSING and retries >= TICK_RETRIES:
            closed, status = start, "DATA_GAP"
    sign = 1 if row["side"] == "BUY" else -1
    entry, reward = row["entry"], abs(row["target"] - row["entry"])
    mark, peak, looked_at = row["mark"], row["peak"], datetime.fromisoformat(row["looked_at"])
    for at, bid, ask in window.ticks:
        if at >= looked_at + LOOK_EVERY:
            if mark is not None:
                peak = max(peak, sign * (mark - entry))
            looked_at += LOOK_EVERY * ((at - looked_at) // LOOK_EVERY)
        mark = bid if sign == 1 else ask
        locked = locked_profit(peak, reward) if trail else None
        stop = row["stop"] if locked is None else entry + sign * locked
        if sign * (mark - stop) <= 0:
            closed, exit_price = at, mark - sign * slippage
            status = "SL" if locked is None else "TRAILING_STOP"
        elif sign * (mark - row["target"]) >= 0:
            closed, status, exit_price = at, "TP", row["target"]
        if closed is not None:
            break
    if exit_price is not None:
        change = sign * (exit_price - entry)
        value = (spec.tick_value_profit if change >= 0 else spec.tick_value_loss) or spec.tick_value
        pnl = round(change / spec.tick_size * value * LOTS, 2)
    db.execute(f"""UPDATE {rule.trades}
        SET cursor=?,retries=?,looked_at=?,mark=?,peak=?,closed=?,exit=?,status=?,pnl=?
        WHERE symbol=? AND opened=? AND closed IS NULL""",
               (_stamp(cursor), retries, _stamp(looked_at), mark, round(peak, 2),
                _stamp(closed) if closed else None, exit_price, status, pnl,
                row["symbol"], row["opened"]))
    return closed is not None


def confirms_retest(sign: int, opening: float, close: float, fast: float, slow: float) -> bool:
    """The touching candle must reject the average with the trend still intact."""
    return (sign * (close - opening) > 0 and sign * (close - fast) > 0
            and sign * (fast - slow) > 0)


def _first_touch(
    gateway: ReadOnlyMT5Gateway, symbol: str, setup: Waiting, candle: datetime, now: datetime,
    *, confirmed: bool = False,
) -> tuple[datetime, float, float] | None:
    """First valid tick after confirmation, or the first line touch for immediate entries."""
    end = candle + CANDLE
    ticks = gateway.ticks(symbol, candle, min(now, end), allow_empty=True)
    if ticks.empty:
        return None
    sign = 1 if setup.side == "BUY" else -1
    for at, bid, ask in ticks.sort_values("time", kind="stable")[
        ["time", "bid", "ask"]
    ].itertuples(index=False, name=None):
        if (candle <= at < end and at <= now and 0 < bid <= ask
                and (confirmed or sign * (bid - setup.level) <= 0)):
            return at.to_pydatetime().astimezone(UTC), float(bid), float(ask)
    return None


def advance_ema_retest_break(
    path: Path, gateway: ReadOnlyMT5Gateway, symbol: str, m5: pd.DataFrame, spec: SymbolSpec,
    now: datetime, *, max_spread_points: float, slippage_points: float,
    entries_only: bool = False, rule: Rule = EMA_RULE,
    confirm_ema_close: bool = True,
) -> None:
    """Settle the open trade, then open a new one if price has touched a line.

    It checks the running candle and the one before, whose last minute may not have been seen yet.
    ``m5`` includes the running candle. ``entries_only`` is for the quick looks between full
    cycles: while a trade is open it does nothing and leaves the touch to the next full cycle.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        with db:
            _tables(db, symbol, now, rule)
        busy = db.execute(
            f"SELECT * FROM {rule.trades} WHERE symbol=? AND closed IS NULL", (symbol,),
        ).fetchone()
        if busy is not None:
            if entries_only:
                return
            with db:
                if _settle(db, busy, gateway, spec, now, slippage_points * spec.point, rule):
                    busy = None
        handled = db.execute(
            f"SELECT last_candle FROM {rule.state} WHERE symbol=?", (symbol,),
        ).fetchone()[0]
        touch = None
        confirmed = rule == EMA_RULE and confirm_ema_close
        for row in (-2, -1):
            candle = pd.Timestamp(m5["time"].iloc[row]).to_pydatetime()
            if not candle < now <= candle + CANDLE + MAX_ENTRY_DELAY or (
                handled is not None and datetime.fromisoformat(handled) >= candle
            ):
                continue  # too old, or this candle's touch was already dealt with
            if confirmed and now < candle + CANDLE:
                continue
            setup = waiting_retest(m5.iloc[:row], rule)
            if setup is None:
                continue
            if rule.line == "VWAP" and sessions(m5["time"].iloc[row - 1:][:2]).nunique() > 1:
                continue  # the market just reopened with a new VWAP
            sign = 1 if setup.side == "BUY" else -1
            if sign * (float(m5["low" if sign == 1 else "high"].iloc[row]) - setup.level) > 0:
                continue  # not touched
            trigger = candle
            if confirmed:
                prices = m5["close"].iloc[:len(m5) + row + 1].astype(float)
                if not confirms_retest(
                    sign, float(m5["open"].iloc[row]), float(prices.iloc[-1]),
                    float(ema(prices, 9).iloc[-1]), float(ema(prices, 21).iloc[-1]),
                ):
                    continue
                trigger = candle + CANDLE
            touch = _first_touch(gateway, symbol, setup, trigger, now, confirmed=confirmed)
            break
        if touch is None or setup is None:
            return  # no touch, or its tick has not arrived yet and the next look tries again
        at, bid, ask = touch
        ended = db.execute(
            f"SELECT MAX(closed) FROM {rule.trades} WHERE symbol=?", (symbol,),
        ).fetchone()[0]
        # One trade at a time: a touch while the previous one was open is skipped, not missed.
        free = busy is None and (ended is None or datetime.fromisoformat(ended) < at)
        if confirmed and ended is not None and datetime.fromisoformat(ended) >= candle:
            free = False
        tradable = now - at <= MAX_ENTRY_DELAY and (
            ask - bid <= max_spread_points * spec.point + 1e-9
        )
        with db:
            if free and tradable:
                entry = ask if sign == 1 else bid
                risk = min(MAX_RISK, max(MIN_RISK, sign * (entry - setup.structure) + STOP_BUFFER))
                db.execute(f"""INSERT INTO {rule.trades}
                    (symbol,opened,side,confirmed_at,entry,stop,target,cursor,looked_at)
                    VALUES (?,?,?,?,?,?,?,?,?)""",
                           (symbol, _stamp(at), setup.side, _stamp(trigger), entry,
                            round(entry - sign * risk, spec.digits),
                            round(entry + sign * risk, spec.digits), _stamp(at), _stamp(at)))
            db.execute(f"UPDATE {rule.state} SET last_candle=?,missed=missed+? WHERE symbol=?",
                       (_stamp(candle), int(free and not tradable), symbol))
