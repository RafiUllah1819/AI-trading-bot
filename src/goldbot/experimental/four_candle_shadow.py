"""Independent four-candle breakout journal. It only consumes broker data."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.data.validation import TIMEFRAME_DURATION
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.features.indicators import ema

TIMEFRAMES = (Timeframe.M5, Timeframe.M3)
NAME = "Four-Candle Inside Bar Breakout"
SHADOW_LOTS = 0.01
M5_RISK_CAP_USD = 8.0
M5_EMA_BUFFER = 1.0
M5_EMA_TRIAL = "M5_EMA_BUFFER"
PARENT_COLUMNS = {
    "parent_high": "REAL",
    "parent_low": "REAL",
    "parent_buy_at": "TEXT",
    "parent_sell_at": "TEXT",
}


class Bar(NamedTuple):
    time: datetime
    open: float
    high: float
    low: float
    close: float


def formation(parent: Bar, inside: Bar, third: Bar) -> bool:
    return (
        parent.low < inside.low and inside.high < parent.high
        and parent.low < third.low and third.high < parent.high
        and third.low >= inside.low
        and inside.low <= min(third.open, third.close) <= inside.high
    )


def _bars(frame: pd.DataFrame) -> list[Bar]:
    return [
        Bar(pd.Timestamp(stamp).to_pydatetime(), float(op), float(high), float(low), float(close))
        for stamp, op, high, low, close in zip(
            frame["time"], frame["open"], frame["high"], frame["low"], frame["close"], strict=True,
        )
    ]


def _schema(db: sqlite3.Connection) -> None:
    db.executescript("""
        CREATE TABLE IF NOT EXISTS four_candle_cursor (
            symbol TEXT, timeframe TEXT, activated_at TEXT NOT NULL, last_bar TEXT NOT NULL,
            PRIMARY KEY (symbol, timeframe));
        CREATE TABLE IF NOT EXISTS four_candle_setup (
            symbol TEXT, timeframe TEXT, opens_at TEXT, expires_at TEXT NOT NULL,
            high REAL NOT NULL, low REAL NOT NULL, scanned_through TEXT NOT NULL,
            buy_at TEXT, sell_at TEXT, buy_eligible_at TEXT, sell_eligible_at TEXT,
            buy_ask REAL, sell_bid REAL, first_direction TEXT,
            status TEXT NOT NULL DEFAULT 'WAITING', finalized INTEGER NOT NULL DEFAULT 0,
            saw_tick INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (symbol, timeframe, opens_at));
        CREATE INDEX IF NOT EXISTS four_candle_pending
            ON four_candle_setup (symbol, timeframe) WHERE finalized=0;
        CREATE TABLE IF NOT EXISTS four_candle_intrabar_trade (
            symbol TEXT, timeframe TEXT, opens_at TEXT, scanned_through TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            side TEXT NOT NULL, opened_at TEXT, entry REAL, target REAL, stop REAL,
            closed_at TEXT, pnl REAL,
            profit_scale REAL, loss_scale REAL,
            PRIMARY KEY (symbol, timeframe, opens_at));
        CREATE INDEX IF NOT EXISTS four_candle_intrabar_trade_pending
            ON four_candle_intrabar_trade(symbol,timeframe)
            WHERE status='OPEN';
        CREATE TABLE IF NOT EXISTS four_candle_trial_start (
            symbol TEXT PRIMARY KEY, started_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS four_candle_trial_setup (
            symbol TEXT, opens_at TEXT, scanned_through TEXT NOT NULL,
            trend INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'WAITING',
            PRIMARY KEY (symbol, opens_at));
    """)


def _advance_ticks(
    db: sqlite3.Connection, row: sqlite3.Row, ticks: pd.DataFrame,
    through: datetime, close_bar: Bar | None, finalized: bool,
    max_spread: float, point: float,
) -> None:
    buy, sell = row["buy_at"], row["sell_at"]
    parent_buy, parent_sell = row["parent_buy_at"], row["parent_sell_at"]
    parent_high, parent_low = row["parent_high"], row["parent_low"]
    eligible_buy, eligible_sell = row["buy_eligible_at"], row["sell_eligible_at"]
    ask_entry, bid_entry, first = row["buy_ask"], row["sell_bid"], row["first_direction"]
    scanned = datetime.fromisoformat(row["scanned_through"])
    expires = datetime.fromisoformat(row["expires_at"])
    saw_tick = bool(row["saw_tick"])
    if not ticks.empty:
        for stamp, bid_raw, ask_raw in ticks.sort_values("time", kind="stable")[
            ["time", "bid", "ask"]
        ].itertuples(index=False, name=None):
            if not scanned <= stamp <= through or stamp >= expires:
                continue
            bid, ask = float(bid_raw), float(ask_raw)
            if not (isfinite(bid) and isfinite(ask) and 0 < bid <= ask):
                continue
            saw_tick = True
            eligible = ask - bid <= max_spread * point + 1e-9
            if bid > row["high"]:
                buy = buy or stamp.isoformat()
                first = first or "BUY"
                if parent_high is not None and bid > parent_high:
                    parent_buy = parent_buy or stamp.isoformat()
                if eligible and eligible_buy is None:
                    eligible_buy, ask_entry = stamp.isoformat(), ask
            elif bid < row["low"]:
                sell = sell or stamp.isoformat()
                first = first or "SELL"
                if parent_low is not None and bid < parent_low:
                    parent_sell = parent_sell or stamp.isoformat()
                if eligible and eligible_sell is None:
                    eligible_sell, bid_entry = stamp.isoformat(), bid
    if buy and sell:
        status = "AMBIGUOUS"
    elif finalized and (
        close_bar is None or not saw_tick
        or (close_bar.high > row["high"] and buy is None)
        or (close_bar.low < row["low"] and sell is None)
        or (parent_high is not None and close_bar.high > parent_high and parent_buy is None)
        or (parent_low is not None and close_bar.low < parent_low and parent_sell is None)
    ):
        status = "DATA GAP"
    elif eligible_buy or eligible_sell:
        side = "BUY" if eligible_buy else "SELL"
        status = f"{side} TRIGGERED"
        if finalized and close_bar is not None:
            held = close_bar.close > row["high"] if eligible_buy else close_bar.close < row["low"]
            status = "BREAKOUT HELD" if held else "FAILED FOLLOW-THROUGH"
    elif buy or sell:
        status = "SPREAD BLOCKED"
    else:
        status = "EXPIRED" if finalized else "WAITING"
    db.execute(
        """UPDATE four_candle_setup SET scanned_through=?,buy_at=?,sell_at=?,
           buy_eligible_at=?,sell_eligible_at=?,buy_ask=?,sell_bid=?,first_direction=?,
           parent_buy_at=?,parent_sell_at=?,
           status=?,finalized=?,saw_tick=? WHERE symbol=? AND timeframe=? AND opens_at=?""",
        (through.isoformat(), buy, sell, eligible_buy, eligible_sell, ask_entry, bid_entry,
         first, parent_buy, parent_sell, status, int(finalized), int(saw_tick),
         row["symbol"], row["timeframe"], row["opens_at"]),
    )


def _advance_trades(
    db: sqlite3.Connection, key: tuple[str, str], gateway: ReadOnlyMT5Gateway, spec: SymbolSpec,
    now: datetime, slippage_points: float,
) -> None:
    profit = spec.tick_value_profit or spec.tick_value
    loss = spec.tick_value_loss or spec.tick_value
    if not all(isfinite(value) and value > 0 for value in (spec.tick_size, profit, loss)):
        return
    setups = db.execute(
        """SELECT s.* FROM four_candle_setup s
           LEFT JOIN four_candle_intrabar_trade t USING(symbol,timeframe,opens_at)
           WHERE s.symbol=? AND s.timeframe=? AND t.opens_at IS NULL
             AND ((s.buy_eligible_at IS NOT NULL AND s.parent_low IS NOT NULL)
               OR (s.sell_eligible_at IS NOT NULL AND s.parent_high IS NOT NULL))""", key,
    ).fetchall()
    slip = slippage_points * spec.point
    for row in setups:
        eligible = [
            (datetime.fromisoformat(row[stamp]), side, row[price], row[stop])
            for stamp, side, price, stop in (
                ("buy_eligible_at", "BUY", "buy_ask", "parent_low"),
                ("sell_eligible_at", "SELL", "sell_bid", "parent_high"),
            )
            if row[stamp] is not None and row[price] is not None and row[stop] is not None
        ]
        if not eligible:
            continue
        opened, side, quote, stop = min(eligible)
        sign = 1 if side == "BUY" else -1
        entry = round(quote + sign * slip, spec.digits)
        risk = sign * (entry - stop)
        if risk <= 0 or risk + 1e-9 < max(0, spec.stops_level) * spec.point:
            continue
        target = round(entry + sign * risk, spec.digits)
        db.execute(
            """INSERT OR IGNORE INTO four_candle_intrabar_trade
               (symbol,timeframe,opens_at,scanned_through,side,opened_at,entry,target,stop,
                profit_scale,loss_scale) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (*key, row["opens_at"], opened.isoformat(), side, opened.isoformat(), entry,
             target, stop, SHADOW_LOTS * profit / spec.tick_size,
             SHADOW_LOTS * loss / spec.tick_size),
        )
    _settle_trades(db, key, gateway, now, slip)


def _settle_trades(
    db: sqlite3.Connection, key: tuple[str, str], gateway: ReadOnlyMT5Gateway,
    now: datetime, slip: float,
) -> None:
    pending = db.execute(
        """SELECT * FROM four_candle_intrabar_trade
           WHERE symbol=? AND timeframe=? AND status='OPEN'""", key,
    ).fetchall()
    for row in pending:
        scanned = datetime.fromisoformat(row["scanned_through"])
        through = min(now, scanned + timedelta(hours=1))
        if scanned >= through:
            continue
        ticks = gateway.ticks(key[0], scanned, through, allow_empty=True)
        status, pnl = row["status"], row["pnl"]
        closed = None
        sign = 1 if row["side"] == "BUY" else -1
        entry, target, stop = row["entry"], row["target"], row["stop"]
        if not ticks.empty:
            for stamp, bid, ask in ticks.sort_values("time", kind="stable")[
                ["time", "bid", "ask"]
            ].itertuples(index=False, name=None):
                if not scanned < stamp <= through or not (0 < bid <= ask < float("inf")):
                    continue
                mark = bid if sign == 1 else ask
                if sign * (mark - stop) <= 0:
                    status, mark = "STOP LOSS", mark - sign * slip
                elif sign * (mark - target) >= 0:
                    status, mark = "TAKE PROFIT", target
                move = sign * (mark - entry)
                pnl = round(move * row["profit_scale" if move >= 0 else "loss_scale"], 2)
                if status != "OPEN":
                    closed = stamp.isoformat()
                    through = stamp
                    break
        db.execute(
            """UPDATE four_candle_intrabar_trade
               SET scanned_through=?, status=?, closed_at=?, pnl=?
               WHERE symbol=? AND timeframe=? AND opens_at=?""",
            (through.isoformat(), status, closed, pnl, *key, row["opens_at"]),
        )


def _advance_ema_trial(
    db: sqlite3.Connection, symbol: str, bars: list[Bar], gateway: ReadOnlyMT5Gateway,
    spec: SymbolSpec, now: datetime, max_spread: float, slippage_points: float,
) -> None:
    profit = spec.tick_value_profit or spec.tick_value
    loss = spec.tick_value_loss or spec.tick_value
    if not all(isfinite(value) and value > 0 for value in (spec.tick_size, profit, loss)):
        return
    db.execute("INSERT OR IGNORE INTO four_candle_trial_start VALUES (?,?)",
               (symbol, now.isoformat()))
    start = db.execute("SELECT started_at FROM four_candle_trial_start WHERE symbol=?",
                       (symbol,)).fetchone()["started_at"]
    unregistered = db.execute(
        """SELECT s.opens_at FROM four_candle_setup s LEFT JOIN four_candle_trial_setup q
           USING(symbol,opens_at)
           WHERE s.symbol=? AND s.timeframe='M5' AND s.opens_at>=? AND q.opens_at IS NULL""",
        (symbol, start),
    ).fetchall()
    if unregistered:
        duration = TIMEFRAME_DURATION[Timeframe.M5]
        closes = pd.Series({bar.time + duration: bar.close for bar in bars}, dtype=float)
        for row in unregistered:
            opened = datetime.fromisoformat(row["opens_at"])
            prefix = closes.loc[closes.index <= opened]
            trend = 0
            if len(prefix) >= 50 and prefix.index[-1] == opened:
                fast, slow = ema(prefix, 21).iloc[-1], ema(prefix, 50).iloc[-1]
                close = prefix.iloc[-1]
                trend = 1 if fast > slow and close > slow else (
                    -1 if fast < slow and close < slow else 0
                )
            db.execute("INSERT INTO four_candle_trial_setup VALUES (?,?,?,?,?)",
                       (symbol, row["opens_at"], row["opens_at"], trend,
                        "WAITING" if trend else "EMA ALIGNMENT BLOCKED"))
    pending = db.execute(
        """SELECT q.*, s.high, s.low, s.parent_low, s.parent_high, s.expires_at
           FROM four_candle_trial_setup q JOIN four_candle_setup s USING(symbol,opens_at)
           WHERE q.symbol=? AND s.timeframe='M5' AND q.status='WAITING'""", (symbol,),
    ).fetchall()
    slip = slippage_points * spec.point
    scale = SHADOW_LOTS * loss / spec.tick_size
    for row in pending:
        scanned = datetime.fromisoformat(row["scanned_through"])
        expires = datetime.fromisoformat(row["expires_at"])
        through = min(now, expires)
        if scanned >= through:
            continue
        status = "EXPIRED" if through == expires else "WAITING"
        quotes = gateway.ticks(symbol, scanned, through, allow_empty=True)
        if not quotes.empty:
            for stamp, bid, ask in quotes.sort_values("time", kind="stable")[
                ["time", "bid", "ask"]
            ].itertuples(index=False, name=None):
                if not scanned <= stamp <= through or stamp >= expires:
                    continue
                if not (0 < bid <= ask < float("inf")):
                    continue
                if ask - bid > max_spread * spec.point + 1e-9:
                    continue
                sign = 1 if bid - row["high"] > M5_EMA_BUFFER + 1e-9 else (
                    -1 if row["low"] - bid > M5_EMA_BUFFER + 1e-9 else 0
                )
                if not sign:
                    continue
                if sign != row["trend"]:
                    status = "EMA ALIGNMENT BLOCKED"
                    break
                stop = row["parent_low"] if sign == 1 else row["parent_high"]
                entry = round((ask if sign == 1 else bid) + sign * slip, spec.digits)
                risk = sign * (entry - stop)
                if risk <= max(0, spec.stops_level) * spec.point:
                    status = "INVALID STOP"
                    break
                if risk * scale > M5_RISK_CAP_USD + 1e-9:
                    status = "RISK CAP BLOCKED"
                    break
                db.execute(
                    """INSERT OR IGNORE INTO four_candle_intrabar_trade
                       (symbol,timeframe,opens_at,scanned_through,side,opened_at,entry,target,stop,
                        profit_scale,loss_scale) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (symbol, M5_EMA_TRIAL, row["opens_at"], stamp.isoformat(),
                     "BUY" if sign == 1 else "SELL", stamp.isoformat(), entry,
                     round(entry + sign * risk, spec.digits), stop,
                     SHADOW_LOTS * profit / spec.tick_size, scale),
                )
                status = "ENTERED"
                break
        db.execute("""UPDATE four_candle_trial_setup SET scanned_through=?,status=?
                      WHERE symbol=? AND opens_at=?""",
                   (through.isoformat(), status, symbol, row["opens_at"]))
    _settle_trades(db, (symbol, M5_EMA_TRIAL), gateway, now, slip)


def advance_four_candle_shadow(
    path: Path, symbol: str, timeframe: Timeframe, frame: pd.DataFrame, gateway: ReadOnlyMT5Gateway,
    spec: SymbolSpec, now: datetime, max_spread: float, slippage_points: float = 0,
) -> None:
    """Register C1–C3 at close, then replay only the seen portion of the C4 tick window."""
    if not isfinite(spec.point) or spec.point <= 0:
        raise ValueError("Four-candle journal requires a valid broker point size")
    now = now.astimezone(UTC)
    duration = TIMEFRAME_DURATION[timeframe]
    bars = [bar for bar in _bars(frame) if bar.time + duration <= now]
    if len(bars) < 3:
        return
    by_time = {bar.time: bar for bar in bars}
    key = (symbol, timeframe.value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        _schema(db)
        db.execute("BEGIN IMMEDIATE")
        columns = {str(col[1]) for col in db.execute("PRAGMA table_info(four_candle_setup)")}
        for name, sql_type in PARENT_COLUMNS.items():
            if name not in columns:
                db.execute(f"ALTER TABLE four_candle_setup ADD COLUMN {name} {sql_type}")
        cursor = db.execute(
            "SELECT activated_at,last_bar FROM four_candle_cursor WHERE symbol=? AND timeframe=?",
            key,
        ).fetchone()
        latest = bars[-1].time
        if cursor is None:
            # On first run, admit a formation whose trigger candle is still open.
            active = max(latest + duration, now - duration)
            db.execute(
                "INSERT INTO four_candle_cursor VALUES (?,?,?,?)",
                (*key, active.isoformat(), latest.isoformat()),
            )
            last: datetime | None = None
        else:
            active = datetime.fromisoformat(cursor["activated_at"])
            last = datetime.fromisoformat(cursor["last_bar"])
        for index, third in enumerate(bars[2:], start=2):
            opens = third.time + duration
            if opens < active or (last is not None and third.time <= last):
                continue
            parent, inside = bars[index - 2:index]
            if (
                parent.time + duration == inside.time and inside.time + duration == third.time
                and formation(parent, inside, third)
            ):
                db.execute(
                    """INSERT OR IGNORE INTO four_candle_setup
                       (symbol,timeframe,opens_at,expires_at,high,low,scanned_through,
                        parent_high,parent_low) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (*key, opens.isoformat(), (opens + duration).isoformat(),
                     third.high, third.low, opens.isoformat(), parent.high, parent.low),
                )
        # Older open formations can replay their original tick window with the
        # parent levels restored from the saved formation time.
        for old in db.execute(
            """SELECT opens_at FROM four_candle_setup
               WHERE symbol=? AND timeframe=? AND finalized=0 AND parent_high IS NULL""", key,
        ).fetchall():
            original_parent = by_time.get(datetime.fromisoformat(old["opens_at"]) - 3 * duration)
            if original_parent is not None:
                db.execute(
                    """UPDATE four_candle_setup SET parent_high=?,parent_low=?,scanned_through=?
                       WHERE symbol=? AND timeframe=? AND opens_at=?""",
                    (original_parent.high, original_parent.low, old["opens_at"], *key,
                     old["opens_at"]),
                )
        pending = db.execute(
            "SELECT * FROM four_candle_setup WHERE symbol=? AND timeframe=? AND finalized=0",
            key,
        ).fetchall()
        for row in pending:
            expires = datetime.fromisoformat(row["expires_at"])
            through = min(now, expires)
            scanned = datetime.fromisoformat(row["scanned_through"])
            close_bar = by_time.get(datetime.fromisoformat(row["opens_at"]))
            finalized = now >= expires and (close_bar is not None or now >= expires + duration)
            # Use the broker's timestamped ticks between polls, including the boundary
            # twice so ticks arriving with the same millisecond cannot be missed.
            ticks = (
                gateway.ticks(symbol, scanned, through, allow_empty=True)
                if scanned < through else pd.DataFrame()
            )
            _advance_ticks(db, row, ticks, through, close_bar, finalized, max_spread, spec.point)
        if last is None or latest > last:
            db.execute(
                "UPDATE four_candle_cursor SET last_bar=? WHERE symbol=? AND timeframe=?",
                (latest.isoformat(), *key),
            )
        db.commit()
        db.execute("BEGIN IMMEDIATE")
        _advance_trades(db, key, gateway, spec, now, slippage_points)
        if timeframe == Timeframe.M5:
            db.commit()
            db.execute("BEGIN IMMEDIATE")
            _advance_ema_trial(db, symbol, bars, gateway, spec, now, max_spread, slippage_points)


def _trade_summary(
    db: sqlite3.Connection, key: tuple[str, str], risk_cap: float | None = None,
    start: str | None = None,
) -> dict[str, Any]:
    return dict(db.execute(
        """SELECT COUNT(*) AS entries,
                  COUNT(CASE WHEN status='OPEN' THEN 1 END) AS open,
                  COUNT(CASE WHEN closed_at IS NOT NULL AND pnl>0 THEN 1 END) AS wins,
                  COUNT(CASE WHEN closed_at IS NOT NULL AND pnl<0 THEN 1 END) AS losses,
                  ROUND(COALESCE(SUM(CASE WHEN closed_at IS NOT NULL THEN pnl END),0),2)
                      AS net_pnl
           FROM four_candle_intrabar_trade WHERE symbol=? AND timeframe=?
           AND (? IS NULL OR ABS(entry-stop)*loss_scale <= ? + 1e-9)
           AND (? IS NULL OR opens_at >= ?)""",
        (*key, risk_cap, risk_cap, start, start),
    ).fetchone())


def read_four_candle_shadow(path: Path, symbol: str) -> dict[str, Any]:
    result: dict[str, Any] = {"name": NAME, "timeframes": [
        {"timeframe": tf.value, "last_candle": None, "recent": [], "counts": {}, "summary": None}
        for tf in TIMEFRAMES
    ]}
    if not path.exists():
        return result
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='four_candle_cursor'",
        ).fetchone():
            return result
        has_trades = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='four_candle_intrabar_trade'",
        ).fetchone() is not None
        has_trial = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='four_candle_trial_start'",
        ).fetchone() is not None
        trial = db.execute("SELECT started_at FROM four_candle_trial_start WHERE symbol=?",
                           (symbol,)).fetchone() if has_trial else None
        if trial is not None:
            start = trial["started_at"]
            result["m5_ema_trial"] = {
                "started_at": start, "buffer": M5_EMA_BUFFER, "risk_cap": M5_RISK_CAP_USD,
                "baseline": _trade_summary(
                    db, (symbol, Timeframe.M5.value), M5_RISK_CAP_USD, start,
                ),
                "filtered": _trade_summary(db, (symbol, M5_EMA_TRIAL), start=start),
                "recent": [dict(row) for row in db.execute(
                    """SELECT q.opens_at, q.status, t.status AS trade_status,
                              t.side, t.entry, t.target, t.stop, t.pnl
                       FROM four_candle_trial_setup q LEFT JOIN four_candle_intrabar_trade t
                       ON t.symbol=q.symbol AND t.opens_at=q.opens_at AND t.timeframe=?
                       WHERE q.symbol=? ORDER BY q.opens_at DESC LIMIT 12""",
                    (M5_EMA_TRIAL, symbol),
                )],
            }
        for item in result["timeframes"]:
            tf = Timeframe(item["timeframe"])
            key = (symbol, tf.value)
            cursor = db.execute(
                "SELECT last_bar FROM four_candle_cursor WHERE symbol=? AND timeframe=?", key,
            ).fetchone()
            if cursor is None:
                continue
            last = datetime.fromisoformat(cursor["last_bar"]) + TIMEFRAME_DURATION[tf]
            item["last_candle"] = last.isoformat()
            item["counts"] = dict(db.execute(
                """SELECT status, COUNT(*) FROM four_candle_setup
                   WHERE symbol=? AND timeframe=? GROUP BY status""", key,
            ).fetchall())
            if has_trades:
                summary = _trade_summary(db, key)
                item["summary"] = summary
                cap = M5_RISK_CAP_USD if tf == Timeframe.M5 else None
                if cap is not None:
                    # Setups are simulated independently. Dropping a setup at entry does
                    # not change the fills or outcomes of other setups in this shadow model.
                    capped = _trade_summary(db, key, cap)
                    item["risk_cap"] = {
                        "usd": cap, "summary": capped,
                        "skipped": summary["entries"] - capped["entries"],
                    }
                query = """SELECT s.*, t.status AS trade_status, t.side AS trade_side,
                                  t.opened_at AS entry_at,
                                  t.entry, t.stop, t.target, t.pnl, t.closed_at,
                                  t.scanned_through AS trade_checked_at,
                                  ABS(t.entry-t.stop)*t.loss_scale AS planned_risk,
                                  COALESCE(ABS(t.entry-t.stop)*t.loss_scale > ? + 1e-9, 0)
                                      AS risk_cap_skipped
                           FROM four_candle_setup s LEFT JOIN four_candle_intrabar_trade t
                           USING(symbol,timeframe,opens_at)
                           WHERE s.symbol=? AND s.timeframe=? ORDER BY s.opens_at DESC LIMIT 12"""
                item["recent"] = [dict(row) for row in db.execute(query, (cap, *key))]
            else:
                query = """SELECT * FROM four_candle_setup WHERE symbol=? AND timeframe=?
                           ORDER BY opens_at DESC LIMIT 12"""
                item["recent"] = [dict(row) for row in db.execute(query, key)]
    return result
