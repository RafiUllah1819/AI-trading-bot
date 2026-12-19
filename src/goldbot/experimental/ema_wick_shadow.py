"""Read-only EMA 9/21 crossover continuation research journal."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd

from goldbot.data.validation import TIMEFRAME_DURATION
from goldbot.domain import SymbolSpec, Timeframe
from goldbot.features.indicators import ema

NAME = "EMA 9/21 Retest"
TIMEFRAMES = (Timeframe.M3, Timeframe.M5)
SETUP_BARS = 12
VOLUME = 0.01
TARGETS = (4, 5)
ENTRY_TYPES = ("Breakout", "EMA Retest", "Earlier setups")
MILESTONES = 15
EPS = 1e-8


class Candle(NamedTuple):
    time: datetime
    open: float
    high: float
    low: float
    close: float
    spread: float
    fast: float
    slow: float


@dataclass(frozen=True)
class Structure:
    index: int
    level: float
    invalidation: float


class Signal(NamedTuple):
    side: str
    kind: str
    level: float
    cross_at: datetime
    structure_at: datetime
    stop: float


class Quote(NamedTuple):
    time: datetime
    bid: float
    ask: float


def _ema_retest_level(prev: Candle, bar: Candle, direction: int) -> float | None:
    """Confirm a touch or cross on the rejection candle or the preceding candle."""
    if direction * (bar.close - bar.open) <= 0:
        return None
    prior_wick = prev.low if direction == 1 else prev.high
    wick = bar.low if direction == 1 else bar.high
    return next(
        (level for previous, level in ((prev.slow, bar.slow), (prev.fast, bar.fast))
         if direction * (bar.close - level) > 0
         and min(direction * (prior_wick - previous), direction * (wick - level)) <= 0),
        None,
    )


def continuation_signals(
    candles: list[Candle], duration: timedelta,
) -> tuple[dict[datetime, Signal], Signal | None, dict[str, Any]]:
    """Replay closed candles and freeze the pullback level before testing it."""
    signals: dict[datetime, Signal] = {}
    direction = 0
    cross_at: datetime | None = None
    origin: Candle | None = None
    swing = 0.0
    impulse: int | None = None
    extreme = 0.0
    pullback: Structure | None = None
    retest_armed = retest_ready = False
    status, reason = "WAITING FOR CROSS", "No closed EMA9/21 crossover"
    breakout_state: dict[str, Any] = {"status": status, "reason": reason}
    last_kind: str | None = None
    last_level: float | None = None
    for i in range(1, len(candles)):
        prev, bar = candles[i - 1:i + 1]
        when = bar.time + duration
        old, current = prev.fast - prev.slow, bar.fast - bar.slow
        cross = 1 if old <= 0 < current else -1 if old >= 0 > current else 0
        if cross:
            status = "INVALIDATED" if pullback or retest_armed else "CROSS DETECTED"
            reason = "Opposite crossover reset the setup" if status == "INVALIDATED" else (
                "Waiting for directional movement"
            )
            direction, cross_at, origin = cross, when, bar
            lead_in = [
                prior for offset in range(min(i, 3) + 1)
                if (prior := candles[i - offset]).time == bar.time - offset * duration
            ]
            swing = min(b.low for b in lead_in) if direction == 1 else max(b.high for b in lead_in)
            impulse = None
            pullback = None
            retest_armed = retest_ready = False
            last_kind = last_level = None
            breakout_state = {"status": status, "reason": reason}
            continue
        if cross_at is None or origin is None:
            continue
        wick = bar.low if direction == 1 else bar.high
        if bar.time != prev.time + duration or current * direction <= 0:
            status, reason = "INVALIDATED", "Candle gap or loss of EMA alignment"
            pullback = None
            retest_armed = retest_ready = False
            impulse, origin, swing = None, bar, wick
            last_kind = last_level = None
            breakout_state = {"status": status, "reason": reason}
            continue

        side = "BUY" if direction == 1 else "SELL"
        candle_direction = direction * (bar.close - bar.open) > 0
        retest = _ema_retest_level(prev, bar, direction) if retest_armed and retest_ready else None
        if min(direction * (wick - level) for level in (bar.fast, bar.slow)) > 0:
            retest_ready = True
        retest_stop = min(swing, wick) if direction == 1 else max(swing, wick)
        if impulse is None:
            swing = retest_stop
            if candle_direction and direction * (bar.close - origin.close) > 0:
                impulse = i
                extreme = bar.high if direction == 1 else bar.low
                status, reason = "WAITING FOR PULLBACK", "Waiting for a retracement"
                last_kind = last_level = None
            elif status == "QUALIFIED":
                status, reason = "WAITING FOR MOVEMENT", "Waiting for a new directional move"
                last_kind = last_level = None
        else:
            invalid = pullback is not None and direction * (bar.close - pullback.invalidation) < 0
            expired = i - impulse > SETUP_BARS
            if invalid or expired:
                status = "INVALIDATED" if invalid else "EXPIRED"
                reason = "Close beyond the pullback boundary" if invalid else (
                    f"No qualifying breakout within {SETUP_BARS} candles of the initial move"
                )
                origin, impulse, swing = bar, None, wick
                pullback = None
                last_kind = last_level = None
            elif pullback and direction * ((bar.high if direction == 1 else bar.low)
                                           - pullback.level) > 0:
                # A completed bar can retire a level. Only a live quote can enter it.
                status, reason = "BREAKOUT PASSED", "The closed candle crossed the saved wick"
                last_kind, last_level = "Breakout", pullback.level
                origin, impulse, swing = bar, None, wick
                pullback = None
            elif pullback is None:
                extreme = max(extreme, bar.high) if direction == 1 else min(extreme, bar.low)
                boundary = origin.low if direction == 1 else origin.high
                if (direction * (bar.close - prev.close) < 0
                        and direction * (bar.close - boundary) >= 0):
                    pullback = Structure(i, extreme, boundary)
                    retest_armed = True
            if pullback:
                status, reason = "WAITING FOR BREAKOUT", "Waiting for bid to break the saved wick"
                last_kind, last_level = "Breakout", pullback.level
        if status != "QUALIFIED":
            breakout_state = {"status": status, "reason": reason, "level": last_level}
        if retest is not None:
            signals[when] = Signal(side, "EMA Retest", retest, cross_at, when, retest_stop)
            status, reason = "QUALIFIED", "Closed candle rejected an EMA in the trend direction"
            last_kind, last_level = "EMA Retest", retest
            retest_ready = False
    latest = candles[-1] if candles else None
    pending = None
    if pullback is not None and cross_at is not None:
        pending = Signal(
            "BUY" if direction == 1 else "SELL", "Breakout", pullback.level, cross_at,
            candles[pullback.index].time + duration, swing,
        )
    return signals, pending, {
        "cross_at": cross_at.isoformat() if cross_at else None,
        "cross_direction": "BUY" if direction == 1 else "SELL" if direction == -1 else None,
        "ema9": latest.fast if latest else None, "ema21": latest.slow if latest else None,
        "setup_type": last_kind, "level": last_level, "status": status, "reason": reason,
        "breakout": breakout_state,
        "swing_stop": signals[latest.time + duration].stop
        if latest and latest.time + duration in signals else swing if impulse is not None else None,
    }


def _schema(db: sqlite3.Connection) -> None:
    db.executescript("""
        CREATE TABLE IF NOT EXISTS ema_wick_shadow_cursor (
            symbol TEXT PRIMARY KEY, activated_at TEXT NOT NULL, last_bar TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS ema_wick_shadow_trade (
            symbol TEXT NOT NULL, opened_at TEXT NOT NULL, level REAL NOT NULL,
            entry REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL,
            profit_scale REAL NOT NULL, loss_scale REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN', closed_at TEXT, pnl REAL,
            peak REAL NOT NULL DEFAULT 0, trough REAL NOT NULL DEFAULT 0,
            touches TEXT NOT NULL DEFAULT '{}',
            PRIMARY KEY(symbol, opened_at)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS ema_wick_one_open
            ON ema_wick_shadow_trade(symbol) WHERE status='OPEN';
    """)


def bracket(bar: Candle, entry: float, stop: float, target: float, sign: int,
            spread: float, slip: float) -> tuple[str, float, float, float]:
    """Bid for BUY exits, ask for SELL. Resolve same-bar collisions stop first."""
    mark = spread if sign < 0 else 0
    op, high, low, close = (v + mark for v in (bar.open, bar.high, bar.low, bar.close))
    if sign * (op - stop) <= EPS:
        status, fill = "STOP LOSS", op - sign * slip
    elif sign * (op - target) >= -EPS:
        status, fill = "TAKE PROFIT", target
        op = target
    elif sign * ((low if sign > 0 else high) - stop) <= EPS:
        status, fill = "STOP LOSS", stop - sign * slip
    elif sign * ((high if sign > 0 else low) - target) >= -EPS:
        status, fill = "TAKE PROFIT", target
    else:
        status, fill = "OPEN", close
    if status != "OPEN":
        high, low = max(op, fill), min(op, fill)
    return status, sign * (fill-entry), sign * ((high if sign > 0 else low)-entry), sign * (
        (low if sign > 0 else high)-entry
    )


def _observe(
    db: sqlite3.Connection, trade: sqlite3.Row, bar: Candle, spread: float, slip: float,
    duration: timedelta,
) -> None:
    result = bracket(
        bar, trade["entry"], trade["stop"], trade["target"],
        1 if trade["side"] == "BUY" else -1, spread, slip,
    )
    _write_observation(db, trade, bar.time + duration, result)


def _observe_opening_ticks(
    db: sqlite3.Connection, trade: sqlite3.Row, ticks: pd.DataFrame,
    opened: datetime, end: datetime, slip: float,
) -> None:
    sign = 1 if trade["side"] == "BUY" else -1
    move = best = worst = 0.0
    for stamp, bid, ask in ticks[["time", "bid", "ask"]].sort_values(
        "time", kind="stable",
    ).itertuples(index=False, name=None):
        if not opened < stamp < end or not (0 < bid <= ask < float("inf")):
            continue
        price = bid if sign == 1 else ask
        move = sign * (price - trade["entry"])
        if sign * (price - trade["stop"]) <= EPS:
            move -= slip
            status = "STOP LOSS"
        elif sign * (price - trade["target"]) >= -EPS:
            move = sign * (trade["target"] - trade["entry"])
            status = "TAKE PROFIT"
        else:
            best, worst = max(best, move), min(worst, move)
            continue
        _write_observation(db, trade, stamp, (status, move, max(best, move), min(worst, move)))
        return
    _write_observation(db, trade, end, ("OPEN", move, best, worst))


def _write_observation(
    db: sqlite3.Connection, trade: sqlite3.Row, observed_at: datetime,
    result: tuple[str, float, float, float],
) -> None:
    status, move, best, worst = result
    def cash(distance: float) -> float:
        scale = float(trade["profit_scale"] if distance >= 0 else trade["loss_scale"])
        return round(distance * scale, 2)

    best, worst = cash(best), cash(worst)
    stamp = observed_at.isoformat()
    touches: dict[str, str] = json.loads(trade["touches"])
    for level in range(1, MILESTONES + 1):
        if best >= level:
            touches.setdefault(f"+{level}", stamp)
        if worst <= -level:
            touches.setdefault(f"-{level}", stamp)
    db.execute(
        """UPDATE ema_wick_shadow_trade SET status=?, closed_at=?, pnl=?,
           peak=?, trough=?, touches=? WHERE symbol=? AND opened_at=?""",
        (status, stamp if status != "OPEN" else None, cash(move),
         max(trade["peak"], best), min(trade["trough"], worst), json.dumps(touches),
         trade["symbol"], trade["opened_at"]),
    )


def closed_candles(frame: pd.DataFrame, duration: timedelta, now: datetime) -> list[Candle]:
    if frame.empty:
        return []
    ordered = frame.sort_values("time").drop_duplicates("time")
    ordered = ordered.loc[ordered["time"] + duration <= now]
    return [
        Candle(pd.Timestamp(stamp).to_pydatetime(), *map(float, prices))
        for stamp, *prices in zip(
            ordered["time"], ordered["open"], ordered["high"], ordered["low"],
            ordered["close"], ordered["spread"], ema(ordered["close"], 9),
            ema(ordered["close"], 21), strict=True,
        )
    ]


def _quote_entry(quote: Quote, signal: Signal, max_spread: float, slip: float) -> tuple[float, str]:
    sign = 1 if signal.side == "BUY" else -1
    entry = quote.ask + slip if sign == 1 else quote.bid - slip
    if not 0 <= quote.ask - quote.bid <= max_spread + EPS:
        return entry, "Spread too wide"
    if signal.kind == "EMA Retest" and sign * (entry - signal.level) < -0.30 - EPS:
        return entry, "Entry returned through the EMA retest level"
    return entry, "Shadow entry recorded"


def record_ema_wick_shadow(
    path: Path, symbol: str, frame: pd.DataFrame, spec: SymbolSpec, now: datetime,
    max_spread_points: float, slippage_points: float, *, timeframe: Timeframe = Timeframe.M5,
    quote: Quote | None = None, max_quote_age_seconds: int = 10,
    read_ticks: Callable[[datetime, datetime], pd.DataFrame] | None = None,
) -> None:
    duration = TIMEFRAME_DURATION[timeframe]
    candles = closed_candles(frame, duration, now)
    if len(candles) < 301:
        return
    profit = spec.tick_value_profit or spec.tick_value
    loss = spec.tick_value_loss or spec.tick_value
    if not all(isfinite(x) and x > 0 for x in (spec.tick_size, spec.point, profit, loss)):
        raise ValueError("GOLD tick size and USD tick values must be positive")
    profit, loss = VOLUME * profit / spec.tick_size, VOLUME * loss / spec.tick_size
    slip = slippage_points * spec.point
    signals, breakout, status = continuation_signals(candles, duration)
    key = f"{symbol}/{timeframe.value}/swing"
    latest = candles[-1].time
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        _schema(db)
        db.execute("BEGIN IMMEDIATE")
        columns = {col[1] for col in db.execute("PRAGMA table_info(ema_wick_shadow_trade)")}
        for name, declaration in (
            ("side", "TEXT NOT NULL DEFAULT 'SELL'"), ("setup_type", "TEXT"),
            ("cross_at", "TEXT"), ("structure_at", "TEXT"),
        ):
            if name not in columns:
                db.execute(f"ALTER TABLE ema_wick_shadow_trade ADD {name} {declaration}")
        db.execute("""CREATE TABLE IF NOT EXISTS ema_wick_state (
                       symbol TEXT PRIMARY KEY, payload TEXT NOT NULL)""")
        position = "SELECT * FROM ema_wick_shadow_trade WHERE symbol=? AND status='OPEN'"
        legacy_keys = [f"{symbol}/{timeframe.value}/continuation"]
        if timeframe == Timeframe.M5:
            legacy_keys.append(symbol)
        for legacy_key in legacy_keys:
            legacy = db.execute(
                "SELECT last_bar FROM ema_wick_shadow_cursor WHERE symbol=?", (legacy_key,),
            ).fetchone()
            if legacy:
                legacy_last = datetime.fromisoformat(legacy["last_bar"])
                for bar in candles:
                    if bar.time <= legacy_last:
                        continue
                    trade = db.execute(position, (legacy_key,)).fetchone()
                    if trade is None:
                        break
                    _observe(db, trade, bar, max(0, bar.spread) * spec.point, slip, duration)
                if latest > legacy_last:
                    db.execute("UPDATE ema_wick_shadow_cursor SET last_bar=? WHERE symbol=?",
                               (latest.isoformat(), legacy_key))
        cursor = db.execute(
            "SELECT activated_at,last_bar FROM ema_wick_shadow_cursor WHERE symbol=?", (key,),
        ).fetchone()
        if not cursor:
            db.execute("INSERT INTO ema_wick_shadow_cursor VALUES (?,?,?)",
                       (key, now.isoformat(), latest.isoformat()))
        last = datetime.fromisoformat(cursor["last_bar"]) if cursor else latest
        if last < candles[0].time:
            raise ValueError("Insufficient history to resume EMA continuation tracking")
        active = datetime.fromisoformat(cursor["activated_at"]) if cursor else now
        previous = db.execute(
            "SELECT payload FROM ema_wick_state WHERE symbol=?", (key,),
        ).fetchone()
        prior = json.loads(previous["payload"]) if previous else {}
        status.update(
            bid=quote.bid if quote else None, ask=quote.ask if quote else None,
            last_trigger_at=prior.get("last_trigger_at"), eligibility=prior.get("eligibility"),
        )
        claimed: dict[str, str] = prior.get("claimed", {})
        status["claimed"] = claimed
        related = (
            symbol, *(f"{symbol}/{tf.value}/continuation" for tf in TIMEFRAMES),
            *(f"{symbol}/{tf.value}/swing/{tp}" for tf in TIMEFRAMES for tp in TARGETS),
        )
        for bar in candles:
            if bar.time <= last:
                continue
            ticks: pd.DataFrame | None = None
            for tp in TARGETS:
                trade = db.execute(position, (f"{key}/{tp}",)).fetchone()
                if trade is None:
                    continue
                opened = datetime.fromisoformat(trade["opened_at"])
                if opened >= bar.time + duration:
                    continue
                if bar.time < opened:
                    if ticks is None:
                        if read_ticks is None:
                            raise ValueError("Opening-candle tick reader is unavailable")
                        ticks = read_ticks(opened, bar.time + duration)
                        if ticks.empty:
                            raise ValueError("Opening-candle broker ticks are unavailable")
                    _observe_opening_ticks(db, trade, ticks, opened, bar.time + duration, slip)
                else:
                    _observe(db, trade, bar, max(0, bar.spread) * spec.point, slip, duration)

        closed_at = latest + duration
        retest = signals.get(closed_at)
        fresh = (
            quote is not None and max(active, closed_at) <= quote.time < closed_at + duration
            and 0 <= (now - quote.time).total_seconds() <= max_quote_age_seconds
            and 0 < quote.bid <= quote.ask < float("inf")
        )
        breakout_state = status.setdefault("breakout", {})
        last_attempt = (prior.get("breakout") or {}).get("last_attempt")
        if breakout is not None:
            identity = breakout.structure_at.isoformat()
            breakout_state.update(side=breakout.side, level=breakout.level, formed_at=identity)
            if claimed.get("Breakout") == identity:
                reason = (
                    last_attempt["reason"] if last_attempt and last_attempt["formed_at"] == identity
                    else "This breakout setup has already been processed"
                )
                breakout_state.update(status="PROCESSED", reason=reason)
            elif not fresh:
                breakout_state.update(
                    status="WAITING FOR QUOTE", reason="Awaiting a fresh broker quote",
                )
            else:
                breakout_state.update(
                    status="WAITING FOR BREAKOUT",
                    reason="Broker bid has not broken the saved wick",
                )
        if quote is not None and fresh:
            for signal in (retest, breakout):
                if signal is None:
                    continue
                identity = signal.structure_at.isoformat()
                if claimed.get(signal.kind) == identity:
                    continue
                sign = 1 if signal.side == "BUY" else -1
                if signal.kind == "Breakout" and sign * (quote.bid - signal.level) <= 0:
                    continue
                entry, eligibility = _quote_entry(
                    quote, signal, max_spread_points * spec.point, slip,
                )
                stop = round(signal.stop, spec.digits)
                if eligibility == "Shadow entry recorded":
                    if db.execute(
                        """SELECT 1 FROM ema_wick_shadow_trade
                           WHERE status='OPEN' AND symbol IN (?,?,?,?,?,?,?) LIMIT 1""", related,
                    ).fetchone():
                        eligibility = "Open shadow position"
                    elif sign * (entry - stop) <= max(spec.stops_level * spec.point, EPS):
                        eligibility = "Swing stop invalid or too close to entry"
                    claimed[signal.kind] = identity
                status.update(last_trigger_at=quote.time.isoformat(), eligibility=eligibility)
                if signal.kind == "Breakout":
                    last_attempt = {
                        "at": quote.time.isoformat(), "formed_at": identity,
                        "side": signal.side, "level": signal.level,
                        "bid": quote.bid, "ask": quote.ask, "reason": eligibility,
                    }
                    decision = (
                        "SHADOW ENTRY" if eligibility == "Shadow entry recorded" else "BLOCKED"
                    )
                    breakout_state.update(status=decision, reason=eligibility)
                if eligibility != "Shadow entry recorded":
                    continue
                db.executemany(
                    """INSERT INTO ema_wick_shadow_trade
                       (symbol,opened_at,level,entry,stop,target,profit_scale,loss_scale,
                        side,setup_type,cross_at,structure_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [
                        (f"{key}/{tp}", quote.time.isoformat(), signal.level, entry, stop,
                         round(entry + sign * tp / profit, spec.digits), profit, loss,
                         signal.side, signal.kind, signal.cross_at.isoformat(), identity)
                        for tp in TARGETS
                    ],
                )
                status.update(status="QUALIFIED", setup_type=signal.kind, level=signal.level,
                              swing_stop=stop, reason=f"{signal.kind} shadow entry recorded")
                if (signal.kind == "EMA Retest" and breakout is not None
                        and claimed.get("Breakout") != breakout.structure_at.isoformat()
                        and (quote.bid > breakout.level if breakout.side == "BUY"
                             else quote.bid < breakout.level)):
                    breakout_state.update(
                        status="BLOCKED", reason="EMA Retest used the single shadow position",
                    )
                    last_attempt = {
                        "at": quote.time.isoformat(),
                        "formed_at": breakout.structure_at.isoformat(),
                        "side": breakout.side, "level": breakout.level,
                        "bid": quote.bid, "ask": quote.ask, "reason": breakout_state["reason"],
                    }
                break
        elif retest is not None and claimed.get(retest.kind) != closed_at.isoformat():
            status.update(last_trigger_at=closed_at.isoformat(),
                          eligibility="Awaiting a fresh quote")
        breakout_state["last_attempt"] = last_attempt
        db.execute("INSERT OR REPLACE INTO ema_wick_state VALUES (?,?)", (key, json.dumps(status)))
        db.execute("UPDATE ema_wick_shadow_cursor SET last_bar=? WHERE symbol=?",
                   (max(last, latest).isoformat(), key))


def read_ema_wick_shadow(
    path: Path, symbol: str, *, closed_since: datetime | None = None,
) -> dict[str, Any]:
    tracks: list[dict[str, Any]] = [
        {"timeframe": tf.value, "last_candle": None, "state": {}, "trades": [],
         "plans": [{"tp": tp, "wins": 0, "losses": 0, "net_pnl": 0.0} for tp in TARGETS],
         "entry_types": [
             {"name": kind, "entries": 0, "open": 0, "closed": 0,
              "plans": [{"tp": tp, "wins": 0, "losses": 0, "net_pnl": 0.0} for tp in TARGETS]}
             for kind in ENTRY_TYPES
         ]}
        for tf in TIMEFRAMES
    ]
    result: dict[str, Any] = {"name": NAME, "tracks": tracks, "legacy_trades": []}
    if not path.exists():
        return result
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "ema_wick_shadow_trade" not in tables:
            return result
        result["legacy_trades"] = [
            {**dict(row), "touches": json.loads(row["touches"])}
            for row in db.execute(
                """SELECT * FROM ema_wick_shadow_trade WHERE symbol IN (?,?,?)
                   ORDER BY opened_at DESC LIMIT 15""",
                (symbol, *(f"{symbol}/{tf.value}/continuation" for tf in TIMEFRAMES)),
            )
        ]
        if "ema_wick_state" not in tables:
            return result
        if closed_since is not None:
            filters = """FROM ema_wick_shadow_trade WHERE symbol=? AND setup_type='EMA Retest'"""
            params = (f"{symbol}/M5/swing/5",)
            totals = db.execute(
                """SELECT COUNT(pnl) AS trades, COUNT(*) FILTER (WHERE pnl>0) AS wins,
                          COUNT(*) FILTER (WHERE pnl<0) AS losses, ROUND(SUM(pnl),2) AS net_pnl """
                + filters + " AND closed_at IS NOT NULL",
                params,
            ).fetchone()
            daily = db.execute(
                "SELECT COUNT(pnl) AS trades, ROUND(SUM(pnl),2) AS net_pnl "
                + filters + " AND closed_at>=?",
                (*params, closed_since.astimezone(UTC).isoformat()),
            ).fetchone()
            recent = [dict(row) for row in db.execute(
                "SELECT opened_at, side, status, entry, target, stop, pnl, closed_at "
                + filters + " ORDER BY closed_at IS NOT NULL, opened_at DESC LIMIT 12",
                params,
            )]
            result["m5_retest_5"] = {
                "total": dict(totals), "today": dict(daily),
                "latest": recent[0] if recent else None, "recent": recent,
            }
        for item in tracks:
            key = f"{symbol}/{item['timeframe']}/swing"
            cursor = db.execute(
                "SELECT last_bar FROM ema_wick_shadow_cursor WHERE symbol=?", (key,),
            ).fetchone()
            if not cursor:
                continue
            duration = TIMEFRAME_DURATION[Timeframe(item["timeframe"])]
            last = datetime.fromisoformat(cursor["last_bar"])
            item["last_candle"] = (last + duration).isoformat()
            state = db.execute(
                "SELECT payload FROM ema_wick_state WHERE symbol=?", (key,),
            ).fetchone()
            if state:
                item["state"] = json.loads(state["payload"])
            item["trades"] = [
                {**dict(row), "touches": json.loads(row["touches"]),
                 "tp_cash": int(row["symbol"].rsplit("/", 1)[1])}
                for row in db.execute(
                    """SELECT * FROM ema_wick_shadow_trade WHERE symbol IN (?,?)
                       ORDER BY opened_at DESC, symbol LIMIT 20""",
                    tuple(f"{key}/{tp}" for tp in TARGETS),
                )
            ]
            groups = {group["name"]: group for group in item["entry_types"]}
            for index, plan in enumerate(item["plans"]):
                other = TARGETS[1 - index]
                summaries = db.execute(
                    """SELECT CASE WHEN a.setup_type IN ('Breakout','EMA Retest')
                                   THEN a.setup_type ELSE 'Earlier setups' END AS entry_type,
                              COUNT(*) AS entries,
                              COUNT(*) FILTER (WHERE a.status='OPEN' OR b.status='OPEN') AS open,
                              COUNT(CASE WHEN a.closed_at IS NOT NULL
                                         AND b.closed_at IS NOT NULL THEN 1 END) AS closed,
                              COUNT(CASE WHEN a.closed_at IS NOT NULL AND b.closed_at IS NOT NULL
                                         AND a.pnl>0 THEN 1 END) AS wins,
                              COUNT(CASE WHEN a.closed_at IS NOT NULL AND b.closed_at IS NOT NULL
                                         AND a.pnl<0 THEN 1 END) AS losses,
                              ROUND(COALESCE(SUM(a.pnl) FILTER (
                                  WHERE a.closed_at IS NOT NULL AND b.closed_at IS NOT NULL
                              ), 0), 2) AS net_pnl
                       FROM ema_wick_shadow_trade a JOIN ema_wick_shadow_trade b
                       ON a.opened_at=b.opened_at
                       WHERE a.symbol=? AND b.symbol=?
                       GROUP BY entry_type""",
                    (f"{key}/{plan['tp']}", f"{key}/{other}"),
                )
                for row in summaries:
                    group = groups[row["entry_type"]]
                    group.update({field: row[field] for field in ("entries", "open", "closed")})
                    group["plans"][index].update(
                        {field: row[field] for field in ("wins", "losses", "net_pnl")}
                    )
                for field in ("wins", "losses", "net_pnl"):
                    plan[field] = round(sum(
                        group["plans"][index][field] for group in groups.values()
                    ), 2)
    return result
