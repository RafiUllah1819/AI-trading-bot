"""Forward, shadow-only comparison of the Opening Range Breakout exits."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Any

from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.domain import SymbolSpec
from goldbot.experimental.shadow_setups import ShadowSetup, _stamp

STRATEGY = "m5_opening_range_breakout"
TP_SL_USD = 10.0


def _fixed_exit(source: ShadowSetup, spec: SymbolSpec) -> ShadowSetup | None:
    if source.entry_price is None or source.currency != "USD" or source.tick_size <= 0:
        return None
    gain = source.volume * source.tick_value_profit / source.tick_size
    loss = source.volume * source.tick_value_loss / source.tick_size
    if abs(source.volume - 0.01) > 1e-9 or not all(
        isfinite(v) and v > 0 for v in (gain, loss)
    ):
        return None
    sign = 1 if source.direction == "BUY" else -1
    entry = source.entry_price
    stop = round(entry - sign * TP_SL_USD / loss, spec.digits)
    target = round(entry + sign * TP_SL_USD / gain, spec.digits)
    minimum = max(0, spec.stops_level) * spec.point
    if min(stop, target) <= 0 or min(abs(entry - stop), abs(entry - target)) <= minimum:
        return None
    return replace(
        source, stop=stop, target=target, status="OPEN", closed_at=None, exit_price=None,
        pnl=None, pnl_r=None, breakeven=False, breakeven_distance=0,
        last_mark=None, last_mark_at=None,
    )


def _advance_fixed(
    db: sqlite3.Connection, gateway: ReadOnlyMT5Gateway, symbol: str, until: datetime,
) -> bool:
    row = db.execute("""
        SELECT event_id,fixed_cursor,fixed_outcome FROM orb_exit_trial_entries
        WHERE symbol=? AND fixed_outcome IS NOT NULL AND fixed_closed IS NULL
    """, (symbol,)).fetchone()
    if row is None:
        return False
    trade = ShadowSetup(**json.loads(row["fixed_outcome"]))
    scanned = datetime.fromisoformat(row["fixed_cursor"])
    expiry = datetime.fromisoformat(trade.expiry)
    end = min(until, expiry)
    if scanned < end:
        ticks = gateway.ticks(symbol, scanned, end, allow_empty=True)
        if not ticks.empty:
            sign = 1 if trade.direction == "BUY" else -1
            for at, bid, ask in ticks.sort_values("time", kind="stable")[
                ["time", "bid", "ask"]
            ].itertuples(index=False, name=None):
                if not (scanned < at <= end and 0 < bid <= ask < float("inf")):
                    continue
                mark = bid if sign == 1 else ask
                stamp = _stamp(at)
                trade.last_mark, trade.last_mark_at = mark, stamp
                if sign * (mark - trade.stop) <= 0:
                    trade.close("SL", stamp, mark)
                    break
                if sign * (mark - trade.target) >= 0:
                    trade.close("TP", stamp, trade.target)
                    break
    if trade.closed_at is None and until >= expiry:
        trade.close("EXPIRED", trade.expiry, trade.last_mark)
    db.execute("""
        UPDATE orb_exit_trial_entries SET fixed_cursor=?,fixed_outcome=?,fixed_closed=?
        WHERE symbol=? AND event_id=?
    """, (_stamp(max(scanned, end)), json.dumps(asdict(trade)), trade.closed_at,
          symbol, row["event_id"]))
    return trade.closed_at is None


def advance_opening_range_trial(
    path: Path, gateway: ReadOnlyMT5Gateway, symbol: str, spec: SymbolSpec, now: datetime,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            CREATE TABLE IF NOT EXISTS orb_exit_trial (
                symbol TEXT PRIMARY KEY, started_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS orb_exit_trial_entries (
                symbol TEXT NOT NULL, event_id TEXT NOT NULL, opened_at TEXT NOT NULL,
                original_taken INTEGER NOT NULL, fixed_cursor TEXT, fixed_outcome TEXT,
                fixed_closed TEXT, PRIMARY KEY(symbol,event_id));
            CREATE UNIQUE INDEX IF NOT EXISTS orb_exit_trial_one_open
                ON orb_exit_trial_entries(symbol)
                WHERE fixed_outcome IS NOT NULL AND fixed_closed IS NULL;
        """)
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT OR IGNORE INTO orb_exit_trial VALUES (?,?)", (symbol, _stamp(now)))
        if not _has_shadow_setups(db):
            return
        start = db.execute("SELECT started_at FROM orb_exit_trial WHERE symbol=?",
                           (symbol,)).fetchone()["started_at"]
        # Newly registered setups may use a broker tick up to five seconds older than the poll.
        through = _stamp(now - timedelta(seconds=5))
        pending_cursor = db.execute("""
            SELECT MIN(cursor_at) FROM setup_shadow_outcomes
            WHERE closed_at IS NULL AND json_extract(candidate,'$.strategy_name')=?
        """, (STRATEGY,)).fetchone()[0]
        if pending_cursor is not None:
            through = min(through, pending_cursor)
        latest = db.execute("""
            SELECT s.closed_at FROM orb_exit_trial_entries e
            JOIN setup_shadow_outcomes s USING(event_id)
            WHERE e.symbol=? AND e.original_taken=1
            ORDER BY e.opened_at DESC, e.event_id DESC LIMIT 1
        """, (symbol,)).fetchone()
        busy_until = latest["closed_at"] if latest is not None else ""
        trades = db.execute("""
            SELECT s.event_id, s.closed_at, s.outcome,
                   json_extract(s.outcome,'$.entry_at') AS entry_at
            FROM setup_shadow_outcomes s LEFT JOIN orb_exit_trial_entries e
            ON e.event_id=s.event_id AND e.symbol=?
            WHERE e.event_id IS NULL AND json_extract(s.candidate,'$.strategy_name')=?
              AND entry_at BETWEEN ? AND ? ORDER BY entry_at,s.event_id
        """, (symbol, STRATEGY, start, through)).fetchall()
        for row in trades:
            source = ShadowSetup(**json.loads(row["outcome"]))
            opened_at = row["entry_at"]
            fixed = _fixed_exit(source, spec)
            original_taken = (
                fixed is not None and busy_until is not None and opened_at >= busy_until
            )
            if original_taken:
                busy_until = row["closed_at"]
            if fixed and _advance_fixed(db, gateway, symbol, datetime.fromisoformat(opened_at)):
                fixed = None
            db.execute("""
                INSERT INTO orb_exit_trial_entries
                (symbol,event_id,opened_at,original_taken,fixed_cursor,fixed_outcome)
                VALUES (?,?,?,?,?,?)
            """, (symbol, row["event_id"], opened_at, int(original_taken),
                  opened_at if fixed else None, json.dumps(asdict(fixed)) if fixed else None))
        _advance_fixed(db, gateway, symbol, datetime.fromisoformat(through))


def _has_shadow_setups(db: sqlite3.Connection) -> bool:
    return db.execute("""SELECT 1 FROM sqlite_master
                         WHERE name='setup_shadow_outcomes'""").fetchone() is not None


def read_opening_range_trial(path: Path, symbol: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='orb_exit_trial'").fetchone():
            return None
        trial = db.execute("SELECT started_at FROM orb_exit_trial WHERE symbol=?",
                           (symbol,)).fetchone()
        if trial is None:
            return None
        result: dict[str, Any] = {"started_at": trial["started_at"], "cash": TP_SL_USD}
        for name, expression in (
            ("original", "CASE WHEN e.original_taken=1 THEN s.outcome END"),
            ("fixed", "e.fixed_outcome"),
        ):
            rows = db.execute(f"""
                WITH trades AS (
                    SELECT {expression} AS outcome FROM orb_exit_trial_entries e
                    LEFT JOIN setup_shadow_outcomes s USING(event_id) WHERE e.symbol=?
                ) SELECT outcome FROM trades WHERE outcome IS NOT NULL
                ORDER BY json_extract(outcome,'$.entry_at') DESC
            """, (symbol,)) if _has_shadow_setups(db) else []
            outcomes = [ShadowSetup(**json.loads(row["outcome"])) for row in rows]
            closed = [trade.pnl for trade in outcomes if trade.closed_at and trade.pnl is not None]
            result[name] = {
                "entries": len(outcomes), "open": sum(t.closed_at is None for t in outcomes),
                "wins": sum(pnl > 0 for pnl in closed), "losses": sum(pnl < 0 for pnl in closed),
                "net_pnl": round(sum(closed), 2),
                "recent": [{
                    "opened_at": t.entry_at, "closed_at": t.closed_at, "side": t.direction,
                    "entry": t.entry_price, "target": t.target, "stop": t.stop, "status": t.status,
                    "pnl": t.pnl if t.closed_at else t.cash_pnl(t.last_mark),
                } for t in outcomes[:12]],
            }
        return result
