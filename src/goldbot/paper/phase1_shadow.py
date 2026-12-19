"""Persistent virtual lifecycle for conservative Phase 1 plans.

This module contains no MetaTrader order functions.  It observes broker quotes,
waits for the declared entry zone and records causal virtual outcomes.
"""

from __future__ import annotations

import hashlib
import math
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from goldbot.domain import AnalysisResult, Decision

PKT = ZoneInfo("Asia/Karachi")
ACTIVE_STATUSES = ("WAITING_ENTRY", "OPEN")


class Phase1ShadowTracker:
    """Track Phase 1 plans as virtual observations, never broker orders."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS phase1_shadow_trades (
                signal_id TEXT PRIMARY KEY,
                strategy TEXT NOT NULL,
                source_candle_at TEXT NOT NULL,
                first_qualified_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                direction TEXT NOT NULL,
                entry_low REAL NOT NULL,
                entry_high REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL NOT NULL,
                reward_risk REAL NOT NULL,
                volume REAL NOT NULL,
                tick_size REAL NOT NULL,
                tick_value REAL NOT NULL,
                status TEXT NOT NULL,
                opened_at TEXT,
                entry_price REAL,
                closed_at TEXT,
                exit_price REAL,
                pnl REAL,
                outcome_r REAL,
                exit_reason TEXT,
                mfe REAL NOT NULL DEFAULT 0,
                mae REAL NOT NULL DEFAULT 0,
                last_mark_at TEXT NOT NULL,
                last_bid REAL NOT NULL,
                last_ask REAL NOT NULL
                )"""
            )
            db.execute(
                """CREATE INDEX IF NOT EXISTS idx_phase1_shadow_status
                ON phase1_shadow_trades(status)"""
            )

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA busy_timeout=10000")
        db.row_factory = sqlite3.Row
        return db

    def observe(
        self,
        analysis: AnalysisResult,
        *,
        now: datetime,
        bid: float,
        ask: float,
        closed_m15_price: float,
        volume: float,
        tick_size: float,
        tick_value: float,
    ) -> dict[str, Any]:
        """Advance existing observations and register a newly qualified plan."""
        _validate_inputs(now, bid, ask, volume, tick_size, tick_value)
        stamp = now.astimezone(UTC).isoformat()
        with self.connect() as db:
            self._advance(
                db,
                now=now,
                bid=bid,
                ask=ask,
                closed_m15_price=closed_m15_price,
            )
            if analysis.decision in (Decision.BUY, Decision.SELL) and analysis.plan is not None:
                self._register(
                    db,
                    analysis,
                    now=now,
                    bid=bid,
                    ask=ask,
                    volume=volume,
                    tick_size=tick_size,
                    tick_value=tick_value,
                )
            db.execute(
                """UPDATE phase1_shadow_trades SET last_mark_at=?,last_bid=?,last_ask=?
                WHERE status IN ('WAITING_ENTRY','OPEN')""",
                (stamp, bid, ask),
            )
        return self.summary(now=now)

    def _register(
        self,
        db: sqlite3.Connection,
        analysis: AnalysisResult,
        *,
        now: datetime,
        bid: float,
        ask: float,
        volume: float,
        tick_size: float,
        tick_value: float,
    ) -> None:
        plan = analysis.plan
        if plan is None:
            return
        direction = plan.direction.value
        existing = db.execute(
            """SELECT signal_id FROM phase1_shadow_trades
            WHERE direction=? AND status IN ('WAITING_ENTRY','OPEN') LIMIT 1""",
            (direction,),
        ).fetchone()
        if existing is not None:
            return
        signal_id = _signal_id(analysis)
        if db.execute(
            "SELECT 1 FROM phase1_shadow_trades WHERE signal_id=?", (signal_id,)
        ).fetchone():
            return
        source_time = analysis.timestamp
        if source_time.tzinfo is None:
            source_time = source_time.replace(tzinfo=UTC)
        expires_at = now + timedelta(minutes=15 * plan.valid_for_bars)
        executable = ask if direction == "BUY" else bid
        status = "WAITING_ENTRY"
        exit_reason: str | None = None
        closed_at: str | None = None
        exit_price: float | None = None
        if _target_passed(direction, executable, plan.take_profit):
            status = "MISSED_TARGET"
            exit_reason = "TARGET_PASSED_BEFORE_OBSERVED_ENTRY"
            closed_at = now.astimezone(UTC).isoformat()
            exit_price = executable
        opened_at: str | None = None
        entry_price: float | None = None
        if status == "WAITING_ENTRY" and plan.entry_low <= executable <= plan.entry_high:
            status = "OPEN"
            opened_at = now.astimezone(UTC).isoformat()
            entry_price = executable
        db.execute(
            """INSERT INTO phase1_shadow_trades(
            signal_id,strategy,source_candle_at,first_qualified_at,expires_at,
            direction,entry_low,entry_high,stop_loss,take_profit,reward_risk,
            volume,tick_size,tick_value,status,opened_at,entry_price,closed_at,
            exit_price,exit_reason,last_mark_at,last_bid,last_ask)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                signal_id,
                "conservative_phase1",
                source_time.astimezone(UTC).isoformat(),
                now.astimezone(UTC).isoformat(),
                expires_at.astimezone(UTC).isoformat(),
                direction,
                plan.entry_low,
                plan.entry_high,
                plan.stop_loss,
                plan.take_profit,
                plan.reward_risk,
                volume,
                tick_size,
                tick_value,
                status,
                opened_at,
                entry_price,
                closed_at,
                exit_price,
                exit_reason,
                now.astimezone(UTC).isoformat(),
                bid,
                ask,
            ),
        )

    def _advance(
        self,
        db: sqlite3.Connection,
        *,
        now: datetime,
        bid: float,
        ask: float,
        closed_m15_price: float,
    ) -> None:
        rows = db.execute(
            "SELECT * FROM phase1_shadow_trades WHERE status IN ('WAITING_ENTRY','OPEN')"
        ).fetchall()
        stamp = now.astimezone(UTC).isoformat()
        for row in rows:
            direction = str(row["direction"])
            entry_quote = ask if direction == "BUY" else bid
            exit_quote = bid if direction == "BUY" else ask
            if str(row["status"]) == "WAITING_ENTRY":
                invalidated = (
                    closed_m15_price <= float(row["stop_loss"])
                    if direction == "BUY"
                    else closed_m15_price >= float(row["stop_loss"])
                )
                if invalidated:
                    self._finish_waiting(
                        db, row, now, entry_quote, "INVALIDATED_CLOSED_M15"
                    )
                elif stamp >= str(row["expires_at"]):
                    self._finish_waiting(db, row, now, entry_quote, "ENTRY_EXPIRED")
                elif _target_passed(direction, entry_quote, float(row["take_profit"])):
                    self._finish_waiting(
                        db, row, now, entry_quote, "TARGET_PASSED_BEFORE_OBSERVED_ENTRY"
                    )
                elif float(row["entry_low"]) <= entry_quote <= float(row["entry_high"]):
                    db.execute(
                        """UPDATE phase1_shadow_trades SET status='OPEN',opened_at=?,
                        entry_price=?,last_mark_at=?,last_bid=?,last_ask=? WHERE signal_id=?""",
                        (stamp, entry_quote, stamp, bid, ask, row["signal_id"]),
                    )
                continue
            entry = float(row["entry_price"])
            move = exit_quote - entry if direction == "BUY" else entry - exit_quote
            pnl = move / float(row["tick_size"]) * float(row["tick_value"]) * float(
                row["volume"]
            )
            mfe = max(float(row["mfe"]), pnl)
            mae = min(float(row["mae"]), pnl)
            stop_hit = (
                exit_quote <= float(row["stop_loss"])
                if direction == "BUY"
                else exit_quote >= float(row["stop_loss"])
            )
            target_hit = _target_passed(direction, exit_quote, float(row["take_profit"]))
            if not stop_hit and not target_hit:
                db.execute(
                    """UPDATE phase1_shadow_trades SET mfe=?,mae=?,last_mark_at=?,
                    last_bid=?,last_ask=? WHERE signal_id=?""",
                    (mfe, mae, stamp, bid, ask, row["signal_id"]),
                )
                continue
            reason = "STOP_LOSS" if stop_hit else "TAKE_PROFIT"
            exit_price = exit_quote if stop_hit else float(row["take_profit"])
            exit_move = exit_price - entry if direction == "BUY" else entry - exit_price
            final_pnl = (
                exit_move
                / float(row["tick_size"])
                * float(row["tick_value"])
                * float(row["volume"])
            )
            risk = abs(entry - float(row["stop_loss"]))
            outcome_r = exit_move / risk if risk > 0 else None
            db.execute(
                """UPDATE phase1_shadow_trades SET status='CLOSED',closed_at=?,
                exit_price=?,pnl=?,outcome_r=?,exit_reason=?,mfe=?,mae=?,
                last_mark_at=?,last_bid=?,last_ask=? WHERE signal_id=?""",
                (
                    stamp,
                    exit_price,
                    final_pnl,
                    outcome_r,
                    reason,
                    mfe,
                    mae,
                    stamp,
                    bid,
                    ask,
                    row["signal_id"],
                ),
            )

    @staticmethod
    def _finish_waiting(
        db: sqlite3.Connection,
        row: sqlite3.Row,
        now: datetime,
        exit_price: float,
        reason: str,
    ) -> None:
        status = "MISSED_TARGET" if reason.startswith("TARGET_PASSED") else reason
        db.execute(
            """UPDATE phase1_shadow_trades SET status=?,closed_at=?,exit_price=?,
            exit_reason=? WHERE signal_id=?""",
            (
                status,
                now.astimezone(UTC).isoformat(),
                exit_price,
                reason,
                row["signal_id"],
            ),
        )

    def summary(self, *, now: datetime | None = None) -> dict[str, Any]:
        return read_phase1_shadow_summary(self.path, now=now)


def read_phase1_shadow_summary(
    path: Path, *, now: datetime | None = None
) -> dict[str, Any]:
    empty = _empty_summary()
    if not path.exists():
        return empty
    current = now or datetime.now(UTC)
    today = current.astimezone(PKT).date().isoformat()
    try:
        with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                "SELECT * FROM phase1_shadow_trades ORDER BY first_qualified_at DESC"
            ).fetchall()
    except sqlite3.Error:
        return empty
    items = [_serialize(row) for row in rows]
    closed = [item for item in items if item["status"] == "CLOSED"]
    profits = [float(item["pnl"]) for item in closed if item["pnl"] is not None]
    gains = sum(value for value in profits if value > 0)
    losses = abs(sum(value for value in profits if value < 0))
    wins = sum(value > 0 for value in profits)
    equity = 0.0
    peak = 0.0
    drawdown = 0.0
    for value in reversed(profits):
        equity += value
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    today_items = [
        item
        for item in items
        if datetime.fromisoformat(str(item["first_qualified_at"]))
        .astimezone(PKT)
        .date()
        .isoformat()
        == today
    ]
    current_item = next(
        (item for item in items if item["status"] in ACTIVE_STATUSES),
        items[0] if items else None,
    )
    return {
        "mode": "PHASE1_VIRTUAL_SHADOW_ONLY",
        "orders_available": False,
        "total": len(items),
        "waiting": sum(item["status"] == "WAITING_ENTRY" for item in items),
        "open": sum(item["status"] == "OPEN" for item in items),
        "closed": len(closed),
        "missed": sum(item["status"] == "MISSED_TARGET" for item in items),
        "expired": sum(item["status"] == "ENTRY_EXPIRED" for item in items),
        "invalidated": sum(item["status"] == "INVALIDATED_CLOSED_M15" for item in items),
        "today_total": len(today_items),
        "current": current_item,
        "recent": items[:20],
        "performance": {
            "trades": len(profits),
            "wins": wins,
            "losses": sum(value < 0 for value in profits),
            "win_rate": wins / len(profits) if profits else None,
            "net_profit": round(sum(profits), 2),
            "expectancy": round(sum(profits) / len(profits), 4) if profits else None,
            "profit_factor": round(gains / losses, 4) if losses else None,
            "maximum_drawdown": round(drawdown, 2),
        },
    }


def _empty_summary() -> dict[str, Any]:
    return {
        "mode": "PHASE1_VIRTUAL_SHADOW_ONLY",
        "orders_available": False,
        "total": 0,
        "waiting": 0,
        "open": 0,
        "closed": 0,
        "missed": 0,
        "expired": 0,
        "invalidated": 0,
        "today_total": 0,
        "current": None,
        "recent": [],
        "performance": {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": None,
            "net_profit": 0.0,
            "expectancy": None,
            "profit_factor": None,
            "maximum_drawdown": 0.0,
        },
    }


def _serialize(row: sqlite3.Row) -> dict[str, Any]:
    return dict(row)


def _signal_id(analysis: AnalysisResult) -> str:
    plan = analysis.plan
    if plan is None:
        raise ValueError("qualified analysis requires a plan")
    raw = "|".join(
        (
            "conservative_phase1_v1",
            analysis.symbol,
            analysis.timestamp.isoformat(),
            plan.direction.value,
            f"{plan.entry_low:.5f}",
            f"{plan.entry_high:.5f}",
            f"{plan.stop_loss:.5f}",
            f"{plan.take_profit:.5f}",
        )
    )
    return "phase1-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _target_passed(direction: str, executable: float, target: float) -> bool:
    return executable >= target if direction == "BUY" else executable <= target


def _validate_inputs(
    now: datetime,
    bid: float,
    ask: float,
    volume: float,
    tick_size: float,
    tick_value: float,
) -> None:
    if now.tzinfo is None:
        raise ValueError("observation timestamp must be timezone-aware")
    values = (bid, ask, volume, tick_size, tick_value)
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("invalid Phase 1 shadow inputs")
    if ask < bid:
        raise ValueError("ask must not be below bid")
