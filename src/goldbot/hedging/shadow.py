"""GOLD_HEDGING_V1 Shadow Tracking - Isolated shadow tracking for hedging candidates.

This module provides separate shadow tracking for hedging that:
- Uses a separate database file
- Does not interfere with existing shadow tracking
- Tracks hedging candidates through their lifecycle
- Provides performance metrics for research only
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from goldbot.hedging.hedging_v1 import HedgingCandidate


class HedgingShadowStore:
    """Isolated shadow store for GOLD_HEDGING_V1 candidates."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS hedging_candidates (
                    event_id TEXT PRIMARY KEY,
                    strategy_name TEXT NOT NULL,
                    strategy_version TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    hedge_against_direction TEXT NOT NULL,
                    entry REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    reward_risk REAL NOT NULL,
                    detection_timestamp TEXT NOT NULL,
                    expiry TEXT NOT NULL,
                    qualification_status TEXT NOT NULL,
                    market_regime TEXT NOT NULL,
                    signal_freshness_seconds REAL NOT NULL,
                    rejection_reasons TEXT NOT NULL,  -- JSON array
                    expiry_bars INTEGER NOT NULL,
                    invalidation TEXT NOT NULL,  -- JSON array
                    risk_warnings TEXT NOT NULL,  -- JSON array
                    existing_position_ticket INTEGER,
                    existing_position_volume REAL,
                    existing_position_profit REAL,
                    hedge_ratio REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ACTIVE',
                    exit_price REAL,
                    exit_reason TEXT,
                    pnl REAL,
                    mfe REAL,
                    mae REAL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_hedging_status
                ON hedging_candidates(status, detection_timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_hedging_position
                ON hedging_candidates(existing_position_ticket)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS hedging_monitor (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    checked_at TEXT NOT NULL,
                    valid_until TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT
                )
            """)
            conn.commit()

    def record_monitor_check(
        self, *, now: datetime, poll_seconds: int, status: str, detail: str | None,
    ) -> None:
        checked_at = now.astimezone(UTC)
        valid_until = checked_at + timedelta(seconds=max(180, 3 * poll_seconds))
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO hedging_monitor (singleton, checked_at, valid_until, status, detail)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT (singleton) DO UPDATE SET
                    checked_at = excluded.checked_at,
                    valid_until = excluded.valid_until,
                    status = excluded.status,
                    detail = excluded.detail
                WHERE excluded.checked_at >= hedging_monitor.checked_at
                """,
                (checked_at.isoformat(), valid_until.isoformat(), status, detail),
            )

    def record_candidate(self, candidate: HedgingCandidate) -> None:
        """Record a new hedging candidate."""
        now = datetime.now(UTC).isoformat()
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("""
                INSERT OR IGNORE INTO hedging_candidates (
                    event_id, strategy_name, strategy_version, direction,
                    hedge_against_direction, entry, stop_loss, take_profit,
                    reward_risk, detection_timestamp, expiry, qualification_status,
                    market_regime, signal_freshness_seconds, rejection_reasons,
                    expiry_bars, invalidation, risk_warnings,
                    existing_position_ticket, existing_position_volume,
                    existing_position_profit, hedge_ratio,
                    created_at, updated_at, status
                )
                SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                WHERE NOT EXISTS (
                    SELECT 1 FROM hedging_candidates
                    WHERE existing_position_ticket = ? AND status = 'ACTIVE'
                )
            """, (
                candidate.event_id,
                candidate.strategy_name,
                candidate.strategy_version,
                candidate.direction.value,
                candidate.hedge_against_direction,
                candidate.entry,
                candidate.stop_loss,
                candidate.take_profit,
                candidate.reward_risk,
                candidate.detection_timestamp,
                candidate.expiry,
                candidate.qualification_status,
                candidate.market_regime,
                candidate.signal_freshness_seconds,
                json.dumps(candidate.rejection_reasons),
                candidate.expiry_bars,
                json.dumps(candidate.invalidation),
                json.dumps(candidate.risk_warnings),
                candidate.existing_position_ticket,
                candidate.existing_position_volume,
                candidate.existing_position_profit,
                candidate.hedge_ratio,
                now,
                now,
                "ACTIVE" if candidate.qualification_status == "SHADOW_QUALIFIED" else "REJECTED",
                candidate.existing_position_ticket,
            ))
            conn.commit()

    def update_candidate(
        self,
        event_id: str,
        *,
        status: str | None = None,
        exit_price: float | None = None,
        exit_reason: str | None = None,
        pnl: float | None = None,
        mfe: float | None = None,
        mae: float | None = None,
    ) -> None:
        """Update candidate with exit information."""
        updates = ["updated_at = ?"]
        params: list[str | float] = [datetime.now(UTC).isoformat()]

        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if exit_price is not None:
            updates.append("exit_price = ?")
            params.append(exit_price)
        if exit_reason is not None:
            updates.append("exit_reason = ?")
            params.append(exit_reason)
        if pnl is not None:
            updates.append("pnl = ?")
            params.append(pnl)
        if mfe is not None:
            updates.append("mfe = ?")
            params.append(mfe)
        if mae is not None:
            updates.append("mae = ?")
            params.append(mae)

        params.append(event_id)
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(
                f"UPDATE hedging_candidates SET {', '.join(updates)} WHERE event_id = ?",
                params
            )
            conn.commit()

    def advance_cycle(
        self,
        now: datetime,
        bid: float,
        ask: float,
        volume: float,
        tick_size: float,
        tick_value: float,
    ) -> dict[str, Any]:
        """Advance all active candidates by one cycle."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM hedging_candidates WHERE status = 'ACTIVE'"
            )
            candidates = [dict(row) for row in cursor.fetchall()]

        results: dict[str, Any] = {
            "advanced": 0,
            "closed_tp": 0,
            "closed_sl": 0,
            "expired": 0,
            "invalidated": 0,
            "current": None,
        }

        for cand in candidates:
            event_id = cand["event_id"]
            direction = cand["direction"]
            entry = cand["entry"]
            stop = cand["stop_loss"]
            target = cand["take_profit"]
            expiry = datetime.fromisoformat(cand["expiry"].replace("Z", "+00:00"))

            # Check expiry
            if now >= expiry:
                self.update_candidate(event_id, status="EXPIRED")
                results["expired"] += 1
                continue

            candidate_volume = (
                float(cand["existing_position_volume"]) * float(cand["hedge_ratio"])
                if cand["existing_position_volume"] is not None else volume
            )
            value_per_price = candidate_volume * tick_value / tick_size
            if direction == "HEDGE_BUY":
                hit_tp = bid >= target
                hit_sl = bid <= stop
                current_pnl = (bid - entry) * value_per_price
            else:  # HEDGE_SELL
                hit_tp = ask <= target
                hit_sl = ask >= stop
                current_pnl = (entry - ask) * value_per_price
            mfe = max(cand["mfe"] or 0.0, current_pnl)
            mae = min(cand["mae"] or 0.0, current_pnl)

            if hit_tp:
                self.update_candidate(
                    event_id,
                    status="CLOSED_TP",
                    exit_price=target,
                    exit_reason="TAKE_PROFIT",
                    pnl=abs(target - entry) * value_per_price,
                    mfe=mfe,
                    mae=mae,
                )
                results["closed_tp"] += 1
            elif hit_sl:
                self.update_candidate(
                    event_id,
                    status="CLOSED_SL",
                    exit_price=stop,
                    exit_reason="STOP_LOSS",
                    pnl=-abs(entry - stop) * value_per_price,
                    mfe=mfe,
                    mae=mae,
                )
                results["closed_sl"] += 1
            else:
                # Update MFE/MAE
                self.update_candidate(event_id, mfe=mfe, mae=mae)
                results["advanced"] += 1

        return results

    def summary(self, now: datetime | None = None) -> dict[str, Any]:
        """Get summary of all hedging candidates."""
        if now is None:
            now = datetime.now(UTC)

        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row

            # Total counts
            cursor = conn.execute("SELECT COUNT(*) as total FROM hedging_candidates")
            total = cursor.fetchone()["total"]

            cursor = conn.execute(
                "SELECT COUNT(*) as count FROM hedging_candidates WHERE status = 'ACTIVE'"
            )
            active = cursor.fetchone()["count"]

            cursor = conn.execute(
                "SELECT COUNT(*) as count FROM hedging_candidates "
                "WHERE status IN ('CLOSED_TP', 'CLOSED_SL')"
            )
            closed = cursor.fetchone()["count"]

            cursor = conn.execute(
                "SELECT COUNT(*) as count FROM hedging_candidates WHERE status = 'EXPIRED'"
            )
            expired = cursor.fetchone()["count"]

            cursor = conn.execute(
                "SELECT COUNT(*) as count FROM hedging_candidates WHERE status = 'INVALIDATED'"
            )
            invalidated = cursor.fetchone()["count"]

            cursor = conn.execute(
                "SELECT COUNT(*) as count FROM hedging_candidates WHERE status = 'REJECTED'"
            )
            rejected = cursor.fetchone()["count"]

            # Today's stats
            pakistan_start = now.astimezone(ZoneInfo("Asia/Karachi")).replace(
                hour=0, minute=0, second=0, microsecond=0,
            ).astimezone(UTC)
            cursor = conn.execute(
                "SELECT COUNT(*) as count FROM hedging_candidates WHERE detection_timestamp >= ?",
                (pakistan_start.isoformat(),)
            )
            today_total = cursor.fetchone()["count"]

            # Performance
            cursor = conn.execute("""
                SELECT
                    COUNT(pnl) as trades,
                    SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                    SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) as losses,
                    SUM(pnl) as net_profit,
                    AVG(pnl) as avg_pnl,
                    MAX(CASE WHEN pnl > 0 THEN pnl END) as max_win,
                    MIN(CASE WHEN pnl < 0 THEN pnl END) as max_loss,
                    AVG(mfe) as avg_mfe,
                    AVG(mae) as avg_mae
                FROM hedging_candidates
                WHERE status IN ('CLOSED_TP', 'CLOSED_SL')
            """)
            perf = cursor.fetchone()
            realized = conn.execute("""
                SELECT pnl FROM hedging_candidates
                WHERE status IN ('CLOSED_TP', 'CLOSED_SL') AND pnl IS NOT NULL
                ORDER BY updated_at, event_id
            """).fetchall()
            monitor = conn.execute("""
                SELECT checked_at, valid_until, status, detail FROM hedging_monitor
                WHERE singleton = 1
            """).fetchone()

            # Recent candidates
            cursor = conn.execute("""
                SELECT * FROM hedging_candidates
                ORDER BY detection_timestamp DESC
                LIMIT 10
            """)
            recent = [dict(row) for row in cursor.fetchall()]

            # Current active
            cursor = conn.execute("""
                SELECT * FROM hedging_candidates
                WHERE status = 'ACTIVE'
                ORDER BY detection_timestamp DESC
                LIMIT 1
            """)
            current = cursor.fetchone()

        wins = perf["wins"] or 0
        losses = perf["losses"] or 0
        total_trades = perf["trades"]
        equity = peak = maximum_drawdown = 0.0
        for (pnl,) in realized:
            equity += float(pnl)
            peak = max(peak, equity)
            maximum_drawdown = max(maximum_drawdown, peak - equity)

        return {
            "total": total,
            "active": active,
            "closed": closed,
            "expired": expired,
            "invalidated": invalidated,
            "rejected": rejected,
            "today_total": today_total,
            "performance": {
                "trades": total_trades,
                "wins": wins,
                "losses": losses,
                "win_rate": wins / total_trades if total_trades > 0 else None,
                "net_profit": perf["net_profit"] or 0.0,
                "avg_pnl": perf["avg_pnl"] or 0.0,
                "max_win": perf["max_win"] or 0.0,
                "max_loss": perf["max_loss"] or 0.0,
                "maximum_drawdown": maximum_drawdown,
                "avg_mfe": perf["avg_mfe"] or 0.0,
                "avg_mae": perf["avg_mae"] or 0.0,
            },
            "recent": recent,
            "current": dict(current) if current else None,
            "monitor": dict(monitor) if monitor else None,
        }


def read_hedging_shadow_summary(db_path: Path, now: datetime | None = None) -> dict[str, Any]:
    """Read hedging shadow summary - used by API."""
    if not db_path.exists():
        return {
            "total": 0,
            "active": 0,
            "closed": 0,
            "expired": 0,
            "invalidated": 0,
            "rejected": 0,
            "today_total": 0,
            "performance": {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate": None,
                "net_profit": 0.0,
                "avg_pnl": 0.0,
                "max_win": 0.0,
                "max_loss": 0.0,
                "maximum_drawdown": 0.0,
                "avg_mfe": 0.0,
                "avg_mae": 0.0,
            },
            "recent": [],
            "current": None,
            "monitor": None,
        }
    store = HedgingShadowStore(db_path)
    return store.summary(now)
