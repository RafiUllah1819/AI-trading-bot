"""Independent strategy virtual tracker. No MetaTrader order functions.

Uses broker bid/ask snapshots, not tick-by-tick fills. Research only.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from goldbot.experimental.strategies import M5_WEIGHTED_FIXED_VERSION


def update_virtual_tracker(
    db_path: str | Path,
    candidates: list[dict[str, Any]],
    tick: dict[str, Any],
    now: datetime,
) -> dict[str, Any]:
    """Track one virtual position at a time; no real-money order execution.

    Entry requires RECHECK_TRIGGER, so this tracker is an optimistic *observation*
    model, not a fill simulator or evidence of broker execution quality.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=10) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS virtual_observations (
            group_id TEXT PRIMARY KEY, event_id TEXT NOT NULL, direction TEXT NOT NULL,
            entry REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL,
            opened_at TEXT NOT NULL, closed_at TEXT, exit_price REAL, outcome_r REAL,
            status TEXT NOT NULL)""")
        columns = {str(row[1]) for row in con.execute("PRAGMA table_info(virtual_observations)")}
        if "strategy_name" not in columns:
            con.execute("ALTER TABLE virtual_observations ADD COLUMN strategy_name TEXT")
        if "initial_stop" not in columns:
            con.execute("ALTER TABLE virtual_observations ADD COLUMN initial_stop REAL")
            con.execute("UPDATE virtual_observations SET initial_stop=stop")
        if "breakeven_trigger_distance" not in columns:
            con.execute(
                "ALTER TABLE virtual_observations ADD COLUMN breakeven_trigger_distance REAL"
            )
        if "breakeven_activated_at" not in columns:
            con.execute("ALTER TABLE virtual_observations ADD COLUMN breakeven_activated_at TEXT")
        con.execute("CREATE INDEX IF NOT EXISTS idx_virtual_status ON virtual_observations(status)")
        bid, ask = float(tick["bid"]), float(tick["ask"])
        if bid <= 0 or ask < bid:
            raise ValueError("Invalid bid/ask quote")
        opened = con.execute(
            "SELECT group_id,direction,entry,stop,target,"
            "COALESCE(initial_stop,stop),breakeven_trigger_distance,"
            "breakeven_activated_at "
            "FROM virtual_observations WHERE status='OPEN'"
        ).fetchall()
        for (
            gid,
            direction,
            entry,
            stop,
            target,
            initial_stop,
            breakeven_distance,
            breakeven_activated_at,
        ) in opened:
            mark = bid if direction == "BUY" else ask
            stopped = mark <= stop if direction == "BUY" else mark >= stop
            target_hit = mark >= target if direction == "BUY" else mark <= target
            if stopped or target_hit:
                risk = abs(entry - initial_stop)
                r = ((mark - entry) if direction == "BUY" else (entry - mark)) / risk
                con.execute(
                    "UPDATE virtual_observations "
                    "SET closed_at=?,exit_price=?,outcome_r=?,status=? WHERE group_id=?",
                    (now.astimezone(UTC).isoformat(), mark, r, "CLOSED", gid),
                )
            elif breakeven_distance is not None and breakeven_activated_at is None:
                favorable_move = mark - entry if direction == "BUY" else entry - mark
                if favorable_move >= float(breakeven_distance):
                    con.execute(
                        "UPDATE virtual_observations SET stop=?,breakeven_activated_at=? "
                        "WHERE group_id=?",
                        (entry, now.astimezone(UTC).isoformat(), gid),
                    )
        opened_count = con.execute(
            "SELECT COUNT(*) FROM virtual_observations WHERE status='OPEN'"
        ).fetchone()[0]
        # No new observation while another is open; avoid correlated stacking.
        if not opened_count:
            day = now.astimezone(UTC).date().isoformat()
            day_r = con.execute(
                "SELECT COALESCE(SUM(outcome_r),0) FROM virtual_observations "
                "WHERE closed_at LIKE ?",
                (day + "%",),
            ).fetchone()[0]
            if day_r > -2:
                for c in candidates:
                    if (
                        c.get("execution_readiness") != "RECHECK_TRIGGER"
                        or c.get("qualification_status") != "QUALIFIED"
                        or c.get("historical_signal") is True
                    ):
                        continue
                    direction = c.get("direction")
                    if direction not in ("BUY", "SELL"):
                        continue
                    gid = str(c.get("setup_group_id") or c.get("event_id") or "")
                    if not gid:
                        continue
                    entry = ask if direction == "BUY" else bid
                    stop, target = float(c["stop_loss"]), float(c["take_profit"])
                    risk = (entry - stop) if direction == "BUY" else (stop - entry)
                    reward = (target - entry) if direction == "BUY" else (entry - target)
                    fibonacci_shadow = c.get("pipeline") == "FIBONACCI_ENGULFING_SHADOW"
                    min_reward_risk = 1.5
                    if (
                        c.get("pipeline") == "WEIGHTED_RESEARCH"
                        and c.get("strategy_version") == M5_WEIGHTED_FIXED_VERSION
                        and c.get("execution_eligible") is False
                    ):
                        min_reward_risk = float(c["reward_risk"]) - 1e-9
                    if risk <= 0 or reward <= 0 or (
                        not fibonacci_shadow and reward / risk < min_reward_risk
                    ):
                        continue
                    trigger_value = c.get("virtual_breakeven_trigger_distance")
                    trigger = float(trigger_value) if trigger_value is not None else None
                    con.execute(
                        """INSERT OR IGNORE INTO virtual_observations (
                            group_id, event_id, direction, entry, stop, target,
                            opened_at, status, strategy_name, initial_stop,
                            breakeven_trigger_distance
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            gid,
                            str(c["event_id"]),
                            direction,
                            entry,
                            stop,
                            target,
                            now.astimezone(UTC).isoformat(),
                            "OPEN",
                            str(c.get("strategy_name") or "UNKNOWN"),
                            stop,
                            trigger,
                        ),
                    )
                    break
        total, open_count, closed = con.execute(
            "SELECT COUNT(*),"
            "SUM(CASE WHEN status='OPEN' THEN 1 ELSE 0 END),"
            "SUM(CASE WHEN status='CLOSED' THEN 1 ELSE 0 END) "
            "FROM virtual_observations"
        ).fetchone()
        total_r = con.execute(
            "SELECT COALESCE(SUM(outcome_r),0) FROM virtual_observations WHERE status='CLOSED'"
        ).fetchone()[0]
        by_strategy = _strategy_metrics(con)
        return {
            "mode": "VIRTUAL_OBSERVATION_ONLY",
            "orders_available": False,
            "total": total,
            "open": open_count or 0,
            "closed": closed or 0,
            "realized_r": round(total_r, 3),
            "by_strategy": by_strategy,
        }


def _strategy_metrics(connection: sqlite3.Connection) -> dict[str, dict[str, float | int | None]]:
    rows = connection.execute(
        """SELECT COALESCE(strategy_name, 'UNKNOWN'), COUNT(*),
        COALESCE(SUM(outcome_r), 0),
        COALESCE(SUM(CASE WHEN outcome_r > 0 THEN outcome_r ELSE 0 END), 0),
        ABS(COALESCE(SUM(CASE WHEN outcome_r < 0 THEN outcome_r ELSE 0 END), 0)),
        COALESCE(SUM(outcome_r > 0), 0)
        FROM virtual_observations WHERE status = 'CLOSED'
        GROUP BY COALESCE(strategy_name, 'UNKNOWN')"""
    ).fetchall()
    return {
        str(name): {
            "trades": int(trades),
            "total_r": round(float(total_r), 3),
            "expectancy_r": round(float(total_r) / int(trades), 4) if trades else None,
            "profit_factor": round(float(gains) / float(losses), 3) if losses else None,
            "win_rate": round(float(wins) / int(trades), 4) if trades else None,
        }
        for name, trades, total_r, gains, losses, wins in rows
    }


def read_virtual_summary(db_path: str | Path) -> dict[str, Any]:
    """Read tracker state without creating or modifying its database."""
    path = Path(db_path)
    empty: dict[str, Any] = {
        "mode": "VIRTUAL_OBSERVATION_ONLY",
        "orders_available": False,
        "total": 0,
        "open": 0,
        "closed": 0,
        "realized_r": 0.0,
        "by_strategy": {},
    }
    if not path.exists():
        return empty
    try:
        with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as con:
            total, opened, closed, realized = con.execute(
                """SELECT COUNT(*), COALESCE(SUM(status='OPEN'), 0),
                COALESCE(SUM(status='CLOSED'), 0), COALESCE(SUM(outcome_r), 0)
                FROM virtual_observations"""
            ).fetchone()
            by_strategy = _strategy_metrics(con)
        return dict(
            empty,
            total=total,
            open=opened,
            closed=closed,
            realized_r=round(realized, 3),
            by_strategy=by_strategy,
        )
    except sqlite3.Error:
        return empty
