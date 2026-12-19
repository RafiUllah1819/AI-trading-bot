"""Remember since when the signal monitor has been polling without a break.

Entries that filled while it was asleep, stopped or disconnected are found later by replaying
history. They belong in the shadow journal, but nobody could have traded them, so they must not
reach the demo follower. The record is stored in the database and therefore survives a restart.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta

# A running monitor starts a cycle about every minute; slow cycles rarely exceed two.
MIN_ROUTINE_GAP = timedelta(minutes=2)


def record_poll(
    db: sqlite3.Connection, symbol: str, now: datetime, poll_seconds: int,
) -> datetime | None:
    """Store this poll and return the previous one. A long gap restarts the watch."""
    routine = max(MIN_ROUTINE_GAP, timedelta(seconds=2 * poll_seconds))
    db.execute("""
        CREATE TABLE IF NOT EXISTS shadow_watch (
            symbol TEXT PRIMARY KEY, since TEXT NOT NULL, polled_at TEXT NOT NULL,
            routine_seconds REAL NOT NULL
        )
    """)
    now = now.astimezone(UTC)
    row = db.execute(
        "SELECT since, polled_at FROM shadow_watch WHERE symbol=?", (symbol,),
    ).fetchone()
    previous = datetime.fromisoformat(row[1]) if row else None
    unbroken = previous is not None and timedelta(0) <= now - previous <= routine
    db.execute(
        "INSERT OR REPLACE INTO shadow_watch VALUES (?,?,?,?)",
        (symbol, row[0] if row and unbroken else now.isoformat(), now.isoformat(),
         routine.total_seconds()),
    )
    return previous


def watched_live(
    db: sqlite3.Connection, symbol: str, opened: datetime, now: datetime,
    *, candle: timedelta | None = None,
) -> bool:
    """True only if the entry filled during unbroken polling and was found promptly.

    Pass ``candle`` when the entry is read from a bar, which is visible only after it closes.
    Otherwise two routine gaps are allowed, as the portfolio admits an entry a cycle later.
    """
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='shadow_watch'").fetchone():
        return False
    row = db.execute(
        "SELECT since, routine_seconds FROM shadow_watch WHERE symbol=?", (symbol,),
    ).fetchone()
    if row is None:
        return False
    routine = timedelta(seconds=row[1])
    limit = 2 * routine if candle is None else candle + routine
    return opened >= datetime.fromisoformat(row[0]) and now - opened <= limit
