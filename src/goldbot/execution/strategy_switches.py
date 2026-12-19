"""Dashboard on/off switches for the multi-strategy demo route.

A strategy is on until someone switches it off. Off stops new demo orders only: open positions
keep their stop, target and time limit, and the shadow journals are not touched.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path


def switched_off(path: Path) -> set[str]:
    """Strategies switched off. An unreadable database raises, so no order can be sent."""
    if not path.exists():
        return set()
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='strategy_switches'"
        ).fetchone():
            return set()
        return {row[0] for row in db.execute(
            "SELECT strategy FROM strategy_switches WHERE enabled=0"
        )}


def set_switches(path: Path, strategies: Iterable[str], *, enabled: bool, now: datetime) -> None:
    """Save one state for all the given strategies together."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS strategy_switches (
            strategy TEXT PRIMARY KEY, enabled INTEGER NOT NULL, updated_at TEXT NOT NULL)""")
        db.executemany(
            "INSERT INTO strategy_switches VALUES (?,?,?) ON CONFLICT(strategy) DO UPDATE SET"
            " enabled=excluded.enabled, updated_at=excluded.updated_at",
            [(name, int(enabled), now.astimezone(UTC).isoformat()) for name in strategies],
        )
