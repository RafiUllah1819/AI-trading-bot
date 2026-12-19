"""Let the dashboard and audits read a journal while a monitor saves to it."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path


def allow_reads_while_saving(path: Path) -> bool:
    """Switch a database to write-ahead logging; True once it is on.

    In SQLite's default mode a reader blocks every commit, so a slow read made the monitor fail
    with "database is locked". The mode is stored in the file, so switching once is enough and
    later calls only confirm it. Switching needs a moment with no other connection open; if there
    is none this returns False and the caller can simply try again later.

    Recent saves can sit in the ``-wal`` file next to the database. Copy the database with
    SQLite's backup, not as a plain file, and never delete the ``-wal`` file.
    """
    if not path.exists():
        return False
    try:
        with closing(sqlite3.connect(path)) as db:
            return bool(db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal")
    except sqlite3.OperationalError:
        return False
