from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def read_demo_execution_summary(path: Path, limit: int = 12) -> dict[str, Any]:
    """Read execution diagnostics without importing or exposing order functions."""
    empty: dict[str, Any] = {
        "last_cycle": None,
        "recent_cycles": [],
        "recent_submissions": [],
    }
    if not path.exists():
        return empty
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        tables = {
            str(row[0])
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        cycles: list[dict[str, Any]] = []
        if "execution_cycles" in tables:
            for row in connection.execute(
                """SELECT checked_at, status, reason, candidate_id, ticket, details_json
                FROM execution_cycles ORDER BY cycle_id DESC LIMIT ?""",
                (limit,),
            ):
                item = dict(row)
                item["details"] = json.loads(item.pop("details_json") or "null")
                cycles.append(item)
        submissions = (
            [
                dict(row)
                for row in connection.execute(
                    """SELECT candidate_id, status, created_at, ticket, response
                    FROM submissions ORDER BY created_at DESC LIMIT ?""",
                    (limit,),
                )
            ]
            if "submissions" in tables
            else []
        )
    return {
        "last_cycle": cycles[0] if cycles else None,
        "recent_cycles": cycles,
        "recent_submissions": submissions,
    }
