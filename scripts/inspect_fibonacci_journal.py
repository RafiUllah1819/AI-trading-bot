"""Read-only summary of persisted Fibonacci dashboard records."""

from __future__ import annotations

import json
import sqlite3

from goldbot.config import Settings
from goldbot.experimental.virtual_tracker import read_virtual_summary


def main() -> None:
    settings = Settings()
    with sqlite3.connect(settings.experimental_signal_db) as connection:
        rows = connection.execute(
            """SELECT payload_json, first_seen_at, last_seen_at, seen_count,
            first_qualified_at FROM experimental_signals
            WHERE json_extract(payload_json, '$.pipeline') = ?
            ORDER BY last_seen_at DESC LIMIT 20""",
            ("FIBONACCI_ENGULFING_SHADOW",),
        ).fetchall()
    records = []
    for payload, first_seen, last_seen, seen_count, first_qualified in rows:
        item = json.loads(str(payload))
        records.append(
            {
                "timeframe": item.get("source_timeframe"),
                "event_id": item.get("event_id"),
                "version": item.get("strategy_version"),
                "direction": item.get("direction"),
                "status": item.get("qualification_status"),
                "detection": item.get("detection_timestamp"),
                "entry": item.get("entry"),
                "stop": item.get("stop_loss"),
                "target": item.get("take_profit"),
                "reward_risk": item.get("reward_risk"),
                "breakeven_trigger": item.get(
                    "virtual_breakeven_trigger_distance"
                ),
                "reasons": item.get("rejection_reasons"),
                "first_seen": first_seen,
                "last_seen": last_seen,
                "seen_count": seen_count,
                "first_qualified": first_qualified,
            }
        )
    print(
        json.dumps(
            {
                "virtual": read_virtual_summary(
                    settings.fibonacci_engulfing_virtual_db
                ),
                "records": records,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
