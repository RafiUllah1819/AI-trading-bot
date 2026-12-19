"""Read-only broker tick audit for stopped micro-scalper positions."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway


def main() -> None:
    settings = Settings()
    with sqlite3.connect(settings.micro_scalper_audit_db) as db:
        db.row_factory = sqlite3.Row
        rows = list(
            db.execute(
                """SELECT position_id,direction,opened_at,closed_at,actual_entry,net_profit
                FROM micro_trades WHERE exit_reason='STOP_LOSS' ORDER BY opened_at"""
            )
        )
    output: list[dict[str, float | int | str | None]] = []
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        for row in rows:
            start = datetime.fromisoformat(row["opened_at"]).astimezone(UTC)
            end = datetime.fromisoformat(row["closed_at"]).astimezone(UTC)
            frame = gateway.ticks(settings.symbol, start, end)
            entry = float(row["actual_entry"])
            values = (
                frame["bid"].astype(float) - entry
                if row["direction"] == "BUY"
                else entry - frame["ask"].astype(float)
            )
            item: dict[str, float | int | str | None] = {
                "ticket": int(row["position_id"]),
                "direction": str(row["direction"]),
                "duration_seconds": (end - start).total_seconds(),
                "mfe_usd": round(float(values.max()), 2),
                "mae_usd": round(float(values.min()), 2),
            }
            for horizon in (60, 180, 300, 600):
                available = frame.loc[frame["time"] <= start + timedelta(seconds=horizon)]
                if available.empty:
                    item[f"pnl_{horizon}s"] = None
                else:
                    last = available.iloc[-1]
                    pnl = (
                        float(last["bid"]) - entry
                        if row["direction"] == "BUY"
                        else entry - float(last["ask"])
                    )
                    item[f"pnl_{horizon}s"] = round(pnl, 2)
            output.append(item)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
