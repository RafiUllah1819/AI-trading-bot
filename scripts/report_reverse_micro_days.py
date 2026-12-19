"""Report daily reversed micro-scalper shadow results in Pakistan time."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from goldbot.config import Settings


def main(days: list[str]) -> None:
    settings = Settings()
    with sqlite3.connect(settings.micro_scalper_audit_db) as connection:
        connection.row_factory = sqlite3.Row
        rows = [
            dict(row)
            for row in connection.execute(
                """SELECT candidate_id, opened_at, exit_at, status, direction,
                pnl, exit_reason, mfe, mae FROM micro_shadow_trades
                WHERE strategy = ? ORDER BY opened_at""",
                ("reversed_tick_momentum",),
            )
        ]
    pakistan = ZoneInfo("Asia/Karachi")
    report: dict[str, object] = {}
    for day in days:
        selected = [
            row
            for row in rows
            if datetime.fromisoformat(str(row["opened_at"]))
            .astimezone(pakistan)
            .date()
            .isoformat()
            == day
        ]
        closed = [
            row
            for row in selected
            if row["status"] == "CLOSED" and row["pnl"] is not None
        ]
        values = [float(row["pnl"]) for row in closed]
        gains = sum(value for value in values if value > 0)
        losses = abs(sum(value for value in values if value < 0))
        reasons = sorted({str(row["exit_reason"]) for row in closed})
        exit_breakdown = {}
        for reason in reasons:
            reason_values = [
                float(row["pnl"])
                for row in closed
                if str(row["exit_reason"]) == reason
            ]
            exit_breakdown[reason] = {
                "trades": len(reason_values),
                "net": round(sum(reason_values), 2),
                "average": round(sum(reason_values) / len(reason_values), 2),
                "minimum": round(min(reason_values), 2),
                "maximum": round(max(reason_values), 2),
            }
        report[day] = {
            "trades": len(closed),
            "wins": sum(value > 0 for value in values),
            "losses": sum(value < 0 for value in values),
            "breakeven": sum(value == 0 for value in values),
            "win_rate_pct": (
                round(100 * sum(value > 0 for value in values) / len(values), 1)
                if values
                else None
            ),
            "gross_profit": round(gains, 2),
            "gross_loss": round(losses, 2),
            "net_profit": round(sum(values), 2),
            "profit_factor": round(gains / losses, 3) if losses else None,
            "expectancy": round(sum(values) / len(values), 2) if values else None,
            "open": sum(row["status"] == "OPEN" for row in selected),
            "exit_reasons": {
                reason: sum(str(row["exit_reason"]) == reason for row in closed)
                for reason in reasons
            },
            "exit_breakdown": exit_breakdown,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or [datetime.now(ZoneInfo("Asia/Karachi")).date().isoformat()])
