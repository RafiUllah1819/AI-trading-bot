"""Read-only same-day TP/SL replay using broker executable tick prices."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway


def main() -> None:
    settings = Settings()
    today = datetime.now().astimezone().date().isoformat()
    with sqlite3.connect(settings.micro_scalper_audit_db) as db:
        db.row_factory = sqlite3.Row
        trades = list(
            db.execute(
                """SELECT position_id,direction,opened_at,closed_at,actual_entry,net_profit
                FROM micro_trades
                WHERE closed_at IS NOT NULL AND substr(opened_at,1,10)=?
                ORDER BY opened_at""",
                (today,),
            )
        )
    paths: list[tuple[sqlite3.Row, list[float]]] = []
    excursions: list[dict[str, float | int | str]] = []
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        for trade in trades:
            start = datetime.fromisoformat(str(trade["opened_at"])).astimezone(UTC)
            end = datetime.fromisoformat(str(trade["closed_at"])).astimezone(UTC)
            ticks = gateway.ticks(settings.symbol, start, end)
            entry = float(trade["actual_entry"])
            if str(trade["direction"]) == "BUY":
                pnl_path = (ticks["bid"].astype(float) - entry).tolist()
            else:
                pnl_path = (entry - ticks["ask"].astype(float)).tolist()
            if not pnl_path:
                continue
            paths.append((trade, pnl_path))
            excursions.append(
                {
                    "ticket": int(trade["position_id"]),
                    "direction": str(trade["direction"]),
                    "actual_pnl": round(float(trade["net_profit"]), 2),
                    "mfe": round(max(pnl_path), 2),
                    "mae": round(min(pnl_path), 2),
                }
            )

    grid: list[dict[str, float | int]] = []
    for target in (1.5, 2.0):
        for stop in (2.0, 3.0, 4.0, 5.0, 6.0):
            outcomes: list[float] = []
            for trade, path in paths:
                outcome = float(trade["net_profit"])
                for pnl in path:
                    if pnl >= target:
                        outcome = pnl
                        break
                    if pnl <= -stop:
                        outcome = pnl
                        break
                outcomes.append(outcome)
            wins = [value for value in outcomes if value > 0]
            losses = [value for value in outcomes if value < 0]
            gross_win = sum(wins)
            gross_loss = abs(sum(losses))
            grid.append(
                {
                    "target": target,
                    "stop": stop,
                    "trades": len(outcomes),
                    "wins": len(wins),
                    "losses": len(losses),
                    "win_rate": round(len(wins) / len(outcomes), 4) if outcomes else 0.0,
                    "net": round(sum(outcomes), 2),
                    "expectancy": round(sum(outcomes) / len(outcomes), 2) if outcomes else 0.0,
                    "profit_factor": round(gross_win / gross_loss, 3) if gross_loss else 0.0,
                }
            )
    print(json.dumps({"date": today, "excursions": excursions, "grid": grid}, indent=2))


if __name__ == "__main__":
    main()
