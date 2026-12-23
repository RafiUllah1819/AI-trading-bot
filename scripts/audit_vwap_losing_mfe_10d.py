"""Read-only M1 reconstruction of pre-stop MFE for recent VWAP pullback losses."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.domain import Timeframe
from goldbot.experimental.forward_exits import VWAP

PKT = ZoneInfo("Asia/Karachi")
DAYS = 10
M1_BARS = 20_000


def main() -> None:
    settings = Settings()
    now = datetime.now(UTC)
    today = now.astimezone(PKT).date()
    cutoff_day = today - timedelta(days=DAYS - 1)
    with closing(sqlite3.connect(settings.experimental_signal_db)) as db:
        db.row_factory = sqlite3.Row
        rows = [
            dict(row) for row in db.execute("""
                SELECT opened,closed,side,entry,stop,target,pnl,reason,gain,loss
                FROM forward_exits
                WHERE symbol=? AND strategy=? AND variant='fixed'
                  AND closed IS NOT NULL AND reason='SL'
                ORDER BY julianday(opened)
            """, (settings.symbol, VWAP))
            if datetime.fromisoformat(row["closed"]).astimezone(PKT).date() >= cutoff_day
        ]

    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        bars = gateway.bars(settings.symbol, Timeframe.M1, M1_BARS)
        spec = gateway.symbol_spec(settings.symbol)

    bars = bars.sort_values("time").drop_duplicates("time").copy()
    bars["time"] = pd.to_datetime(bars["time"], utc=True)
    bars["spread_price"] = bars["spread"].astype(float) * spec.point
    results: list[dict[str, object]] = []
    for row in rows:
        opened = datetime.fromisoformat(row["opened"]).astimezone(UTC)
        closed = datetime.fromisoformat(row["closed"]).astimezone(UTC)
        stop_bar = closed - timedelta(minutes=1)
        observed = bars.loc[(bars["time"] >= opened) & (bars["time"] < stop_bar)]
        if row["side"] == "BUY":
            favorable = observed["high"].astype(float) - float(row["entry"])
        else:
            favorable = float(row["entry"]) - (
                observed["low"].astype(float) + observed["spread_price"]
            )
        favorable = favorable.clip(lower=0)
        if len(favorable):
            best_index = favorable.idxmax()
            best_price_move = float(favorable.loc[best_index])
            mfe_at = pd.Timestamp(bars.loc[best_index, "time"]).to_pydatetime()
        else:
            best_price_move = 0.0
            mfe_at = None
        mfe = round(best_price_move * float(row["gain"]), 2)
        results.append({
            "opened_pkt": opened.astimezone(PKT).isoformat(),
            "closed_pkt": closed.astimezone(PKT).isoformat(),
            "side": row["side"],
            "entry": row["entry"],
            "stop": row["stop"],
            "target": row["target"],
            "realized_pnl": row["pnl"],
            "max_profit_before_stop_usd": mfe,
            "mfe_at_pkt": mfe_at.astimezone(PKT).isoformat() if mfe_at else None,
        })

    summary = {
        "period": {"from": cutoff_day.isoformat(), "to": today.isoformat()},
        "method": (
            "M1 bid/ask reconstruction; stop candle excluded because intrabar order is unknown"
        ),
        "losses": len(results),
        "average_max_profit_before_stop_usd": round(
            sum(float(row["max_profit_before_stop_usd"]) for row in results) / len(results), 2,
        ) if results else 0.0,
        "reached": {
            f"{level}_usd": sum(
                float(row["max_profit_before_stop_usd"]) >= level for row in results
            )
            for level in (1, 2, 3, 5, 8, 10, 12)
        },
        "trades": results,
    }
    output = Path("data/reports") / f"vwap_losing_mfe_{today.isoformat()}.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"report={output}")


if __name__ == "__main__":
    main()
