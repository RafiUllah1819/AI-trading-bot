"""Reconstruct 23-Nov-2026 broker-confirmed micro trades against causal XM data."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.mt5_gateway import ReadOnlyMT5Gateway
from goldbot.domain import Timeframe
from goldbot.safety.demo_guard import DemoAccountGuard
from goldbot.scalper.micro_replay import _prepare_context

AUDIT_DATE = "2026-11-23"


def _m5_support(m1: pd.DataFrame) -> pd.DataFrame:
    frame = m1.copy()
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    m5 = (
        frame.set_index("time")
        .resample("5min", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    low = m5["low"].astype(float)
    pivot = low.shift(2).where(
        (low.shift(2) < low.shift(4))
        & (low.shift(2) <= low.shift(3))
        & (low.shift(2) < low.shift(1))
        & (low.shift(2) <= low)
    )
    m5["confirmed_support"] = pivot.ffill().fillna(low.rolling(20, min_periods=1).min())
    m5["available_at"] = m5["time"] + pd.Timedelta(minutes=5)
    return m5


def _split_slippage(values: list[float]) -> dict[str, Any]:
    adverse = [value for value in values if value > 0]
    favorable = [value for value in values if value < 0]
    return {
        "count": len(values),
        "signed_mean": round(float(np.mean(values)), 4),
        "absolute_mean": round(float(np.mean(np.abs(values))), 4),
        "adverse_count": len(adverse),
        "adverse_mean": None if not adverse else round(float(np.mean(adverse)), 4),
        "favorable_count": len(favorable),
        "favorable_mean": None if not favorable else round(float(np.mean(favorable)), 4),
        "zero_count": sum(abs(value) < 1e-12 for value in values),
    }


def main() -> None:
    settings = Settings()
    connection = sqlite3.connect(settings.micro_scalper_audit_db)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        """
        SELECT * FROM micro_trades
        WHERE substr(opened_at, 1, 10) = ?
        ORDER BY opened_at
        """,
        (AUDIT_DATE,),
    ).fetchall()
    if len(rows) != 26:
        raise RuntimeError(f"expected 26 broker trades, found {len(rows)}")

    start = datetime(2026, 11, 23, tzinfo=UTC)
    end = datetime(2026, 11, 24, tzinfo=UTC)
    with ReadOnlyMT5Gateway(
        settings.mt5_path,
        bar_timestamp_offset_seconds=settings.mt5_bar_timestamp_offset_seconds,
        tick_timestamp_offset_seconds=settings.mt5_tick_timestamp_offset_seconds,
    ) as gateway:
        guard = DemoAccountGuard(
            settings.allowed_demo_logins, settings.allowed_demo_servers
        ).inspect(gateway.account())
        if not guard.allowed:
            raise RuntimeError("verified XM demo connection required")
        ticks = gateway.ticks(settings.symbol, start, end).sort_values("time")
        m1 = gateway.bars(settings.symbol, Timeframe.M1, 45_000)

    contexts = _prepare_context(m1)
    supports_m5 = _m5_support(m1)
    tick_times = pd.to_datetime(ticks["time"], utc=True)
    records: list[dict[str, Any]] = []
    for row in rows:
        opened = pd.Timestamp(row["opened_at"])
        tick_index = int(tick_times.searchsorted(opened, side="right") - 1)
        context_index = int(contexts["available_at"].searchsorted(opened, side="right") - 1)
        m5_index = int(supports_m5["available_at"].searchsorted(opened, side="right") - 1)
        if min(tick_index, context_index, m5_index) < 0:
            raise RuntimeError(f"causal context unavailable for {row['position_id']}")
        tick = ticks.iloc[tick_index]
        context = contexts.iloc[context_index]
        support_m5 = float(supports_m5.iloc[m5_index]["confirmed_support"])
        entry = float(row["actual_entry"])
        atr = float(context["atr"])
        is_sell = str(row["direction"]) == "SELL"
        records.append(
            {
                "position_id": int(row["position_id"]),
                "direction": str(row["direction"]),
                "opened_at": str(row["opened_at"]),
                "closed_at": str(row["closed_at"]),
                "actual_entry": entry,
                "actual_exit": float(row["actual_exit"]),
                "net_profit": float(row["net_profit"]),
                "source_strategy": str(row["strategy"]),
                "latest_tick_time": pd.Timestamp(tick["time"]).isoformat(),
                "latest_tick_lag_ms": round(
                    (opened - pd.Timestamp(tick["time"])).total_seconds() * 1000, 3
                ),
                "latest_tick_bid": float(tick["bid"]),
                "latest_tick_ask": float(tick["ask"]),
                "closed_m1_available_at": pd.Timestamp(context["available_at"]).isoformat(),
                "closed_m1_ema20": float(context["ema20"]),
                "closed_m1_atr14": atr,
                "sell_extension_below_ema20_atr": (
                    round(max(0.0, (float(context["ema20"]) - entry) / atr), 4)
                    if is_sell
                    else None
                ),
                "recent_downward_displacement_atr": (
                    round(max(0.0, (float(context["close_5"]) - entry) / atr), 4)
                    if is_sell
                    else None
                ),
                "distance_to_m1_support_atr": (
                    round((entry - float(context["confirmed_support"])) / atr, 4)
                    if is_sell
                    else None
                ),
                "distance_to_m5_support_atr": (
                    round((entry - support_m5) / atr, 4) if is_sell else None
                ),
                "entry_slippage": float(row["entry_slippage"]),
                "exit_slippage": float(row["exit_slippage"]),
                "mfe_broker_profit_usd": float(row["mfe"]),
                "mae_broker_profit_usd": float(row["mae"]),
            }
        )

    sell = [item for item in records if item["direction"] == "SELL"]
    winners = [item for item in records if item["net_profit"] > 0]
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "READ_ONLY_BROKER_CONFIRMED_RECONSTRUCTION",
        "orders_available": False,
        "trade_count": len(records),
        "sell_count": len(sell),
        "sell_entry_diagnostics": {
            name: round(float(np.mean([float(item[name]) for item in sell])), 4)
            for name in (
                "sell_extension_below_ema20_atr",
                "recent_downward_displacement_atr",
                "distance_to_m1_support_atr",
                "distance_to_m5_support_atr",
            )
        },
        "entry_slippage": _split_slippage([item["entry_slippage"] for item in records]),
        "exit_slippage": _split_slippage([item["exit_slippage"] for item in records]),
        "mfe_denominators": {
            "overall_average_mfe_usd": round(
                float(np.mean([item["mfe_broker_profit_usd"] for item in records])), 4
            ),
            "overall_trade_count": len(records),
            "average_winning_realized_pnl_usd": round(
                float(np.mean([item["net_profit"] for item in winners])), 4
            ),
            "winning_trade_count": len(winners),
            "explanation": (
                "MFE averages sampled broker floating profit over all trades; average winning P&L "
                "uses realized net P&L for winners only. They do not share a denominator."
            ),
        },
        "exit_slippage_limitation": (
            "Historical exit slippage is measured against the originally requested SL/TP. Two "
            "stop-coded exits used modified protection, so their large negative values are not "
            "pure broker fill improvement and inflate absolute exit slippage."
        ),
        "trades": records,
    }
    output = Path("data/reports") / "broker_trade_reconstruction_20261123.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "trades"}, indent=2))


if __name__ == "__main__":
    main()
