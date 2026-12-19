"""Chronological, cost-adjusted comparison of forward-recorded micro strategies.

This report uses only candidates that were actually recorded by the running
shadow monitor. It never reconstructs unavailable ticks and never submits an
order. Bid/ask spread is already embedded in the shadow lifecycle; a fixed
five-point adverse slippage assumption is charged on both entry and exit.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from goldbot.config import Settings

DEVELOPMENT_END = "2026-11-23T00:00:00+00:00"
VALIDATION_END = "2026-11-25T00:00:00+00:00"
STRATEGIES = (
    "fast_tick_momentum",
    "reversed_tick_momentum",
    "confirmed_buy_momentum_v2",
    "confirmed_momentum_v3",
    "confirmed_momentum_v4",
    "confirmed_momentum_v5",
)


def _ci(values: np.ndarray, *, samples: int = 2_000) -> list[float] | None:
    if len(values) < 5:
        return None
    block = max(2, round(math.sqrt(len(values))))
    rng = np.random.default_rng(25112026)
    estimates: list[float] = []
    for _ in range(samples):
        rebuilt: list[float] = []
        while len(rebuilt) < len(values):
            start = int(rng.integers(0, max(1, len(values) - block + 1)))
            rebuilt.extend(values[start : start + block].tolist())
        estimates.append(float(np.mean(rebuilt[: len(values)])))
    low, high = np.quantile(estimates, (0.025, 0.975))
    return [round(float(low), 4), round(float(high), 4)]


def _metrics(rows: list[dict[str, Any]], *, round_trip_slippage_usd: float) -> dict[str, Any]:
    values = np.asarray([float(row["pnl"]) - round_trip_slippage_usd for row in rows], dtype=float)
    wins = values[values > 0]
    losses = values[values < 0]
    equity = np.cumsum(values) if len(values) else np.asarray([], dtype=float)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], equity)))
    drawdown = float(np.max(peaks[1:] - equity)) if len(values) else 0.0
    gross_loss = abs(float(losses.sum()))
    return {
        "trades": int(len(values)),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate": None if not len(values) else round(float(len(wins) / len(values)), 4),
        "net_profit": round(float(values.sum()), 4),
        "expectancy": None if not len(values) else round(float(values.mean()), 4),
        "profit_factor": None if gross_loss == 0 else round(float(wins.sum()) / gross_loss, 4),
        "maximum_drawdown": round(drawdown, 4),
        "expectancy_95pct_moving_block_bootstrap": _ci(values),
    }


def _segment(opened_at: str) -> str:
    if opened_at < DEVELOPMENT_END:
        return "development"
    if opened_at < VALIDATION_END:
        return "validation"
    return "forward_after_2026_11_25"


def main() -> None:
    settings = Settings()
    round_trip_slippage_usd = 0.10
    connection = sqlite3.connect(settings.micro_scalper_audit_db)
    connection.row_factory = sqlite3.Row
    rows = [
        dict(row)
        for row in connection.execute(
            """SELECT strategy,direction,opened_at,exit_at,pnl,exit_reason
               FROM micro_shadow_trades
               WHERE status='CLOSED' AND pnl IS NOT NULL
               ORDER BY opened_at"""
        )
        if str(row["strategy"]) in STRATEGIES
    ]
    rejection_rows = [
        dict(row)
        for row in connection.execute(
            """SELECT day_key,strategy,reason,count,last_at
               FROM micro_strategy_rejections
               WHERE strategy IN ('confirmed_buy_momentum_v2','confirmed_momentum_v5')
               ORDER BY day_key,strategy,count DESC"""
        )
    ]
    connection.close()

    comparison: dict[str, Any] = {}
    for strategy in STRATEGIES:
        strategy_rows = [row for row in rows if row["strategy"] == strategy]
        segments: dict[str, Any] = {}
        for segment in ("development", "validation", "forward_after_2026_11_25"):
            selected = [row for row in strategy_rows if _segment(str(row["opened_at"])) == segment]
            segments[segment] = {
                "overall": _metrics(selected, round_trip_slippage_usd=round_trip_slippage_usd),
                "BUY": _metrics(
                    [row for row in selected if row["direction"] == "BUY"],
                    round_trip_slippage_usd=round_trip_slippage_usd,
                ),
                "SELL": _metrics(
                    [row for row in selected if row["direction"] == "SELL"],
                    round_trip_slippage_usd=round_trip_slippage_usd,
                ),
            }
        comparison[strategy] = segments

    forward_candidates: list[tuple[str, dict[str, Any]]] = []
    for strategy, segments in comparison.items():
        metrics = segments["forward_after_2026_11_25"]["overall"]
        interval = metrics["expectancy_95pct_moving_block_bootstrap"]
        if metrics["trades"] >= 30 and interval is not None and interval[0] > 0:
            forward_candidates.append((strategy, metrics))
    recommendation = (
        {
            "status": "EXPERIMENTAL_FORWARD_CANDIDATE",
            "strategy": max(
                forward_candidates,
                key=lambda item: float(item[1]["expectancy"]),
            )[0],
        }
        if forward_candidates
        else {
            "status": "INCONCLUSIVE",
            "strategy": None,
            "reason": (
                "No strategy has >=30 fresh forward trades with an expectancy "
                "confidence interval above zero."
            ),
        }
    )
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "FORWARD_RECORDED_SHADOW_ONLY",
        "orders_available": False,
        "period_boundaries": {
            "development_end": DEVELOPMENT_END,
            "validation_end": VALIDATION_END,
            "forward_start": VALIDATION_END,
        },
        "cost_model": {
            "spread": "embedded in bid/ask shadow entry and exit prices",
            "slippage_points_per_fill": 5,
            "round_trip_slippage_usd_at_0_01_lot": round_trip_slippage_usd,
            "commission": 0.0,
            "volume_lots": settings.demo_max_lot,
            "target_usd": settings.micro_scalper_target_usd,
            "stop_usd": settings.micro_scalper_emergency_stop_usd,
        },
        "comparison": comparison,
        "rejection_audit": rejection_rows,
        "recommendation": recommendation,
        "limitations": [
            (
                "XM historical tick retrieval was unavailable during this audit, "
                "so no candle-derived pseudo-ticks were substituted."
            ),
            (
                "Shadow fills model bid/ask barriers but cannot reproduce broker "
                "latency or gap slippage exactly."
            ),
            (
                "The new symmetric v5 requires fresh forward observations before "
                "any execution decision."
            ),
        ],
    }
    output = Path("data/reports") / (
        f"confirmed_momentum_comparison_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(output), "recommendation": recommendation}, indent=2))


if __name__ == "__main__":
    main()
