"""Causal audit of weighted M5/M15 and strict M15 momentum research.

Research only. This module has no broker order integration and changes no
execution setting. The 20% freshness challenger is declared here before the
replay result is inspected and differs from control only in entry tolerance.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from goldbot.config import Settings
from goldbot.data.snapshots import SnapshotStore
from goldbot.domain import Decision, Timeframe
from goldbot.experimental.strategies import (
    IntradayMomentumStrategy,
    WeightedIntradayMomentumStrategy,
)
from goldbot.experimental.virtual_tracker import read_virtual_summary
from goldbot.phase2.domain import MarketRegime, StrategyCandidate
from goldbot.research.timeframe_study import build_primary_table

CONTROL_FRESHNESS = 0.10
CHALLENGER_FRESHNESS = 0.20
SLIPPAGE_POINTS_EACH_SIDE = 5.0
MomentumStrategy = IntradayMomentumStrategy | WeightedIntradayMomentumStrategy


@dataclass(frozen=True)
class ReplayTrade:
    signal_time: str
    entry_time: str
    exit_time: str
    direction: str
    result_r: float
    exit_reason: str
    freshness_ratio: float


def _candidate(
    strategy: IntradayMomentumStrategy | WeightedIntradayMomentumStrategy,
    row: pd.Series,
) -> StrategyCandidate:
    return strategy.evaluate(row, MarketRegime(str(row["market_regime"])), ())


def _static_failures(
    candidate: StrategyCandidate,
    row: pd.Series,
    *,
    maximum_spread_points: int,
    minimum_stop_distance: float,
) -> list[str]:
    failures = list(candidate.rejection_reasons)
    spread = float(row["spread"])
    if not math.isfinite(spread) or spread > maximum_spread_points:
        failures.append("spread")
    if candidate.direction is None:
        return failures
    if candidate.entry is None or candidate.stop is None or candidate.target is None:
        failures.append("stop_geometry")
        return failures
    geometry = (
        candidate.direction == Decision.BUY
        and candidate.stop < candidate.entry < candidate.target
    ) or (
        candidate.direction == Decision.SELL
        and candidate.target < candidate.entry < candidate.stop
    )
    if not geometry or abs(candidate.entry - candidate.stop) < minimum_stop_distance:
        failures.append("stop_geometry")
    if candidate.reward_risk is None or candidate.reward_risk < 1.5:
        failures.append("reward_risk")
    return failures


def _entry_quote(row: pd.Series, direction: Decision, point: float) -> float:
    open_price = float(row["open"])
    spread_distance = max(0.0, float(row["spread"])) * point
    return open_price + spread_distance if direction == Decision.BUY else open_price


def _simulate(
    table: pd.DataFrame,
    entry_index: int,
    candidate: StrategyCandidate,
    *,
    point: float,
    slippage_points: float,
) -> tuple[ReplayTrade, int]:
    assert candidate.direction is not None
    assert candidate.entry is not None
    assert candidate.stop is not None
    assert candidate.target is not None
    direction = candidate.direction
    quote_entry = _entry_quote(table.iloc[entry_index], direction, point)
    slip = slippage_points * point
    fill_entry = quote_entry + slip if direction == Decision.BUY else quote_entry - slip
    fill_risk = (
        fill_entry - candidate.stop
        if direction == Decision.BUY
        else candidate.stop - fill_entry
    )
    original_risk = abs(candidate.entry - candidate.stop)
    freshness_ratio = abs(quote_entry - candidate.entry) / original_risk
    last_index = min(
        len(table) - 1,
        entry_index + max(1, int(candidate.expected_holding_bars)),
    )
    exit_price = fill_entry
    exit_reason = "TIME_EXIT"
    exit_index = last_index
    for index in range(entry_index, last_index + 1):
        row = table.iloc[index]
        spread_distance = max(0.0, float(row["spread"])) * point
        if direction == Decision.BUY:
            stop_hit = float(row["low"]) <= candidate.stop
            target_hit = float(row["high"]) >= candidate.target
            if stop_hit:
                exit_price = (
                    float(row["open"]) - slip
                    if float(row["open"]) <= candidate.stop
                    else candidate.stop - slip
                )
                exit_reason, exit_index = "STOP", index
                break
            if target_hit:
                exit_price = max(candidate.target, float(row["open"])) - slip
                exit_reason, exit_index = "TARGET", index
                break
        else:
            ask_open = float(row["open"]) + spread_distance
            ask_high = float(row["high"]) + spread_distance
            ask_low = float(row["low"]) + spread_distance
            stop_hit = ask_high >= candidate.stop
            target_hit = ask_low <= candidate.target
            if stop_hit:
                exit_price = (
                    ask_open + slip if ask_open >= candidate.stop else candidate.stop + slip
                )
                exit_reason, exit_index = "STOP", index
                break
            if target_hit:
                exit_price = min(candidate.target, ask_open) + slip
                exit_reason, exit_index = "TARGET", index
                break
    else:
        row = table.iloc[exit_index]
        spread_distance = max(0.0, float(row["spread"])) * point
        exit_price = (
            float(row["close"]) - slip
            if direction == Decision.BUY
            else float(row["close"]) + spread_distance + slip
        )
    result_r = (
        (exit_price - fill_entry) / fill_risk
        if direction == Decision.BUY
        else (fill_entry - exit_price) / fill_risk
    )
    return (
        ReplayTrade(
            signal_time=pd.Timestamp(table.iloc[entry_index - 1]["decision_time"]).isoformat(),
            entry_time=pd.Timestamp(table.iloc[entry_index]["time"]).isoformat(),
            exit_time=pd.Timestamp(table.iloc[exit_index]["time"]).isoformat(),
            direction=direction.value,
            result_r=round(float(result_r), 8),
            exit_reason=exit_reason,
            freshness_ratio=round(float(freshness_ratio), 8),
        ),
        exit_index,
    )


def _metrics(trades: list[ReplayTrade]) -> dict[str, Any]:
    values = np.asarray([trade.result_r for trade in trades], dtype=float)
    if not len(values):
        return {
            "trades": 0,
            "expectancy_r": None,
            "profit_factor": None,
            "maximum_drawdown_r": 0.0,
            "total_r": 0.0,
            "win_rate": None,
        }
    gains = float(values[values > 0].sum())
    losses = abs(float(values[values < 0].sum()))
    equity = np.concatenate(([0.0], values.cumsum()))
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(values)),
        "expectancy_r": round(float(values.mean()), 5),
        "profit_factor": round(gains / losses, 5) if losses else None,
        "maximum_drawdown_r": round(float(drawdown.max()), 5),
        "total_r": round(float(values.sum()), 5),
        "win_rate": round(float((values > 0).mean()), 5),
    }


def _summarize(trades: list[ReplayTrade]) -> dict[str, Any]:
    return {
        "combined": _metrics(trades),
        "BUY": _metrics([trade for trade in trades if trade.direction == "BUY"]),
        "SELL": _metrics([trade for trade in trades if trade.direction == "SELL"]),
    }


def _replay(
    table: pd.DataFrame,
    strategy: IntradayMomentumStrategy | WeightedIntradayMomentumStrategy,
    *,
    tolerance: float,
    point: float,
    maximum_spread_points: int,
    minimum_stop_distance: float,
) -> dict[str, Any]:
    gate_counts: Counter[str] = Counter()
    first_failure_counts: Counter[str] = Counter()
    trades: list[ReplayTrade] = []
    otherwise_valid_freshness_rejections = 0
    recovered_from_control = 0
    busy_until = -1
    for index in range(len(table) - 1):
        row = table.iloc[index]
        candidate = _candidate(strategy, row)
        failures = _static_failures(
            candidate,
            row,
            maximum_spread_points=maximum_spread_points,
            minimum_stop_distance=minimum_stop_distance,
        )
        if failures:
            first_failure_counts[failures[0]] += 1
            gate_counts.update(set(failures))
            continue
        assert candidate.direction is not None
        assert candidate.entry is not None
        assert candidate.stop is not None
        assert candidate.target is not None
        next_row = table.iloc[index + 1]
        if float(next_row["spread"]) > maximum_spread_points:
            gate_counts["spread"] += 1
            first_failure_counts["spread"] += 1
            continue
        quote_entry = _entry_quote(next_row, candidate.direction, point)
        risk = (
            quote_entry - candidate.stop
            if candidate.direction == Decision.BUY
            else candidate.stop - quote_entry
        )
        reward = (
            candidate.target - quote_entry
            if candidate.direction == Decision.BUY
            else quote_entry - candidate.target
        )
        if risk <= 0 or reward <= 0:
            gate_counts["stop_geometry"] += 1
            first_failure_counts["stop_geometry"] += 1
            continue
        if reward / risk + 1e-9 < 1.5:
            gate_counts["reward_risk"] += 1
            first_failure_counts["reward_risk"] += 1
            continue
        ratio = abs(quote_entry - candidate.entry) / abs(candidate.entry - candidate.stop)
        if ratio > tolerance:
            gate_counts["entry_freshness"] += 1
            first_failure_counts["entry_freshness"] += 1
            otherwise_valid_freshness_rejections += 1
            continue
        if tolerance == CHALLENGER_FRESHNESS and CONTROL_FRESHNESS < ratio <= tolerance:
            recovered_from_control += 1
        if index + 1 <= busy_until:
            gate_counts["position_busy"] += 1
            continue
        trade, busy_until = _simulate(
            table,
            index + 1,
            candidate,
            point=point,
            slippage_points=SLIPPAGE_POINTS_EACH_SIDE,
        )
        trades.append(trade)
    split_time = pd.Timestamp(table.iloc[int(len(table) * 0.7)]["decision_time"])
    development = [
        trade for trade in trades if pd.Timestamp(trade.signal_time) < split_time
    ]
    holdout = [trade for trade in trades if pd.Timestamp(trade.signal_time) >= split_time]
    return {
        "freshness_fraction": tolerance,
        "gate_failure_counts": dict(gate_counts.most_common()),
        "first_failure_counts": dict(first_failure_counts.most_common()),
        "otherwise_valid_rejected_by_freshness": otherwise_valid_freshness_rejections,
        "recovered_from_10pct_control": recovered_from_control,
        "development": _summarize(development),
        "holdout": _summarize(holdout),
        "all": _summarize(trades),
        "trade_details": [asdict(trade) for trade in trades],
    }


def _fresh_shadow_summary(
    signal_db: Path,
    virtual_db: Path,
    *,
    since: pd.Timestamp,
) -> dict[str, Any]:
    names = {
        "m5_weighted_momentum_research",
        "m15_weighted_momentum_research",
        "m15_momentum_optional_h1",
    }
    records: list[dict[str, Any]] = []
    if signal_db.exists():
        with sqlite3.connect(f"file:{signal_db.resolve()}?mode=ro", uri=True) as connection:
            rows = connection.execute(
                "SELECT payload_json,first_seen_at,last_seen_at FROM experimental_signals "
                "WHERE last_seen_at >= ?",
                (since.isoformat(),),
            ).fetchall()
        for payload_json, first_seen, last_seen in rows:
            payload = json.loads(str(payload_json))
            if payload.get("strategy_name") not in names:
                continue
            records.append({**payload, "first_seen_at": first_seen, "last_seen_at": last_seen})
    by_strategy: dict[str, Any] = {}
    for name in sorted(names):
        selected = [item for item in records if item.get("strategy_name") == name]
        reasons = Counter(
            reason for item in selected for reason in item.get("rejection_reasons", [])
        )
        by_strategy[name] = {
            "unique_events": len(selected),
            "qualified": sum(item.get("qualification_status") == "QUALIFIED" for item in selected),
            "rejected": sum(item.get("qualification_status") == "REJECTED" for item in selected),
            "by_direction": dict(Counter(str(item.get("direction")) for item in selected)),
            "rejection_reasons": dict(reasons.most_common()),
        }
    return {
        "period_start": since.isoformat(),
        "unique_events": len(records),
        "by_strategy": by_strategy,
        "virtual_outcomes": read_virtual_summary(virtual_db),
        "limitation": (
            "The existing signal journal stores qualification events, not every transient "
            "quote-readiness state. Freshness rejection evidence therefore comes from the "
            "causal replay; forward collection is required for independent confirmation."
        ),
    }


def main() -> None:
    settings = Settings()
    manifest_path = SnapshotStore(settings.snapshot_dir).latest_manifest()
    manifest, bars = SnapshotStore.load(manifest_path)
    as_of = max(pd.Timestamp(frame["time"].iloc[-1]) for frame in bars.values()) + pd.Timedelta(
        hours=4
    )
    spec = manifest.symbol_spec
    point = float(spec["point"])
    minimum_stop_distance = float(spec["stops_level"]) * point
    strategies: dict[str, tuple[str, MomentumStrategy]] = {
        "weighted_m5": ("M5", WeightedIntradayMomentumStrategy("M5", settings.min_reward_risk)),
        "weighted_m15": (
            "M15",
            WeightedIntradayMomentumStrategy("M15", settings.min_reward_risk),
        ),
        "strict_m15": ("M15", IntradayMomentumStrategy("M15", settings.min_reward_risk)),
    }
    tables = {
        name: build_primary_table(bars, Timeframe(timeframe), as_of=as_of)
        for name, (timeframe, _) in strategies.items()
    }
    results: dict[str, Any] = {}
    for name, (_, strategy) in strategies.items():
        table = tables[name]
        control = _replay(
            table,
            strategy,
            tolerance=CONTROL_FRESHNESS,
            point=point,
            maximum_spread_points=settings.max_spread_points,
            minimum_stop_distance=minimum_stop_distance,
        )
        challenger = _replay(
            table,
            strategy,
            tolerance=CHALLENGER_FRESHNESS,
            point=point,
            maximum_spread_points=settings.max_spread_points,
            minimum_stop_distance=minimum_stop_distance,
        )
        results[name] = {
            "rows": len(table),
            "control_10pct": control,
            "challenger_20pct_shadow_only": challenger,
        }
    snapshot_end = max(pd.Timestamp(meta["last_time"]) for meta in manifest.files.values())
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": "READ_ONLY_SHADOW_RESEARCH",
        "orders_available": False,
        "snapshot": {
            "id": manifest.snapshot_id,
            "hashes_verified": True,
            "end": snapshot_end.isoformat(),
        },
        "assumptions": {
            "entry": "next bar executable bid/ask quote",
            "spread": "recorded XM bar spread",
            "slippage_points_each_side": SLIPPAGE_POINTS_EACH_SIDE,
            "same_bar_collision": "STOP_FIRST_CONSERVATIVE",
            "gap_handling": "adverse stop gaps fill at next available open",
            "control_freshness": CONTROL_FRESHNESS,
            "single_controlled_alternative": CHALLENGER_FRESHNESS,
            "all_other_rules": "UNCHANGED",
            "chronological_split": "70% development / 30% untouched holdout",
        },
        "strategies": results,
        "fresh_shadow": _fresh_shadow_summary(
            settings.experimental_signal_db,
            Path("data/experimental_virtual_observations.sqlite"),
            since=snapshot_end,
        ),
        "conclusion_rule": (
            "Do not promote the 20% challenger unless holdout expectancy and profit factor "
            "improve without materially worse drawdown and fresh forward shadow data agrees."
        ),
    }
    output = Path("data/reports") / (
        f"weighted_strict_momentum_audit_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    )
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compact = {
        "report": str(output),
        "snapshot": report["snapshot"],
        "assumptions": report["assumptions"],
        "strategies": {
            name: {
                variant: {
                    "holdout": value[variant]["holdout"],
                    "gate_failure_counts": value[variant]["gate_failure_counts"],
                    "otherwise_valid_rejected_by_freshness": value[variant][
                        "otherwise_valid_rejected_by_freshness"
                    ],
                    "recovered_from_10pct_control": value[variant][
                        "recovered_from_10pct_control"
                    ],
                }
                for variant in ("control_10pct", "challenger_20pct_shadow_only")
            }
            for name, value in results.items()
        },
        "fresh_shadow": report["fresh_shadow"],
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
