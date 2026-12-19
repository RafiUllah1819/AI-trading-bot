from __future__ import annotations

from collections import defaultdict
from statistics import mean, median
from typing import Any

import numpy as np
import pandas as pd


def _session(timestamp: pd.Timestamp) -> str:
    hour = timestamp.tz_convert("UTC").hour
    if 0 <= hour < 7:
        return "ASIAN"
    if 7 <= hour < 13:
        return "LONDON"
    if 13 <= hour < 16:
        return "LONDON_NEW_YORK_OVERLAP"
    if 16 <= hour < 21:
        return "NEW_YORK"
    return "OFF_HOURS"


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"trades": 0, "expectancy_r": None, "profit_factor": None, "win_rate": None}
    gains = sum(value for value in values if value > 0)
    losses = abs(sum(value for value in values if value < 0))
    return {
        "trades": len(values),
        "expectancy_r": round(mean(values), 6),
        "profit_factor": round(gains / losses, 6) if losses else None,
        "win_rate": round(sum(value > 0 for value in values) / len(values), 6),
    }


def diagnose_trades(
    table: pd.DataFrame,
    trades: list[dict[str, Any]],
    *,
    point: float,
    slippage_points: float,
    rejected_decisions: int,
) -> dict[str, Any]:
    """Measure recorded trades. Unmeasurable counterfactuals are explicitly reported."""
    indexed = table.copy()
    indexed["_time"] = pd.to_datetime(indexed["time"], utc=True)
    by_session: dict[str, list[float]] = defaultdict(list)
    by_strategy: dict[str, list[float]] = defaultdict(list)
    by_regime: dict[str, list[float]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    daily: dict[tuple[str, str], float] = defaultdict(float)
    for trade in trades:
        execution = trade["execution"]
        direction = str(execution["direction"])
        entry_time = pd.Timestamp(execution["entry_time"])
        exit_time = pd.Timestamp(execution["exit_time"])
        if entry_time.tzinfo is None:
            entry_time = entry_time.tz_localize("UTC")
        else:
            entry_time = entry_time.tz_convert("UTC")
        if exit_time.tzinfo is None:
            exit_time = exit_time.tz_localize("UTC")
        else:
            exit_time = exit_time.tz_convert("UTC")
        path = indexed.loc[(indexed["_time"] >= entry_time) & (indexed["_time"] <= exit_time)]
        entry = float(execution["entry"])
        stop = float(execution["stop"])
        risk = abs(entry - stop)
        if path.empty or risk <= 0:
            mfe_r = mae_r = None
            spread_r = 0.0
            stop_atr = None
        else:
            spreads = path["spread"].astype(float) * point
            if direction == "BUY":
                mfe_r = float((path["high"].astype(float).max() - entry) / risk)
                mae_r = float((entry - path["low"].astype(float).min()) / risk)
                spread_r = float(spreads.iloc[0] / risk)
            else:
                ask_low = path["low"].astype(float) + spreads
                ask_high = path["high"].astype(float) + spreads
                mfe_r = float((entry - ask_low.min()) / risk)
                mae_r = float((ask_high.max() - entry) / risk)
                spread_r = float(spreads.iloc[-1] / risk)
            signal = indexed.loc[indexed["_time"] <= entry_time].iloc[-1]
            atr = float(signal["m15_atr_14"])
            stop_atr = risk / atr if atr > 0 else None
            h1_adx = float(signal.get("h1_adx_14", np.nan))
            volatility_rank = float(signal.get("m15_atr_percentile_100", np.nan))
            entry_spread_points = float(signal.get("spread", np.nan))
        if path.empty or risk <= 0:
            h1_adx = volatility_rank = entry_spread_points = float("nan")
        reason = str(execution["reason"])
        exit_slippage_fills = 0 if reason == "TARGET" else 1
        slippage_r = (1 + exit_slippage_fills) * slippage_points * point / risk if risk > 0 else 0.0
        net_r = float(execution["result_r"])
        gross_r = net_r + spread_r + slippage_r
        holding_minutes = max(0.0, (exit_time - entry_time).total_seconds() / 60.0)
        signal_time = pd.Timestamp(execution["signal_time"])
        if signal_time.tzinfo is None:
            signal_time = signal_time.tz_localize("UTC")
        else:
            signal_time = signal_time.tz_convert("UTC")
        entry_delay_minutes = max(0.0, (entry_time - signal_time).total_seconds() / 60.0)
        strategy = str(trade["strategy_id"])
        regime = str(trade["regime"])
        session = _session(entry_time)
        by_session[session].append(net_r)
        by_strategy[strategy].append(net_r)
        by_regime[regime].append(net_r)
        daily[(entry_time.date().isoformat(), strategy)] += net_r
        rows.append(
            {
                "strategy": strategy,
                "regime": regime,
                "session": session,
                "net_r": net_r,
                "gross_r_estimate": round(gross_r, 6),
                "spread_cost_r_estimate": round(spread_r, 6),
                "slippage_cost_r_estimate": round(slippage_r, 6),
                "mfe_r": round(mfe_r, 6) if mfe_r is not None else None,
                "mae_r": round(mae_r, 6) if mae_r is not None else None,
                "holding_minutes": round(holding_minutes, 2),
                "entry_delay_minutes": round(entry_delay_minutes, 2),
                "stop_distance_atr": round(stop_atr, 6) if stop_atr is not None else None,
                "exit_reason": reason,
                "h1_adx": round(h1_adx, 6) if np.isfinite(h1_adx) else None,
                "volatility_percentile": (
                    round(volatility_rank, 6) if np.isfinite(volatility_rank) else None
                ),
                "entry_spread_points": (
                    round(entry_spread_points, 2) if np.isfinite(entry_spread_points) else None
                ),
            }
        )

    def numeric(name: str) -> list[float]:
        return [float(row[name]) for row in rows if row[name] is not None]

    strategy_names = sorted(by_strategy)
    dates = sorted({key[0] for key in daily})
    matrix = np.array([[daily[(date, strategy)] for strategy in strategy_names] for date in dates])
    correlations: dict[str, dict[str, float | None]] = {}
    if len(dates) >= 3 and len(strategy_names) >= 2:
        values = np.corrcoef(matrix, rowvar=False)
        correlations = {
            left: {
                right: (round(float(values[i, j]), 6) if np.isfinite(values[i, j]) else None)
                for j, right in enumerate(strategy_names)
            }
            for i, left in enumerate(strategy_names)
        }
    context = pd.DataFrame(rows)
    context_groups: dict[str, dict[str, dict[str, float | int | None]]] = {}
    if not context.empty:
        context["adx_bucket"] = pd.cut(
            context["h1_adx"],
            bins=[-np.inf, 20, 30, 40, np.inf],
            labels=["BELOW_20", "20_TO_30", "30_TO_40", "ABOVE_40"],
        )
        context["volatility_bucket"] = pd.cut(
            context["volatility_percentile"],
            bins=[-np.inf, 0.25, 0.75, 0.95, np.inf],
            labels=["LOW", "NORMAL", "HIGH", "EXTREME"],
        )
        for column in ("adx_bucket", "volatility_bucket"):
            context_groups[column] = {
                str(group): _stats(frame["net_r"].astype(float).tolist())
                for group, frame in context.dropna(subset=[column]).groupby(column, observed=True)
            }
    cost_sensitivity = {
        f"cost_multiplier_{multiplier:.1f}": _stats(
            [
                float(row["net_r"])
                - (multiplier - 1.0)
                * (float(row["spread_cost_r_estimate"]) + float(row["slippage_cost_r_estimate"]))
                for row in rows
            ]
        )
        for multiplier in (1.0, 1.5, 2.0, 3.0)
    }
    return {
        "scope": "previously observed Phase 2 combined-router trades; diagnostic only",
        "measured": {
            "gross_expectancy_r_estimate": round(mean(numeric("gross_r_estimate")), 6)
            if rows
            else None,
            "net_expectancy_r": round(mean(numeric("net_r")), 6) if rows else None,
            "mean_spread_cost_r_estimate": round(mean(numeric("spread_cost_r_estimate")), 6)
            if rows
            else None,
            "mean_slippage_cost_r_estimate": round(mean(numeric("slippage_cost_r_estimate")), 6)
            if rows
            else None,
            "median_mfe_r": round(median(numeric("mfe_r")), 6) if numeric("mfe_r") else None,
            "median_mae_r": round(median(numeric("mae_r")), 6) if numeric("mae_r") else None,
            "median_holding_minutes": round(median(numeric("holding_minutes")), 2)
            if rows
            else None,
            "median_entry_delay_minutes": round(median(numeric("entry_delay_minutes")), 2)
            if rows
            else None,
            "median_stop_distance_atr": round(median(numeric("stop_distance_atr")), 6)
            if numeric("stop_distance_atr")
            else None,
            "time_to_exit_by_reason_minutes": {
                reason: round(
                    median(
                        [
                            float(row["holding_minutes"])
                            for row in rows
                            if row["exit_reason"] == reason
                        ]
                    ),
                    2,
                )
                for reason in sorted({str(row["exit_reason"]) for row in rows})
            },
            "by_session": {key: _stats(value) for key, value in sorted(by_session.items())},
            "by_strategy": {key: _stats(value) for key, value in sorted(by_strategy.items())},
            "by_regime": {key: _stats(value) for key, value in sorted(by_regime.items())},
            "strategy_daily_return_correlation": correlations,
            "entry_context": context_groups,
            "transaction_cost_sensitivity": cost_sensitivity,
            "accepted_trades": len(rows),
            "rejected_decisions": rejected_decisions,
        },
        "not_measured": [
            (
                "Rejected-candidate outcomes were not stored by Phase 2, so accepted-versus-"
                "rejected outcome comparison needs a new counterfactual replay."
            ),
            (
                "Intrabar ordering is unavailable in M15 OHLC; MFE/MAE do not establish "
                "whether an excursion occurred before the recorded exit event."
            ),
            (
                "Gross expectancy and spread/slippage contributions are reconstructed estimates "
                "from configured fills, not broker execution receipts."
            ),
            (
                "Missed-move opportunity cost before next-bar fill is not identifiable when "
                "stored signal and entry timestamps coincide."
            ),
            (
                "Candidate-level strategy overlap was not persisted; daily return correlation "
                "is reported instead."
            ),
        ],
        "hypotheses": [],
        "trade_diagnostics": rows,
    }
