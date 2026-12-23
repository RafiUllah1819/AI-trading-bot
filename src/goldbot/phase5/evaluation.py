from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from goldbot.phase2.backtest import StrategyExecutionBacktester
from goldbot.phase2.domain import MarketRegime
from goldbot.phase2.evaluation import _evaluate_folds
from goldbot.phase2.strategies import IndependentStrategy
from goldbot.phase3.diagnostics import _session
from goldbot.phase5.router import ExperimentalM5Router
from goldbot.phase5.strategies import experimental_m5_strategies
from goldbot.research.evaluation import moving_block_bootstrap_intervals
from goldbot.research.walk_forward import purged_event_walk_forward


def audit_shadow_journal(path: Path) -> dict[str, Any]:
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = [
            dict(row)
            for row in connection.execute("SELECT * FROM shadow_candidates ORDER BY signal_time")
        ]
    if not rows:
        return {"records": 0, "limitation": "shadow journal is empty"}
    days: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    gates: Counter[str] = Counter()
    sessions: Counter[str] = Counter()
    regimes: Counter[str] = Counter()
    strategies: Counter[str] = Counter()
    timestamps: Counter[str] = Counter()
    directions: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        timestamp = pd.Timestamp(row["signal_time"])
        days[timestamp.date().isoformat()] += 1
        statuses[str(row["status"])] += 1
        sessions[_session(timestamp)] += 1
        regimes[str(row.get("market_regime") or "UNRECORDED")] += 1
        strategies[str(row.get("strategy_name") or "existing_rule_baseline")] += 1
        timestamps[str(row["signal_time"])] += 1
        directions[str(row["signal_time"])].add(str(row["direction"]))
        for reason in json.loads(row.get("rejection_reasons_json") or "[]"):
            gates[str(reason)] += 1
    completed = [float(row["result_r"]) for row in rows if row.get("result_r") is not None]
    return {
        "records": len(rows),
        "date_range": [rows[0]["signal_time"], rows[-1]["signal_time"]],
        "candidates_by_day": dict(days),
        "status": dict(statuses),
        "rejection_counts_by_gate": dict(gates),
        "by_timeframe": {"M15_EXISTING": len(rows)},
        "by_strategy": dict(strategies),
        "by_session": dict(sessions),
        "by_regime": dict(regimes),
        "duplicate_timestamps": sum(value > 1 for value in timestamps.values()),
        "conflicting_timestamps": sum(len(value) > 1 for value in directions.values()),
        "completed_outcomes": _simple_metrics(completed),
        "limitation": (
            "The existing journal records accepted baseline candidates only; it has no "
            "rejected Phase 2 decision records, so rejected-journal outcomes are not measurable."
        ),
    }


LONDON = ZoneInfo("Europe/London")
NEW_YORK = ZoneInfo("America/New_York")


def local_open_starts(raw_day: pd.Timestamp) -> list[pd.Timestamp]:
    """UTC instants of the London 08:00 and New York 09:30 opens on a calendar day.

    These follow daylight saving: London opens at 08:00 UTC in winter and 07:00 UTC in
    summer, New York at 14:30 UTC in winter and 13:30 UTC in summer.
    """
    day = pd.Timestamp(raw_day).date()
    return [
        pd.Timestamp(datetime(day.year, day.month, day.day, hour, minute, tzinfo=zone)).tz_convert(
            "UTC"
        )
        for zone, hour, minute in ((LONDON, 8, 0), (NEW_YORK, 9, 30))
    ]


def attach_intraday_state(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy().sort_values("decision_time").reset_index(drop=True)
    times = pd.to_datetime(result["decision_time"], utc=True)
    result["session"] = times.map(_session)
    result["opening_range_high"] = np.nan
    result["opening_range_low"] = np.nan
    result["opening_range_active"] = False
    # Same rule, but anchored to the real London/New York opens (daylight-saving aware).
    result["opening_range_local_high"] = np.nan
    result["opening_range_local_low"] = np.nan
    result["opening_range_local_active"] = False
    for raw_day in times.dt.floor("D").drop_duplicates():
        fixed = [pd.Timestamp(raw_day) + pd.Timedelta(hours=hour) for hour in (7, 13)]
        for prefix, starts in (
            ("opening_range", fixed),
            ("opening_range_local", local_open_starts(raw_day)),
        ):
            for start in starts:
                end = start + pd.Timedelta(minutes=30)
                active_end = start + pd.Timedelta(hours=2, minutes=30)
                # decision_time is the close. The first tradable bar closes after the range.
                opening = result.loc[(times > start) & (times <= end)]
                expected = pd.date_range(start, end, freq="5min", inclusive="right")
                if list(times.loc[opening.index]) != list(expected):
                    continue
                active = (times > end) & (times <= active_end)
                result.loc[active, f"{prefix}_high"] = float(opening["high"].max())
                result.loc[active, f"{prefix}_low"] = float(opening["low"].min())
                result.loc[active, f"{prefix}_active"] = True
    direction = np.zeros(len(result), dtype=int)
    retest_level = np.full(len(result), np.nan, dtype=float)
    retest_breakout_time: list[str | None] = [None] * len(result)
    bull_level: tuple[float, int, str] | None = None
    bear_level: tuple[float, int, str] | None = None
    for index in range(len(result)):
        row = result.iloc[index]
        close, low, high = float(row["close"]), float(row["low"]), float(row["high"])
        resistance = float(row["m15_prior_resistance_20"])
        support = float(row["m15_prior_support_20"])
        if (
            bull_level
            and index > bull_level[1]
            and index - bull_level[1] <= 6
            and low <= bull_level[0] < close
        ):
            direction[index] = 1
            retest_level[index] = bull_level[0]
            retest_breakout_time[index] = bull_level[2]
            bull_level = None
        elif (
            bear_level
            and index > bear_level[1]
            and index - bear_level[1] <= 6
            and high >= bear_level[0] > close
        ):
            direction[index] = -1
            retest_level[index] = bear_level[0]
            retest_breakout_time[index] = bear_level[2]
            bear_level = None
        if close > resistance:
            bull_level = (resistance, index, pd.Timestamp(row["decision_time"]).isoformat())
        if close < support:
            bear_level = (support, index, pd.Timestamp(row["decision_time"]).isoformat())
        if bull_level and index - bull_level[1] > 6:
            bull_level = None
        if bear_level and index - bear_level[1] > 6:
            bear_level = None
    result["retest_direction"] = direction
    result["retest_reference_price"] = retest_level
    result["retest_breakout_time"] = pd.Series(retest_breakout_time, dtype="string")
    return result


def _simple_metrics(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    gains = float(array[array > 0].sum()) if len(array) else 0.0
    losses = abs(float(array[array < 0].sum())) if len(array) else 0.0
    return {
        "trades": len(array),
        "expectancy_r": round(float(array.mean()), 5) if len(array) else None,
        "profit_factor": round(gains / losses, 5) if losses else None,
        "confidence_intervals": moving_block_bootstrap_intervals(array),
    }


def _enrich_execution_diagnostics(
    report: dict[str, Any],
    table: pd.DataFrame,
    *,
    point: float,
    slippage_points: float,
) -> None:
    indexed = table.set_index(pd.to_datetime(table["decision_time"], utc=True))
    by_session: dict[str, list[float]] = defaultdict(list)
    spread_cost_r = 0.0
    slippage_cost_r = 0.0
    for trade in report.get("trade_diagnostics", []):
        execution = trade["execution"]
        entry = float(execution["entry"])
        stop = float(execution["stop"])
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        signal_time = pd.Timestamp(execution["signal_time"])
        row = indexed.loc[signal_time]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        spread_cost_r += float(row["spread"]) * point / risk
        exit_slippage_fills = 0 if execution["reason"] == "TARGET" else 1
        slippage_cost_r += (1 + exit_slippage_fills) * slippage_points * point / risk
        session = _session(pd.Timestamp(execution["entry_time"]))
        by_session[session].append(float(execution["result_r"]))
    report["performance_by_session"] = {
        session: _simple_metrics(values) for session, values in sorted(by_session.items())
    }
    report["trading_cost_attribution_r_estimate"] = {
        "spread": round(spread_cost_r, 5),
        "slippage": round(slippage_cost_r, 5),
        "total": round(spread_cost_r + slippage_cost_r, 5),
    }


def candidate_frequency_audit(
    table: pd.DataFrame, executor: StrategyExecutionBacktester, router: ExperimentalM5Router
) -> dict[str, Any]:
    gates: Counter[str] = Counter()
    accepted_by_strategy: Counter[str] = Counter()
    rejected_by_strategy: Counter[str] = Counter()
    by_session: Counter[str] = Counter()
    by_regime: Counter[str] = Counter()
    accepted_at: dict[str, list[str]] = defaultdict(list)
    directions_at: dict[str, set[str]] = defaultdict(set)
    accepted_results: list[float] = []
    rejected_results: list[float] = []
    accepted = rejected = evaluable_rejected = 0
    for index in range(len(table) - 1):
        row = table.iloc[index]
        regime = MarketRegime(str(row["market_regime"]))
        routed = router.route(row, regime, ())
        for candidate in routed.candidates:
            if candidate.accepted:
                accepted += 1
                accepted_by_strategy[candidate.strategy_id] += 1
                by_session[str(row["session"])] += 1
                by_regime[regime.value] += 1
                key = pd.Timestamp(row["decision_time"]).isoformat()
                accepted_at[key].append(candidate.strategy_id)
                if candidate.direction:
                    directions_at[key].add(candidate.direction.value)
                trade, _ = executor.simulate_candidate(table, index, candidate)
                if trade is not None:
                    accepted_results.append(trade.result_r)
            else:
                rejected += 1
                rejected_by_strategy[candidate.strategy_id] += 1
                for reason in candidate.rejection_reasons:
                    gates[reason] += 1
                if (
                    candidate.direction is not None
                    and candidate.entry is not None
                    and candidate.stop is not None
                    and candidate.target is not None
                ):
                    trade, _ = executor.simulate_candidate(table, index, candidate)
                    if trade is not None:
                        rejected_results.append(trade.result_r)
                        evaluable_rejected += 1
    days = max(
        1.0,
        (
            pd.Timestamp(table.iloc[-1]["decision_time"])
            - pd.Timestamp(table.iloc[0]["decision_time"])
        ).total_seconds()
        / 86400,
    )
    return {
        "rows": len(table),
        "calendar_days": round(days, 2),
        "accepted_candidates": accepted,
        "rejected_candidates": rejected,
        "accepted_per_day": round(accepted / days, 3),
        "all_evaluations_per_day": round((accepted + rejected) / days, 3),
        "accepted_by_strategy": dict(accepted_by_strategy),
        "rejected_by_strategy": dict(rejected_by_strategy),
        "rejection_counts_by_gate": dict(gates.most_common()),
        "accepted_by_session": dict(by_session),
        "accepted_by_regime": dict(by_regime),
        "duplicate_candidate_timestamps": sum(len(v) > 1 for v in accepted_at.values()),
        "conflicting_candidate_timestamps": sum(len(v) > 1 for v in directions_at.values()),
        "accepted_counterfactual_outcomes": _simple_metrics(accepted_results),
        "rejected_counterfactual_outcomes": {
            **_simple_metrics(rejected_results),
            "evaluable_rejected": evaluable_rejected,
            "warning": "Only rejected rows with a complete direction/stop/target are measurable.",
        },
    }


def run_intraday_opportunity_study(
    table: pd.DataFrame,
    *,
    selection_end: pd.Timestamp,
    new_data_start: pd.Timestamp,
    point: float,
    tick_size: float,
    stops_level_points: int,
    reward_risk: float,
    max_spread_points: int,
    slippage_points: float,
    maximum_entry_gap_atr: float,
) -> dict[str, Any]:
    full_table = attach_intraday_state(table)
    table = full_table[full_table["decision_time"] < selection_end].reset_index(drop=True)
    horizon = 72
    events = table["decision_time"] + pd.Timedelta(hours=6)
    size = len(table)
    folds = purged_event_walk_forward(
        table["decision_time"],
        events,
        minimum_train=max(2000, int(size * 0.4)),
        calibration_size=max(500, int(size * 0.1)),
        test_size=max(500, int(size * 0.1)),
        embargo_size=horizon,
    )
    strategies = experimental_m5_strategies(reward_risk)

    def engine(items: tuple[IndependentStrategy, ...]) -> StrategyExecutionBacktester:
        return StrategyExecutionBacktester(
            ExperimentalM5Router(
                items, max_spread_points=max_spread_points, minimum_reward_risk=reward_risk
            ),
            point=point,
            tick_size=tick_size,
            stops_level_points=stops_level_points,
            slippage_points=slippage_points,
            maximum_entry_gap_atr=maximum_entry_gap_atr,
        )

    individual: dict[str, dict[str, Any]] = {}
    for strategy in strategies:

        def strategy_engine(
            selected: IndependentStrategy = strategy,
        ) -> StrategyExecutionBacktester:
            return engine((selected,))

        individual[strategy.strategy_id] = _evaluate_folds(table, folds, strategy_engine)
        _enrich_execution_diagnostics(
            individual[strategy.strategy_id],
            table,
            point=point,
            slippage_points=slippage_points,
        )
    combined_router = ExperimentalM5Router(
        strategies, max_spread_points=max_spread_points, minimum_reward_risk=reward_risk
    )
    combined = _evaluate_folds(table, folds, lambda: engine(strategies))
    _enrich_execution_diagnostics(
        combined,
        table,
        point=point,
        slippage_points=slippage_points,
    )
    audit = candidate_frequency_audit(table, engine(strategies), combined_router)
    new_table = full_table[full_table["decision_time"] > new_data_start].reset_index(drop=True)

    def new_summary(items: tuple[Any, ...]) -> dict[str, Any]:
        report = engine(items).run(new_table)
        values = [trade.execution.result_r for trade in report.trades_detail]
        days = (
            max(
                1.0,
                (
                    pd.Timestamp(new_table.iloc[-1]["decision_time"])
                    - pd.Timestamp(new_table.iloc[0]["decision_time"])
                ).total_seconds()
                / 86400,
            )
            if len(new_table)
            else 1.0
        )
        return {
            **_simple_metrics(values),
            "total_r": round(sum(values), 5),
            "maximum_drawdown_r": report.maximum_drawdown_r,
            "opportunities_per_day": round(len(values) / days, 3),
            "rows": len(new_table),
        }

    new_results = {strategy.strategy_id: new_summary((strategy,)) for strategy in strategies}
    new_results["combined_router"] = new_summary(strategies)
    unsupported = [
        name
        for name, value in individual.items()
        if value["trades"] < 30
        or (value["confidence_intervals"].get("expectancy_r", {}).get("lower_95") or -1) <= 0
    ]
    return {
        "schema_version": 1,
        "status": "INCONCLUSIVE",
        "recommendation": None,
        "selection_period": {"end_exclusive": selection_end.isoformat()},
        "genuinely_new_period": {
            "start_exclusive": new_data_start.isoformat(),
            "warning": "Short monitoring sample; never used for tuning.",
        },
        "candidate_frequency_audit": audit,
        "individual_strategies": individual,
        "combined_router": combined,
        "genuinely_new_results": new_results,
        "statistical_note": (
            "No strategy is eligible for recommendation unless expectancy lower 95% bound "
            "is positive on development walk-forward and corroborated on genuinely new "
            "chronological data."
        ),
        "unsupported_strategies": unsupported,
        "orders_available": False,
        "feature_flags_default": "disabled",
    }
