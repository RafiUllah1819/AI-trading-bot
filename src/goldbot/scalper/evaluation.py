from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from goldbot.phase2.backtest import StrategyExecutionBacktester
from goldbot.phase2.evaluation import _evaluate_folds
from goldbot.phase2.strategies import IndependentStrategy
from goldbot.phase5.evaluation import attach_intraday_state
from goldbot.phase5.router import ExperimentalM5Router
from goldbot.phase5.strategies import M5BreakoutRetestStrategy, M5TrendPullbackStrategy
from goldbot.research.walk_forward import purged_event_walk_forward
from goldbot.scalper.strategies import scalper_v2_strategies


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "trades",
        "win_rate",
        "expectancy_r",
        "profit_factor",
        "total_r",
        "maximum_drawdown_r",
        "trade_frequency_per_1_000_bars",
        "exposure",
        "confidence_intervals",
        "performance_by_regime",
        "performance_by_fold",
    )
    return {key: report.get(key) for key in keys}


def run_scalper_v2_study(
    table: pd.DataFrame,
    *,
    point: float,
    tick_size: float,
    stops_level_points: int,
    reward_risk: float,
    max_spread_points: int,
    slippage_points: float,
    maximum_entry_gap_atr: float,
) -> dict[str, Any]:
    """Compare new scalper versions on purged development folds only.

    The current historical snapshot has already been inspected, so this report
    deliberately cannot promote a strategy or describe its folds as untouched.
    """
    research = attach_intraday_state(table)
    if len(research) < 5_000:
        raise ValueError("at least 5,000 initialized M5 rows are required")
    horizon = 24
    event_end = research["decision_time"] + pd.Timedelta(minutes=5 * horizon)
    size = len(research)
    folds = purged_event_walk_forward(
        research["decision_time"],
        event_end,
        minimum_train=max(2_000, int(size * 0.4)),
        calibration_size=max(500, int(size * 0.1)),
        test_size=max(500, int(size * 0.1)),
        embargo_size=horizon,
    )

    def engine(items: tuple[IndependentStrategy, ...]) -> StrategyExecutionBacktester:
        return StrategyExecutionBacktester(
            ExperimentalM5Router(
                items,
                max_spread_points=max_spread_points,
                minimum_reward_risk=reward_risk,
            ),
            point=point,
            tick_size=tick_size,
            stops_level_points=stops_level_points,
            slippage_points=slippage_points,
            maximum_entry_gap_atr=maximum_entry_gap_atr,
        )

    new_items = scalper_v2_strategies(reward_risk)

    def selected_engine(
        selected: IndependentStrategy,
    ) -> Callable[[], StrategyExecutionBacktester]:
        def factory() -> StrategyExecutionBacktester:
            return engine((selected,))

        return factory

    individual = {
        strategy.strategy_id: _evaluate_folds(research, folds, selected_engine(strategy))
        for strategy in new_items
    }
    combined = _evaluate_folds(research, folds, lambda: engine(new_items))

    legacy_items: tuple[IndependentStrategy, ...] = (
        M5TrendPullbackStrategy(reward_risk),
        M5BreakoutRetestStrategy(reward_risk),
    )
    legacy = {
        strategy.strategy_id: _summary(_evaluate_folds(research, folds, selected_engine(strategy)))
        for strategy in legacy_items
    }

    sensitivity: dict[str, dict[str, Any]] = {}
    for ratio in (1.25, 1.5, 2.0):
        items = scalper_v2_strategies(ratio)

        def ratio_engine(
            selected: tuple[IndependentStrategy, ...] = items,
            selected_ratio: float = ratio,
        ) -> StrategyExecutionBacktester:
            return StrategyExecutionBacktester(
                ExperimentalM5Router(
                    selected,
                    max_spread_points=max_spread_points,
                    minimum_reward_risk=selected_ratio,
                ),
                point=point,
                tick_size=tick_size,
                stops_level_points=stops_level_points,
                slippage_points=slippage_points,
                maximum_entry_gap_atr=maximum_entry_gap_atr,
            )

        sensitivity[f"{ratio:.2f}R"] = _summary(_evaluate_folds(research, folds, ratio_engine))

    expectancy_interval = combined.get("confidence_intervals", {}).get("expectancy_r", {})
    lower = expectancy_interval.get("lower_95")
    evidence_blockers = [
        "the snapshot was previously inspected and is development evidence only",
        "native M1 history is absent, so optional M1 confirmation is not evaluated",
    ]
    if int(combined.get("trades", 0)) < 100:
        evidence_blockers.append("fewer than 100 combined out-of-sample fold trades")
    if lower is None or float(lower) <= 0:
        evidence_blockers.append("combined expectancy lower 95% confidence bound is not positive")

    return {
        "schema_version": 1,
        "study": "scalper_m5_v2",
        "status": "INCONCLUSIVE",
        "promoted": False,
        "development_only": True,
        "execution_enabled": False,
        "cost_assumptions": {
            "point": point,
            "tick_size": tick_size,
            "stops_level_points": stops_level_points,
            "slippage_points_per_fill": slippage_points,
            "maximum_entry_gap_atr": maximum_entry_gap_atr,
            "max_spread_points": max_spread_points,
        },
        "individual_strategies": individual,
        "combined_router": combined,
        "legacy_same_fold_comparison": legacy,
        "reward_risk_sensitivity": sensitivity,
        "evidence_blockers": evidence_blockers,
        "methodology": (
            "Purged rolling walk-forward test folds with event-end overlap removal, "
            "embargo, next-bar bid/ask entry, spread, slippage, adverse gaps and time exits."
        ),
    }
