from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from goldbot.backtest.corrected_engine import CorrectedRuleBacktester
from goldbot.backtest.engine import RuleBacktester
from goldbot.phase2.backtest import (
    Phase2BacktestReport,
    Phase2Trade,
    StrategyExecutionBacktester,
)
from goldbot.phase2.router import StrategyRouter
from goldbot.phase2.strategies import IndependentStrategy, default_strategies
from goldbot.research.evaluation import moving_block_bootstrap_intervals
from goldbot.research.walk_forward import WalkForwardFold, expanding_walk_forward


@dataclass(frozen=True)
class Phase2EvaluationReport:
    schema_version: int
    research_rows: int
    development_rows: int
    final_evaluation_rows: int
    assumptions: dict[str, Any]
    individual_strategies: dict[str, dict[str, Any]]
    combined_router: dict[str, Any]
    frozen_comparisons: dict[str, dict[str, Any]]
    parameter_sensitivity: dict[str, dict[str, Any]]
    promoted: bool
    blockers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _metrics(values: np.ndarray) -> dict[str, float | int | None]:
    wins = int((values > 0).sum()) if len(values) else 0
    losses = int((values < 0).sum()) if len(values) else 0
    gains = float(values[values > 0].sum()) if wins else 0.0
    losses_total = abs(float(values[values < 0].sum())) if losses else 0.0
    equity = np.concatenate(([0.0], values.cumsum())) if len(values) else np.array([0.0])
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": len(values),
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / len(values), 5) if len(values) else 0.0,
        "expectancy_r": round(float(values.mean()), 5) if len(values) else 0.0,
        "profit_factor": round(gains / losses_total, 5) if losses_total else None,
        "total_r": round(float(values.sum()), 5),
        "maximum_drawdown_r": round(float(drawdown.max()), 5),
    }


def _phase2_values(trades: tuple[Phase2Trade, ...]) -> np.ndarray:
    return np.asarray([trade.execution.result_r for trade in trades], dtype=float)


def _summarize_reports(
    reports: list[Phase2BacktestReport],
    tables: list[pd.DataFrame],
) -> dict[str, Any]:
    trades = tuple(trade for report in reports for trade in report.trades_detail)
    values = _phase2_values(trades)
    metrics = _metrics(values)
    total_bars = sum(len(table) for table in tables)
    exposed_seconds = sum(
        max(
            pd.Timedelta(minutes=15),
            pd.Timestamp(trade.execution.exit_time) - pd.Timestamp(trade.execution.entry_time),
        ).total_seconds()
        for trade in trades
    )
    available_seconds = total_bars * pd.Timedelta(minutes=15).total_seconds()
    by_strategy: dict[str, dict[str, float | int | None]] = {}
    by_regime: dict[str, dict[str, float | int | None]] = {}
    for strategy in sorted({trade.strategy_id for trade in trades}):
        subset = np.asarray(
            [trade.execution.result_r for trade in trades if trade.strategy_id == strategy],
            dtype=float,
        )
        by_strategy[strategy] = _metrics(subset)
    for regime in sorted({trade.regime.value for trade in trades}):
        subset = np.asarray(
            [trade.execution.result_r for trade in trades if trade.regime.value == regime],
            dtype=float,
        )
        by_regime[regime] = _metrics(subset)
    return {
        **metrics,
        "trade_frequency_per_1_000_bars": (
            round(len(values) / total_bars * 1_000, 5) if total_bars else 0.0
        ),
        "exposure": round(exposed_seconds / available_seconds, 5) if available_seconds else 0.0,
        "confidence_intervals": moving_block_bootstrap_intervals(values),
        "performance_by_strategy": by_strategy,
        "performance_by_regime": by_regime,
        "rejected_decisions": sum(report.rejected_decisions for report in reports),
        "trade_diagnostics": [trade.to_dict() for trade in trades],
    }


def _evaluate_folds(
    table: pd.DataFrame,
    folds: list[WalkForwardFold],
    engine_factory: Callable[[], StrategyExecutionBacktester],
) -> dict[str, Any]:
    reports: list[Phase2BacktestReport] = []
    tables: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []
    for fold_index, fold in enumerate(folds):
        test = table.iloc[fold.test].reset_index(drop=True)
        report = engine_factory().run(test)
        reports.append(report)
        tables.append(test)
        fold_metrics.append(
            {
                "fold": fold_index,
                "test_start_row": int(fold.test[0]),
                "test_end_row": int(fold.test[-1]),
                **_metrics(_phase2_values(report.trades_detail)),
            }
        )
    result = _summarize_reports(reports, tables)
    result["performance_by_fold"] = fold_metrics
    return result


def _baseline_comparison(
    table: pd.DataFrame,
    *,
    point: float,
    tick_size: float,
    stops_level_points: int,
    reward_risk: float,
    max_spread_points: int,
    slippage_points: float,
    maximum_entry_gap_atr: float,
) -> dict[str, dict[str, Any]]:
    baseline = RuleBacktester(
        point=point,
        reward_risk=reward_risk,
        max_spread_points=max_spread_points,
    ).run(table)
    baseline_values = np.asarray(
        [
            trade.result_r - (2 * slippage_points * point / abs(trade.entry - trade.stop))
            for trade in baseline.trades_detail
        ],
        dtype=float,
    )
    corrected = CorrectedRuleBacktester(
        point=point,
        tick_size=tick_size,
        stops_level_points=stops_level_points,
        slippage_points=slippage_points,
        maximum_entry_gap_atr=maximum_entry_gap_atr,
        reward_risk=reward_risk,
        max_spread_points=max_spread_points,
    ).run(table)
    corrected_values = np.asarray(
        [trade.result_r for trade in corrected.trades_detail], dtype=float
    )
    return {
        "frozen_baseline_logic": {
            **_metrics(baseline_values),
            "confidence_intervals": moving_block_bootstrap_intervals(baseline_values),
        },
        "corrected_v2": {
            **_metrics(corrected_values),
            "confidence_intervals": moving_block_bootstrap_intervals(corrected_values),
        },
    }


def run_phase2_evaluation(
    table: pd.DataFrame,
    *,
    point: float,
    tick_size: float,
    stops_level_points: int,
    reward_risk: float,
    max_spread_points: int,
    slippage_points: float,
    maximum_entry_gap_atr: float,
) -> Phase2EvaluationReport:
    final_start = int(len(table) * 0.80)
    development = table.iloc[:final_start].reset_index(drop=True)
    final = table.iloc[min(len(table), final_start + 24) :].reset_index(drop=True)
    folds = expanding_walk_forward(
        size=len(development),
        minimum_train=max(2_000, int(len(development) * 0.45)),
        calibration_size=max(500, int(len(development) * 0.10)),
        test_size=max(500, int(len(development) * 0.10)),
        gap=24,
        label_horizon=24,
    )

    def engine(strategies: tuple[IndependentStrategy, ...]) -> StrategyExecutionBacktester:
        return StrategyExecutionBacktester(
            StrategyRouter(
                strategies,
                max_spread_points=max_spread_points,
                minimum_reward_risk=reward_risk,
            ),
            point=point,
            tick_size=tick_size,
            stops_level_points=stops_level_points,
            slippage_points=slippage_points,
            maximum_entry_gap_atr=maximum_entry_gap_atr,
        )

    individual: dict[str, dict[str, Any]] = {}
    for strategy in default_strategies(reward_risk):

        def individual_factory(
            selected: IndependentStrategy = strategy,
        ) -> StrategyExecutionBacktester:
            return engine((selected,))

        development_result = _evaluate_folds(development, folds, individual_factory)
        final_report = engine((strategy,)).run(final)
        individual[strategy.strategy_id] = {
            "development_walk_forward": development_result,
            "final_untouched": _summarize_reports([final_report], [final]),
        }

    all_strategies = default_strategies(reward_risk)
    combined_development = _evaluate_folds(development, folds, lambda: engine(all_strategies))
    combined_final_report = engine(all_strategies).run(final)
    combined = {
        "development_walk_forward": combined_development,
        "final_untouched": _summarize_reports([combined_final_report], [final]),
    }

    sensitivity: dict[str, dict[str, Any]] = {}
    for ratio in (1.25, 1.5, 2.0):
        strategies = default_strategies(ratio)

        def sensitivity_factory(
            selected: tuple[IndependentStrategy, ...] = strategies,
            selected_ratio: float = ratio,
        ) -> StrategyExecutionBacktester:
            return StrategyExecutionBacktester(
                StrategyRouter(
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

        sensitivity[f"reward_risk_{ratio:.2f}"] = _evaluate_folds(
            development,
            folds,
            sensitivity_factory,
        )

    comparisons = _baseline_comparison(
        final,
        point=point,
        tick_size=tick_size,
        stops_level_points=stops_level_points,
        reward_risk=reward_risk,
        max_spread_points=max_spread_points,
        slippage_points=slippage_points,
        maximum_entry_gap_atr=maximum_entry_gap_atr,
    )
    final_metrics = combined["final_untouched"]
    blockers = ["Phase 2 features are experimental and cannot be promoted automatically"]
    if int(final_metrics["trades"]) < 30:
        blockers.append("combined final evaluation has fewer than 30 trades")
    if float(final_metrics["expectancy_r"]) <= 0:
        blockers.append("combined final expectancy is not positive")
    if (final_metrics["profit_factor"] or 0.0) <= 1.05:
        blockers.append("combined final profit factor is not above 1.05")
    return Phase2EvaluationReport(
        schema_version=1,
        research_rows=len(table),
        development_rows=len(development),
        final_evaluation_rows=len(final),
        assumptions={
            "reward_risk": reward_risk,
            "maximum_spread_points": max_spread_points,
            "slippage_points_per_fill": slippage_points,
            "maximum_entry_gap_atr": maximum_entry_gap_atr,
            "development_fraction": 0.80,
            "final_gap_bars": 24,
            "final_period_used_for_selection": False,
        },
        individual_strategies=individual,
        combined_router=combined,
        frozen_comparisons=comparisons,
        parameter_sensitivity=sensitivity,
        promoted=False,
        blockers=tuple(blockers),
    )
