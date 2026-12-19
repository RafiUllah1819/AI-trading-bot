from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from goldbot.backtest.advanced_strategy import AdvancedRegimeBacktester
from goldbot.backtest.corrected_engine import CorrectedRuleBacktester
from goldbot.backtest.engine import BacktestTrade, RuleBacktester
from goldbot.labels.triple_barrier import execution_aligned_triple_barrier_labels
from goldbot.research.walk_forward import (
    WalkForwardFold,
    expanding_walk_forward,
    purged_event_walk_forward,
)


@dataclass(frozen=True)
class EvaluationAssumptions:
    reward_risk: float
    stop_atr: float
    horizon_bars: int
    maximum_spread_points: int
    slippage_points_per_fill: float
    entry_timeframe: str
    ambiguous_bar_policy: str


@dataclass(frozen=True)
class StrategyEvaluation:
    name: str
    trades: int
    wins: int
    losses: int
    win_rate: float
    expectancy_r: float
    profit_factor: float | None
    total_r: float
    maximum_drawdown_r: float
    trade_sharpe: float | None
    exposure: float
    trades_per_1_000_bars: float
    confidence_intervals: dict[str, dict[str, float | None]]
    performance_by_fold: tuple[dict[str, Any], ...]
    performance_by_timeframe: dict[str, dict[str, float | int | None]]
    trade_diagnostics: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class Phase1EvaluationReport:
    schema_version: int
    research_rows: int
    evaluation_rows: int
    folds: int
    assumptions: EvaluationAssumptions
    baseline: StrategyEvaluation
    challenger: StrategyEvaluation
    promotion_allowed: bool
    promotion_blockers: tuple[str, ...]
    methodology: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _metrics(values: np.ndarray) -> dict[str, float | int | None]:
    wins = int((values > 0).sum()) if len(values) else 0
    losses = int((values < 0).sum()) if len(values) else 0
    gains = float(values[values > 0].sum()) if wins else 0.0
    losses_total = abs(float(values[values < 0].sum())) if losses else 0.0
    equity = np.concatenate(([0.0], values.cumsum())) if len(values) else np.array([0.0])
    drawdown = np.maximum.accumulate(equity) - equity
    standard_deviation = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {
        "trades": len(values),
        "wins": wins,
        "losses": losses,
        "win_rate": float(wins / len(values)) if len(values) else 0.0,
        "expectancy_r": float(values.mean()) if len(values) else 0.0,
        "profit_factor": gains / losses_total if losses_total else None,
        "total_r": float(values.sum()) if len(values) else 0.0,
        "maximum_drawdown_r": float(drawdown.max()),
        "trade_sharpe": (
            float(values.mean() / standard_deviation * np.sqrt(len(values)))
            if standard_deviation > 0
            else None
        ),
    }


def moving_block_bootstrap_intervals(
    values: np.ndarray,
    *,
    samples: int = 2_000,
    block_length: int | None = None,
    random_state: int = 42,
) -> dict[str, dict[str, float | None]]:
    """Bootstrap consecutive trade blocks to retain short-range serial dependence."""
    if len(values) < 2:
        return {}
    block = block_length or max(2, int(round(np.sqrt(len(values)))))
    block = min(block, len(values))
    generator = np.random.default_rng(random_state)
    sampled: dict[str, list[float]] = {
        "expectancy_r": [],
        "profit_factor": [],
        "win_rate": [],
        "maximum_drawdown_r": [],
    }
    for _ in range(samples):
        indices: list[int] = []
        while len(indices) < len(values):
            start = int(generator.integers(0, len(values)))
            indices.extend((start + offset) % len(values) for offset in range(block))
        metrics = _metrics(values[np.asarray(indices[: len(values)], dtype=int)])
        for name in sampled:
            value = metrics[name]
            if value is not None and np.isfinite(float(value)):
                sampled[name].append(float(value))
    intervals: dict[str, dict[str, float | None]] = {}
    for name, observations in sampled.items():
        intervals[name] = {
            "lower_95": (
                round(float(np.quantile(observations, 0.025)), 5) if observations else None
            ),
            "upper_95": (
                round(float(np.quantile(observations, 0.975)), 5) if observations else None
            ),
        }
    return intervals


def _adjust_trade_for_slippage(
    trade: BacktestTrade,
    *,
    point: float,
    slippage_points: float,
) -> tuple[float, float]:
    risk = abs(trade.entry - trade.stop)
    if risk <= 0:
        raise ValueError("trade risk must be positive")
    round_trip_cost_r = 2.0 * slippage_points * point / risk
    return trade.result_r - round_trip_cost_r, round_trip_cost_r


def _evaluate(
    name: str,
    table: pd.DataFrame,
    folds: list[WalkForwardFold],
    engine_factory: Callable[[], RuleBacktester],
    *,
    point: float,
    slippage_points: float,
) -> StrategyEvaluation:
    trade_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    evaluation_bars = 0
    exposed_seconds = 0.0
    available_seconds = 0.0
    for fold_index, fold in enumerate(folds):
        test = table.iloc[fold.test].reset_index(drop=True)
        evaluation_bars += len(test)
        report = engine_factory().run(test)
        fold_values: list[float] = []
        if len(test):
            start = pd.Timestamp(test.iloc[0]["decision_time"])
            end = pd.Timestamp(test.iloc[-1]["decision_time"]) + pd.Timedelta(minutes=15)
            available_seconds += max(0.0, (end - start).total_seconds())
        for trade in report.trades_detail:
            adjusted, slippage_r = _adjust_trade_for_slippage(
                trade,
                point=point,
                slippage_points=slippage_points,
            )
            entry_time = pd.Timestamp(trade.entry_time)
            exit_time = pd.Timestamp(trade.exit_time)
            duration = max(pd.Timedelta(minutes=15), exit_time - entry_time)
            exposed_seconds += duration.total_seconds()
            fold_values.append(adjusted)
            trade_rows.append(
                {
                    "fold": fold_index,
                    "strategy": name,
                    "entry_timeframe": "M15",
                    "direction": trade.direction.value,
                    "signal_time": trade.signal_time,
                    "entry_time": trade.entry_time,
                    "exit_time": trade.exit_time,
                    "entry": trade.entry,
                    "stop": trade.stop,
                    "target": trade.target,
                    "exit_price": trade.exit_price,
                    "reason": trade.reason,
                    "raw_result_r": trade.result_r,
                    "slippage_cost_r": round(slippage_r, 6),
                    "adjusted_result_r": round(adjusted, 6),
                }
            )
        fold_metrics = _metrics(np.asarray(fold_values, dtype=float))
        fold_metrics["fold"] = fold_index
        fold_metrics["test_start_row"] = int(fold.test[0])
        fold_metrics["test_end_row"] = int(fold.test[-1])
        fold_rows.append(fold_metrics)

    values = np.asarray([float(row["adjusted_result_r"]) for row in trade_rows], dtype=float)
    metrics = _metrics(values)
    exposure = exposed_seconds / available_seconds if available_seconds else 0.0
    timeframe_metrics = {
        "M15": {
            key: round(float(value), 5) if isinstance(value, float) else value
            for key, value in metrics.items()
        }
    }
    return StrategyEvaluation(
        name=name,
        trades=cast(int, metrics["trades"]),
        wins=cast(int, metrics["wins"]),
        losses=cast(int, metrics["losses"]),
        win_rate=round(cast(float, metrics["win_rate"]), 5),
        expectancy_r=round(cast(float, metrics["expectancy_r"]), 5),
        profit_factor=(
            round(float(metrics["profit_factor"]), 5)
            if metrics["profit_factor"] is not None
            else None
        ),
        total_r=round(cast(float, metrics["total_r"]), 5),
        maximum_drawdown_r=round(cast(float, metrics["maximum_drawdown_r"]), 5),
        trade_sharpe=(
            round(float(metrics["trade_sharpe"]), 5)
            if metrics["trade_sharpe"] is not None
            else None
        ),
        exposure=round(exposure, 5),
        trades_per_1_000_bars=(
            round(len(values) / evaluation_bars * 1_000, 5) if evaluation_bars else 0.0
        ),
        confidence_intervals=moving_block_bootstrap_intervals(values),
        performance_by_fold=tuple(fold_rows),
        performance_by_timeframe=timeframe_metrics,
        trade_diagnostics=tuple(trade_rows),
    )


def run_phase1_evaluation(
    table: pd.DataFrame,
    *,
    point: float,
    reward_risk: float,
    maximum_spread_points: int,
    slippage_points: float,
) -> Phase1EvaluationReport:
    size = len(table)
    folds = expanding_walk_forward(
        size=size,
        minimum_train=max(2_000, int(size * 0.40)),
        calibration_size=max(500, int(size * 0.10)),
        test_size=max(500, int(size * 0.10)),
        gap=24,
        label_horizon=24,
    )
    baseline = _evaluate(
        "frozen_baseline",
        table,
        folds,
        lambda: RuleBacktester(
            point=point,
            reward_risk=reward_risk,
            stop_atr=1.25,
            horizon=24,
            max_spread_points=maximum_spread_points,
        ),
        point=point,
        slippage_points=slippage_points,
    )
    challenger = _evaluate(
        "advanced_challenger",
        table,
        folds,
        lambda: AdvancedRegimeBacktester(
            point=point,
            reward_risk=reward_risk,
            stop_atr=1.25,
            horizon=24,
            max_spread_points=maximum_spread_points,
        ),
        point=point,
        slippage_points=slippage_points,
    )
    return Phase1EvaluationReport(
        schema_version=1,
        research_rows=size,
        evaluation_rows=sum(len(fold.test) for fold in folds),
        folds=len(folds),
        assumptions=EvaluationAssumptions(
            reward_risk=reward_risk,
            stop_atr=1.25,
            horizon_bars=24,
            maximum_spread_points=maximum_spread_points,
            slippage_points_per_fill=slippage_points,
            entry_timeframe="M15",
            ambiguous_bar_policy="STOP_FIRST",
        ),
        baseline=baseline,
        challenger=challenger,
        promotion_allowed=False,
        promotion_blockers=(
            "Phase 1 evaluation cannot promote strategies or models",
            "existing challenger final evaluation contained only 11 trades",
        ),
        methodology=(
            "Both frozen strategies are evaluated on identical rolling chronological test "
            "folds. A 24-bar purge/embargo equals the forward trade horizon. Spread is read "
            "from each bar; identical configured slippage is deducted per entry and exit. "
            "Moving-block bootstrap intervals preserve local trade-result dependence."
        ),
    )


def run_corrected_strategy_evaluation(
    table: pd.DataFrame,
    *,
    point: float,
    tick_size: float,
    stops_level_points: int,
    reward_risk: float,
    maximum_spread_points: int,
    slippage_points: float,
    maximum_entry_gap_atr: float,
    event_time_purging: bool = False,
) -> Phase1EvaluationReport:
    """Compare the immutable baseline with versioned point-in-time corrections."""
    size = len(table)
    minimum_train = max(2_000, int(size * 0.40))
    calibration_size = max(500, int(size * 0.10))
    test_size = max(500, int(size * 0.10))
    if event_time_purging:
        outcomes = execution_aligned_triple_barrier_labels(
            table,
            point=point,
            horizon=24,
            reward_risk=reward_risk,
            stop_atr=1.25,
            slippage_points=slippage_points,
        )
        folds = purged_event_walk_forward(
            table["decision_time"],
            outcomes["event_end_time"],
            minimum_train=minimum_train,
            calibration_size=calibration_size,
            test_size=test_size,
            embargo_size=24,
        )
    else:
        folds = expanding_walk_forward(
            size=size,
            minimum_train=minimum_train,
            calibration_size=calibration_size,
            test_size=test_size,
            gap=24,
            label_horizon=24,
        )
    baseline = _evaluate(
        "frozen_baseline",
        table,
        folds,
        lambda: RuleBacktester(
            point=point,
            reward_risk=reward_risk,
            stop_atr=1.25,
            horizon=24,
            max_spread_points=maximum_spread_points,
        ),
        point=point,
        slippage_points=slippage_points,
    )
    corrected = _evaluate(
        "corrected_v2",
        table,
        folds,
        lambda: CorrectedRuleBacktester(
            point=point,
            tick_size=tick_size,
            stops_level_points=stops_level_points,
            slippage_points=slippage_points,
            maximum_entry_gap_atr=maximum_entry_gap_atr,
            reward_risk=reward_risk,
            stop_atr=1.25,
            horizon=24,
            max_spread_points=maximum_spread_points,
        ),
        point=point,
        slippage_points=0.0,
    )
    return Phase1EvaluationReport(
        schema_version=2,
        research_rows=size,
        evaluation_rows=sum(len(fold.test) for fold in folds),
        folds=len(folds),
        assumptions=EvaluationAssumptions(
            reward_risk=reward_risk,
            stop_atr=1.25,
            horizon_bars=24,
            maximum_spread_points=maximum_spread_points,
            slippage_points_per_fill=slippage_points,
            entry_timeframe="M15",
            ambiguous_bar_policy="STOP_FIRST",
        ),
        baseline=baseline,
        challenger=corrected,
        promotion_allowed=False,
        promotion_blockers=(
            "corrected strategy is a new research version, never a baseline replacement",
            "Phase 1 evaluation cannot promote strategies or models",
        ),
        methodology=(
            "The frozen baseline and corrected_v2 use identical rolling test folds, spread, "
            "slippage, stop, target and horizon assumptions. corrected_v2 uses each "
            "timeframe's own closed price, next-bar bid/ask entry, adverse gap stop fills, "
            "tick-size rounding and broker minimum-stop constraints. Moving-block bootstrap "
            "intervals retain local dependence. Purging uses actual event end times when "
            f"enabled (enabled={event_time_purging})."
        ),
    )
