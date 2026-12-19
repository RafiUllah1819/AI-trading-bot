from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from goldbot.experimental.ict_smc import IctSmcRouter, ict_smc_strategies
from goldbot.phase2.backtest import StrategyExecutionBacktester
from goldbot.phase2.evaluation import (
    _baseline_comparison,
    _evaluate_folds,
    _summarize_reports,
)
from goldbot.phase2.strategies import IndependentStrategy
from goldbot.research.walk_forward import purged_event_walk_forward


@dataclass(frozen=True)
class IctEvaluationConfig:
    point: float
    tick_size: float
    stops_level_points: int
    reward_risk: float
    maximum_spread_points: int
    slippage_points: float
    maximum_entry_gap_atr: float
    holding_bars: int = 16


def run_ict_smc_evaluation(
    table: pd.DataFrame,
    *,
    selection_end: pd.Timestamp,
    fresh_start: pd.Timestamp,
    config: IctEvaluationConfig,
) -> dict[str, Any]:
    """Evaluate the two causal ICT/SMC definitions without promoting either one."""

    selection_end = pd.Timestamp(selection_end)
    fresh_start = pd.Timestamp(fresh_start)
    development = table[table["decision_time"] < selection_end].reset_index(drop=True)
    fresh = table[table["decision_time"] > fresh_start].reset_index(drop=True)
    event_ends = development["decision_time"] + pd.Timedelta(minutes=15 * config.holding_bars)
    size = len(development)
    folds = purged_event_walk_forward(
        development["decision_time"],
        event_ends,
        minimum_train=max(1_000, int(size * 0.40)),
        calibration_size=max(300, int(size * 0.10)),
        test_size=max(300, int(size * 0.10)),
        embargo_size=config.holding_bars,
    )

    def engine(strategies: tuple[IndependentStrategy, ...]) -> StrategyExecutionBacktester:
        return StrategyExecutionBacktester(
            IctSmcRouter(
                strategies,
                max_spread_points=config.maximum_spread_points,
                minimum_reward_risk=config.reward_risk,
            ),
            point=config.point,
            tick_size=config.tick_size,
            stops_level_points=config.stops_level_points,
            slippage_points=config.slippage_points,
            maximum_entry_gap_atr=config.maximum_entry_gap_atr,
        )

    strategies = ict_smc_strategies(config.reward_risk)
    individual: dict[str, dict[str, Any]] = {}
    for strategy in strategies:

        def individual_factory(
            selected: IndependentStrategy = strategy,
        ) -> StrategyExecutionBacktester:
            return engine((selected,))

        development_result = _evaluate_folds(
            development,
            folds,
            individual_factory,
        )
        fresh_report = engine((strategy,)).run(fresh)
        individual[strategy.strategy_id] = {
            "development_walk_forward": development_result,
            "fresh_chronological": _summarize_reports([fresh_report], [fresh]),
        }

    combined_development = _evaluate_folds(
        development,
        folds,
        lambda: engine(strategies),
    )
    combined_fresh_report = engine(strategies).run(fresh)
    combined = {
        "development_walk_forward": combined_development,
        "fresh_chronological": _summarize_reports([combined_fresh_report], [fresh]),
    }
    evidence = combined["fresh_chronological"]
    interval = evidence["confidence_intervals"].get("expectancy_r", {})
    supported = (
        int(evidence["trades"]) >= 30
        and float(interval.get("lower_95", -1.0)) > 0
        and float(combined_development["expectancy_r"]) > 0
    )
    return {
        "schema_version": 1,
        "status": "SUPPORTED" if supported else "INCONCLUSIVE",
        "promoted": False,
        "selection_end_exclusive": selection_end.isoformat(),
        "fresh_start_exclusive": fresh_start.isoformat(),
        "development_rows": len(development),
        "fresh_rows": len(fresh),
        "assumptions": asdict(config),
        "individual_strategies": individual,
        "combined_router": combined,
        "baseline_comparison_on_fresh_period": _baseline_comparison(
            fresh,
            point=config.point,
            tick_size=config.tick_size,
            stops_level_points=config.stops_level_points,
            reward_risk=config.reward_risk,
            max_spread_points=config.maximum_spread_points,
            slippage_points=config.slippage_points,
            maximum_entry_gap_atr=config.maximum_entry_gap_atr,
        ),
        "methodology": (
            "Signals use closed M15 candles and structure events whose availability timestamps "
            "are no later than decision time. Development results use repeated event-end-time "
            "purged walk-forward folds and a 16-bar embargo. Fresh chronological data is not "
            "used for selection. All executions use corrected_v2 next-bar bid/ask, spread, "
            "slippage, tick-size, adverse-gap and stop-first assumptions."
        ),
        "limitations": (
            "OHLC/tick-volume patterns do not prove institutional liquidity or orders.",
            "The result remains research-only regardless of trade frequency.",
        ),
        "orders_available": False,
    }
