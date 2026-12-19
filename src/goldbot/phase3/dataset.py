from __future__ import annotations

import pandas as pd

from goldbot.ml.training import make_model_features
from goldbot.phase2.backtest import StrategyExecutionBacktester
from goldbot.phase2.domain import MarketRegime
from goldbot.phase2.router import StrategyRouter
from goldbot.phase2.strategies import IndependentStrategy
from goldbot.phase3.candidate_quality import CandidatePanel


def _event_performance(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"candidates": 0, "expectancy_r": None, "win_rate": None}
    return {
        "candidates": len(values),
        "expectancy_r": round(sum(values) / len(values), 6),
        "win_rate": round(sum(value > 0 for value in values) / len(values), 6),
    }


def build_rejected_candidate_diagnostics(
    table: pd.DataFrame,
    strategies: tuple[IndependentStrategy, ...],
    *,
    point: float,
    tick_size: float,
    stops_level_points: int,
    slippage_points: float,
    maximum_entry_gap_atr: float,
    max_spread_points: int,
    reward_risk: float,
) -> dict[str, object]:
    """Development-only event study for candidates rejected by strategy/router gates."""
    accepted: list[float] = []
    rejected: list[float] = []
    by_reason: dict[str, list[float]] = {}
    unscorable = 0
    for strategy in strategies:
        router = StrategyRouter(
            (strategy,),
            max_spread_points=max_spread_points,
            minimum_reward_risk=reward_risk,
        )
        engine = StrategyExecutionBacktester(
            router,
            point=point,
            tick_size=tick_size,
            stops_level_points=stops_level_points,
            slippage_points=slippage_points,
            maximum_entry_gap_atr=maximum_entry_gap_atr,
        )
        for index in range(len(table) - 2):
            row = table.iloc[index]
            regime = MarketRegime(str(row["market_regime"]))
            events_value = row.get("structure_events", ())
            events = events_value if isinstance(events_value, tuple) else ()
            routed = router.route(row, regime, events)
            candidate = routed.candidates[0]
            if any(
                value is None
                for value in (
                    candidate.direction,
                    candidate.entry,
                    candidate.stop,
                    candidate.target,
                )
            ):
                unscorable += 1
                continue
            trade, _ = engine.simulate_candidate(table, index, candidate)
            if trade is None:
                unscorable += 1
                continue
            if candidate.accepted:
                accepted.append(trade.result_r)
            else:
                rejected.append(trade.result_r)
                for reason in candidate.rejection_reasons:
                    by_reason.setdefault(reason, []).append(trade.result_r)
    return {
        "scope": "development-only overlapping counterfactual event study",
        "accepted": _event_performance(accepted),
        "rejected": _event_performance(rejected),
        "rejected_by_reason": {
            reason: _event_performance(values) for reason, values in sorted(by_reason.items())
        },
        "unscorable_candidates": unscorable,
        "limitations": [
            "overlapping candidate outcomes are not portfolio returns",
            "results are diagnostic and cannot be used to tune gates on the final period",
            "candidates without a causal direction and complete price proposal are unscorable",
        ],
    }


def build_candidate_panel(
    table: pd.DataFrame,
    strategies: tuple[IndependentStrategy, ...],
    *,
    point: float,
    tick_size: float,
    stops_level_points: int,
    slippage_points: float,
    maximum_entry_gap_atr: float,
    max_spread_points: int,
    reward_risk: float,
) -> CandidatePanel:
    """Create execution-aligned strategy candidates without suppressing overlaps."""
    base = make_model_features(table, point)
    feature_rows: list[pd.Series] = []
    outcomes: list[int] = []
    returns: list[float] = []
    sample_times: list[str] = []
    event_ends: list[str] = []
    strategy_ids: list[str] = []
    regimes: list[str] = []
    outcome_kinds: list[str] = []
    directions: list[str] = []
    for strategy in strategies:
        router = StrategyRouter(
            (strategy,),
            max_spread_points=max_spread_points,
            minimum_reward_risk=reward_risk,
        )
        engine = StrategyExecutionBacktester(
            router,
            point=point,
            tick_size=tick_size,
            stops_level_points=stops_level_points,
            slippage_points=slippage_points,
            maximum_entry_gap_atr=maximum_entry_gap_atr,
        )
        for index in range(len(table) - 2):
            row = table.iloc[index]
            regime = MarketRegime(str(row["market_regime"]))
            events_value = row.get("structure_events", ())
            events = events_value if isinstance(events_value, tuple) else ()
            routed = router.route(row, regime, events)
            if routed.selected is None:
                continue
            trade, _ = engine.simulate_candidate(table, index, routed.selected)
            if trade is None:
                continue
            feature_rows.append(base.iloc[index])
            outcomes.append(int(trade.result_r > 0))
            returns.append(trade.result_r)
            sample_times.append(str(row["decision_time"]))
            event_ends.append(str(trade.exit_time))
            strategy_ids.append(strategy.strategy_id)
            regimes.append(regime.value)
            if trade.reason == "TARGET":
                outcome_kinds.append("WIN_TARGET")
            elif trade.reason == "TIME_EXIT":
                outcome_kinds.append("TIME_EXIT")
            else:
                outcome_kinds.append("LOSS_STOP_OR_GAP")
            directions.append(trade.direction.value)
    if not feature_rows:
        raise ValueError("Phase 2 strategies generated no executable candidates")
    features = pd.DataFrame(feature_rows).reset_index(drop=True)
    identifiers = pd.get_dummies(
        pd.DataFrame({"strategy": strategy_ids, "regime": regimes}),
        columns=["strategy", "regime"],
        dtype=float,
    )
    combined = pd.concat([features, identifiers], axis=1)
    order = pd.Series(pd.to_datetime(sample_times, utc=True)).sort_values(kind="stable").index
    return CandidatePanel(
        features=combined.iloc[order].reset_index(drop=True),
        outcome=pd.Series(outcomes, dtype=int).iloc[order].reset_index(drop=True),
        result_r=pd.Series(returns, dtype=float).iloc[order].reset_index(drop=True),
        sample_time=pd.Series(pd.to_datetime(sample_times, utc=True))
        .iloc[order]
        .reset_index(drop=True),
        event_end_time=pd.Series(pd.to_datetime(event_ends, utc=True))
        .iloc[order]
        .reset_index(drop=True),
        outcome_kind=pd.Series(outcome_kinds, dtype=str).iloc[order].reset_index(drop=True),
        direction=pd.Series(directions, dtype=str).iloc[order].reset_index(drop=True),
    )
