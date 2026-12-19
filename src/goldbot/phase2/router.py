from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.domain import (
    MarketRegime,
    RoutedDecision,
    StrategyCandidate,
    StructureEvent,
)
from goldbot.phase2.strategies import IndependentStrategy

_ALLOWED = {
    MarketRegime.TRENDING_UP: {
        "trend_following",
        "trend_pullback",
        "breakout_retest",
        "fast_scalper",
        "quick_profit",
        "momentum_burst",
    },
    MarketRegime.TRENDING_DOWN: {
        "trend_following",
        "trend_pullback",
        "breakout_retest",
        "fast_scalper",
        "quick_profit",
        "momentum_burst",
    },
    MarketRegime.RANGING: {"range_reversal", "quick_profit"},
    MarketRegime.VOLATILITY_EXPANSION: {
        "breakout_retest",
        "trend_following",
        "fast_scalper",
        "quick_profit",
        "momentum_burst",
    },
    MarketRegime.UNCERTAIN: set(),
}


class StrategyRouter:
    def __init__(
        self,
        strategies: tuple[IndependentStrategy, ...],
        *,
        max_spread_points: int = 80,
        minimum_reward_risk: float = 1.5,
    ) -> None:
        self._strategies = strategies
        self._max_spread = max_spread_points
        self._minimum_rr = minimum_reward_risk

    def route(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> RoutedDecision:
        candidates: list[StrategyCandidate] = []
        common_rejections: list[str] = []
        spread = float(row["spread"])
        volatility_rank = float(row["m15_atr_percentile_100"])
        if not np.isfinite(spread) or spread > self._max_spread:
            common_rejections.append("spread gate failed")
        if not np.isfinite(volatility_rank) or volatility_rank > 0.97:
            common_rejections.append("abnormal-volatility gate failed")

        allowed = _ALLOWED[regime]
        for strategy in self._strategies:
            candidate = strategy.evaluate(row.copy(deep=True), regime, tuple(events))
            rejections = list(candidate.rejection_reasons)
            if strategy.strategy_id not in allowed:
                rejections.append(f"{strategy.strategy_id} is not routed for {regime.value}")
            rejections.extend(common_rejections)
            reward_risk = candidate.reward_risk
            if reward_risk is not None and reward_risk < self._minimum_rr:
                rejections.append("risk/reward gate failed")
            candidates.append(
                replace(
                    candidate,
                    accepted=candidate.accepted and not rejections,
                    rejection_reasons=tuple(dict.fromkeys(rejections)),
                )
            )

        accepted = [candidate for candidate in candidates if candidate.accepted]
        directions = {candidate.direction for candidate in accepted}
        if len(directions) > 1:
            return RoutedDecision(
                regime=regime,
                decision=Decision.NO_TRADE,
                selected=None,
                candidates=tuple(candidates),
                rejection_reasons=("accepted strategies disagree on direction",),
            )
        if not accepted:
            reasons = tuple(
                dict.fromkeys(
                    reason for candidate in candidates for reason in candidate.rejection_reasons
                )
            )
            return RoutedDecision(
                regime=regime,
                decision=Decision.NO_TRADE,
                selected=None,
                candidates=tuple(candidates),
                rejection_reasons=reasons,
            )

        priority = {
            "breakout_retest": 0,
            "trend_pullback": 1,
            "trend_following": 2,
            "range_reversal": 3,
        }
        selected = min(accepted, key=lambda item: priority[item.strategy_id])
        assert selected.direction is not None
        return RoutedDecision(
            regime=regime,
            decision=selected.direction,
            selected=selected,
            candidates=tuple(candidates),
            rejection_reasons=(),
        )
