from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from goldbot.domain import Decision
from goldbot.phase2.domain import MarketRegime, RoutedDecision, StrategyCandidate, StructureEvent
from goldbot.phase2.router import StrategyRouter
from goldbot.phase2.strategies import IndependentStrategy, primary_value


class ExperimentalM5Router(StrategyRouter):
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
        self, row: pd.Series, regime: MarketRegime, events: tuple[StructureEvent, ...]
    ) -> RoutedDecision:
        common: list[str] = []
        if not np.isfinite(float(row["spread"])) or float(row["spread"]) > self._max_spread:
            common.append("spread gate failed")
        if primary_value(row, "atr_percentile_100") > 0.97:
            common.append("abnormal-volatility gate failed")
        candidates: list[StrategyCandidate] = []
        for strategy in self._strategies:
            candidate = strategy.evaluate(row.copy(deep=True), regime, events)
            reasons = [*candidate.rejection_reasons, *common]
            if candidate.reward_risk is not None and candidate.reward_risk < self._minimum_rr:
                reasons.append("risk/reward gate failed")
            candidates.append(
                replace(
                    candidate,
                    accepted=candidate.accepted and not reasons,
                    rejection_reasons=tuple(dict.fromkeys(reasons)),
                )
            )
        accepted = [candidate for candidate in candidates if candidate.accepted]
        directions = {candidate.direction for candidate in accepted}
        if len(directions) > 1:
            return RoutedDecision(
                regime,
                Decision.NO_TRADE,
                None,
                tuple(candidates),
                ("accepted strategies disagree on direction",),
            )
        if not accepted:
            all_reasons = tuple(
                dict.fromkeys(
                    reason for candidate in candidates for reason in candidate.rejection_reasons
                )
            )
            return RoutedDecision(regime, Decision.NO_TRADE, None, tuple(candidates), all_reasons)
        priority = {
            "scalper_m5_breakout_retest": 0,
            "scalper_m5_trend_pullback": 1,
            "m5_breakout_retest_continuation": 10,
            "m5_liquidity_sweep_shift": 11,
            "m5_ema_pullback": 12,
            "m5_opening_range_breakout": 13,
            "m5_range_mean_reversion": 14,
            "m5_ema_crossover": 15,
        }
        selected = min(
            accepted,
            key=lambda item: (priority.get(item.strategy_id, 100), item.strategy_id),
        )
        assert selected.direction is not None
        return RoutedDecision(regime, selected.direction, selected, tuple(candidates), ())
