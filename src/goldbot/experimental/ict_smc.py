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
    StructureEventType,
)
from goldbot.phase2.strategies import IndependentStrategy


def _latest(
    events: tuple[StructureEvent, ...],
    event_type: StructureEventType,
    direction: Decision | None = None,
) -> StructureEvent | None:
    matches = [
        event
        for event in events
        if event.event_type == event_type and (direction is None or event.direction == direction)
    ]
    return max(matches, key=lambda event: event.availability_time, default=None)


class HighVolumeBreakoutRetestStrategy(IndependentStrategy):
    """Observable high-volume zone breakout and confirmed closed-candle retest."""

    strategy_id = "ict_high_volume_breakout_retest"
    version = "0.1.0-research"

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        retest = _latest(events, StructureEventType.RETEST)
        direction = retest.direction if retest else None
        reasons: list[str] = []
        atr = float(row["m15_atr_14"])
        close = float(row["m15_close"])
        volume_ratio = float(row["m15_tick_volume_ratio"])
        zone = np.nan
        if direction == Decision.BUY:
            zone = float(row["m15_high_volume_resistance_40"])
        elif direction == Decision.SELL:
            zone = float(row["m15_high_volume_support_40"])
        zone_confirmed = (
            retest is not None
            and np.isfinite(zone)
            and np.isfinite(atr)
            and atr > 0
            and abs(retest.source_pivot_price - zone) <= 0.50 * atr
        )
        trigger = (
            direction == Decision.BUY and retest is not None and close > retest.reference_price
        ) or (direction == Decision.SELL and retest is not None and close < retest.reference_price)
        if retest is None:
            reasons.append("no active confirmed breakout and retest event")
        if not zone_confirmed:
            reasons.append("retest is not associated with a causal high-volume zone")
        if not np.isfinite(volume_ratio) or volume_ratio < 0.80:
            reasons.append("retest candle volume participation is below 0.80x median")
        if not trigger:
            reasons.append("closed retest candle did not hold the breakout level")
        return self._proposal(
            row,
            regime,
            direction,
            eligible=retest is not None and zone_confirmed,
            entry_ok=trigger and volume_ratio >= 0.80,
            eligibility=(
                "confirmed non-repainting breakout and later retest",
                "breakout level overlaps a prior high-volume support/resistance box",
                "H1/H4 are risk context, not universal entry gates",
            ),
            conditions=("closed retest candle holds the broken high-volume level",),
            invalidation=("close back through the opposite side of the retest zone",),
            rejections=reasons,
            event_ids=(retest.event_id,) if retest else (),
            holding_bars=16,
        )


class LiquiditySweepStructureShiftStrategy(IndependentStrategy):
    """Confirmed pivot sweep followed by a later BOS/CHoCH in the recovery direction."""

    strategy_id = "ict_liquidity_sweep_structure_shift"
    version = "0.1.0-research"

    def evaluate(
        self,
        row: pd.Series,
        regime: MarketRegime,
        events: tuple[StructureEvent, ...],
    ) -> StrategyCandidate:
        sweeps = [
            event for event in events if event.event_type == StructureEventType.LIQUIDITY_SWEEP
        ]
        sweep = max(sweeps, key=lambda event: event.availability_time, default=None)
        direction = sweep.direction if sweep else None
        shifts = [
            event
            for event in events
            if direction is not None
            and event.direction == direction
            and event.event_type in {StructureEventType.BOS, StructureEventType.CHOCH}
            and pd.Timestamp(event.availability_time)
            > pd.Timestamp(sweep.availability_time if sweep else event.availability_time)
        ]
        shift = max(shifts, key=lambda event: event.availability_time, default=None)
        close = float(row["m15_close"])
        macd = float(row["m15_macd_hist"])
        recovered = (
            direction == Decision.BUY
            and sweep is not None
            and close > sweep.source_pivot_price
            and macd > 0
        ) or (
            direction == Decision.SELL
            and sweep is not None
            and close < sweep.source_pivot_price
            and macd < 0
        )
        reasons: list[str] = []
        if sweep is None:
            reasons.append("no active confirmed liquidity-sweep pattern")
        if shift is None:
            reasons.append("no later confirmed BOS/CHoCH in the sweep recovery direction")
        if not recovered:
            reasons.append("closed candle momentum does not confirm recovery after the sweep")
        event_ids = tuple(event.event_id for event in (sweep, shift) if event is not None)
        return self._proposal(
            row,
            regime,
            direction,
            eligible=sweep is not None and shift is not None,
            entry_ok=shift is not None and recovered,
            eligibility=(
                "confirmed swing sweep and close back through the swept level",
                "later confirmed BOS or CHoCH in the recovery direction",
                "H1/H4 disagreement is reported as a countertrend warning",
            ),
            conditions=("closed-candle momentum confirms the structure shift",),
            invalidation=("close beyond the swept extreme or proposed ATR/swing stop",),
            rejections=reasons,
            event_ids=event_ids,
            holding_bars=16,
        )


class IctSmcRouter:
    """Independent research router with abstention and common execution gates."""

    def __init__(
        self,
        strategies: tuple[IndependentStrategy, ...],
        *,
        max_spread_points: int,
        minimum_reward_risk: float,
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
        for strategy in self._strategies:
            candidate = strategy.evaluate(row.copy(deep=True), regime, events)
            reasons = list(candidate.rejection_reasons)
            spread = float(row["spread"])
            if not np.isfinite(spread) or spread > self._max_spread:
                reasons.append("spread gate failed")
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
        if len(directions) != 1:
            decision_reasons = (
                ("accepted ICT/SMC strategies disagree",)
                if len(directions) > 1
                else tuple(
                    dict.fromkeys(
                        reason for candidate in candidates for reason in candidate.rejection_reasons
                    )
                )
            )
            return RoutedDecision(
                regime, Decision.NO_TRADE, None, tuple(candidates), decision_reasons
            )
        selected = accepted[0]
        assert selected.direction is not None
        return RoutedDecision(regime, selected.direction, selected, tuple(candidates), ())


def ict_smc_strategies(
    reward_risk: float = 1.5,
) -> tuple[IndependentStrategy, ...]:
    return (
        HighVolumeBreakoutRetestStrategy(reward_risk),
        LiquiditySweepStructureShiftStrategy(reward_risk),
    )
