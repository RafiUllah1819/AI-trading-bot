from __future__ import annotations

import pandas as pd

from goldbot.domain import Decision, Timeframe
from goldbot.experimental.ict_smc import (
    HighVolumeBreakoutRetestStrategy,
    IctSmcRouter,
    LiquiditySweepStructureShiftStrategy,
)
from goldbot.phase2.domain import MarketRegime, StructureEvent, StructureEventType


def _row() -> pd.Series:
    return pd.Series(
        {
            "m15_close": 101.0,
            "m15_atr_14": 1.0,
            "m15_swing_low_5": 98.0,
            "m15_swing_high_5": 102.0,
            "m15_macd_hist": 0.3,
            "m15_tick_volume_ratio": 1.1,
            "m15_high_volume_resistance_40": 100.0,
            "m15_high_volume_support_40": 99.0,
            "spread": 20.0,
            "h1_close": 90.0,
            "h1_ema_50": 95.0,
            "h4_close": 90.0,
            "h4_ema_50": 95.0,
        }
    )


def _event(
    event_id: str,
    event_type: StructureEventType,
    availability: str,
    *,
    direction: Decision = Decision.BUY,
) -> StructureEvent:
    return StructureEvent(
        event_id=event_id,
        event_type=event_type,
        direction=direction,
        timeframe=Timeframe.M15,
        source_pivot_time="2026-11-10T07:00:00+00:00",
        source_pivot_price=100.0,
        confirmation_time=availability,
        availability_time=availability,
        reference_price=100.0,
        invalidation_criteria="closed-candle invalidation",
        invalidation_price=99.5,
        expires_at="2026-11-10T12:00:00+00:00",
    )


def test_high_volume_breakout_retest_is_independent_of_h1_h4_direction() -> None:
    candidate = HighVolumeBreakoutRetestStrategy().evaluate(
        _row(),
        MarketRegime.UNCERTAIN,
        (_event("retest", StructureEventType.RETEST, "2026-11-10T08:00:00+00:00"),),
    )
    assert candidate.accepted
    assert candidate.direction == Decision.BUY
    assert candidate.structure_event_ids == ("retest",)


def test_liquidity_sweep_requires_a_later_structure_shift() -> None:
    sweep = _event("sweep", StructureEventType.LIQUIDITY_SWEEP, "2026-11-10T08:00:00+00:00")
    too_early = _event("early", StructureEventType.BOS, "2026-11-10T07:45:00+00:00")
    later = _event("later", StructureEventType.CHOCH, "2026-11-10T08:15:00+00:00")
    strategy = LiquiditySweepStructureShiftStrategy()
    rejected = strategy.evaluate(_row(), MarketRegime.UNCERTAIN, (too_early, sweep))
    accepted = strategy.evaluate(_row(), MarketRegime.UNCERTAIN, (sweep, later))
    assert not rejected.accepted
    assert accepted.accepted
    assert accepted.structure_event_ids == ("sweep", "later")


def test_ict_router_keeps_spread_and_reward_risk_gates_mandatory() -> None:
    row = _row()
    row["spread"] = 100.0
    router = IctSmcRouter(
        (HighVolumeBreakoutRetestStrategy(),),
        max_spread_points=80,
        minimum_reward_risk=1.5,
    )
    result = router.route(
        row,
        MarketRegime.UNCERTAIN,
        (_event("retest", StructureEventType.RETEST, "2026-11-10T08:00:00+00:00"),),
    )
    assert result.selected is None
    assert "spread gate failed" in result.candidates[0].rejection_reasons
