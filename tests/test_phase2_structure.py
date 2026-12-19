from datetime import UTC

import numpy as np
import pandas as pd

from goldbot.domain import Decision, Timeframe
from goldbot.phase2.domain import StructureEventType
from goldbot.phase2.structure import detect_structure_events, event_state_at


def _structure_bars(extra: int = 0) -> pd.DataFrame:
    periods = 55 + extra
    times = pd.date_range("2025-01-01", periods=periods, freq="15min", tz=UTC)
    close = 100 + np.sin(np.arange(periods) * 0.45)
    close[28:47] = [
        102.0,
        103.5,
        105.0,
        104.0,
        103.6,
        104.2,
        104.7,
        106.0,
        105.7,
        105.9,
        105.0,
        104.0,
        103.0,
        103.5,
        104.0,
        103.8,
        103.2,
        101.8,
        102.2,
    ]
    frame = pd.DataFrame(
        {
            "time": times,
            "open": close - 0.1,
            "high": close + 0.3,
            "low": close - 0.3,
            "close": close,
            "tick_volume": 100,
            "spread": 20,
        }
    )
    frame.loc[34, ["open", "high", "low", "close"]] = [104.5, 105.6, 104.3, 104.8]
    frame.loc[36, ["open", "high", "low", "close"]] = [105.8, 106.0, 105.1, 105.7]
    return frame


def test_pivots_are_available_only_after_right_side_confirmation() -> None:
    events = detect_structure_events(_structure_bars(), Timeframe.M15, pivot_radius=2)
    swings = [
        event
        for event in events
        if event.event_type in {StructureEventType.SWING_HIGH, StructureEventType.SWING_LOW}
    ]
    assert swings
    for event in swings:
        expected = pd.Timestamp(event.source_pivot_time) + pd.Timedelta(minutes=45)
        assert pd.Timestamp(event.availability_time) == expected


def test_structure_engine_detects_sweep_break_retest_and_choch() -> None:
    events = detect_structure_events(_structure_bars(), Timeframe.M15, pivot_radius=2)
    kinds = {event.event_type for event in events}
    assert StructureEventType.LIQUIDITY_SWEEP in kinds
    assert StructureEventType.BREAKOUT in kinds
    assert StructureEventType.RETEST in kinds
    assert StructureEventType.BOS in kinds
    assert any(
        event.event_type == StructureEventType.CHOCH and event.direction == Decision.SELL
        for event in events
    )


def test_appending_future_candles_does_not_create_earlier_events() -> None:
    original = _structure_bars()
    extended = _structure_bars(extra=8)
    cutoff = pd.Timestamp(original["time"].iloc[-1]) + pd.Timedelta(minutes=15)
    before = detect_structure_events(original, Timeframe.M15)
    after = detect_structure_events(extended, Timeframe.M15)
    before_keys = {
        (event.event_id, event.event_type, event.availability_time)
        for event in before
        if pd.Timestamp(event.availability_time) <= cutoff
    }
    after_keys = {
        (event.event_id, event.event_type, event.availability_time)
        for event in after
        if pd.Timestamp(event.availability_time) <= cutoff
    }
    assert before_keys == after_keys


def test_invalidation_is_not_visible_before_it_happens() -> None:
    events = detect_structure_events(_structure_bars(), Timeframe.M15)
    invalidated = next(
        event
        for event in events
        if event.event_type == StructureEventType.BREAKOUT and event.invalidated_at is not None
    )
    assert event_state_at(invalidated, invalidated.availability_time) == "ACTIVE"
    assert event_state_at(invalidated, invalidated.invalidated_at) == "INVALIDATED"
