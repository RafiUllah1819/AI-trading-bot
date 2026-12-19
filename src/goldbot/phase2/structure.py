from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import UTC
from typing import Any, TypedDict

import numpy as np
import pandas as pd

from goldbot.data.validation import TIMEFRAME_DURATION, validate_bars
from goldbot.domain import Decision, Timeframe
from goldbot.features.indicators import add_features
from goldbot.phase2.domain import StructureEvent, StructureEventType


def _event_id(
    event_type: StructureEventType,
    timeframe: Timeframe,
    pivot_time: pd.Timestamp,
    availability: pd.Timestamp,
    direction: Decision,
) -> str:
    value = (
        f"{event_type.value}|{timeframe.value}|{pivot_time.isoformat()}|"
        f"{availability.isoformat()}|{direction.value}"
    )
    return hashlib.sha256(value.encode()).hexdigest()[:24]


class _BreakoutState(TypedDict):
    direction: Decision
    pivot_time: str
    pivot_price: float
    break_index: int
    expires_at: str
    event_ids: tuple[str, str]
    invalidated_at: str | None
    retested: bool


def _timestamp(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError("market-structure timestamps must be timezone-aware")
    return timestamp.tz_convert(UTC)


def detect_structure_events(
    frame: pd.DataFrame,
    timeframe: Timeframe,
    *,
    pivot_radius: int = 2,
    expiry_bars: int = 8,
    breakout_buffer_atr: float = 0.05,
    retest_tolerance_atr: float = 0.20,
) -> tuple[StructureEvent, ...]:
    """Detect observable closed-candle patterns without inferring order flow.

    A pivot at row ``i`` becomes available only after row ``i + pivot_radius`` closes.
    Sweep means price traded beyond a confirmed pivot and closed back inside it.
    """
    if pivot_radius < 1 or expiry_bars < 1:
        raise ValueError("pivot radius and expiry must be positive")
    validate_bars(frame)
    data = add_features(frame).reset_index(drop=True)
    duration = pd.Timedelta(TIMEFRAME_DURATION[timeframe])
    events: list[StructureEvent] = []
    event_positions: dict[str, int] = {}
    confirmed_highs: list[tuple[int, pd.Timestamp, float]] = []
    confirmed_lows: list[tuple[int, pd.Timestamp, float]] = []
    swept: set[tuple[str, str]] = set()
    broken: set[tuple[str, str]] = set()
    active_breakouts: list[_BreakoutState] = []
    structural_bias: Decision | None = None

    def append_event(
        event_type: StructureEventType,
        direction: Decision,
        pivot_time: pd.Timestamp,
        pivot_price: float,
        confirmation_time: pd.Timestamp,
        reference_price: float,
        invalidation_price: float | None,
        invalidation_criteria: str,
        event_expiry_bars: int = expiry_bars,
    ) -> StructureEvent:
        availability = confirmation_time + duration
        event = StructureEvent(
            event_id=_event_id(event_type, timeframe, pivot_time, availability, direction),
            event_type=event_type,
            direction=direction,
            timeframe=timeframe,
            source_pivot_time=pivot_time.isoformat(),
            source_pivot_price=round(pivot_price, 5),
            confirmation_time=confirmation_time.isoformat(),
            availability_time=availability.isoformat(),
            reference_price=round(reference_price, 5),
            invalidation_criteria=invalidation_criteria,
            invalidation_price=(
                round(invalidation_price, 5) if invalidation_price is not None else None
            ),
            expires_at=(availability + event_expiry_bars * duration).isoformat(),
        )
        event_positions[event.event_id] = len(events)
        events.append(event)
        return event

    for index in range(len(data)):
        candle_time = _timestamp(data.iloc[index]["time"])
        availability = candle_time + duration
        atr = float(data.iloc[index]["atr_14"])
        if not np.isfinite(atr) or atr <= 0:
            continue

        pivot_index = index - pivot_radius
        if pivot_index >= pivot_radius:
            window = data.iloc[pivot_index - pivot_radius : pivot_index + pivot_radius + 1]
            pivot_time = _timestamp(data.iloc[pivot_index]["time"])
            pivot_high = float(data.iloc[pivot_index]["high"])
            pivot_low = float(data.iloc[pivot_index]["low"])
            if pivot_high >= float(window["high"].max()):
                confirmed_highs.append((pivot_index, pivot_time, pivot_high))
                append_event(
                    StructureEventType.SWING_HIGH,
                    Decision.SELL,
                    pivot_time,
                    pivot_high,
                    candle_time,
                    pivot_high,
                    None,
                    "swing reference only",
                    event_expiry_bars=max(expiry_bars, 40),
                )
            if pivot_low <= float(window["low"].min()):
                confirmed_lows.append((pivot_index, pivot_time, pivot_low))
                append_event(
                    StructureEventType.SWING_LOW,
                    Decision.BUY,
                    pivot_time,
                    pivot_low,
                    candle_time,
                    pivot_low,
                    None,
                    "swing reference only",
                    event_expiry_bars=max(expiry_bars, 40),
                )

        close = float(data.iloc[index]["close"])
        high = float(data.iloc[index]["high"])
        low = float(data.iloc[index]["low"])
        tolerance = retest_tolerance_atr * atr
        buffer = breakout_buffer_atr * atr

        for breakout in active_breakouts:
            if breakout["invalidated_at"] is not None or breakout["retested"]:
                continue
            expires_at = pd.Timestamp(str(breakout["expires_at"]))
            if availability > expires_at:
                continue
            direction = breakout["direction"]
            pivot_price = float(breakout["pivot_price"])
            invalidated = (direction == Decision.BUY and close < pivot_price - tolerance) or (
                direction == Decision.SELL and close > pivot_price + tolerance
            )
            if invalidated:
                breakout["invalidated_at"] = availability.isoformat()
                for event_id in breakout["event_ids"]:
                    position = event_positions[str(event_id)]
                    events[position] = replace(
                        events[position], invalidated_at=availability.isoformat()
                    )
                continue
            retested = (
                direction == Decision.BUY and low <= pivot_price + tolerance and close > pivot_price
            ) or (
                direction == Decision.SELL
                and high >= pivot_price - tolerance
                and close < pivot_price
            )
            if retested and index > int(breakout["break_index"]):
                pivot_time = pd.Timestamp(str(breakout["pivot_time"]))
                append_event(
                    StructureEventType.RETEST,
                    direction,
                    pivot_time,
                    pivot_price,
                    candle_time,
                    close,
                    pivot_price - tolerance
                    if direction == Decision.BUY
                    else pivot_price + tolerance,
                    "close through the opposite side of the retest level",
                )
                breakout["retested"] = True

        if confirmed_highs:
            _, pivot_time, pivot_price = confirmed_highs[-1]
            pivot_key = pivot_time.isoformat()
            if high > pivot_price and close < pivot_price and (pivot_key, "BEAR") not in swept:
                append_event(
                    StructureEventType.LIQUIDITY_SWEEP,
                    Decision.SELL,
                    pivot_time,
                    pivot_price,
                    candle_time,
                    close,
                    high,
                    "invalid if a later candle closes above the swept high",
                )
                swept.add((pivot_key, "BEAR"))
            if close > pivot_price + buffer and (pivot_key, "BULL") not in broken:
                kind = (
                    StructureEventType.CHOCH
                    if structural_bias == Decision.SELL
                    else StructureEventType.BOS
                )
                structure_event = append_event(
                    kind,
                    Decision.BUY,
                    pivot_time,
                    pivot_price,
                    candle_time,
                    close,
                    pivot_price - tolerance,
                    "invalid if a later candle closes back below the breakout level",
                )
                breakout_event = append_event(
                    StructureEventType.BREAKOUT,
                    Decision.BUY,
                    pivot_time,
                    pivot_price,
                    candle_time,
                    close,
                    pivot_price - tolerance,
                    "invalid if a later candle closes back below the breakout level",
                )
                active_breakouts.append(
                    {
                        "direction": Decision.BUY,
                        "pivot_time": pivot_time.isoformat(),
                        "pivot_price": pivot_price,
                        "break_index": index,
                        "expires_at": breakout_event.expires_at,
                        "event_ids": (structure_event.event_id, breakout_event.event_id),
                        "invalidated_at": None,
                        "retested": False,
                    }
                )
                structural_bias = Decision.BUY
                broken.add((pivot_key, "BULL"))

        if confirmed_lows:
            _, pivot_time, pivot_price = confirmed_lows[-1]
            pivot_key = pivot_time.isoformat()
            if low < pivot_price and close > pivot_price and (pivot_key, "BULL") not in swept:
                append_event(
                    StructureEventType.LIQUIDITY_SWEEP,
                    Decision.BUY,
                    pivot_time,
                    pivot_price,
                    candle_time,
                    close,
                    low,
                    "invalid if a later candle closes below the swept low",
                )
                swept.add((pivot_key, "BULL"))
            if close < pivot_price - buffer and (pivot_key, "BEAR") not in broken:
                kind = (
                    StructureEventType.CHOCH
                    if structural_bias == Decision.BUY
                    else StructureEventType.BOS
                )
                structure_event = append_event(
                    kind,
                    Decision.SELL,
                    pivot_time,
                    pivot_price,
                    candle_time,
                    close,
                    pivot_price + tolerance,
                    "invalid if a later candle closes back above the breakout level",
                )
                breakout_event = append_event(
                    StructureEventType.BREAKOUT,
                    Decision.SELL,
                    pivot_time,
                    pivot_price,
                    candle_time,
                    close,
                    pivot_price + tolerance,
                    "invalid if a later candle closes back above the breakout level",
                )
                active_breakouts.append(
                    {
                        "direction": Decision.SELL,
                        "pivot_time": pivot_time.isoformat(),
                        "pivot_price": pivot_price,
                        "break_index": index,
                        "expires_at": breakout_event.expires_at,
                        "event_ids": (structure_event.event_id, breakout_event.event_id),
                        "invalidated_at": None,
                        "retested": False,
                    }
                )
                structural_bias = Decision.SELL
                broken.add((pivot_key, "BEAR"))

    return tuple(sorted(events, key=lambda event: event.availability_time))


def event_state_at(event: StructureEvent, as_of: object) -> str:
    timestamp = _timestamp(as_of)
    if timestamp < pd.Timestamp(event.availability_time):
        return "FUTURE"
    if event.invalidated_at is not None and timestamp >= pd.Timestamp(event.invalidated_at):
        return "INVALIDATED"
    if timestamp > pd.Timestamp(event.expires_at):
        return "EXPIRED"
    return "ACTIVE"


def active_events_at(
    events: tuple[StructureEvent, ...],
    as_of: object,
    *,
    timeframe: Timeframe | None = None,
) -> tuple[StructureEvent, ...]:
    return tuple(
        event
        for event in events
        if (timeframe is None or event.timeframe == timeframe)
        and event_state_at(event, as_of) == "ACTIVE"
    )
