from __future__ import annotations

from dataclasses import replace

import pandas as pd

from goldbot.domain import Decision, Timeframe
from goldbot.phase2.domain import StructureEvent, StructureEventType
from goldbot.phase2.regime import DeterministicRegimeClassifier
from goldbot.phase2.structure import detect_structure_events, event_state_at


def build_phase2_research_table(
    table: pd.DataFrame,
    bars: dict[Timeframe, pd.DataFrame],
    *,
    pivot_radius: int = 2,
    event_expiry_bars: int = 8,
    regime_persistence: int = 3,
) -> pd.DataFrame:
    """Attach causal structure snapshots and persistent regimes to the Phase 1 table."""
    result = table.copy()
    all_events = tuple(
        event
        for timeframe in (Timeframe.M15, Timeframe.H1, Timeframe.H4)
        for event in detect_structure_events(
            bars[timeframe],
            timeframe,
            pivot_radius=pivot_radius,
            expiry_bars=event_expiry_bars,
        )
    )
    ordered = sorted(all_events, key=lambda event: event.availability_time)
    active: list[StructureEvent] = []
    pointer = 0
    snapshots: list[tuple[StructureEvent, ...]] = []
    directions: dict[Timeframe, list[str]] = {
        Timeframe.M15: [],
        Timeframe.H1: [],
        Timeframe.H4: [],
    }
    for raw_time in result["decision_time"]:
        decision_time = pd.Timestamp(raw_time)
        while (
            pointer < len(ordered)
            and pd.Timestamp(ordered[pointer].availability_time) <= decision_time
        ):
            active.append(ordered[pointer])
            pointer += 1
        active = [event for event in active if event_state_at(event, decision_time) == "ACTIVE"]
        current = tuple(
            replace(event, invalidated_at=None)
            if event.invalidated_at is not None
            and pd.Timestamp(event.invalidated_at) > decision_time
            else event
            for event in active
        )
        snapshots.append(current)
        for timeframe in directions:
            structural = [
                event
                for event in current
                if event.timeframe == timeframe
                and event.event_type in {StructureEventType.BOS, StructureEventType.CHOCH}
            ]
            directions[timeframe].append(structural[-1].direction.value if structural else "NONE")
    result = result.assign(structure_events=pd.Series(snapshots, index=result.index, dtype=object))
    for timeframe, values in directions.items():
        result[f"{timeframe.value.lower()}_structure_direction"] = values
    result["market_regime"] = DeterministicRegimeClassifier(
        minimum_persistence=regime_persistence
    ).classify_sequence(result)
    return result


def visible_event_ids(row: pd.Series) -> tuple[str, ...]:
    events = row.get("structure_events", ())
    if not isinstance(events, tuple):
        return ()
    return tuple(event.event_id for event in events)


def latest_structure_direction(row: pd.Series, timeframe: Timeframe) -> Decision | None:
    value = str(row.get(f"{timeframe.value.lower()}_structure_direction", "NONE"))
    return Decision(value) if value in {Decision.BUY.value, Decision.SELL.value} else None
