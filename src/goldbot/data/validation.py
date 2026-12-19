from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from goldbot.domain import Timeframe

REQUIRED_BAR_COLUMNS = frozenset({"time", "open", "high", "low", "close", "tick_volume", "spread"})
TIMEFRAME_DURATION = {
    Timeframe.M1: timedelta(minutes=1),
    Timeframe.M3: timedelta(minutes=3),
    Timeframe.M5: timedelta(minutes=5),
    Timeframe.M15: timedelta(minutes=15),
    Timeframe.M30: timedelta(minutes=30),
    Timeframe.H1: timedelta(hours=1),
    Timeframe.H4: timedelta(hours=4),
    Timeframe.D1: timedelta(days=1),
}


def validate_bars(frame: pd.DataFrame) -> None:
    missing = REQUIRED_BAR_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"bar data is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("bar data is empty")
    if frame["time"].duplicated().any():
        raise ValueError("bar data contains duplicate timestamps")
    if not frame["time"].is_monotonic_increasing:
        raise ValueError("bar timestamps are not ordered")
    if (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("bar data contains invalid high values")
    if (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("bar data contains invalid low values")


def only_closed_bars(
    frame: pd.DataFrame,
    timeframe: Timeframe,
    now: datetime | None = None,
) -> pd.DataFrame:
    validate_bars(frame)
    reference = now or datetime.now(UTC)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=UTC)
    timestamps = pd.to_datetime(frame["time"], utc=True)
    closed = timestamps + TIMEFRAME_DURATION[timeframe] <= reference
    result = frame.loc[closed].copy()
    if result.empty:
        raise ValueError(f"no closed {timeframe.value} bars are available")
    return result.reset_index(drop=True)
