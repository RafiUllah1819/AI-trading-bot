from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from goldbot.data.validation import TIMEFRAME_DURATION, validate_bars
from goldbot.domain import Timeframe


@dataclass(frozen=True)
class BarGap:
    previous_time: str
    next_time: str
    missing_bars: int
    category: str


@dataclass(frozen=True)
class TimelineIntegrityReport:
    timeframe: str
    rows: int
    first_time: str
    last_time: str
    duplicate_rows: int
    incomplete_rows: int
    future_rows: int
    gaps: tuple[BarGap, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonicalize_utc_times(frame: pd.DataFrame) -> pd.DataFrame:
    """Return timezone-aware UTC timestamps and reject ambiguous naive input."""
    result = frame.copy()
    parsed: list[pd.Timestamp] = []
    for raw in result["time"]:
        timestamp = pd.Timestamp(raw)
        if timestamp.tzinfo is None:
            raise ValueError("bar timestamps must include an explicit timezone")
        parsed.append(timestamp.tz_convert(UTC))
    result["time"] = pd.DatetimeIndex(parsed)
    return result


def inspect_bar_timeline(
    frame: pd.DataFrame,
    timeframe: Timeframe,
    *,
    now: datetime | None = None,
) -> TimelineIntegrityReport:
    """Validate OHLC integrity and classify gaps without treating closures as prices."""
    canonical = canonicalize_utc_times(frame)
    validate_bars(canonical)
    reference = now or datetime.now(UTC)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=UTC)
    reference = reference.astimezone(UTC)
    duration = pd.Timedelta(TIMEFRAME_DURATION[timeframe])
    timestamps = pd.to_datetime(canonical["time"], utc=True)
    incomplete = timestamps + duration > reference
    future = timestamps > reference
    gaps: list[BarGap] = []
    for previous, current in zip(timestamps.iloc[:-1], timestamps.iloc[1:], strict=True):
        difference = current - previous
        if difference <= duration:
            continue
        missing = max(0, int(round(difference / duration)) - 1)
        weekend = any(
            day.weekday() >= 5
            for day in pd.date_range(previous.floor("D"), current.floor("D"), freq="D")
        )
        if weekend:
            category = "WEEKEND_OR_MARKET_CLOSURE"
        elif difference >= pd.Timedelta(hours=6):
            category = "SESSION_CLOSURE_OR_LARGE_GAP"
        else:
            category = "DATA_GAP"
        gaps.append(
            BarGap(
                previous_time=previous.isoformat(),
                next_time=current.isoformat(),
                missing_bars=missing,
                category=category,
            )
        )
    return TimelineIntegrityReport(
        timeframe=timeframe.value,
        rows=len(canonical),
        first_time=timestamps.iloc[0].isoformat(),
        last_time=timestamps.iloc[-1].isoformat(),
        duplicate_rows=int(timestamps.duplicated().sum()),
        incomplete_rows=int(incomplete.sum()),
        future_rows=int(future.sum()),
        gaps=tuple(gaps),
    )


def require_complete_history(
    frame: pd.DataFrame,
    timeframe: Timeframe,
    *,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Fail closed when research input contains future or incomplete candles."""
    canonical = canonicalize_utc_times(frame)
    report = inspect_bar_timeline(canonical, timeframe, now=now)
    if report.future_rows or report.incomplete_rows:
        raise ValueError(
            f"{timeframe.value} contains {report.future_rows} future and "
            f"{report.incomplete_rows} incomplete rows"
        )
    return canonical.reset_index(drop=True)
