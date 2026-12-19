"""Validate MT5 tick timestamps after an explicit verified broker-clock adjustment."""

from __future__ import annotations

import math
from datetime import UTC, datetime


def quote_age_seconds(time_msc: int, now: datetime, offset_seconds: int = 0) -> float:
    """Offset is the observed raw MT5 timestamp minus real UTC time.

    Default zero fails closed. Never infer or silently apply a broker offset.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if not isinstance(offset_seconds, int) or abs(offset_seconds) > 43200:
        raise ValueError("invalid MT5 timestamp offset")
    stamp = int(time_msc) / 1000.0
    if not math.isfinite(stamp) or stamp <= 0:
        raise ValueError("invalid MT5 tick timestamp")
    return now.astimezone(UTC).timestamp() - (stamp - offset_seconds)


def validated_quote_age(
    time_msc: int, now: datetime, offset_seconds: int, max_age: int, max_future: int = 5
) -> float:
    age = quote_age_seconds(time_msc, now, offset_seconds)
    if age > max_age or age < -max_future:
        raise ValueError(
            f"MT5 quote age invalid after configured offset: {age:.1f}s (offset={offset_seconds}s)"
        )
    return age
