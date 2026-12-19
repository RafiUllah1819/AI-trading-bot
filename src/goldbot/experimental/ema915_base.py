"""Closed-candle signals for the EMA9/15 compact-base shadow comparison."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from math import atan, degrees, isfinite
from typing import NamedTuple

import pandas as pd

from goldbot.features.indicators import atr, ema

EMA915_ALL = "m5_ema915_base_all_hours"
EMA915_MORNING = "m5_ema915_base_pkt_morning"
EMA915_MODES = (EMA915_ALL, EMA915_MORNING)
EMA915_TARGET_USD = 8
M5 = timedelta(minutes=5)


class BaseBreak(NamedTuple):
    sign: int
    stop: float


def ema915_base_signals(
    closed_m5: pd.DataFrame, tick_size: float, digits: int,
) -> dict[datetime, BaseBreak]:
    """Return at most one confirmed break per crossover, using only closed candles."""
    fast = ema(closed_m5["close"], 9).to_numpy()
    slow = ema(closed_m5["close"], 15).to_numpy()
    volatility = atr(closed_m5, 14).to_numpy()
    times = [datetime.fromisoformat(str(t)).astimezone(UTC) for t in closed_m5["time"]]
    opening, high, low, close = (
        closed_m5[column].to_numpy() for column in ("open", "high", "low", "close")
    )
    signals: dict[datetime, BaseBreak] = {}
    active = 0
    cross_at = -1
    for i in range(3, len(times)):
        if times[i] - times[i - 1] != M5:
            active = 0
            continue
        before, current = fast[i - 1] - slow[i - 1], fast[i] - slow[i]
        if before <= 0 < current:
            active, cross_at = 1, i
        elif before >= 0 > current:
            active, cross_at = -1, i
        if not active or i - cross_at > 12 or active * current <= 0:
            active = 0
            continue
        prior_atr = volatility[i - 1]
        if times[i] - times[i - 3] != 3 * M5 or not isfinite(prior_atr) or prior_atr <= 0:
            continue
        base_high = max(high[i - 3:i])
        base_low = min(low[i - 3:i])
        edge = base_high if active == 1 else base_low
        body = active * (close[i] - opening[i])
        if (
            base_high - base_low > 1.5 * prior_atr
            or body < max(0.60 * (high[i] - low[i]), 0.75 * prior_atr)
            or active * (close[i] - edge) <= 0
        ):
            continue
        if active == 1:
            current_atr = volatility[i]
            if not current_atr > 0 or not all(
                degrees(atan((line[i] - line[i - 3]) / current_atr)) >= 30
                for line in (fast, slow)
            ):
                continue
        anchor = base_low if active == 1 else base_high
        signals[times[i] + M5] = BaseBreak(active, round(anchor - active * tick_size, digits))
        active = 0
    return signals
