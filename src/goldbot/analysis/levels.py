from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from goldbot.domain import Timeframe


@dataclass(frozen=True)
class PriceZone:
    timeframe: Timeframe
    side: str
    low: float
    high: float
    midpoint: float
    touches: int
    distance_atr: float
    strength: float
    volume_ratio: float
    volume_confirmed: bool
    role_reversed: bool


_TIMEFRAME_WEIGHT = {
    Timeframe.M5: 0.75,
    Timeframe.M15: 1.0,
    Timeframe.H1: 1.6,
    Timeframe.H4: 2.4,
}


def detect_price_zones(
    frame: pd.DataFrame,
    timeframe: Timeframe,
    *,
    pivot_radius: int = 2,
    lookback: int = 240,
    tolerance_atr: float = 0.35,
    max_each_side: int = 3,
    require_high_volume: bool = False,
    minimum_volume_ratio: float = 1.25,
) -> tuple[PriceZone, ...]:
    """Build ATR-width zones from confirmed, clustered swing pivots.

    The final ``pivot_radius`` candles cannot become pivots, which prevents a live
    decision from using future candles to confirm the latest high or low.
    """
    if len(frame) < 30 or "atr_14" not in frame:
        return ()
    sample = frame.tail(lookback).reset_index(drop=True)
    current = sample.iloc[-1]
    close = float(current["close"])
    atr = float(current["atr_14"])
    if not np.isfinite(atr) or atr <= 0:
        return ()
    tolerance = atr * tolerance_atr
    pivots: list[tuple[float, int, str, float]] = []
    for index in range(pivot_radius, len(sample) - pivot_radius):
        window = sample.iloc[index - pivot_radius : index + pivot_radius + 1]
        high = float(sample.iloc[index]["high"])
        low = float(sample.iloc[index]["low"])
        volume_ratio = float(sample.iloc[index].get("tick_volume_ratio", 1.0))
        signed_volume = float(sample.iloc[index].get("signed_tick_volume", 0.0))
        high_allowed = not require_high_volume or (
            volume_ratio >= minimum_volume_ratio and signed_volume < 0
        )
        low_allowed = not require_high_volume or (
            volume_ratio >= minimum_volume_ratio and signed_volume > 0
        )
        if high_allowed and high >= float(window["high"].max()):
            pivots.append((high, index, "RESISTANCE", volume_ratio))
        if low_allowed and low <= float(window["low"].min()):
            pivots.append((low, index, "SUPPORT", volume_ratio))

    clusters: list[dict[str, object]] = []
    for price, index, origin, volume_ratio in sorted(pivots, key=lambda item: item[0]):
        matching = next(
            (
                cluster
                for cluster in clusters
                if abs(price - cast(float, cluster["midpoint"])) <= tolerance
            ),
            None,
        )
        if matching is None:
            clusters.append(
                {
                    "prices": [price],
                    "indices": [index],
                    "origins": [origin],
                    "volume_ratios": [volume_ratio],
                    "midpoint": price,
                }
            )
            continue
        prices = matching["prices"]
        indices = matching["indices"]
        origins = matching["origins"]
        volume_ratios = matching["volume_ratios"]
        assert isinstance(prices, list) and isinstance(indices, list)
        assert isinstance(origins, list) and isinstance(volume_ratios, list)
        prices.append(price)
        indices.append(index)
        origins.append(origin)
        volume_ratios.append(volume_ratio)
        matching["midpoint"] = float(np.mean(prices))

    zones: list[PriceZone] = []
    for cluster in clusters:
        prices = cluster["prices"]
        indices = cluster["indices"]
        origins = cluster["origins"]
        volume_ratios = cluster["volume_ratios"]
        assert isinstance(prices, list) and isinstance(indices, list)
        assert isinstance(origins, list) and isinstance(volume_ratios, list)
        touches = len(prices)
        if touches < 2:
            continue
        midpoint = float(np.mean(prices))
        side = "SUPPORT" if midpoint < close else "RESISTANCE"
        recency = max(indices) / max(1, len(sample) - 1)
        average_volume_ratio = float(np.mean(volume_ratios))
        volume_confirmed = average_volume_ratio >= minimum_volume_ratio
        role_reversed = any(origin != side for origin in origins)
        strength = (
            _TIMEFRAME_WEIGHT[timeframe]
            * (1 + 0.22 * min(touches - 1, 5))
            * (0.75 + 0.25 * recency)
            * min(1.6, max(0.85, average_volume_ratio))
        )
        zones.append(
            PriceZone(
                timeframe=timeframe,
                side=side,
                low=round(midpoint - tolerance, 5),
                high=round(midpoint + tolerance, 5),
                midpoint=round(midpoint, 5),
                touches=touches,
                distance_atr=round(abs(midpoint - close) / atr, 4),
                strength=round(strength, 4),
                volume_ratio=round(average_volume_ratio, 4),
                volume_confirmed=volume_confirmed,
                role_reversed=role_reversed,
            )
        )

    selected: list[PriceZone] = []
    for side in ("SUPPORT", "RESISTANCE"):
        candidates = [zone for zone in zones if zone.side == side]
        candidates.sort(key=lambda zone: (zone.distance_atr, -zone.strength))
        selected.extend(candidates[:max_each_side])
    return tuple(sorted(selected, key=lambda zone: zone.midpoint))


def classify_price_action(frame: pd.DataFrame) -> str:
    """Classify closed-candle rejection, breakout, or retest evidence."""
    if len(frame) < 25:
        return "NONE"
    current = frame.iloc[-1]
    previous = frame.iloc[-2]
    atr = float(current["atr_14"])
    if not np.isfinite(atr) or atr <= 0:
        return "NONE"

    prior_resistance = frame["high"].shift(1).rolling(20).max()
    prior_support = frame["low"].shift(1).rolling(20).min()
    resistance = float(prior_resistance.iloc[-1])
    support = float(prior_support.iloc[-1])
    open_price = float(current["open"])
    close = float(current["close"])
    high = float(current["high"])
    low = float(current["low"])
    body = max(abs(close - open_price), atr * 0.03)
    upper_wick = high - max(open_price, close)
    lower_wick = min(open_price, close) - low

    recent_resistance = prior_resistance.iloc[-6:-1]
    recent_support = prior_support.iloc[-6:-1]
    recent_closes = frame["close"].iloc[-6:-1]
    bullish_breakouts = recent_closes > recent_resistance
    bearish_breakouts = recent_closes < recent_support
    tolerance = 0.20 * atr
    if bool(bullish_breakouts.any()):
        level = float(recent_resistance[bullish_breakouts].iloc[-1])
        if low <= level + tolerance and close > level:
            return "BULLISH_RETEST"
    if bool(bearish_breakouts.any()):
        level = float(recent_support[bearish_breakouts].iloc[-1])
        if high >= level - tolerance and close < level:
            return "BEARISH_RETEST"
    if close > resistance and float(previous["close"]) <= resistance:
        return "BULLISH_BREAKOUT"
    if close < support and float(previous["close"]) >= support:
        return "BEARISH_BREAKOUT"
    if lower_wick >= 1.5 * body and lower_wick >= 0.15 * atr and close > open_price:
        return "BULLISH_REJECTION"
    if upper_wick >= 1.5 * body and upper_wick >= 0.15 * atr and close < open_price:
        return "BEARISH_REJECTION"
    return "NONE"


def nearest_opposing_zone(
    zones: tuple[PriceZone, ...], direction: str, price: float
) -> PriceZone | None:
    if direction == "BUY":
        candidates = [zone for zone in zones if zone.side == "RESISTANCE" and zone.low > price]
        return min(candidates, key=lambda zone: zone.low, default=None)
    candidates = [zone for zone in zones if zone.side == "SUPPORT" and zone.high < price]
    return max(candidates, key=lambda zone: zone.high, default=None)
