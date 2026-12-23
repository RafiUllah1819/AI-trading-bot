"""Closed-M5 EMA 9/15 directional crossover signals for forward-only research."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import NamedTuple

import pandas as pd

from goldbot.features.indicators import adx, atr, ema, ema_crossovers

EMA915_TREND_1R_BE5 = "m5_ema9_15_trend_1r_be5"
EMA915_TREND_BE_TRIGGER_USD = 10.0  # was 5.0 until 22 Dec 2026 (user moved it after the M1 check)
M5 = timedelta(minutes=5)


class TrendCross(NamedTuple):
    sign: int
    stop: float


def ema915_trend_frame(closed_m5: pd.DataFrame) -> pd.DataFrame:
    """Return causal trend qualifications; every input row must already be closed."""
    frame = closed_m5.sort_values("time").drop_duplicates("time").copy().reset_index(drop=True)
    frame["time"] = pd.to_datetime(frame["time"], utc=True).astype("datetime64[ns, UTC]")
    frame["fast"] = ema(frame["close"], 9)
    frame["slow"] = ema(frame["close"], 15)
    up, down = ema_crossovers(frame["fast"], frame["slow"])
    frame["direction"] = pd.Series(None, index=frame.index, dtype=object)
    frame.loc[up, "direction"] = "BUY"
    frame.loc[down, "direction"] = "SELL"
    frame["closed_at"] = frame["time"] + pd.Timedelta(minutes=5)
    frame["atr"] = atr(frame, 14)
    frame["adx"], _, _ = adx(frame, 14)
    travel = frame["close"].diff().abs().rolling(10).sum()
    frame["efficiency"] = (frame["close"] - frame["close"].shift(10)).abs() / travel
    frame["fast_slope"] = frame["fast"].diff(3)
    frame["slow_slope"] = frame["slow"].diff(3)
    frame["buy_swing"] = frame["low"].rolling(5).min()
    frame["sell_swing"] = frame["high"].rolling(5).max()
    continuous = frame["time"].diff().eq(pd.Timedelta(minutes=5)).rolling(10).sum().eq(10)
    sign = frame["direction"].map({"BUY": 1.0, "SELL": -1.0})
    beyond = ((frame["close"] > frame[["fast", "slow"]].max(axis=1)) & (sign == 1)) | (
        (frame["close"] < frame[["fast", "slow"]].min(axis=1)) & (sign == -1)
    )
    frame["trend_qualified"] = (
        continuous
        & (frame["adx"] >= 20)
        & (frame["efficiency"] >= 0.35)
        & (sign * frame["fast_slope"] >= 0.10 * frame["atr"])
        & (sign * frame["slow_slope"] >= 0.05 * frame["atr"])
        & (sign * (frame["close"] - frame["open"]) >= 0.35 * frame["atr"])
        & beyond
    )
    return frame


def ema915_trend_signals(
    closed_m5: pd.DataFrame, tick_size: float, digits: int,
) -> dict[datetime, TrendCross]:
    """Return one next-open decision per qualified cross, with a five-bar swing stop."""
    frame = ema915_trend_frame(closed_m5)
    signals: dict[datetime, TrendCross] = {}
    for row in frame.loc[frame["trend_qualified"]].itertuples(index=False):
        sign = 1 if row.direction == "BUY" else -1
        stop = row.buy_swing - tick_size if sign == 1 else row.sell_swing + tick_size
        signals[row.closed_at.to_pydatetime().astimezone(UTC)] = TrendCross(
            sign, round(stop, digits),
        )
    return signals
