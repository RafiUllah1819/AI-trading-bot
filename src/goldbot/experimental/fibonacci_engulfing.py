"""Closed-candle engulfing and body-Fibonacci research strategy.

The module observes ordinary OHLC patterns. It makes no claim about hidden
orders or institutional activity and never submits broker orders.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from goldbot.data.validation import TIMEFRAME_DURATION, only_closed_bars
from goldbot.domain import Decision, Timeframe

SUPPORTED_TIMEFRAMES = (
    Timeframe.M15,
    Timeframe.M30,
    Timeframe.H1,
    Timeframe.H4,
    Timeframe.D1,
)


@dataclass(frozen=True)
class EngulfingFibonacciSetup:
    event_id: str
    timeframe: Timeframe
    direction: Decision
    pattern_time: str
    availability_time: str
    detection_time: str
    expiry: str
    status: str
    entry: float
    zone_low: float
    zone_high: float
    stop: float
    target: float
    reward_risk: float
    invalidation: str
    rejection_reasons: tuple[str, ...] = ()


def _direction(previous: pd.Series, engulfing: pd.Series) -> Decision | None:
    previous_open = float(previous["open"])
    previous_close = float(previous["close"])
    current_open = float(engulfing["open"])
    current_close = float(engulfing["close"])
    bullish = (
        previous_close < previous_open
        and current_close > current_open
        and current_open <= previous_close
        and current_close >= previous_open
    )
    bearish = (
        previous_close > previous_open
        and current_close < current_open
        and current_open >= previous_close
        and current_close <= previous_open
    )
    if bullish:
        return Decision.BUY
    if bearish:
        return Decision.SELL
    return None


def _setup_at(
    frame: pd.DataFrame,
    index: int,
    timeframe: Timeframe,
    *,
    now: datetime,
    reward_risk: float,
    target_distance: float | None,
    expiry_bars: int,
) -> EngulfingFibonacciSetup | None:
    previous = frame.iloc[index - 1]
    engulfing = frame.iloc[index]
    direction = _direction(previous, engulfing)
    if direction is None:
        return None
    body_low = min(float(engulfing["open"]), float(engulfing["close"]))
    body_high = max(float(engulfing["open"]), float(engulfing["close"]))
    body_range = body_high - body_low
    if not math.isfinite(body_range) or body_range <= 0:
        return None
    entry = body_low + 0.5 * body_range
    fib_618 = (
        body_low + 0.618 * body_range
        if direction == Decision.BUY
        else body_high - 0.618 * body_range
    )
    zone_low, zone_high = sorted((entry, fib_618))
    pattern_low = min(float(previous["low"]), float(engulfing["low"]))
    pattern_high = max(float(previous["high"]), float(engulfing["high"]))
    stop = pattern_low if direction == Decision.BUY else pattern_high
    risk = abs(entry - stop)
    if not math.isfinite(risk) or risk <= 0:
        return None
    actual_reward_risk = target_distance / risk if target_distance is not None else reward_risk
    target = (
        entry + actual_reward_risk * risk
        if direction == Decision.BUY
        else entry - actual_reward_risk * risk
    )
    duration = TIMEFRAME_DURATION[timeframe]
    pattern_time = pd.Timestamp(engulfing["time"])
    availability = pattern_time + duration
    expiry = availability + expiry_bars * duration
    status = "DEVELOPING"
    detection_time = availability
    reasons: list[str] = ["waiting for the Fibonacci 0.50 body retracement"]
    later = frame.iloc[index + 1 :]
    for _, candle in later.iterrows():
        candle_available = pd.Timestamp(candle["time"]) + duration
        if candle_available > pd.Timestamp(now):
            break
        if candle_available > expiry:
            break
        invalidated = (
            float(candle["close"]) < pattern_low
            if direction == Decision.BUY
            else float(candle["close"]) > pattern_high
        )
        if invalidated:
            status = "REJECTED"
            detection_time = candle_available
            reasons = ["engulfing-pattern wick invalidated before entry"]
            break
        if float(candle["low"]) <= entry <= float(candle["high"]):
            status = "QUALIFIED"
            detection_time = candle_available
            reasons = []
            break
    if status == "DEVELOPING" and pd.Timestamp(now) >= expiry:
        status = "EXPIRED"
        detection_time = expiry
        reasons = ["Fibonacci retracement did not occur before setup expiry"]
    identity = "|".join(
        (
            timeframe.value,
            direction.value,
            pattern_time.isoformat(),
            f"{entry:.8f}",
            f"target-{target_distance if target_distance is not None else reward_risk:.8f}",
        )
    )
    return EngulfingFibonacciSetup(
        event_id=hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24],
        timeframe=timeframe,
        direction=direction,
        pattern_time=pattern_time.isoformat(),
        availability_time=availability.isoformat(),
        detection_time=detection_time.isoformat(),
        expiry=expiry.isoformat(),
        status=status,
        entry=entry,
        zone_low=zone_low,
        zone_high=zone_high,
        stop=stop,
        target=target,
        reward_risk=actual_reward_risk,
        invalidation=(
            f"closed {timeframe.value} candle below {pattern_low:.5f}"
            if direction == Decision.BUY
            else f"closed {timeframe.value} candle above {pattern_high:.5f}"
        ),
        rejection_reasons=tuple(reasons),
    )


def latest_engulfing_fibonacci_setup(
    frame: pd.DataFrame,
    timeframe: Timeframe,
    *,
    now: datetime,
    reward_risk: float = 1.5,
    target_distance: float | None = None,
    expiry_bars: int = 6,
) -> EngulfingFibonacciSetup | None:
    """Return the latest causal setup visible at ``now`` for one timeframe."""
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError("engulfing Fibonacci timeframe must be M15, M30, H1, H4 or D1")
    if now.tzinfo is None:
        raise ValueError("evaluation time must be timezone-aware")
    if reward_risk < 1 or expiry_bars < 1:
        raise ValueError("invalid engulfing Fibonacci configuration")
    if target_distance is not None and target_distance <= 0:
        raise ValueError("target distance must be positive")
    closed = only_closed_bars(frame, timeframe, now=now)
    if len(closed) < 2:
        return None
    search = min(len(closed) - 1, expiry_bars + 2)
    for index in range(len(closed) - 1, len(closed) - search - 1, -1):
        if index < 1:
            break
        setup = _setup_at(
            closed,
            index,
            timeframe,
            now=now,
            reward_risk=reward_risk,
            target_distance=target_distance,
            expiry_bars=expiry_bars,
        )
        if setup is not None:
            return setup
    return None


def backtest_engulfing_fibonacci(
    frame: pd.DataFrame,
    timeframe: Timeframe,
    *,
    reward_risk: float = 1.5,
    expiry_bars: int = 6,
    holding_bars: int = 12,
    point: float = 0.01,
    slippage_points: float = 5.0,
    breakeven_trigger_r: float | None = None,
    target_distance: float | None = None,
    breakeven_trigger_distance: float | None = None,
) -> pd.DataFrame:
    """Causal one-position replay with conservative same-bar barrier handling."""
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError("unsupported timeframe")
    if min(reward_risk, expiry_bars, holding_bars, point) <= 0 or slippage_points < 0:
        raise ValueError("invalid backtest configuration")
    if breakeven_trigger_r is not None and not 0 < breakeven_trigger_r < reward_risk:
        raise ValueError("breakeven trigger must be positive and below the target")
    if target_distance is not None and target_distance <= 0:
        raise ValueError("target distance must be positive")
    if breakeven_trigger_distance is not None:
        if target_distance is None:
            raise ValueError("distance-based breakeven requires a target distance")
        if not 0 < breakeven_trigger_distance < target_distance:
            raise ValueError("breakeven distance must be positive and below the target")
    if breakeven_trigger_r is not None and breakeven_trigger_distance is not None:
        raise ValueError("configure only one breakeven trigger")
    ordered = frame.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    records: list[dict[str, object]] = []
    busy_until = -1
    for index in range(1, len(ordered) - 1):
        if index <= busy_until:
            continue
        direction = _direction(ordered.iloc[index - 1], ordered.iloc[index])
        if direction is None:
            continue
        current = ordered.iloc[index]
        body_low = min(float(current["open"]), float(current["close"]))
        body_high = max(float(current["open"]), float(current["close"]))
        entry = body_low + 0.5 * (body_high - body_low)
        pattern_low = min(float(ordered.iloc[index - 1]["low"]), float(current["low"]))
        pattern_high = max(float(ordered.iloc[index - 1]["high"]), float(current["high"]))
        stop = pattern_low if direction == Decision.BUY else pattern_high
        risk = abs(entry - stop)
        if not math.isfinite(risk) or risk <= 0:
            continue
        target_r = target_distance / risk if target_distance is not None else reward_risk
        target = entry + target_r * risk if direction == Decision.BUY else entry - target_r * risk
        entry_index: int | None = None
        invalidated = False
        for candidate_index in range(index + 1, min(len(ordered), index + expiry_bars + 1)):
            candle = ordered.iloc[candidate_index]
            invalidated = (
                float(candle["close"]) < pattern_low
                if direction == Decision.BUY
                else float(candle["close"]) > pattern_high
            )
            if invalidated:
                break
            if float(candle["low"]) <= entry <= float(candle["high"]):
                entry_index = candidate_index
                break
        if invalidated or entry_index is None:
            continue
        exit_index = min(len(ordered) - 1, entry_index + holding_bars)
        gross_r = 0.0
        exit_reason = "TIME_EXIT"
        breakeven_active = False
        for candidate_index in range(entry_index, exit_index + 1):
            candle = ordered.iloc[candidate_index]
            active_stop = entry if breakeven_active else stop
            stop_hit = (
                float(candle["low"]) <= active_stop
                if direction == Decision.BUY
                else float(candle["high"]) >= active_stop
            )
            target_hit = (
                float(candle["high"]) >= target
                if direction == Decision.BUY
                else float(candle["low"]) <= target
            )
            if stop_hit:
                gross_r = 0.0 if breakeven_active else -1.0
                exit_reason = "BREAKEVEN" if breakeven_active else "STOP"
                exit_index = candidate_index
                break
            if target_hit:
                gross_r = target_r
                exit_reason = "TARGET"
                exit_index = candidate_index
                break
            trigger_r = (
                breakeven_trigger_distance / risk
                if breakeven_trigger_distance is not None
                else breakeven_trigger_r
            )
            if trigger_r is not None and not breakeven_active:
                trigger = (
                    entry + trigger_r * risk
                    if direction == Decision.BUY
                    else entry - trigger_r * risk
                )
                trigger_hit = (
                    float(candle["high"]) >= trigger
                    if direction == Decision.BUY
                    else float(candle["low"]) <= trigger
                )
                # Arm at this candle's close. This avoids assuming an unknown
                # intrabar order between the trigger and a later retracement.
                if trigger_hit:
                    breakeven_active = True
        else:
            exit_close = float(ordered.iloc[exit_index]["close"])
            gross_r = (
                (exit_close - entry) / risk
                if direction == Decision.BUY
                else (entry - exit_close) / risk
            )
        spread_points = max(0.0, float(ordered.iloc[entry_index].get("spread", 0.0)))
        cost_distance = spread_points * point + 2 * slippage_points * point
        cost_r = cost_distance / risk
        records.append(
            {
                "timeframe": timeframe.value,
                "direction": direction.value,
                "pattern_time": pd.Timestamp(current["time"]),
                "entry_time": pd.Timestamp(ordered.iloc[entry_index]["time"]),
                "exit_time": pd.Timestamp(ordered.iloc[exit_index]["time"]),
                "entry": entry,
                "stop": stop,
                "target": target,
                "risk_distance": risk,
                "gross_r": gross_r,
                "cost_r": cost_r,
                "net_r": gross_r - cost_r,
                "gross_price_move": gross_r * risk,
                "cost_price_move": cost_distance,
                "net_price_move": gross_r * risk - cost_distance,
                "exit_reason": exit_reason,
                "breakeven_trigger_r": breakeven_trigger_r,
                "target_distance": target_distance,
                "breakeven_trigger_distance": breakeven_trigger_distance,
            }
        )
        busy_until = exit_index
    return pd.DataFrame.from_records(records)
